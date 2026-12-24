// 哨兵视觉前端 ROS2 薄壳（可选）：相机/回放 → ArmorDetector →
// VisionObservationArray。 上游薄壳与下游后端薄壳经 vision/observations
// 衔接；算法仍在纯 C++ 核心库。
//
// 契约（diesel_ros_interfaces_onboard/msg/VisionObservationArray.msg）：
// - header.frame_id = camera_optical_frame；header.stamp 用 ROS 时钟。
// - 数组级 source = 0（自身相机）；每条观测带 target_type / armor_color /
//   pose_valid / normal_valid 等字段。
// - 内部 C++ 枚举：target_type -1/0/1/2，armor_color Blue/Red/Unknown；
//   消息层按 fail-closed 映射：target_type 0 unknown/1 sentry/2 infantry/3
//   heavy， armor_color 0 unknown/1 red/2 blue。
// - pose_valid=false 时 xyz_camera 全 0；normal_valid=false 时 normal_camera 全
// 0。
// - 不放 yaw / corners / armor_type；不放每观测 stamp/frame_id。
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>

#include "diesel_vision_frontend/armor/armor_detector.hpp"
#include "diesel_vision_frontend/common/detector_registry.hpp"
#include "diesel_vision_frontend/common/observation.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"
#include "mvs_camera.hpp"

#include "diesel_ros_interfaces_onboard/msg/vision_observation.hpp"
#include "diesel_ros_interfaces_onboard/msg/vision_observation_array.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fe = diesel_vision_frontend;

namespace diesel_vision_frontend_ros {
namespace msg = diesel_ros_interfaces_onboard::msg;

std::uint8_t target_type_to_msg(int target_type) {
  switch (target_type) {
  case 0:
    return 1; // SENTRY
  case 1:
    return 2; // INFANTRY
  case 2:
    return 3; // HEAVY
  default:
    return 0; // UNKNOWN
  }
}

std::uint8_t armor_color_to_msg(const std::optional<fe::ArmorColor> &color) {
  if (!color) {
    return 0;
  }
  switch (*color) {
  case fe::ArmorColor::Red:
    return 1;
  case fe::ArmorColor::Blue:
    return 2;
  default:
    return 0;
  }
}

class VisionFrontendNode : public rclcpp::Node {
public:
  explicit VisionFrontendNode(const rclcpp::NodeOptions &options)
      : Node("vision_frontend", options) {
    vehicle_ = declare_parameter<std::string>("vehicle", "sentry");
    model_ = declare_parameter<std::string>("model", "");
    image_dir_ = declare_parameter<std::string>("image_dir", "");
    video_ = declare_parameter<std::string>("video", "");
    rate_hz_ = declare_parameter<double>("rate_hz", 50.0);
    // 当前单模型输出灯带端点：PnP 物点尺寸是“灯带间距 × 灯带长度”。
    // 允许参数覆盖，默认值对应本队小装甲板 0.135 × 0.056 m。
    pnp_width_m_ = declare_parameter<double>("pnp_width_m", 0.135);
    pnp_height_m_ = declare_parameter<double>("pnp_height_m", 0.056);
    if (model_.empty()) {
      RCLCPP_ERROR(get_logger(), "param 'model' (ONNX path) required");
      throw std::runtime_error("model param required");
    }
    if (!std::isfinite(rate_hz_) || rate_hz_ <= 0.0) {
      RCLCPP_ERROR(get_logger(), "param 'rate_hz' must be positive");
      throw std::runtime_error("rate_hz must be positive");
    }
    if (!std::isfinite(pnp_width_m_) || pnp_width_m_ <= 0.0 ||
        !std::isfinite(pnp_height_m_) || pnp_height_m_ <= 0.0) {
      RCLCPP_ERROR(get_logger(),
                   "params 'pnp_width_m'/'pnp_height_m' must be positive");
      throw std::runtime_error("pnp keypoint size must be positive");
    }
    profile_ = fe::load_vehicle_profile(vehicle_);
    fe::DetectorConfig config;
    config.name = "armor";
    config.target_class = fe::TargetClass::Armor;
    config.params["pose_model"] = model_;
    config.params["pnp_width_m"] = std::to_string(pnp_width_m_);
    config.params["pnp_height_m"] = std::to_string(pnp_height_m_);
    fe::ArmorDetectorOptions det_options =
        fe::ArmorDetectorOptions::from_config(config, profile_);
    det_options.camera_to_gimbal.R = profile_.extrinsics_R;
    det_options.camera_to_gimbal.t = profile_.extrinsics_t;
    RCLCPP_INFO(get_logger(), "detector: %s",
                det_options.describe_consumption().c_str());
    detector_ = std::make_unique<fe::ArmorDetector>(std::move(det_options));

    pub_ = create_publisher<msg::VisionObservationArray>(
        "vision/observations", rclcpp::SensorDataQoS());
    if (!image_dir_.empty()) {
      cv::glob(image_dir_ + "/*.jpg", files_, false);
      std::sort(files_.begin(), files_.end());
    } else if (!video_.empty()) {
      cap_.open(video_);
    } else {
      diesel_vision_tools::CameraSettings s;
      s.width = profile_.camera_width;
      s.height = profile_.camera_height;
      s.exposure_us = profile_.exposure_us;
      s.gain = profile_.gain;
      camera_ = std::make_unique<diesel_vision_tools::MvsCamera>(0, s);
    }
    const auto period = std::chrono::duration<double>(1.0 / rate_hz_);
    timer_ = create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(period),
        [this] { tick(); });
    RCLCPP_INFO(get_logger(),
                "vision_frontend shell up: vehicle=%s rate=%.0fHz",
                vehicle_.c_str(), rate_hz_);
  }

private:
  void tick() {
    cv::Mat img;
    if (!files_.empty()) {
      if (idx_ >= files_.size()) {
        idx_ = 0;
      }
      img = cv::imread(files_[idx_++]);
    } else if (cap_.isOpened()) {
      if (!cap_.read(img) || img.empty())
        return;
    } else if (camera_) {
      unsigned int fn = 0;
      if (!camera_->read(img, fn))
        return;
    } else {
      return;
    }
    if (img.empty())
      return;

    const rclcpp::Time stamp = this->now();
    const std::uint64_t stamp_ns =
        static_cast<std::uint64_t>(stamp.nanoseconds());
    const std::vector<fe::Observation> observations =
        detector_->detect(img, stamp_ns);
    msg::VisionObservationArray arr;
    arr.header.stamp = stamp;
    arr.header.frame_id = "camera_optical_frame";
    arr.source = static_cast<std::uint8_t>(fe::ObservationSource::OwnCamera);
    for (const auto &obs : observations) {
      msg::VisionObservation o;
      o.target_class = static_cast<std::uint8_t>(obs.target_class);
      o.pose_valid = obs.pose_valid;
      o.normal_valid = obs.normal_valid;
      if (obs.pose_valid) {
        o.xyz_camera.x = obs.xyz_camera[0];
        o.xyz_camera.y = obs.xyz_camera[1];
        o.xyz_camera.z = obs.xyz_camera[2];
      }
      if (obs.normal_valid) {
        o.normal_camera.x = obs.normal_camera[0];
        o.normal_camera.y = obs.normal_camera[1];
        o.normal_camera.z = obs.normal_camera[2];
      }
      o.confidence = static_cast<float>(obs.confidence);
      o.reprojection_error = static_cast<float>(obs.reprojection_error);
      o.armor_id = static_cast<std::int8_t>(obs.armor_id);
      o.target_type = target_type_to_msg(obs.target_type);
      o.armor_color = armor_color_to_msg(obs.armor_color);
      arr.observations.push_back(o);
    }
    pub_->publish(arr);
  }

  std::string vehicle_, model_, image_dir_, video_;
  double rate_hz_;
  double pnp_width_m_ = 0.135;
  double pnp_height_m_ = 0.056;
  fe::VehicleProfile profile_;
  std::unique_ptr<fe::ArmorDetector> detector_;
  std::unique_ptr<diesel_vision_tools::MvsCamera> camera_;
  cv::VideoCapture cap_;
  std::vector<std::string> files_;
  std::size_t idx_ = 0;
  rclcpp::Publisher<msg::VisionObservationArray>::SharedPtr pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

} // namespace diesel_vision_frontend_ros

RCLCPP_COMPONENTS_REGISTER_NODE(diesel_vision_frontend_ros::VisionFrontendNode)
