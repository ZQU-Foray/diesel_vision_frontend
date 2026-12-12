// 哨兵视觉前端 ROS2 壳：相机/回放 → 装甲板检测器（ArmorDetector）→ 发布
// ObservationArray。 上游壳（前端）与下游壳（vision_backend_node）经 ROS 话题
// vision/observations 衔接。 算法（检测/PnP）仍是纯 C++ 前端库（§7.5 去 ROS）；
// 本壳只做 ROS 收发 + 消息填充。
//
//  契约说明（对齐 diesel_interfaces/generated/msg/Observation.msg）：
//  - 装配走唯一入口 ArmorDetector（检测 + PnP + 有效性判定都在核心里），
//    本壳不再自己调 SingleDetector / Solver / 旧 process_armor_solver。
//  - Observation.target_class 取核心的 TargetClass（当前 Armor=0）；armor_id
//    取核心给的 -1「未编号」。协议暂无兵种字段（无 target_type /
//    armor_color），核心的 target_type / armor_color 无法下发，待 interfaces
//    补；此处不拿兵种 id 冒充板号。
//  - 未解算（normal_valid=false）时 xyz_camera / normal_camera / yaw /
//    reprojection_error 四个数值字段一律填 quiet_NaN，禁止填 0。
//    注意 msg 没有 pose_valid 字段：镜像歧义（位置可用但法向不可信）目前也走
//    NaN 分支，属保守口径，待 interfaces 补 pose_valid。
//  - 前端不做朝向估计：yaw 恒填 NaN（协议规定未知时填 NaN，不得填 0 冒充）；
//    后端由 normal_camera 用 atan2 自行求 yaw。
//  - 图像采集时刻用绝对 ROS 时间（与后端壳 X-2 口径一致）。
//  - 手眼/内参来自兵种档案；frame_id 用 camera_optical_frame（REP-105）。
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>

#include "diesel_vision_frontend/armor/armor_detector.hpp"
#include "diesel_vision_frontend/common/detector_registry.hpp"
#include "diesel_vision_frontend/common/observation.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"
#include "mvs_camera.hpp"

#include "diesel_interfaces/msg/observation_array.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fe = diesel_vision_frontend;

namespace diesel_vision_frontend_ros {
namespace msg = diesel_interfaces::msg;

class VisionFrontendNode : public rclcpp::Node {
public:
  explicit VisionFrontendNode(const rclcpp::NodeOptions &options)
      : Node("vision_frontend", options) {
    vehicle_ = declare_parameter<std::string>("vehicle", "infantry");
    model_ = declare_parameter<std::string>("model", "");
    image_dir_ = declare_parameter<std::string>("image_dir", "");
    video_ = declare_parameter<std::string>("video", "");
    rate_hz_ = declare_parameter<double>("rate_hz", 50.0);
    if (model_.empty()) {
      RCLCPP_ERROR(get_logger(), "param 'model' (ONNX path) required");
      throw std::runtime_error("model param required");
    }
    profile_ = fe::load_vehicle_profile(vehicle_);
    // 装配走唯一入口：模型路径由 ROS 参数给，letterbox 几何 / 内参 / 板尺寸全部
    // 来自兵种档案，保证壳与档案一致（不在壳里另造一套解析）。
    fe::DetectorConfig config;
    config.name = "armor";
    config.target_class = fe::TargetClass::Armor;
    config.params["pose_model"] = model_;
    fe::ArmorDetectorOptions det_options =
        fe::ArmorDetectorOptions::from_config(config, profile_);
    // 手眼外参不在 from_config 里读，按档案在此显式补上（相机系 → 云台系）。
    det_options.camera_to_gimbal.R = profile_.extrinsics_R;
    det_options.camera_to_gimbal.t = profile_.extrinsics_t;
    RCLCPP_INFO(get_logger(), "detector: %s",
                det_options.describe_consumption().c_str());
    detector_ = std::make_unique<fe::ArmorDetector>(std::move(det_options));

    pub_ = create_publisher<msg::ObservationArray>("vision/observations",
                                                   rclcpp::SensorDataQoS());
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
      } // 回放循环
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
    // 契约：未解算时数值字段一律 quiet_NaN（0 是相机系原点/完美解算，冒充不得）
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    msg::ObservationArray arr;
    arr.stamp = stamp;
    arr.frame_id = "camera_optical_frame";
    for (const auto &obs : observations) {
      msg::Observation o;
      o.stamp = arr.stamp;
      o.frame_id = arr.frame_id;
      o.target_class = static_cast<std::uint8_t>(obs.target_class);
      o.source = obs.source;
      // 核心单模型不识板号，Observation.armor_id 填 -1（未编号）；协议暂无
      // 兵种字段，核心的 target_type / armor_color 无处承载，不硬塞进本字段。
      o.armor_id = static_cast<std::int8_t>(obs.armor_id);
      for (int k = 0; k < 4; ++k) {
        o.corners[2 * k] = obs.corners[k].x;
        o.corners[2 * k + 1] = obs.corners[k].y;
      }
      o.normal_valid = obs.normal_valid;
      if (obs.normal_valid) {
        o.xyz_camera = {float(obs.xyz_camera[0]), float(obs.xyz_camera[1]),
                        float(obs.xyz_camera[2])};
        o.normal_camera = {float(obs.normal_camera[0]),
                           float(obs.normal_camera[1]),
                           float(obs.normal_camera[2])};
        // 协议：yaw 未知填 NaN、不得填 0；前端不估朝向，后端由法向求 yaw。
        o.yaw = kNaN;
        o.reprojection_error = static_cast<float>(obs.reprojection_error);
      } else {
        // 镜像解 / 未标定 / 未解算：位置与法向都不可信，四个字段全 NaN。
        o.xyz_camera = {kNaN, kNaN, kNaN};
        o.normal_camera = {kNaN, kNaN, kNaN};
        o.yaw = kNaN;
        o.reprojection_error = kNaN;
      }
      o.confidence = static_cast<float>(obs.confidence);
      arr.observations.push_back(o);
    }
    pub_->publish(arr);
  }

  std::string vehicle_, model_, image_dir_, video_;
  double rate_hz_;
  fe::VehicleProfile profile_;
  std::unique_ptr<fe::ArmorDetector> detector_;
  std::unique_ptr<diesel_vision_tools::MvsCamera> camera_;
  cv::VideoCapture cap_;
  std::vector<std::string> files_;
  std::size_t idx_ = 0;
  rclcpp::Publisher<msg::ObservationArray>::SharedPtr pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

} // namespace diesel_vision_frontend_ros

RCLCPP_COMPONENTS_REGISTER_NODE(diesel_vision_frontend_ros::VisionFrontendNode)
