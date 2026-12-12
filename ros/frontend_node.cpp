// 哨兵视觉前端 ROS2 壳：相机/回放 → 单模型检测 → PnP → 发布 ObservationArray。
// 上游壳（前端）与下游壳（vision_backend_node）经 ROS 话题 vision/observations
// 衔接。 算法（检测/PnP）仍是纯 C++ 前端库（§7.5 去 ROS）；本壳只做 ROS 收发 +
// 消息填充。
//
//  provisional 说明：
//  - Observation.target_class 填 Armor(0)；兵种(哨兵/步兵)契约暂无独立字段，
//    暂以 armor_id 携带前端 detection.id（兵种），后端壳按 target_class
//    取先验，待契约细化。
//  - 图像采集时刻用绝对 ROS 时间（与后端壳 X-2 口径一致）。
//  - 手眼/内参来自兵种档案；frame_id 用 camera_optical_frame（REP-105）。
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>

#include "diesel_vision_frontend/armor/armor_pipeline.hpp"
#include "diesel_vision_frontend/armor/pnp_solver.hpp"
#include "diesel_vision_frontend/armor/single_detector.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"
#include "mvs_camera.hpp"

#include "diesel_interfaces/msg/observation_array.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <memory>
#include <string>
#include <thread>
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
    fe::Camera2gimbal c2g;
    c2g.R = profile_.extrinsics_R;
    c2g.t = profile_.extrinsics_t;
    solver_ = std::make_unique<fe::Solver>(profile_.camera_matrix,
                                           profile_.distortion, c2g);
    fe::SingleDetectorOptions opt;
    opt.model = model_;
    opt.input_w = profile_.model_input_w > 0 ? profile_.model_input_w : 640;
    opt.input_h = profile_.model_input_h > 0 ? profile_.model_input_h : 480;
    detector_ = std::make_unique<fe::SingleDetector>(opt);
    size_ = fe::ArmorSize{float(profile_.armor_width_m),
                          float(profile_.armor_height_m)};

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

    const auto detected = detector_->detect(img);
    const auto solved =
        fe::process_armor_solver(detected.armors, *solver_, size_);
    msg::ObservationArray arr;
    arr.stamp = this->now();
    arr.frame_id = "camera_optical_frame";
    for (const auto &a : solved.armors) {
      if (a.detection.corners.size() != 4)
        continue;
      msg::Observation o;
      o.stamp = arr.stamp;
      o.frame_id = arr.frame_id;
      o.target_class = 0;          // Armor
      o.source = 0;                // OwnCamera
      o.armor_id = a.detection.id; // provisional：携带兵种，待契约细化板号
      for (int k = 0; k < 4; ++k) {
        o.corners[2 * k] = a.detection.corners[k].x;
        o.corners[2 * k + 1] = a.detection.corners[k].y;
      }
      o.xyz_camera = {float(a.pose.tvec_in_camera[0]),
                      float(a.pose.tvec_in_camera[1]),
                      float(a.pose.tvec_in_camera[2])};
      const auto n = a.pose.R_armor2camera * cv::Vec3d(0.0, 0.0, -1.0);
      o.normal_camera = {float(n[0]), float(n[1]), float(n[2])};
      o.normal_valid = a.pose.success && !a.pose.pnp_ambiguous;
      o.yaw = 0.0F;
      o.confidence = float(a.detection.confidence);
      o.reprojection_error = a.pose.reprojection_error;
      arr.observations.push_back(o);
    }
    pub_->publish(arr);
  }

  std::string vehicle_, model_, image_dir_, video_;
  double rate_hz_;
  fe::VehicleProfile profile_;
  std::unique_ptr<fe::Solver> solver_;
  std::unique_ptr<fe::SingleDetector> detector_;
  fe::ArmorSize size_{};
  std::unique_ptr<diesel_vision_tools::MvsCamera> camera_;
  cv::VideoCapture cap_;
  std::vector<std::string> files_;
  std::size_t idx_ = 0;
  rclcpp::Publisher<msg::ObservationArray>::SharedPtr pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

} // namespace diesel_vision_frontend_ros

RCLCPP_COMPONENTS_REGISTER_NODE(diesel_vision_frontend_ros::VisionFrontendNode)
