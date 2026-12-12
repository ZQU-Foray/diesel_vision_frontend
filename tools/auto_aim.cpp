// 步兵/重装自动瞄准入口（纯 C++，不依赖 ROS2）。
// 链路：相机/回放 → 单模型检测 → PnP → 后端 AimPipeline → 云台目标角
//       → （可选）NativeControlLoop 经 platform RoboLink 下发。
// 无 --link-device 时为干跑：只产出并打印瞄准角，不下发任何控制。
#include "cli_parse.hpp"

#include "diesel_vision_frontend/armor/armor_pipeline.hpp"
#include "diesel_vision_frontend/armor/pnp_solver.hpp"
#include "diesel_vision_frontend/armor/single_detector.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"
#include "mvs_camera.hpp"

#include "diesel_vision_backend/armor/aim_pipeline.hpp"
#include "diesel_vision_backend/armor/native_control_loop.hpp"
#include "diesel_vision_backend/armor/observation.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace fe = diesel_vision_frontend;
namespace be = diesel_vision_backend;

namespace {
double steady_s() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
} // namespace

int main(int argc, char **argv) {
  std::string vehicle = "standard3";
  std::string model_path;
  std::string image_dir;
  std::string video_path;
  std::string link_device;
  bool arm = false;
  int max_frames = 0;
  double exposure_us = -1.0, gain = -1.0, rate_deg_s = 30.0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      return i + 1 < argc ? argv[++i] : std::string();
    };
    if (a == "--vehicle")
      vehicle = next();
    else if (a == "--model")
      model_path = next();
    else if (a == "--images")
      image_dir = next();
    else if (a == "--video")
      video_path = next();
    else if (a == "--link-device")
      link_device = next();
    else if (a == "--arm")
      arm = true;
    else if (a == "--max-frames") {
      if (!diesel_vision_tools::parse_cli_int(next(), max_frames)) {
        std::cerr << "invalid value for --max-frames\n";
        return 2;
      }
    } else if (a == "--exposure-us") {
      if (!diesel_vision_tools::parse_cli_double(next(), exposure_us)) {
        std::cerr << "invalid value for --exposure-us\n";
        return 2;
      }
    } else if (a == "--gain") {
      if (!diesel_vision_tools::parse_cli_double(next(), gain)) {
        std::cerr << "invalid value for --gain\n";
        return 2;
      }
    } else if (a == "--rate-deg-s") {
      if (!diesel_vision_tools::parse_cli_double(next(), rate_deg_s)) {
        std::cerr << "invalid value for --rate-deg-s\n";
        return 2;
      }
    }
  }
  if (model_path.empty()) {
    std::cerr << "usage: --model ONNX [--vehicle NAME] [--images DIR | --video "
                 "FILE | 实时相机]\n"
                 "       [--link-device PATH --arm] [--max-frames N] "
                 "[--exposure-us U] [--gain G]\n";
    return 2;
  }

  const fe::VehicleProfile profile = fe::load_vehicle_profile(vehicle);
  if (!profile.has_intrinsics()) {
    std::cerr << "profile has no intrinsics\n";
    return 2;
  }
  fe::Camera2gimbal c2g;
  c2g.R = profile.extrinsics_R;
  c2g.t = profile.extrinsics_t;
  fe::Solver solver(profile.camera_matrix, profile.distortion, c2g);
  fe::SingleDetectorOptions det_options;
  det_options.model = model_path;
  det_options.input_w = profile.model_input_w > 0 ? profile.model_input_w : 640;
  det_options.input_h = profile.model_input_h > 0 ? profile.model_input_h : 480;
  if (arm && !det_options.confirm_color) {
    std::cerr
        << "[auto_aim] 当前模型颜色未验收，禁止 arm；请先完成敌我确认验收\n";
    return 2;
  }
  fe::SingleDetector detector(det_options);
  const fe::ArmorSize size{static_cast<float>(profile.armor_width_m),
                           static_cast<float>(profile.armor_height_m)};

  be::HandEyeCalibration handeye;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      handeye.rotation(r, c) = profile.extrinsics_R(r, c);
  handeye.translation_m =
      Eigen::Vector3d(profile.extrinsics_t[0], profile.extrinsics_t[1],
                      profile.extrinsics_t[2]);
  be::AimPipelineConfig cfg;
  cfg.backend = be::AimBackend::TrackerEkf;
  cfg.tracker = be::runtime_tracker_config(0.092, 0.25);
  be::AimPipeline pipeline(handeye, cfg);

  // 控制输出（任务2）：经 platform RoboLink，不在本入口直接开 USB。
  std::unique_ptr<be::NativeControlLoop> control;
  if (!link_device.empty()) {
    control = std::make_unique<be::NativeControlLoop>(link_device);
    control->arm(arm);
    std::cerr << "[auto_aim] control link=" << link_device
              << " arm=" << (arm ? "on" : "off") << "\n";
  } else {
    std::cerr << "[auto_aim] dry-run：无 --link-device，只产瞄准角不下发\n";
  }

  // 帧源：回放图 / 视频 / 实时相机。
  std::vector<std::string> files;
  cv::VideoCapture video;
  std::unique_ptr<diesel_vision_tools::MvsCamera> camera;
  const bool replay_images = !image_dir.empty();
  const bool replay_video = !video_path.empty();
  if (replay_images) {
    cv::glob(image_dir + "/*.jpg", files, false);
    std::sort(files.begin(), files.end());
  } else if (replay_video) {
    video.open(video_path);
    if (!video.isOpened()) {
      std::cerr << "cannot open video\n";
      return 2;
    }
  } else {
    diesel_vision_tools::CameraSettings settings;
    settings.width = profile.camera_width;
    settings.height = profile.camera_height;
    settings.exposure_us = exposure_us >= 0 ? exposure_us : profile.exposure_us;
    settings.gain = gain >= 0 ? gain : profile.gain;
    camera = std::make_unique<diesel_vision_tools::MvsCamera>(0, settings);
  }

  int frames = 0, valid = 0, det_total = 0, submitted = 0;
  const double t0 = steady_s();
  while (true) {
    if (max_frames > 0 && frames >= max_frames)
      break;
    cv::Mat img;
    if (replay_images) {
      if (static_cast<std::size_t>(frames) >= files.size())
        break;
      img = cv::imread(files[frames]);
    } else if (replay_video) {
      if (!video.read(img) || img.empty())
        break;
    } else {
      unsigned int fn = 0;
      if (!camera->read(img, fn))
        continue;
    }
    if (img.empty())
      continue;
    const double t = steady_s() - t0;

    const auto detected = detector.detect(img);
    const auto solved = fe::process_armor_solver(detected.armors, solver, size);
    std::vector<be::Observation> obs;
    for (const auto &armor : solved.armors) {
      if (armor.detection.id < 0 || !armor.pose.success)
        continue;
      be::Observation o;
      o.stamp_s = t;
      o.target_class = be::TargetClass::Armor;
      o.source = be::ObservationSource::OwnCamera;
      o.xyz_camera = Eigen::Vector3d(armor.pose.tvec_in_camera[0],
                                     armor.pose.tvec_in_camera[1],
                                     armor.pose.tvec_in_camera[2]);
      const auto n = armor.pose.R_armor2camera * cv::Vec3d(0.0, 0.0, -1.0);
      o.normal_camera = Eigen::Vector3d(n[0], n[1], n[2]);
      o.armor_id = -1; // Tracker 按几何关联，不按检测顺序伪造板号
      o.target_type = armor.detection.id;
      o.armor_color = armor.detection.color == fe::ArmorColor::Red
                          ? be::ArmorColor::Red
                      : armor.detection.color == fe::ArmorColor::Blue
                          ? be::ArmorColor::Blue
                          : be::ArmorColor::Unknown;
      o.normal_valid = true;
      o.reprojection_error = armor.pose.reprojection_error;
      o.confidence = armor.detection.confidence;
      obs.push_back(o);
    }
    det_total += static_cast<int>(obs.size());
    // 台架假设云台固定：姿态用单位四元数；实车由 NativeControlLoop 取真实 IMU。
    const std::vector<be::AttitudeSample> hist{
        {t - 0.005, Eigen::Quaterniond::Identity()},
        {t + 0.005, Eigen::Quaterniond::Identity()}};
    const auto out = pipeline.process_observations(obs, t, t, hist);
    ++frames;
    if (out.valid) {
      ++valid;
      std::printf("frame=%d dets=%zu yaw=%.4f pitch=%.4f\n", frames, obs.size(),
                  out.angles.yaw_rad, out.angles.pitch_rad);
      if (control) {
        control->submit(out.angles, t, rate_deg_s);
        ++submitted;
      }
    }
    // 回放按 ~50fps 节流，给控制链路握手/排队的真实时间窗（实时相机自带帧率）。
    if (replay_images || replay_video)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  std::uint64_t queued = 0;
  if (control)
    queued = control->feedback().queued_controls;
  std::printf(
      "SUMMARY frames=%d detections=%d valid=%d submitted=%d queued=%llu\n",
      frames, det_total, valid, submitted,
      static_cast<unsigned long long>(queued));
  return 0;
}
