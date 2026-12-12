#include "cli_parse.hpp"

#include "diesel_vision_frontend/armor/armor_pipeline.hpp"
#include "diesel_vision_frontend/armor/pnp_solver.hpp"
#include "diesel_vision_frontend/armor/single_detector.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"

#include <opencv2/imgcodecs.hpp>

#include "diesel_vision_backend/armor/aim_pipeline.hpp"
#include "diesel_vision_backend/armor/observation.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace fe = diesel_vision_frontend;
namespace be = diesel_vision_backend;

int main(int argc, char **argv) {
  std::string vehicle = "standard3";
  std::string image_dir;
  std::string model_path;
  int max_frames = 50;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      return i + 1 < argc ? argv[++i] : std::string();
    };
    if (a == "--vehicle")
      vehicle = next();
    else if (a == "--image-dir")
      image_dir = next();
    else if (a == "--model")
      model_path = next();
    else if (a == "--max-frames") {
      if (!diesel_vision_tools::parse_cli_int(next(), max_frames)) {
        std::cerr << "invalid value for --max-frames\n";
        return 2;
      }
    }
  }
  if (image_dir.empty() || model_path.empty()) {
    std::cerr << "usage: --image-dir DIR --model ONNX [--vehicle NAME] "
                 "[--max-frames N]\n";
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

  std::vector<std::string> files;
  cv::glob(image_dir + "/*.jpg", files, false);
  std::vector<std::string> png_files;
  cv::glob(image_dir + "/*.png", png_files, false);
  files.insert(files.end(), png_files.begin(), png_files.end());
  std::sort(files.begin(), files.end());
  if (static_cast<int>(files.size()) > max_frames)
    files.resize(max_frames);

  int frames = 0, valid = 0, det_total = 0;
  const auto t0 = std::chrono::steady_clock::now();
  for (const auto &path : files) {
    cv::Mat img = cv::imread(path);
    if (img.empty())
      continue;
    const auto detected = detector.detect(img);
    const auto result = fe::process_armor_solver(detected.armors, solver, size);
    const double t =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    std::vector<be::Observation> obs;
    for (const auto &armor : result.armors) {
      if (armor.detection.id < 0 || !armor.pose.success)
        continue;
      be::Observation o;
      o.stamp_s = t;
      o.target_class = be::TargetClass::Armor;
      o.source = be::ObservationSource::OwnCamera;
      o.xyz_camera = Eigen::Vector3d(armor.pose.tvec_in_camera[0],
                                     armor.pose.tvec_in_camera[1],
                                     armor.pose.tvec_in_camera[2]);
      // 板面法向朝向相机：取板坐标系 -z（PnP 的 +z 指向板内）。
      const auto n = armor.pose.R_armor2camera * cv::Vec3d(0.0, 0.0, -1.0);
      o.normal_camera = Eigen::Vector3d(n[0], n[1], n[2]);
      // 板号未知：前端只给兵种，后端 Tracker 按几何关联。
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
    const std::vector<be::AttitudeSample> hist{
        {t - 0.005, Eigen::Quaterniond::Identity()},
        {t + 0.005, Eigen::Quaterniond::Identity()}};
    const auto out = pipeline.process_observations(obs, t, t, hist);
    ++frames;
    if (out.valid)
      ++valid;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    std::printf("%s dets=%zu fused=%d world=%d track=%d valid=%d reason=%s "
                "yaw=%.4f pitch=%.4f\n",
                path.c_str(), obs.size(), out.fused_count,
                out.world_observation_count,
                out.tracked ? static_cast<int>(out.tracked->state) : -1,
                out.valid ? 1 : 0, out.reason.c_str(), out.angles.yaw_rad,
                out.angles.pitch_rad);
  }
  std::printf("SUMMARY frames=%d detections=%d valid=%d (%.1f%%)\n", frames,
              det_total, valid, frames ? 100.0 * valid / frames : 0.0);
  return 0;
}
