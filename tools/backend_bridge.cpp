#include "diesel_vision_frontend/armor/armor_detector.hpp"
#include "diesel_vision_frontend/common/detector_registry.hpp"
#include "diesel_vision_frontend/common/observation.hpp"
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
#include <utility>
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
    else if (a == "--max-frames")
      max_frames = std::stoi(next());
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
  // 装配走唯一入口 ArmorDetector：档案例负责 letterbox 几何 / 内参 / 板尺寸，
  // 手眼外参（相机系 → 云台系）按档案在此显式补上。
  fe::DetectorConfig config;
  config.name = "armor";
  config.target_class = fe::TargetClass::Armor;
  config.params["pose_model"] = model_path;
  fe::ArmorDetectorOptions det_options =
      fe::ArmorDetectorOptions::from_config(config, profile);
  det_options.camera_to_gimbal.R = profile.extrinsics_R;
  det_options.camera_to_gimbal.t = profile.extrinsics_t;
  fe::ArmorDetector detector(std::move(det_options));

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
    const std::vector<fe::Observation> observations = detector.detect(img);
    const double t =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    std::vector<be::Observation> obs;
    for (const auto &fe_obs : observations) {
      // 位置未解算的观测不下发（法向是否可信由 normal_valid 单独表达）。
      if (!fe_obs.pose_valid)
        continue;
      be::Observation o;
      o.stamp_s = t;
      o.target_class = be::TargetClass::Armor;
      o.source = be::ObservationSource::OwnCamera;
      o.xyz_camera = Eigen::Vector3d(fe_obs.xyz_camera[0], fe_obs.xyz_camera[1],
                                     fe_obs.xyz_camera[2]);
      o.normal_camera =
          Eigen::Vector3d(fe_obs.normal_camera[0], fe_obs.normal_camera[1],
                          fe_obs.normal_camera[2]);
      // 板号未知：核心填 -1，后端 Tracker 按几何关联。
      o.armor_id = fe_obs.armor_id;
      o.target_type = fe_obs.target_type;
      o.armor_color = fe_obs.armor_color == fe::ArmorColor::Red
                          ? be::ArmorColor::Red
                      : fe_obs.armor_color == fe::ArmorColor::Blue
                          ? be::ArmorColor::Blue
                          : be::ArmorColor::Unknown;
      o.normal_valid = fe_obs.normal_valid;
      o.reprojection_error = fe_obs.reprojection_error;
      o.confidence = fe_obs.confidence;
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
