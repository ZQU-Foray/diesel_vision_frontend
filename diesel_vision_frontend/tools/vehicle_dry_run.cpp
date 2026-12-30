// 兵种 dry-run：按 VehicleProfile 装配检测/PnP，打印「实际消费的
// scale/pad/fx」。
//
// 只读配置 + 可选离线帧，不打开相机、不下发任何控制、不写模型文件。
// 用法：
//   diesel_vision_frontend_vehicle_dry_run --vehicle standard3 [--show-all]
//       [--pose-model P.onnx --pattern-model Q.onnx --images DIR [--max-frames
//       N]]
//       [--dump FILE]
//   --no-vehicle  退回 Q-14 之前的老路径（无档案）
#include "diesel_vision_frontend/armor/armor_detector.hpp"
#include "diesel_vision_frontend/common/detector_registry.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string vehicle = "standard3";
  bool no_vehicle = false;
  bool show_all = false;
  std::string pose_model;
  std::string pattern_model;
  std::string image_dir;
  std::string dump_path;
  int max_frames = 0;
  int threads = 0;
  // PnP 物点尺寸：当前灯带端点模型用“灯带间距 × 灯带长度”=135×56 mm。
  double pnp_width_mm = 135.0;
  double pnp_height_mm = 56.0;
};

constexpr const char *kUsage =
    "用法: diesel_vision_frontend_vehicle_dry_run [--vehicle NAME] "
    "[--no-vehicle] [--pose-model FILE --pattern-model FILE [--images DIR] "
    "[--max-frames N] [--threads N]] [--dump FILE] [--show-all] "
    "[--pnp-width-mm N] [--pnp-height-mm N]\n"
    "--vehicle 默认 standard3；--no-vehicle 退回无档案的老路径。\n"
    "--pnp-width-mm/--pnp-height-mm 为 PnP 四点物距；默认 135×56 mm（小装甲"
    "灯带端点）。旧外轮廓模型请显式传 135×125。\n"
    "只读配置与离线帧：不开相机、不写模型文件、不下发控制。\n";

Options parse_args(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help") {
      std::cout << kUsage;
      std::exit(0);
    }
    if (arg == "--no-vehicle") {
      options.no_vehicle = true;
      continue;
    }
    if (arg == "--show-all") {
      options.show_all = true;
      continue;
    }
    if (i + 1 >= argc) {
      throw std::runtime_error("missing value for " + arg);
    }
    const std::string value = argv[++i];
    if (arg == "--vehicle") {
      options.vehicle = value;
      options.no_vehicle = false;
    } else if (arg == "--pose-model") {
      options.pose_model = value;
    } else if (arg == "--pattern-model") {
      options.pattern_model = value;
    } else if (arg == "--images") {
      options.image_dir = value;
    } else if (arg == "--dump") {
      options.dump_path = value;
    } else if (arg == "--max-frames") {
      options.max_frames = std::stoi(value);
    } else if (arg == "--threads") {
      options.threads = std::stoi(value);
    } else if (arg == "--pnp-width-mm") {
      options.pnp_width_mm = std::stod(value);
    } else if (arg == "--pnp-height-mm") {
      options.pnp_height_mm = std::stod(value);
    } else {
      throw std::runtime_error("unknown option: " + arg);
    }
  }
  if (options.max_frames < 0 || options.threads < 0) {
    throw std::runtime_error("--max-frames/--threads must be non-negative");
  }
  if (!std::isfinite(options.pnp_width_mm) || options.pnp_width_mm <= 0.0 ||
      !std::isfinite(options.pnp_height_mm) || options.pnp_height_mm <= 0.0) {
    throw std::runtime_error("--pnp-width-mm/--pnp-height-mm must be positive");
  }
  if (!options.image_dir.empty() &&
      !std::filesystem::is_directory(options.image_dir)) {
    throw std::runtime_error("--images must be an existing directory: " +
                             options.image_dir);
  }
  return options;
}

std::vector<std::string> list_images(const std::string &dir) {
  std::vector<std::string> files;
  for (const auto &entry : std::filesystem::directory_iterator(dir)) {
    if (!entry.is_regular_file())
      continue;
    const std::string ext = entry.path().extension().string();
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp")
      files.push_back(entry.path().string());
  }
  std::sort(files.begin(), files.end());
  return files;
}

/// 逐帧结果用 17 位有效数字写盘：下游 diff 才能分辨「逐位一致」还是「近似」。
void dump_frame(std::ostream &out, const std::string &name,
                const std::vector<diesel_vision_frontend::Observation> &items) {
  out << "frame " << name << " armors=" << items.size() << "\n";
  out << std::setprecision(17);
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto &item = items[i];
    out << "  armor " << i << " id=" << static_cast<int>(item.armor_id)
        << " conf=" << item.confidence
        << " normal_valid=" << (item.normal_valid ? 1 : 0);
    for (std::size_t k = 0; k < item.corners.size(); ++k) {
      out << " c" << k << "=(" << item.corners[k].x << "," << item.corners[k].y
          << ")";
    }
    out << " xyz=(" << item.xyz_camera[0] << "," << item.xyz_camera[1] << ","
        << item.xyz_camera[2] << ") reproj=" << item.reprojection_error << "\n";
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options options = parse_args(argc, argv);

    // ---- 1. 档案 ----
    diesel_vision_frontend::VehicleProfile profile;
    bool has_profile = false;
    if (!options.no_vehicle) {
      profile = diesel_vision_frontend::load_vehicle_profile(
          options.vehicle,
          /*print_warnings=*/false);
      has_profile = true;
      std::cout << profile.describe();
      const std::string warnings = profile.warning_text();
      if (!warnings.empty()) {
        std::cout << "\nwarnings:\n";
        std::istringstream lines(warnings);
        std::string line;
        while (std::getline(lines, line))
          std::cout << "  - " << line << "\n";
      }
      std::cout << "========================================================\n";
    } else {
      std::cout << "[dry-run] --no-vehicle：不读档案，走 Q-14 之前的老路径\n";
    }

    // ---- 2. 装配参数：与生产注册表同一条路径 ----
    diesel_vision_frontend::DetectorConfig config;
    config.name = "armor";
    if (!options.pose_model.empty())
      config.params["pose_model"] = options.pose_model;
    if (!options.pattern_model.empty())
      config.params["pattern_model"] = options.pattern_model;
    config.params["intra_op_threads"] = std::to_string(options.threads);
    config.params["pnp_width_m"] =
        std::to_string(options.pnp_width_mm / 1000.0);
    config.params["pnp_height_m"] =
        std::to_string(options.pnp_height_mm / 1000.0);

    diesel_vision_frontend::ArmorDetectorOptions armor_options;
    if (has_profile) {
      armor_options = diesel_vision_frontend::ArmorDetectorOptions::from_config(
          config, profile);
    } else {
      armor_options =
          diesel_vision_frontend::ArmorDetectorOptions::from_config(config);
    }

    // ---- 3. 启动日志：实际消费的 scale/pad/fx ----
    std::cout << "[consume] " << armor_options.describe_consumption() << "\n";
    const auto geometry = armor_options.resolved_pose_geometry();
    if (has_profile) {
      const auto plan =
          geometry.resolve(profile.camera_width, profile.camera_height);
      std::cout << "[consume] profile letterbox: " << plan.describe()
                << " model.input=" << profile.model_input_w << "x"
                << profile.model_input_h << " fx="
                << (profile.focal_px().has_value()
                        ? std::to_string(*profile.focal_px())
                        : std::string("n/a（uncalibrated）"))
                << "\n";
    }
    if (armor_options.pnp_disabled) {
      std::cout << "[pnp] 禁用：" << armor_options.pnp_note
                << "（只输出像素四角，不输出 xyz/法向）\n";
    } else if (!armor_options.camera_matrix.has_value()) {
      std::cout << "[pnp] OFF：" << armor_options.pnp_note << "\n";
    } else {
      std::cout << "[pnp] ON：板尺寸 armor=" << armor_options.armor_size.width
                << "x" << armor_options.armor_size.height << "m，"
                << armor_options.pnp_note << "\n";
    }

    // ---- 4. 可选：真实权重 + 离线帧 ----
    if (armor_options.pose_model.empty() ||
        armor_options.pattern_model.empty()) {
      std::cout << "[skip] 未给 --pose-model/--pattern-model：只验证配置消费，"
                   "不推理、不做 PnP\n";
      return 0;
    }
    diesel_vision_frontend::ArmorDetector detector(armor_options);
    if (options.image_dir.empty()) {
      std::cout << "[skip] 未给 --images：不跑离线帧\n";
      return 0;
    }
    std::vector<std::string> files = list_images(options.image_dir);
    if (files.empty())
      throw std::runtime_error("no images found in " + options.image_dir);
    std::ofstream dump;
    if (!options.dump_path.empty()) {
      dump.open(options.dump_path);
      if (!dump)
        throw std::runtime_error("cannot write " + options.dump_path);
    }
    const int limit = options.max_frames > 0
                          ? std::min<int>(options.max_frames, files.size())
                          : static_cast<int>(files.size());
    for (int i = 0; i < limit; ++i) {
      const std::string name =
          std::filesystem::path(files[i]).filename().string();
      const cv::Mat image = cv::imread(files[i], cv::IMREAD_COLOR);
      if (image.empty()) {
        std::cerr << "[dry-run] cannot read " << files[i] << "\n";
        continue;
      }
      const auto observations = detector.detect(image, 0);
      std::ostringstream line;
      dump_frame(line, name, observations);
      if (options.show_all || i == 0) {
        std::cout << line.str();
      }
      if (dump)
        dump << line.str();
    }
    std::cout << "[dry-run] 帧数=" << limit << " 目录=" << options.image_dir
              << "\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "vehicle dry-run error: " << error.what() << "\n";
    return 1;
  }
}
