#include "diesel_vision_frontend/armor/armor_pipeline.hpp"
#include "diesel_vision_frontend/armor/single_detector.hpp"
#include "diesel_vision_frontend/armor/vehicle_plate_model.hpp"
#include "diesel_vision_frontend/common/calibration_config.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"

#include "mvs_camera.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

/// 从 vision.conf 里取指定 key；找不到返回空串。
std::string vision_conf_value(const std::string &wanted) {
  const char *env = std::getenv("DIESEL_VISION_CONF");
  if (env == nullptr || *env == '\0')
    env = std::getenv("FORAY_VISION_CONF");
#ifdef FRONTEND_CONFIG_DIR
  const std::string path =
      env != nullptr ? env : std::string(FRONTEND_CONFIG_DIR) + "/vision.conf";
#else
  const std::string path = env != nullptr ? env : "config/vision.conf";
#endif
  std::ifstream in(path);
  if (!in)
    return {};
  std::string line;
  while (std::getline(in, line)) {
    const auto hash = line.find('#');
    if (hash != std::string::npos)
      line.erase(hash);
    const auto eq = line.find('=');
    if (eq == std::string::npos)
      continue;
    std::string key = line.substr(0, eq);
    std::string value = line.substr(eq + 1);
    auto trim = [](std::string &s) {
      while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())))
        s.erase(s.begin());
      while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())))
        s.pop_back();
    };
    trim(key);
    trim(value);
    if (key == wanted)
      return value;
  }
  return {};
}

/// 从 vision.conf 取灯带端点 PnP 尺寸（米 → 毫米）；缺失或非法返回空。
std::optional<std::pair<float, float>> pnp_size_from_config() {
  const std::string w = vision_conf_value("armor.pnp_width_m");
  const std::string h = vision_conf_value("armor.pnp_height_m");
  if (w.empty() || h.empty())
    return std::nullopt;
  try {
    const double width_m = std::stod(w);
    const double height_m = std::stod(h);
    if (!std::isfinite(width_m) || !std::isfinite(height_m) || width_m <= 0.0 ||
        height_m <= 0.0)
      return std::nullopt;
    return std::pair<float, float>{static_cast<float>(width_m * 1000.0),
                                   static_cast<float>(height_m * 1000.0)};
  } catch (const std::exception &) {
    return std::nullopt;
  }
}

std::string pose_model_from_config() {
  return vision_conf_value("armor.pose_model");
}

} // namespace

namespace {

struct Options {
  std::string pose_model;
  std::string pattern_model;
  // 兵种档案：默认 standard3（与 Q-12 的缺省档案一致），--no-vehicle
  // 退回老路径。
  std::string vehicle = "standard3";
  bool no_vehicle = false;
  std::optional<diesel_vision_frontend::VehicleProfile> profile;
  std::string calibration;
  std::string camera2gimbal; // 手眼外参（相机系->云台系）；不给就是 identity
  float armor_width_mm = 0.0F;
  float armor_height_mm = 0.0F;
  int camera_index = 0;
  int threads = 0;
  // 四板叠加：只有显式给出车体半径才启用。没有实测半径时不猜几何，宁可不画。
  double vehicle_radius_mm = 0.0;
  double plate_delta_mm = 0.0;        // l：奇数板半径差
  double plate_height_delta_mm = 0.0; // h：奇数板高度差
  // 离线回放：给 --images DIR 就不打开相机；给 --save-dir DIR
  // 就不建窗口（无显示器也能跑）
  std::string image_dir;
  std::string video_path;
  double exposure_us = -1.0;
  double gain = -1.0;
  int binning = -1;
  std::string save_dir;
  int max_frames = 0;
};

constexpr const char *kWindowTitle = "Foray Vision - camera only / NO CONTROL";

// 只收常见图像扩展名并按名字排序，保证同一批回放顺序稳定。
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

/// 读 config/calibration.conf 的路径：相对该 conf 目录解析，读不到直接报错。
/// 目的：标定文件换机器就断的问题在启动时暴露，而不是静默退化成"没有内参"。
std::string calibration_config_path_or_throw(const char *key) {
  const auto entry = diesel_vision_frontend::calibration_config_value(key);
  if (!entry.has_value()) {
    return {};
  }
  if (!std::filesystem::is_regular_file(entry->value)) {
    throw std::runtime_error(std::string("config/calibration.conf（") +
                             entry->config_path + "）的 " + key +
                             " 指向的文件读不到: " + entry->value +
                             "（相对该 conf 目录解析）");
  }
  return entry->value;
}

Options parse_args(int argc, char **argv) {
  Options options;
  // 默认值来自 config/calibration.conf（相对路径按该 conf
  // 目录解析），命令行优先
  options.calibration = calibration_config_path_or_throw("intrinsics");
  options.camera2gimbal = calibration_config_path_or_throw("camera2gimbal");
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--no-vehicle") {
      options.no_vehicle = true;
      continue;
    }
    if (arg == "--help") {
      std::cout
          << "Usage: diesel_vision_frontend_camera_debug --pose-model FILE "
             "--pattern-model FILE [--vehicle NAME] "
             "[--calibration FILE --armor-width-mm MM --armor-height-mm MM "
             "(PnP keypoint size: current light-bar model 135x56, old outer "
             "model 135x125)] "
             "[--vehicle-radius-mm MM [--plate-delta-mm MM] "
             "[--plate-height-delta-mm MM]] "
             "[--camera-index N] [--threads N] "
             "[--images DIR] [--save-dir DIR] [--max-frames N]\n"
             "--vehicle NAME 读 config/vehicles/NAME.conf（缺省 standard3）："
             "letterbox 几何、内参、板尺寸、相机分辨率/曝光/增益优先取档案，"
             "命令行显式参数仍然优先；--no-vehicle 退回 Q-14 之前的老路径"
             "（640 方画布 + 只用 --calibration）。uncalibrated 档案禁用 "
             "PnP。\n"
             "Four-plate overlay needs --vehicle-radius-mm (measured value, "
             "not a default). It back-projects the car center from one PnP "
             "plate, then draws all four plates; no tracker, no EKF.\n"
             "--images DIR replays a folder instead of the camera; --save-dir "
             "DIR writes annotated frames and opens no window.\n"
             "No serial port, gimbal command, tracking or firing is used. "
             "Press q/Esc to quit.\n";
      std::exit(0);
    }
    if (i + 1 >= argc) {
      throw std::runtime_error("missing value for " + arg);
    }
    const std::string value = argv[++i];
    if (arg == "--pose-model")
      options.pose_model = value;
    else if (arg == "--pattern-model")
      options.pattern_model = value;
    else if (arg == "--vehicle") {
      options.vehicle = value;
      options.no_vehicle = false;
    } else if (arg == "--calibration")
      options.calibration = value;
    else if (arg == "--camera2gimbal")
      options.camera2gimbal = value;
    else if (arg == "--armor-width-mm")
      options.armor_width_mm = std::stof(value);
    else if (arg == "--armor-height-mm")
      options.armor_height_mm = std::stof(value);
    else if (arg == "--camera-index")
      options.camera_index = std::stoi(value);
    else if (arg == "--threads")
      options.threads = std::stoi(value);
    else if (arg == "--vehicle-radius-mm")
      options.vehicle_radius_mm = std::stof(value);
    else if (arg == "--plate-delta-mm")
      options.plate_delta_mm = std::stof(value);
    else if (arg == "--plate-height-delta-mm")
      options.plate_height_delta_mm = std::stof(value);
    else if (arg == "--images")
      options.image_dir = value;
    else if (arg == "--video")
      options.video_path = value;
    else if (arg == "--exposure-us")
      options.exposure_us = std::stod(value);
    else if (arg == "--gain")
      options.gain = std::stod(value);
    else if (arg == "--binning")
      options.binning = std::stoi(value);
    else if (arg == "--save-dir")
      options.save_dir = value;
    else if (arg == "--max-frames")
      options.max_frames = std::stoi(value);
    else
      throw std::runtime_error("unknown option: " + arg);
  }
  // PnP 物点尺寸优先取当前模型契约（vision.conf 的 armor.pnp_*），
  // 没有时再退回档案外轮廓；命令行显式参数永远优先。
  const auto pnp_from_conf = pnp_size_from_config();
  // 兵种档案：默认 standard3；--no-vehicle 退回 Q-14 之前的老路径。
  // 档案只补命令行没给的值，显式参数永远优先；standard3 的数值与
  // config/calibration.conf 一致，所以默认输出与 Q-14 之前逐位相同。
  if (!options.no_vehicle) {
    const auto profile =
        diesel_vision_frontend::load_vehicle_profile(options.vehicle);
    options.profile = profile;
    // 只有"外部文件"来源才落成路径；内联内参/外参由 main 直接用档案里的矩阵，
    // 这样仓库配置不依赖任何本机文件。
    if (options.calibration.empty() &&
        profile.intrinsics_origin ==
            diesel_vision_frontend::IntrinsicsOrigin::File) {
      options.calibration = profile.intrinsics_path;
    }
    if (options.camera2gimbal.empty() &&
        profile.extrinsics_origin ==
            diesel_vision_frontend::ExtrinsicsOrigin::File) {
      options.camera2gimbal = profile.extrinsics_path;
    }
    // 板尺寸只在会做 PnP 时补：否则没有内参 + 尺寸非零会被判成配置错误。
    if (!options.calibration.empty() || profile.has_intrinsics()) {
      if (options.armor_width_mm == 0.0F) {
        options.armor_width_mm =
            pnp_from_conf ? pnp_from_conf->first
                          : static_cast<float>(profile.armor_width_m * 1000.0);
      }
      if (options.armor_height_mm == 0.0F) {
        options.armor_height_mm =
            pnp_from_conf ? pnp_from_conf->second
                          : static_cast<float>(profile.armor_height_m * 1000.0);
      }
    }
    std::cout << profile.describe();
    // 启动日志：这份档案实际会让检测消费的 scale/pad 与 PnP 用的 fx
    const auto geometry =
        diesel_vision_frontend::letterbox_from_profile(profile);
    const auto plan =
        geometry.resolve(profile.camera_width, profile.camera_height);
    std::cout << "[consume] vehicle=" << profile.name << " letterbox "
              << plan.describe() << " model.input=" << profile.model_input_w
              << "x" << profile.model_input_h << " fx=";
    if (profile.focal_px().has_value()) {
      std::cout << std::fixed << std::setprecision(3) << *profile.focal_px();
    } else {
      std::cout << "n/a（uncalibrated）";
    }
    std::cout << "\n";
    if (!profile.has_intrinsics()) {
      std::cout << "[pnp] 禁用：intrinsics_status=" << profile.intrinsics_status
                << "，缺真实内参（不臆造 fx/fy/cx/cy）\n";
    }
  }
  if (options.no_vehicle && !options.calibration.empty()) {
    if (options.armor_width_mm == 0.0F && pnp_from_conf)
      options.armor_width_mm = pnp_from_conf->first;
    if (options.armor_height_mm == 0.0F && pnp_from_conf)
      options.armor_height_mm = pnp_from_conf->second;
  }
  if (options.pose_model.empty())
    options.pose_model = pose_model_from_config();
  if (options.pose_model.empty() || options.camera_index < 0 ||
      options.threads < 0) {
    throw std::runtime_error("single model path is required; camera "
                             "index/threads must be non-negative");
  }
  const bool has_size = std::isfinite(options.armor_width_mm) &&
                        std::isfinite(options.armor_height_mm) &&
                        options.armor_width_mm > 0.0F &&
                        options.armor_height_mm > 0.0F;
  // 内参可能来自档案内联值（没有文件路径），两者都算"会做 PnP"。
  const bool profile_intrinsics =
      options.profile.has_value() && options.profile->has_intrinsics();
  const bool pnp_ready = !options.calibration.empty() || profile_intrinsics;
  if ((pnp_ready && !has_size) ||
      (!pnp_ready &&
       (options.armor_width_mm != 0.0F || options.armor_height_mm != 0.0F))) {
    throw std::runtime_error(
        "PnP needs calibration (档案内联或 --calibration) and positive PnP "
        "keypoint dimensions (current light-bar model: 135x56 mm; old outer "
        "armor model: 135x125 mm)");
  }
  // 四板叠加是 PnP 的下游：没有相机系板位姿就没有车心，半径必须为正。
  if (options.vehicle_radius_mm != 0.0F &&
      (!std::isfinite(options.vehicle_radius_mm) ||
       options.vehicle_radius_mm <= 0.0F)) {
    throw std::runtime_error("--vehicle-radius-mm must be positive");
  }
  if (options.vehicle_radius_mm != 0.0F && !pnp_ready) {
    throw std::runtime_error(
        "four-plate overlay needs calibration (档案内联或 --calibration) and "
        "armor dimensions (PnP)");
  }
  if (!std::isfinite(options.plate_delta_mm) ||
      !std::isfinite(options.plate_height_delta_mm)) {
    throw std::runtime_error("plate delta options must be finite");
  }
  if (options.max_frames < 0) {
    throw std::runtime_error("--max-frames must be non-negative");
  }
  if (!options.image_dir.empty() &&
      !std::filesystem::is_directory(options.image_dir)) {
    throw std::runtime_error("--images must be an existing directory: " +
                             options.image_dir);
  }
  return options;
}

// 取图封装与 check_mvs 由 tools/mvs_camera.hpp 提供（两个调试入口共用）
using diesel_vision_tools::check_mvs;
using Camera = diesel_vision_tools::MvsCamera;

struct Calibration {
  cv::Mat camera_matrix;
  cv::Mat distortion;
  int width = 0;
  int height = 0;
};

Calibration load_calibration(const std::string &path) {
  cv::FileStorage file(path, cv::FileStorage::READ);
  if (!file.isOpened())
    throw std::runtime_error("cannot open calibration: " + path);
  Calibration cal;
  file["image_width"] >> cal.width;
  file["image_height"] >> cal.height;
  file["camera_matrix"] >> cal.camera_matrix;
  file["distortion_coefficients"] >> cal.distortion;
  if (cal.width <= 0 || cal.height <= 0 || cal.camera_matrix.rows != 3 ||
      cal.camera_matrix.cols != 3 || cal.camera_matrix.type() != CV_64F ||
      cal.distortion.empty() || cal.distortion.type() != CV_64F ||
      !cv::checkRange(cal.camera_matrix) || !cv::checkRange(cal.distortion)) {
    throw std::runtime_error(
        "invalid calibration dimensions/matrix/distortion");
  }
  return cal;
}

void put_line(cv::Mat &image, const std::string &text, int line,
              cv::Scalar color) {
  cv::putText(image, text, cv::Point(8, 24 + line * 22),
              cv::FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv::LINE_AA);
}

std::string class_name(int id) {
  if (id == 0)
    return "sentry";
  if (id == 1)
    return "infantry";
  if (id == 2)
    return "heavy";
  return "unknown";
}

/// 本帧要画在图像上的四板模型。全部是像素坐标；3D 只在 build_overlay 内部出现。
/// 画面元素只有两样：四块板的四边（灰白）与车心（紫十字）。朝向、板号、坐标不画。
struct PlateOverlay {
  bool valid = false;
  std::array<std::array<cv::Point2f, 4>, 4> quads{};
  std::array<bool, 4> visible{}; ///< 外法向朝向相机 = 正面，只用来定线宽
  cv::Point2f center{};
  std::string status = "Plate model: OFF";
};

// 显示平滑系数：单帧 PnP 的板心抖动可以到厘米级，直出会让四个框一直跳。
// 只影响绘制，不参与任何解算或控制。
constexpr double kPoseSmoothingAlpha = 0.35;

/// 车心/朝向的指数滑动平均；朝向按最短弧插值，跨 ±pi 时不绕远路。
class PoseSmoother {
public:
  bool has() const { return has_; }

  void update(const diesel_vision_frontend::VehiclePose &pose) {
    if (!has_) {
      center_ = pose.center;
      heading_ = pose.heading_rad;
      has_ = true;
      return;
    }
    center_ = (1.0 - kPoseSmoothingAlpha) * center_ +
              kPoseSmoothingAlpha * pose.center;
    const double delta =
        std::remainder(pose.heading_rad - heading_, 2.0 * M_PI);
    heading_ =
        std::remainder(heading_ + kPoseSmoothingAlpha * delta, 2.0 * M_PI);
  }

  diesel_vision_frontend::VehiclePose pose() const {
    return {center_, heading_};
  }

private:
  bool has_ = false;
  cv::Vec3d center_{};
  double heading_ = 0.0;
};

cv::Point2f to_pixel(const cv::Vec3d &point, const Calibration &calibration) {
  std::vector<cv::Point3d> object_points{{point[0], point[1], point[2]}};
  std::vector<cv::Point2d> projected;
  cv::projectPoints(object_points, cv::Vec3d(0.0, 0.0, 0.0),
                    cv::Vec3d(0.0, 0.0, 0.0), calibration.camera_matrix,
                    calibration.distortion, projected);
  if (projected.empty())
    return {std::nanf(""), std::nanf("")};
  return {static_cast<float>(projected[0].x),
          static_cast<float>(projected[0].y)};
}

/// 用本帧 PnP 反推车心，再正推四块板并投影到像素。
///
/// 只挑"正面唯一解"（pnp_ambiguous=false）里重投影误差最小的那块当锚点：
/// IPPE 的镜像解会让外法向整体翻 180 度，拿它反推车心会落到车体另一侧。
/// 一块合格的锚点都没有时明确不画，不用上一帧的旧中心凑数。
PlateOverlay
build_overlay(const diesel_vision_frontend::VisionFrameResult &solved,
              const diesel_vision_frontend::VehiclePlateModel &model,
              const Calibration &calibration, PoseSmoother &smoother) {
  PlateOverlay overlay;
  int anchor_index = -1;
  float anchor_error = 0.0F;
  for (std::size_t i = 0; i < solved.pnp_by_detection.size(); ++i) {
    const auto &pose = solved.pnp_by_detection[i];
    if (!pose.success || pose.pnp_ambiguous)
      continue;
    if (anchor_index < 0 || pose.reprojection_error < anchor_error) {
      anchor_index = static_cast<int>(i);
      anchor_error = pose.reprojection_error;
    }
  }
  if (anchor_index < 0) {
    overlay.status = "Plate model: no unambiguous PnP this frame";
    return overlay;
  }

  const auto &anchor =
      solved.pnp_by_detection[static_cast<std::size_t>(anchor_index)];
  cv::Matx33d rotation;
  cv::Rodrigues(cv::Vec3d(anchor.rvec_in_camera), rotation);
  // 与 Solver 内部一致：外法向 = R*(0,0,1)，指向车外
  const cv::Vec3d outward(rotation(0, 2), rotation(1, 2), rotation(2, 2));
  // 没有 Tracker，不知道这块是几号板，按 0 号处理：车心对，编号会随换板跳。
  const auto estimated = diesel_vision_frontend::estimate_vehicle_pose(
      anchor.tvec_in_camera, outward, -1, model);
  if (!estimated.has_value()) {
    overlay.status = "Plate model: plate normal degenerate";
    return overlay;
  }
  smoother.update(*estimated);
  const auto plates =
      diesel_vision_frontend::predict_four_plates(smoother.pose(), model);
  if (!plates.has_value()) {
    overlay.status = "Plate model: geometry rejected";
    return overlay;
  }

  overlay.center = to_pixel(smoother.pose().center, calibration);
  for (std::size_t i = 0; i < plates->size(); ++i) {
    const auto &plate = (*plates)[i];
    overlay.quads[i] = diesel_vision_frontend::project_plate_corners(
        plate, calibration.camera_matrix, calibration.distortion);
    overlay.visible[i] = diesel_vision_frontend::plate_faces_camera(plate) &&
                         std::isfinite(overlay.quads[i][0].x) &&
                         std::isfinite(overlay.quads[i][2].x);
  }
  overlay.valid = true;
  std::ostringstream status;
  status << "Plate model: r=" << std::fixed << std::setprecision(3)
         << model.radius_m << "m, up=camera -Y";
  overlay.status = status.str();
  return overlay;
}

void draw(cv::Mat &image,
          const diesel_vision_frontend::SingleDetector::Frame &detected,
          const diesel_vision_frontend::VisionFrameResult *solved,
          unsigned int frame_number, const std::string &pnp_status,
          const PlateOverlay *overlay) {
  const int panel_width = 360;
  cv::Mat canvas(image.rows, image.cols + panel_width, CV_8UC3,
                 cv::Scalar(28, 28, 28));
  image.copyTo(canvas(cv::Rect(0, 0, image.cols, image.rows)));
  const int panel_x = image.cols + 8;
  auto panel = [&](const std::string &text, int line,
                   cv::Scalar color = cv::Scalar(230, 230, 230)) {
    cv::putText(canvas, text, cv::Point(panel_x, 24 + line * 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv::LINE_AA);
  };
  panel("VISION CAMERA TEST - NO CONTROL", 0, cv::Scalar(0, 200, 255));
  panel("Frame: " + std::to_string(frame_number), 2);
  panel("Pose candidates: " + std::to_string(detected.pose_candidates), 3);
  panel("Pattern candidates: " + std::to_string(detected.pattern_candidates),
        4);
  panel("Paired armors: " + std::to_string(detected.armors.size()), 5);
  panel("Detect: " +
            std::to_string(static_cast<int>(detected.timing.total_ms)) + " ms",
        6);
  panel(pnp_status, 8, cv::Scalar(0, 190, 255));
  panel("Coordinates: CAMERA frame only", 9);
  panel("Extrinsics unverified", 10, cv::Scalar(0, 190, 255));
  panel("q/Esc: quit", 12);

  // 四板模型先画：绿色检测框最后画，读图时"绿框=识别到的、灰白框=推出来的"。
  // 四块板一律灰白，只用线宽区分正/背面（正面 2px、背面 1px），不再用颜色区分。
  if (overlay != nullptr && overlay->valid) {
    const cv::Scalar plate_color(235, 235, 235);
    for (std::size_t i = 0; i < overlay->quads.size(); ++i) {
      const auto &quad = overlay->quads[i];
      bool finite = true;
      for (const auto &corner : quad)
        finite = finite && std::isfinite(corner.x) && std::isfinite(corner.y);
      if (!finite)
        continue;
      std::vector<cv::Point> polygon;
      polygon.reserve(4);
      for (const auto &corner : quad)
        polygon.emplace_back(cvRound(corner.x), cvRound(corner.y));
      cv::polylines(canvas, polygon, true, plate_color,
                    overlay->visible[i] ? 2 : 1, cv::LINE_AA);
    }
    if (std::isfinite(overlay->center.x) && std::isfinite(overlay->center.y)) {
      cv::drawMarker(
          canvas,
          cv::Point(cvRound(overlay->center.x), cvRound(overlay->center.y)),
          cv::Scalar(255, 80, 255), cv::MARKER_CROSS, 16, 2);
    }
  }

  for (std::size_t i = 0; i < detected.armors.size(); ++i) {
    const auto &armor = detected.armors[i];
    if (armor.corners.size() != 4)
      continue;
    const cv::Scalar green(80, 230, 80);
    for (int j = 0; j < 4; ++j) {
      cv::line(canvas, armor.corners[j], armor.corners[(j + 1) % 4], green, 2);
      cv::circle(canvas, armor.corners[j], 4, cv::Scalar(0, 230, 255), -1);
      cv::putText(canvas, std::to_string(j),
                  armor.corners[j] + cv::Point2f(5, -5),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 230, 255), 1);
    }
    std::ostringstream label;
    label << i << ' ' << class_name(armor.id) << ' '
          << (armor.color == diesel_vision_frontend::ArmorColor::Red ? "red"
                                                                     : "blue")
          << " conf=" << std::fixed << std::setprecision(2) << armor.confidence;
    const int y = std::max(16, static_cast<int>(armor.corners[0].y) - 8);
    cv::putText(canvas, label.str(),
                cv::Point(std::max(0, static_cast<int>(armor.corners[0].x)), y),
                cv::FONT_HERSHEY_SIMPLEX, 0.42, green, 1);
    panel(label.str(), 14 + static_cast<int>(i) * 3);
    if (solved && i < solved->pnp_by_detection.size()) {
      const auto &pose = solved->pnp_by_detection[i];
      if (pose.success) {
        std::ostringstream value;
        value << std::fixed << std::setprecision(2)
              << "cam xyz[m]=" << pose.tvec_in_camera[0] << ','
              << pose.tvec_in_camera[1] << ',' << pose.tvec_in_camera[2]
              << " err=" << pose.reprojection_error << "px";
        panel(value.str(), 15 + static_cast<int>(i) * 3,
              cv::Scalar(100, 230, 100));
      } else {
        panel("PnP failed", 15 + static_cast<int>(i) * 3,
              cv::Scalar(0, 0, 255));
      }
    }
  }
  const int plate_line = 14 + static_cast<int>(detected.armors.size()) * 3 + 1;
  panel(overlay != nullptr ? overlay->status : std::string("Plate model: OFF"),
        plate_line, cv::Scalar(235, 235, 235));

  image = std::move(canvas);
}

} // namespace

namespace {

/// 按比例缩放内参：分辨率减半/任意等比缩放都能继续做 PnP。
/// 宽高比不一致时返回空（裁剪/拉伸后的图不能用同一标定）。
std::optional<Calibration> scaled_calibration(const Calibration &base,
                                              int width, int height) {
  if (width == base.width && height == base.height)
    return base;
  const double sx = static_cast<double>(width) / base.width;
  const double sy = static_cast<double>(height) / base.height;
  if (std::abs(sx - sy) > 0.01)
    return std::nullopt;
  Calibration scaled = base;
  scaled.camera_matrix = base.camera_matrix.clone();
  scaled.camera_matrix.at<double>(0, 0) *= sx;
  scaled.camera_matrix.at<double>(1, 1) *= sx;
  scaled.camera_matrix.at<double>(0, 2) *= sx;
  scaled.camera_matrix.at<double>(1, 2) *= sx;
  scaled.width = width;
  scaled.height = height;
  return scaled;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options options = parse_args(argc, argv);
    // 内联内参没有文件路径：只要档案里有矩阵就算会做 PnP。
    const bool use_profile_intrinsics = options.calibration.empty() &&
                                        options.profile.has_value() &&
                                        options.profile->has_intrinsics();
    const bool use_pnp = !options.calibration.empty() || use_profile_intrinsics;
    Calibration calibration;
    std::unique_ptr<diesel_vision_frontend::Solver> solver;
    diesel_vision_frontend::Camera2gimbal cam2gimbal{cv::Matx33d::eye(),
                                                     cv::Vec3d(0, 0, 0)};
    diesel_vision_frontend::ArmorSize armor_size{};
    if (use_pnp) {
      if (use_profile_intrinsics) {
        calibration.camera_matrix = options.profile->camera_matrix.clone();
        calibration.distortion = options.profile->distortion.clone();
        calibration.width = options.profile->intrinsics_width;
        calibration.height = options.profile->intrinsics_height;
      } else {
        calibration = load_calibration(options.calibration);
      }
      // 只读取 Solver 的相机系结果；单位由毫米显式换成米，云台外参未验证。
      armor_size = {options.armor_width_mm / 1000.0F,
                    options.armor_height_mm / 1000.0F};
      // 相机系 -> 云台系：默认 identity（"相机=云台"），有手眼结果就填进去
      if (options.camera2gimbal.empty() && options.profile.has_value() &&
          options.profile->has_extrinsics()) {
        // 档案内联外参：直接拿来用，不落地成临时文件。
        cam2gimbal.R = options.profile->extrinsics_R;
        cam2gimbal.t = options.profile->extrinsics_t;
      } else if (!options.camera2gimbal.empty()) {
        cv::FileStorage handeye(options.camera2gimbal, cv::FileStorage::READ);
        if (!handeye.isOpened())
          throw std::runtime_error("cannot open " + options.camera2gimbal);
        cv::Mat R, t;
        handeye["camera2gimbal_R"] >> R;
        handeye["camera2gimbal_t"] >> t;
        if (R.rows != 3 || R.cols != 3 || t.total() != 3)
          throw std::runtime_error("bad camera2gimbal yaml: " +
                                   options.camera2gimbal);
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j)
            cam2gimbal.R(i, j) = R.at<double>(i, j);
        for (int i = 0; i < 3; ++i)
          cam2gimbal.t[i] = t.at<double>(i, 0);
      }
      solver = std::make_unique<diesel_vision_frontend::Solver>(
          calibration.camera_matrix, calibration.distortion, cam2gimbal);
    }
    // 四板叠加只在显式给出实测车体半径时启用：没有实测值就不猜几何。
    diesel_vision_frontend::VehiclePlateModel plate_model{};
    const bool use_plate_model = use_pnp && options.vehicle_radius_mm > 0.0F;
    if (use_plate_model) {
      plate_model.radius_m = options.vehicle_radius_mm / 1000.0;
      plate_model.radius_delta_m = options.plate_delta_mm / 1000.0;
      plate_model.height_delta_m = options.plate_height_delta_mm / 1000.0;
      // 四板叠加用整板外轮廓；当前灯带端点模型的 PnP 尺寸是 135x56，
      // 不能拿它画板的外形。
      const double plate_width_mm =
          options.profile.has_value() ? options.profile->armor_width_m * 1000.0
                                      : options.armor_width_mm;
      const double plate_height_mm =
          options.profile.has_value() ? options.profile->armor_height_m * 1000.0
                                      : options.armor_height_mm;
      plate_model.plate_width_m = plate_width_mm / 1000.0;
      plate_model.plate_height_m = plate_height_mm / 1000.0;
      if (!plate_model.usable()) {
        throw std::runtime_error(
            "four-plate model needs positive radius and plate dimensions");
      }
    }
    PoseSmoother smoother;
    // 检测的 letterbox 几何来自兵种档案；--no-vehicle 时保持在旧方画布上。
    diesel_vision_frontend::SingleDetectorOptions detect_options;
    detect_options.model = options.pose_model;
    detect_options.intra_op_threads = options.threads;
    if (options.profile.has_value()) {
      detect_options.input_w = options.profile->model_input_w > 0
                                   ? options.profile->model_input_w
                                   : detect_options.input_w;
      detect_options.input_h = options.profile->model_input_h > 0
                                   ? options.profile->model_input_h
                                   : detect_options.input_h;
    }
    diesel_vision_frontend::SingleDetector detector(detect_options);
    // 离线回放：--images 时完全不碰相机；--save-dir 时完全不建窗口。
    const bool replay =
        !options.image_dir.empty() || !options.video_path.empty();
    std::vector<std::string> replay_files;
    if (!options.image_dir.empty()) {
      replay_files = list_images(options.image_dir);
      if (replay_files.empty())
        throw std::runtime_error("no images found in " + options.image_dir);
    }
    cv::VideoCapture video;
    if (!options.video_path.empty()) {
      video.open(options.video_path);
      if (!video.isOpened())
        throw std::runtime_error("cannot open video " + options.video_path);
    }
    std::unique_ptr<Camera> camera;
    if (!replay) {
      // 分辨率/曝光/增益优先取档案；档案里是 0（自动/未定）就不动相机，
      // 与 Q-14 之前一样。
      diesel_vision_tools::CameraSettings settings;
      if (options.profile.has_value()) {
        settings.width = options.profile->camera_width;
        settings.height = options.profile->camera_height;
        settings.exposure_us = options.profile->exposure_us;
        settings.gain = options.profile->gain;
      }
      if (options.exposure_us >= 0.0)
        settings.exposure_us = options.exposure_us;
      if (options.gain >= 0.0)
        settings.gain = options.gain;
      if (options.binning >= 0)
        settings.binning = options.binning;
      {
        std::cout << "[camera] request " << settings.width << "x"
                  << settings.height << " exposure=" << settings.exposure_us
                  << "us gain=" << settings.gain
                  << "（0 = 自动/未定，保持相机现状）\n";
      }
      camera = std::make_unique<Camera>(options.camera_index, settings);
    }
    const bool headless = !options.save_dir.empty();
    if (headless)
      std::filesystem::create_directories(options.save_dir);
    else
      cv::namedWindow(kWindowTitle, cv::WINDOW_NORMAL);

    unsigned int failures = 0;
    std::size_t next_file = 0;
    int live_frames = 0;
    while (true) {
      cv::Mat image;
      unsigned int frame_number = 0;
      std::string file_stem;
      if (replay) {
        if (options.max_frames > 0 &&
            static_cast<int>(next_file) >= options.max_frames)
          break;
        if (video.isOpened()) {
          if (!video.read(image) || image.empty())
            break;
          char stem[32];
          std::snprintf(stem, sizeof(stem), "frame_%06zu", next_file);
          file_stem = stem;
          frame_number = static_cast<unsigned int>(next_file);
          ++next_file;
        } else {
          if (next_file >= replay_files.size())
            break;
          image = cv::imread(replay_files[next_file], cv::IMREAD_COLOR);
          const std::filesystem::path path(replay_files[next_file]);
          file_stem = path.filename().string();
          frame_number = static_cast<unsigned int>(next_file);
          ++next_file;
          if (image.empty()) {
            std::cerr << "cannot read " << path << '\n';
            continue;
          }
        }
      } else if (!camera->read(image, frame_number)) {
        if (++failures % 10 == 1)
          std::cerr << "Camera frame timeout (check trigger and connection)\n";
        if (headless)
          break;
        const int key = cv::waitKey(1) & 0xff;
        if (key == 'q' || key == 27)
          break;
        continue;
      }
      failures = 0;
      if (!replay) {
        if (options.max_frames > 0 && live_frames >= options.max_frames)
          break;
        ++live_frames;
      }
      const auto detected = detector.detect(image);
      diesel_vision_frontend::VisionFrameResult solved;
      const diesel_vision_frontend::VisionFrameResult *solved_ptr = nullptr;
      std::string status = "PnP OFF (no calibration + size)";
      if (options.profile.has_value() && !options.profile->has_intrinsics()) {
        status = "PnP OFF: profile uncalibrated";
      }
      std::optional<Calibration> frame_calibration;
      if (use_pnp) {
        frame_calibration =
            scaled_calibration(calibration, image.cols, image.rows);
        if (!frame_calibration.has_value()) {
          status = "PnP OFF: aspect ratio differs from calibration";
        } else {
          diesel_vision_frontend::Solver frame_solver(
              frame_calibration->camera_matrix, frame_calibration->distortion,
              cam2gimbal);
          solved = diesel_vision_frontend::process_armor_solver(
              detected.armors, frame_solver, armor_size);
          solved_ptr = &solved;
          status = image.cols == calibration.width
                       ? "PnP ON: native resolution"
                       : "PnP ON: intrinsics scaled to image";
        }
      }
      PlateOverlay overlay;
      if (use_plate_model && solved_ptr != nullptr) {
        overlay =
            build_overlay(*solved_ptr, plate_model,
                          frame_calibration.value_or(calibration), smoother);
      }
      // 实时取流没有文件名：给每帧一个稳定名字，否则 --save-dir
      // 会反复覆盖同一个空名文件
      if (!replay) {
        std::ostringstream auto_name;
        auto_name << "frame_" << std::setw(6) << std::setfill('0')
                  << frame_number << ".png";
        file_stem = auto_name.str();
      } else {
        status = file_stem + " | " + status;
      }
      draw(image, detected, solved_ptr, frame_number, status,
           use_plate_model ? &overlay : nullptr);
      if (headless) {
        std::filesystem::path out_path =
            std::filesystem::path(options.save_dir) / file_stem;
        if (!out_path.has_extension())
          out_path += ".jpg";
        cv::imwrite(out_path.string(), image);
      } else {
        cv::imshow(kWindowTitle, image);
        // 回放时按任意键看下一张，实时取流时 1 ms 轮询
        const int key = cv::waitKey(replay ? 0 : 1) & 0xff;
        if (key == 'q' || key == 27)
          break;
      }
    }
    if (!headless)
      cv::destroyAllWindows();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Camera debug error: " << error.what() << '\n';
    return 1;
  }
}