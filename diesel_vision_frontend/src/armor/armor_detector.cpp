#include "diesel_vision_frontend/armor/armor_detector.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <opencv2/core/persistence.hpp>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace diesel_vision_frontend {
namespace {

// 模型权重不入库（大二进制），路径按机器配置：绝对路径直接用；相对路径相对
// DIESEL_MODEL_DIR（默认 models/）解析，避免在配置里写死 /home/xxx 本机路径。
std::string resolve_model_path(const std::string &path) {
  namespace fs = std::filesystem;
  if (path.empty() || fs::path(path).is_absolute())
    return path;
  const char *dir = std::getenv("DIESEL_MODEL_DIR");
  const fs::path base =
      (dir != nullptr && *dir != '\0') ? fs::path(dir) : fs::path("models");
  return (base / path).lexically_normal().string();
}

ArmorCorners to_armor_corners(const std::vector<cv::Point2f> &corners) {
  // 约定：0=左上、1=右上、2=右下、3=左下
  return ArmorCorners{corners[0], corners[1], corners[2], corners[3]};
}

std::array<cv::Point2f, 4>
to_corner_array(const std::vector<cv::Point2f> &corners) {
  return {corners[0], corners[1], corners[2], corners[3]};
}

/// 装甲板法向 = 装甲板系 z 轴（PnP 的第三列）；朝外为正。
cv::Vec3d normal_from_rotation(const cv::Matx33d &rotation) {
  const cv::Vec3d normal{rotation(0, 2), rotation(1, 2), rotation(2, 2)};
  const double norm = std::sqrt(normal.dot(normal));
  if (!std::isfinite(norm) || norm <= 0.0) {
    return cv::Vec3d{0.0, 0.0, 0.0};
  }
  return normal * (1.0 / norm);
}

std::string fixed3(double value) {
  std::ostringstream out;
  out.setf(std::ios::fixed);
  out.precision(3);
  out << value;
  return out.str();
}

/// 老路径：模型 / 线程 / 方画布参数（两个 from_config 共用）。
void parse_models(const DetectorConfig &config, ArmorDetectorOptions &options) {
  // 单模型：一个 ONNX 同时出框/四角/颜色/兵种，只需 pose_model。
  // pattern_model 为旧双模型遗留键，给了也忽略（不再使用）。
  options.pose_model = resolve_model_path(config.param("pose_model"));
  options.pattern_model = config.param("pattern_model");
  if (options.pose_model.empty()) {
    throw std::invalid_argument("detector 'armor' requires pose_model");
  }
  if (!options.pattern_model.empty()) {
    std::cerr << "[armor][WARN] pattern_model 已忽略：前端为单模型\n";
  }
  options.intra_op_threads = config.int_param("intra_op_threads", 0);
  options.pose_side = config.int_param("pose_side", 640);
  options.pattern_side = config.int_param("pattern_side", 640);
  if (options.pose_side <= 0 || options.pattern_side <= 0) {
    throw std::invalid_argument(
        "detector 'armor' model sides must be positive");
  }
}

/// 老路径的标定：只认 armor.calibration 指向的 FileStorage。
void load_legacy_calibration(const DetectorConfig &config,
                             ArmorDetectorOptions &options) {
  const std::string calibration = config.param("calibration");
  if (calibration.empty()) {
    options.pnp_note = "未给 armor.calibration";
    return;
  }
  // 复用 MVS 调试工具同一套标定文件约定：camera_matrix /
  // distortion_coefficients
  cv::FileStorage file(calibration, cv::FileStorage::READ);
  if (!file.isOpened()) {
    throw std::invalid_argument("detector 'armor' cannot open calibration: " +
                                calibration);
  }
  cv::Mat camera_matrix;
  cv::Mat distortion;
  file["camera_matrix"] >> camera_matrix;
  file["distortion_coefficients"] >> distortion;
  if (camera_matrix.rows != 3 || camera_matrix.cols != 3 ||
      camera_matrix.type() != CV_64F || distortion.type() != CV_64F ||
      distortion.empty()) {
    throw std::invalid_argument("detector 'armor' invalid calibration: " +
                                calibration);
  }
  options.camera_matrix = camera_matrix;
  options.distortion = distortion;
  options.pnp_note = "内参来自 armor.calibration";
}

/// 构造期前置校验 + 归一化，**必须早于 ORT 会话建立**（见 ArmorDetector 构造
/// 函数的成员初始化顺序）：内参与畸变不成对属于配置级错误，先抛它才能在无模型
/// 文件的环境里被测到（否则会被 "加载 ONNX 失败" 盖住，测试只能 SKIP）。
/// 错误文本保持不变，调用方已有的依赖不受影响。
ArmorDetectorOptions prepare_options(ArmorDetectorOptions options) {
  if (options.camera_matrix.has_value() != options.distortion.has_value()) {
    throw std::invalid_argument(
        "detector 'armor' needs both camera_matrix and distortion, or neither");
  }
  return options;
}

} // namespace

namespace detail {

namespace {
/// 两轴缩放比例的容差：小于它就是数值噪声，不算非等比。
constexpr double kNonUniformTolerance = 1e-3;
} // namespace

IntrinsicsFit fit_camera_matrix(const cv::Mat &camera_matrix, int calib_w,
                                int calib_h, int frame_w, int frame_h) {
  IntrinsicsFit fit;
  if (camera_matrix.rows != 3 || camera_matrix.cols != 3 ||
      camera_matrix.type() != CV_64F)
    return fit;
  const double fx = camera_matrix.at<double>(0, 0);
  const double fy = camera_matrix.at<double>(1, 1);
  const double cx = camera_matrix.at<double>(0, 2);
  const double cy = camera_matrix.at<double>(1, 2);
  if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) ||
      !std::isfinite(cy) || !(fx > 0.0) || !(fy > 0.0))
    return fit;
  if (frame_w <= 0 || frame_h <= 0)
    return fit;
  if (calib_w <= 0 || calib_h <= 0) {
    // 标定分辨率未知：不能判断帧是否与标定一致，也不许猜比例。
    fit.camera_matrix = camera_matrix.clone();
    fit.valid = true;
    fit.resolution_known = false;
    return fit;
  }
  fit.resolution_known = true;
  fit.scale_x = static_cast<double>(frame_w) / calib_w;
  fit.scale_y = static_cast<double>(frame_h) / calib_h;
  // 两轴比例不同（裁剪或非等比降采样）时 fx/fy 的缩放不一致，PnP 距离会有
  // 系统性偏差。仍然照常缩放（裁剪可能是有意的），但把事实标出来交给调用方
  // 提醒，不静默。
  fit.non_uniform = std::abs(fit.scale_x - fit.scale_y) > kNonUniformTolerance;
  if (frame_w == calib_w && frame_h == calib_h) {
    // 尺寸一致：原样使用标定内参（老行为，零开销）。
    fit.camera_matrix = camera_matrix.clone();
    fit.valid = true;
    return fit;
  }
  cv::Mat scaled = cv::Mat::eye(3, 3, CV_64F);
  scaled.at<double>(0, 0) = fx * fit.scale_x;
  scaled.at<double>(1, 1) = fy * fit.scale_y;
  scaled.at<double>(0, 2) = cx * fit.scale_x;
  scaled.at<double>(1, 2) = cy * fit.scale_y;
  if (!std::isfinite(scaled.at<double>(0, 0)) ||
      !std::isfinite(scaled.at<double>(1, 1)) ||
      !std::isfinite(scaled.at<double>(0, 2)) ||
      !std::isfinite(scaled.at<double>(1, 2)))
    return fit; // 比例离谱：宁可不做 PnP，也不拿脏内参解算
  fit.camera_matrix = scaled;
  fit.scaled = true;
  fit.valid = true;
  return fit;
}

} // namespace detail

LetterboxGeometry ArmorDetectorOptions::resolved_pose_geometry() const {
  return pose_geometry.has_value() ? *pose_geometry
                                   : legacy_letterbox(pose_side);
}

LetterboxGeometry ArmorDetectorOptions::resolved_pattern_geometry() const {
  return pattern_geometry.has_value() ? *pattern_geometry
                                      : legacy_letterbox(pattern_side);
}

std::string ArmorDetectorOptions::describe_consumption() const {
  const LetterboxGeometry pose = resolved_pose_geometry();
  std::ostringstream out;
  out.setf(std::ios::fixed);
  out << "vehicle=" << (vehicle.empty() ? std::string("none") : vehicle)
      << " letterbox(" << pose.describe() << ")";
  if (camera_width > 0 && camera_height > 0) {
    const LetterboxPlan plan = pose.resolve(camera_width, camera_height);
    out << " frame=" << camera_width << "x" << camera_height << " "
        << plan.describe();
  }
  out.precision(3);
  out << " armor=" << armor_size.width << "x" << armor_size.height << "m";
  if (pnp_disabled) {
    out << " pnp=DISABLED(" << pnp_note << ")";
    return out.str();
  }
  if (!camera_matrix.has_value()) {
    out << " pnp=OFF(" << pnp_note << ")";
    return out.str();
  }
  const cv::Mat &k = camera_matrix.value();
  // 三位小数：与 Q-12 的 describe() 同一口径（fx=1797.316）
  out.precision(3);
  out << " fx=" << k.at<double>(0, 0) << " fy=" << k.at<double>(1, 1)
      << " cx=" << k.at<double>(0, 2) << " cy=" << k.at<double>(1, 2)
      << " pnp=ON";
  return out.str();
}

ArmorDetectorOptions
ArmorDetectorOptions::from_config(const DetectorConfig &config) {
  // 配置里点名兵种就走档案；不点名则完全保持 Q-14 之前的行为。
  const std::string vehicle = config.param("vehicle");
  if (!vehicle.empty()) {
    return from_config(config, load_vehicle_profile(vehicle));
  }
  ArmorDetectorOptions options;
  parse_models(config, options);
  load_legacy_calibration(config, options);
  options.armor_size.width = static_cast<float>(config.double_param(
      "pnp_width_m", config.double_param("armor_width_m", 0.135)));
  options.armor_size.height = static_cast<float>(config.double_param(
      "pnp_height_m", config.double_param("armor_height_m", 0.125)));
  if (options.armor_size.width <= 0.0F || options.armor_size.height <= 0.0F) {
    throw std::invalid_argument(
        "detector 'armor' armor sizes must be positive");
  }
  return options;
}

ArmorDetectorOptions
ArmorDetectorOptions::from_config(const DetectorConfig &config,
                                  const VehicleProfile &profile) {
  ArmorDetectorOptions options;
  parse_models(config, options);
  // 两个内参来源不许打架：档案是唯一权威，配置里的 calibration
  // 只允许指向同一份。 内联内参没有文件可指，所以只要配置里另给了文件就算冲突。
  const std::string calibration = config.param("calibration");
  if (!calibration.empty() && profile.has_intrinsics()) {
    const bool same_file =
        profile.intrinsics_origin == IntrinsicsOrigin::File &&
        calibration == profile.intrinsics_path;
    if (!same_file) {
      throw std::invalid_argument(
          "detector 'armor' 内参来源冲突：armor.calibration='" + calibration +
          "'，兵种档案 '" + profile.name + "' 的内参为 " +
          profile.intrinsics_description() +
          "（档案为唯一来源，删掉其中一个）");
    }
  }
  options.vehicle = profile.name;
  options.camera_width = profile.camera_width;
  options.camera_height = profile.camera_height;
  options.pose_geometry = letterbox_from_profile(profile);
  options.pattern_geometry = letterbox_from_profile(profile);
  // 灯带端点模型与 2026 外轮廓模型共用档案；PnP 物点尺寸允许单独覆盖。
  options.armor_size.width = static_cast<float>(
      config.double_param("pnp_width_m", profile.armor_width_m));
  options.armor_size.height = static_cast<float>(
      config.double_param("pnp_height_m", profile.armor_height_m));
  if (!std::isfinite(options.armor_size.width) ||
      !std::isfinite(options.armor_size.height) ||
      options.armor_size.width <= 0.0F || options.armor_size.height <= 0.0F) {
    throw std::invalid_argument("detector 'armor' PnP keypoint sizes "
                                "(pnp_width_m/pnp_height_m) must be positive");
  }
  if (profile.has_intrinsics()) {
    options.camera_matrix = profile.camera_matrix.clone();
    options.distortion = profile.distortion.clone();
    options.pnp_note = "内参来自档案 " + profile.intrinsics_description();
  } else {
    // uncalibrated：不臆造 fx/fy/cx/cy，也不用任何默认路径，PnP 明确禁用。
    options.pnp_disabled = true;
    options.pnp_note = "档案 intrinsics_status=" + profile.intrinsics_status +
                       "，缺真实内参（PnP 禁用，不臆造内参）";
  }
  return options;
}

ArmorDetector::ArmorDetector(ArmorDetectorOptions options)
    // options_ 先于 single_ 初始化：prepare_options 里的成对校验因此发生在建
    // ORT 会话之前，配置错误不依赖模型文件就能被测到。
    : options_(prepare_options(std::move(options))),
      single_(std::make_unique<SingleDetector>(SingleDetectorOptions{
          options_.pose_model, options_.resolved_pose_geometry().input_w,
          options_.resolved_pose_geometry().input_h,
          options_.intra_op_threads})) {
  if (options_.pnp_disabled) {
    // 档案 uncalibrated：明确禁用 PnP，绝不拿占位内参凑位姿。
    options_.camera_matrix.reset();
    options_.distortion.reset();
    std::cerr << "[armor][WARN] " << options_.pnp_note << "\n";
  } else if (options_.camera_matrix.has_value()) {
    solver_.emplace(options_.camera_matrix.value(), options_.distortion.value(),
                    options_.camera_to_gimbal);
  }
  std::cerr << "[armor] " << options_.describe_consumption() << "\n";
}

ArmorDetector::ArmorDetector(const DetectorConfig &config)
    : ArmorDetector(ArmorDetectorOptions::from_config(config)) {}

const Solver *ArmorDetector::solver_for_frame(int cols, int rows) {
  if (options_.pnp_disabled || !options_.camera_matrix.has_value() ||
      !options_.distortion.has_value())
    return nullptr;
  if (cols <= 0 || rows <= 0)
    return nullptr; // 空帧：SingleDetector 已直接返回空 Frame
  const detail::IntrinsicsFit fit = detail::fit_camera_matrix(
      options_.camera_matrix.value(), options_.camera_width,
      options_.camera_height, cols, rows);
  if (!fit.valid) {
    if (!warned_pnp_unavailable_) {
      warned_pnp_unavailable_ = true;
      std::cerr << "[armor][WARN] 帧 " << cols << "x" << rows
                << " 无法安全缩放内参（标定矩阵非法），本帧跳过 PnP\n";
    }
    return nullptr;
  }
  if (!fit.resolution_known) {
    // 标定分辨率未知：无法核对帧是否与标定一致。
    if (!options_.vehicle.empty()) {
      // 有档案却连 camera 宽高都没有：档案不自洽，禁用 PnP，不瞎算。
      if (!warned_pnp_unavailable_) {
        warned_pnp_unavailable_ = true;
        std::cerr << "[armor][WARN] 档案 '" << options_.vehicle
                  << "' 未声明 camera 宽高，无法核对内参分辨率，PnP 禁用\n";
      }
      return nullptr;
    }
    // 老路径（无兵种档案）从来不声明分辨率：沿用原内参，但只提醒一次。
    if (!warned_unknown_resolution_) {
      warned_unknown_resolution_ = true;
      std::cerr << "[armor][WARN] 未声明标定分辨率（camera_width/height=0），"
                   "无法核对帧 "
                << cols << "x" << rows
                << " 与标定是否一致；沿用原内参，降采样时会算错距离\n";
    }
    return solver_.has_value() ? &*solver_ : nullptr;
  }
  if (fit.scaled && fit.non_uniform && !warned_non_uniform_scale_) {
    // 不拒绝（裁剪/非等比降采样可能是有意的），但必须让人看见：fx/fy 两轴
    // 缩放不一致，解出来的距离会系统性偏。
    warned_non_uniform_scale_ = true;
    std::cerr << "[armor][WARN] 帧 " << cols << "x" << rows << " 与标定分辨率 "
              << options_.camera_width << "x" << options_.camera_height
              << " 非等比缩放（sx=" << fixed3(fit.scale_x)
              << " sy=" << fixed3(fit.scale_y)
              << "）：fx/fy 缩放不一致，PnP 距离会有系统性偏差；"
                 "裁剪场景可忽略，否则请改回等比降采样\n";
  }
  if (!fit.scaled)
    return solver_.has_value() ? &*solver_ : nullptr;
  // 尺寸变了才重建；同一尺寸复用缓存，避免每帧重建 Solver。
  if (frame_solver_.has_value() && frame_solver_cols_ == cols &&
      frame_solver_rows_ == rows)
    return &*frame_solver_;
  std::cerr << "[armor] 帧 " << cols << "x" << rows << " 与标定分辨率 "
            << options_.camera_width << "x" << options_.camera_height
            << " 不同，内参缩放 sx=" << fixed3(fit.scale_x)
            << " sy=" << fixed3(fit.scale_y) << "（畸变系数不缩放）\n";
  frame_solver_.emplace(fit.camera_matrix, options_.distortion.value(),
                        options_.camera_to_gimbal);
  frame_solver_cols_ = cols;
  frame_solver_rows_ = rows;
  return &*frame_solver_;
}

std::vector<Observation> ArmorDetector::detect(const cv::Mat &bgr_image,
                                               std::uint64_t stamp_ns) {
  last_frame_ = single_->detect(bgr_image);
  // 内参按本帧实际尺寸取：降采样帧必须用缩放后的 K，否则距离整体算错。
  const Solver *solver = solver_for_frame(bgr_image.cols, bgr_image.rows);
  std::vector<Observation> observations;
  observations.reserve(last_frame_.armors.size());
  for (const ArmorDetection &armor : last_frame_.armors) {
    if (armor.corners.size() != 4) {
      continue; // 四点不完整的候选不做位姿，也不进入逐帧契约
    }
    // 模型关键点顺序不等于 PnP 的 TL/TR/BR/BL；在边界只排序一次，
    // 后续 PnP 与对外 Observation 共用同一组有序角点。
    const std::array<cv::Point2f, 4> sorted =
        sort_keypoints_tl_tr_br_bl({armor.corners[0], armor.corners[1],
                                    armor.corners[2], armor.corners[3]});
    const std::vector<cv::Point2f> corners(sorted.begin(), sorted.end());
    Observation observation;
    observation.target_class = TargetClass::Armor;
    observation.corners = to_corner_array(corners);
    observation.confidence = armor.confidence;
    observation.stamp_ns = stamp_ns;
    observation.source =
        static_cast<std::uint8_t>(ObservationSource::OwnCamera);
    observation.armor_id = -1; // 单模型只识兵种，局部板号交给后端关联
    observation.target_type = armor.id;
    observation.armor_color = armor.color;
    if (solver != nullptr) {
      const PnPResult pose =
          solver->solve(to_armor_corners(corners), options_.armor_size);
      observation.reprojection_error = pose.reprojection_error;
      // 有效性由纯函数统一判定：位置可用(pose_valid)与法向可信
      // (normal_valid) 是两层独立口径，不再用"重投影误差 0"当哨兵。
      const PoseValidity validity = classify_pose_validity(pose);
      if (validity.pose_valid) {
        observation.xyz_camera = pose.tvec_in_camera;
        observation.pose_valid = true;
        if (validity.normal_valid) {
          // 平面靶标有镜像解时法向不可信，交给下游降级处理
          observation.normal_camera = normal_from_rotation(pose.R_armor2camera);
          observation.normal_valid = true;
        }
      }
    }
    observations.push_back(observation);
  }
  return observations;
}

namespace {
std::unique_ptr<Detector> make_armor_detector(const DetectorConfig &config) {
  return std::make_unique<ArmorDetector>(config);
}
} // namespace

void register_armor_detector() {
  DetectorRegistry &registry = DetectorRegistry::instance();
  if (registry.contains("armor")) {
    return; // 幂等：静态初始化与显式入口谁先到都不重复注册
  }
  registry.add("armor", TargetClass::Armor, make_armor_detector);
}

namespace {
// 共享库/插件加载路径：保持静态初始化自动注册（行为不变）。
// 静态链接场景若链接器丢弃本 TU，调用 ensure_detectors_registered() 兜底。
const bool kArmorDetectorRegistered = [] {
  register_armor_detector();
  return true;
}();
} // namespace

} // namespace diesel_vision_frontend
