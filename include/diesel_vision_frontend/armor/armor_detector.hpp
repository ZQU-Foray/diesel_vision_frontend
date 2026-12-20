#ifndef DIESEL_VISION_FRONTEND_ARMOR_DETECTOR_HPP
#define DIESEL_VISION_FRONTEND_ARMOR_DETECTOR_HPP

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "diesel_vision_frontend/armor/pnp_solver.hpp"
#include "diesel_vision_frontend/armor/single_detector.hpp"
#include "diesel_vision_frontend/common/detection_geometry.hpp"
#include "diesel_vision_frontend/common/detector.hpp"
#include "diesel_vision_frontend/common/detector_registry.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"

namespace diesel_vision_frontend {

namespace detail {

/// 内参随实际帧尺寸缩放的纯结果：不碰 ONNX、不建 Solver，便于单测钉住口径。
struct IntrinsicsFit {
  cv::Mat camera_matrix;         ///< 3x3 CV_64F；valid=false 时为空
  double scale_x = 1.0;          ///< frame_w / calib_w
  double scale_y = 1.0;          ///< frame_h / calib_h
  bool scaled = false;           ///< true = 帧尺寸与标定分辨率不同，已缩放
  bool valid = false;            ///< true = camera_matrix 可用于建 Solver
  bool resolution_known = false; ///< 标定分辨率是否已知（>0）
  /// true = 两轴缩放比例差超过 1e-3，即帧尺寸与标定分辨率**非等比**
  /// （裁剪或非等比降采样）。这种缩放仍然做（裁剪可能是有意的），但 PnP
  /// 距离会有系统性偏差，调用方应提醒一次，不要静默缩放。
  bool non_uniform = false;
};

/// 纯函数：把标定内参 K 缩放到实际帧尺寸。
///   * 标定分辨率已知（calib_w/calib_h > 0）：sx=frame_w/calib_w、
///     sy=frame_h/calib_h，fx*=sx、fy*=sy、cx*=sx、cy*=sy；尺寸一致时原样
///     返回（scaled=false，零开销路径）。
///   * 标定分辨率未知（任一 <= 0）：无法核对帧与标定是否一致，本函数不猜
///     比例，返回 valid=true / scaled=false / resolution_known=false，由调用
///     方决定警告或禁用 PnP。
///   * 非等比（|sx - sy| > 1e-3）：照常缩放并置 `non_uniform=true`；不拒绝，
///     但调用方必须提醒"PnP 距离会有系统性偏差"。
///   * K 非法（非 3x3 CV_64F、fx/fy/cx/cy 非有限或 fx/fy <= 0）或帧尺寸非法：
///     valid=false。
/// 畸变系数不缩放：它定义在归一化平面，与像素分辨率无关。
IntrinsicsFit fit_camera_matrix(const cv::Mat &camera_matrix, int calib_w,
                                int calib_h, int frame_w, int frame_h);

} // namespace detail

/// 装甲板检测器的装配参数。
///
/// 两套装配入口，语义不同：
///   * `from_config(config)`：Q-14 之前的老路径，模型输入 640 方画布、
///     内参只从 `armor.calibration` 读；
///   * `from_config(config, profile)`：兵种档案驱动——letterbox 几何取
///     `model.input_w/h`，内参取 `intrinsics`，板尺寸取
///     `armor.width_m/height_m`； 档案 `uncalibrated` 时置
///     `pnp_disabled`，**不使用占位内参**。
struct ArmorDetectorOptions {
  std::string pose_model;
  std::string pattern_model;
  int intra_op_threads = 0; ///< 0 = 沿用 ONNX Runtime 默认
  int pose_side = 640;      ///< 无档案时的旧方画布边长
  int pattern_side = 640;
  /// 档案派生的 letterbox 几何；有值则优先于 pose_side/pattern_side。
  std::optional<LetterboxGeometry> pose_geometry;
  std::optional<LetterboxGeometry> pattern_geometry;

  std::optional<cv::Mat> camera_matrix;
  std::optional<cv::Mat> distortion;
  /// 相机系到云台系；默认单位阵表示「相机系即云台系」，上机前必须标定。
  Camera2gimbal camera_to_gimbal{};
  /// 装甲板真实尺寸（米）；档案给值前默认 135×125 mm（2026 赛季规则）。
  ArmorSize armor_size{0.135F, 0.125F};

  /// 兵种档案名（空 = 未接档案）与档案声明的相机分辨率（启动日志用）。
  std::string vehicle;
  int camera_width = 0;
  int camera_height = 0;
  /// 档案 uncalibrated：明确禁用 PnP，只输出像素四角。
  bool pnp_disabled = false;
  /// PnP 状态的一句话说明（日志与工具透传，不猜）。
  std::string pnp_note;

  /// 从注册表配置解析；缺失 pose_model/pattern_model 或标定不成对时抛
  /// std::invalid_argument。配置里给了 `vehicle` 时按兵种档案装配。
  static ArmorDetectorOptions from_config(const DetectorConfig &config);

  /// 档案版：letterbox / 内参 / 板尺寸全部来自档案。
  /// `uncalibrated` 时置 `pnp_disabled`（不设 camera_matrix）。
  static ArmorDetectorOptions from_config(const DetectorConfig &config,
                                          const VehicleProfile &profile);

  /// 实际会送进 DualDetector 的几何（档案优先，否则旧方画布）。
  LetterboxGeometry resolved_pose_geometry() const;
  LetterboxGeometry resolved_pattern_geometry() const;

  /// 启动日志：档案声明的帧尺寸下实际消费的 scale/pad/模型输入与 fx。
  std::string describe_consumption() const;
};

class TrtSingleDetector;

/// 装甲板检测器：检测 + PnP，首个 TargetClass::Armor 实现。
class ArmorDetector final : public Detector {
public:
  explicit ArmorDetector(ArmorDetectorOptions options);
  explicit ArmorDetector(const DetectorConfig &config);
  ~ArmorDetector() override;

  TargetClass target_class() const override { return TargetClass::Armor; }
  std::vector<Observation> detect(const cv::Mat &bgr_image,
                                  std::uint64_t stamp_ns = 0) override;

  /// 最近一帧的原始检测细节，仅供调试与计时；不进入 Observation 契约。
  const SingleDetector::Frame &last_frame() const { return last_frame_; }

  /// 装配结果（幂等；启动日志与工具共用同一份文本）。
  const ArmorDetectorOptions &options() const { return options_; }

private:
  /// 取本帧要用的解算器（P4：内参必须按实际帧尺寸缩放，否则降采样会算错距离）：
  ///   * 帧尺寸 == 标定分辨率 → 构造期 solver_，零开销、不重建；
  ///   * 帧尺寸 != 标定分辨率 → 按 sx/sy 缩放 fx/fy/cx/cy 建 Solver，并按
  ///     (cols, rows) 缓存，尺寸变了才重建；
  ///   * 标定分辨率未知：有兵种档案 → 档案不自洽，禁用 PnP 并 WARN 一次；
  ///     无档案（老路径不声明分辨率）→ WARN 一次并沿用原内参，不瞎算比例。
  /// 返回 nullptr 表示本帧不做 PnP。
  const Solver *solver_for_frame(int cols, int rows);

  ArmorDetectorOptions options_;
  std::unique_ptr<SingleDetector> single_;
  std::unique_ptr<TrtSingleDetector> trt_;
  std::optional<Solver> solver_;
  std::optional<Solver> frame_solver_; ///< 按实际帧尺寸缩放后的缓存
  int frame_solver_cols_ = -1;
  int frame_solver_rows_ = -1;
  bool warned_unknown_resolution_ = false;
  bool warned_pnp_unavailable_ = false;
  bool warned_non_uniform_scale_ = false; ///< 非等比缩放只提醒一次
  SingleDetector::Frame last_frame_;
};

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_ARMOR_DETECTOR_HPP
