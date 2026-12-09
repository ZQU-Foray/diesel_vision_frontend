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

/// 装甲板检测器：双模型检测 + PnP，首个 TargetClass::Armor 实现。
class ArmorDetector final : public Detector {
public:
  explicit ArmorDetector(ArmorDetectorOptions options);
  explicit ArmorDetector(const DetectorConfig &config);

  TargetClass target_class() const override { return TargetClass::Armor; }
  std::vector<Observation> detect(const cv::Mat &bgr_image,
                                  std::uint64_t stamp_ns = 0) override;

  /// 最近一帧的原始检测细节，仅供调试与计时；不进入 Observation 契约。
  const SingleDetector::Frame &last_frame() const { return last_frame_; }

  /// 装配结果（幂等；启动日志与工具共用同一份文本）。
  const ArmorDetectorOptions &options() const { return options_; }

private:
  ArmorDetectorOptions options_;
  std::unique_ptr<SingleDetector> single_;
  std::optional<Solver> solver_;
  SingleDetector::Frame last_frame_;
};

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_ARMOR_DETECTOR_HPP
