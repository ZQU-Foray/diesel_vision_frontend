#ifndef DIESEL_VISION_FRONTEND_DUAL_DETECTOR_HPP
#define DIESEL_VISION_FRONTEND_DUAL_DETECTOR_HPP

#include "diesel_vision_frontend/armor/armor_detection.hpp"
#include "diesel_vision_frontend/armor/pattern_match.hpp"
#include "diesel_vision_frontend/common/detection_geometry.hpp"

#include <memory>
#include <string>

namespace diesel_vision_frontend {

/// Pose 模型训练标签契约：0 为红色、1 为蓝色。
ArmorColor pose_class_to_armor_color(int class_id);

/// 双模型装配参数。
///
/// letterbox 几何来自兵种档案（`letterbox_from_profile`）：`model.input_w/h`
/// 决定缩放与居中填充，权重只决定张量画布尺寸。旧调用方不填几何时退回
/// `legacy_letterbox(side)`，行为与 Q-14 之前完全一致。
struct DualDetectorOptions {
  std::string pose_model;
  std::string pattern_model;
  int intra_op_threads = 0; ///< 0 = 沿用 ONNX Runtime 默认
  LetterboxGeometry pose_geometry = legacy_letterbox(640);
  LetterboxGeometry pattern_geometry = legacy_letterbox(640);
};

// 颜色/四角点与图案模型各管一件事。
//
// 历史双模型链路：**新代码不要用**，唯一公开入口是
// `SingleDetector`（检测）+ `Solver`（PnP）+ `Observation`（契约）。
// 保留原因：图案模型的对照实验与历史工具仍在使用，迁移期不删代码。
class [[deprecated("use SingleDetector + Solver + Observation")]] DualDetector {
public:
  // intra_op_threads=0 沿用 ONNX Runtime 默认值；可按部署机器实测调节。
  // pose/pattern 各自一份 letterbox 几何；几何相同时共用一次预处理，
  // 不同则各自预处理，两次输出都已按各自 scale/pad 映射回原图像素坐标，
  // 配对契约仍然成立。
  explicit DualDetector(const DualDetectorOptions &options);
  // 兼容旧调用：方画布、左上对齐、不填充（= Q-14 之前的行为）。
  DualDetector(const std::string &color_pose_model,
               const std::string &pattern_model, int intra_op_threads = 0,
               int pose_side = 640, int pattern_side = 640);
  ~DualDetector();
  DualDetector(const DualDetector &) = delete;
  DualDetector &operator=(const DualDetector &) = delete;

  /// 单帧阶段耗时（毫秒）；两个模型并行，分项时间不能直接相加成总耗时。
  struct Timing {
    double preprocess_ms = 0.0;
    double pose_inference_ms = 0.0;
    double pose_postprocess_ms = 0.0;
    double pattern_inference_ms = 0.0;
    double pattern_postprocess_ms = 0.0;
    double match_ms = 0.0;
    double total_ms = 0.0;
  };

  struct Frame {
    std::vector<ArmorDetection> armors; // 仅唯一配对、四点可用的目标
    PatternMatchResult matches;         // 按原始候选下标保留失败原因
    std::size_t pose_candidates = 0;
    std::size_t pattern_candidates = 0;
    Timing timing;
    /// 本帧实际消费的 letterbox 数值（启动日志/排查用，不进入契约）。
    LetterboxPlan pose_plan;
    LetterboxPlan pattern_plan;
  };
  Frame detect(const cv::Mat &bgr_image);

  /// 档案声明的 letterbox 几何（只读；启动日志用）。
  const LetterboxGeometry &pose_geometry() const { return pose_geometry_; }
  const LetterboxGeometry &pattern_geometry() const {
    return pattern_geometry_;
  }

private:
  class Model;
  std::unique_ptr<Model> pose_;
  std::unique_ptr<Model> pattern_;
  LetterboxGeometry pose_geometry_;
  LetterboxGeometry pattern_geometry_;
  bool plan_logged_ = false; ///< 首帧打一次实际消费的 scale/pad，之后不再刷屏
};

} // namespace diesel_vision_frontend
#endif
