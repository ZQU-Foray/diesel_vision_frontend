#ifndef DIESEL_VISION_FRONTEND_SINGLE_DETECTOR_HPP
#define DIESEL_VISION_FRONTEND_SINGLE_DETECTOR_HPP

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "diesel_vision_frontend/armor/armor_detection.hpp"

namespace diesel_vision_frontend {

/// 单模型前端：一个 ONNX 同时给出框、四角、颜色与兵种。
/// 输出契约（与训练导出一致）：[1, 20, N] =
///   box(4) + 解耦颜色(ch4红/ch5蓝) + 兵种(ch6哨兵/ch7步兵),
///   blue_infantry)
///   + 4x(x, y, vis)。
/// 角点顺序沿用 ArmorDetection：左上、右上、右下、左下。
struct SingleDetectorOptions {
  std::string model;
  int input_w = 640;
  int input_h = 480;
  int intra_op_threads = 0;
  float conf_thres = 0.30F; ///< 候选检出阈值
  float iou_thres = 0.5F;
  float color_margin = 0.15F; ///< 仅在颜色独立验收后用于候选分差检查
  bool confirm_color = false; ///< 当前权重高分错色，默认全部输出 Unknown
};

namespace detail {

/// 居中 letterbox 的几何结果：原图等比缩放到画布内，其余留白。
/// 退化输入（帧宽高 <= 0、画布宽高 <= 0）返回 ok=false——调用方不得继续做
/// 除法或 lround，那是除零与 lround(inf) 的未定义行为。
struct LetterboxFit {
  double scale = 1.0; ///< 原图 -> 画布缩放系数（>0 才有效）
  int content_w = 0;  ///< 缩放后内容宽（已夹到画布内）
  int content_h = 0;  ///< 缩放后内容高（已夹到画布内）
  int pad_x = 0;
  int pad_y = 0;
  bool ok = false;
};

/// 纯函数：只算几何、不碰图像，便于单测钉住退化输入的口径（空帧不除零）。
LetterboxFit plan_letterbox(int frame_w, int frame_h, int canvas_w,
                            int canvas_h);

/// 纯解码：把 [rows, count] 的原始输出（可 channel-first 或 channel-last）转成
/// ArmorDetection。scale/pad 用于把输入画布坐标还原到原图；不依赖 ONNX，
/// 便于单测覆盖解耦颜色/兵种解码、四角顺序与 NMS。
/// 坏框（非有限/非正宽高）与坏角点（任一坐标非有限或 vis 不足）按非法拒绝，
/// 不让 NaN/Inf 进 Observation.corners。
std::vector<ArmorDetection>
decode_pose_output(const float *data, int rows, int count, bool channel_first,
                   double scale, int pad_x, int pad_y, float conf_thres,
                   float iou_thres, float color_margin = 0.15F,
                   bool confirm_color = false);

} // namespace detail

class SingleDetector {
public:
  explicit SingleDetector(const SingleDetectorOptions &options);
  ~SingleDetector();
  SingleDetector(const SingleDetector &) = delete;
  SingleDetector &operator=(const SingleDetector &) = delete;

  struct Frame {
    std::vector<ArmorDetection> armors;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
    // 兼容旧调用方的展示字段：单模型没有图案阶段，pattern_candidates 恒为 0。
    std::size_t pose_candidates = 0;
    std::size_t pattern_candidates = 0;
    struct Timing {
      double total_ms = 0.0;
    } timing;
  };

  /// 空帧（empty / cols<=0 / rows<=0）不做推理：直接返回空 Frame，scale/pad
  /// 保持默认值，只打一次 WARN。调用方不必先判空，但也不会拿到假的几何。
  Frame detect(const cv::Mat &bgr_image);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace diesel_vision_frontend

#endif
