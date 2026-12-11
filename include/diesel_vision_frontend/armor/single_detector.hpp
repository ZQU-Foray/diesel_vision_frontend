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
///   box(4) + 四个联合类别(red_sentry, red_infantry, blue_sentry,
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

/// 纯解码：把 [rows, count] 的原始输出（可 channel-first 或 channel-last）转成
/// ArmorDetection。scale/pad 用于把输入画布坐标还原到原图；不依赖 ONNX，
/// 便于单测覆盖四类联合解码、四角顺序与 NMS。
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

  Frame detect(const cv::Mat &bgr_image);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace diesel_vision_frontend

#endif
