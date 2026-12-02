#ifndef DIESEL_VISION_FRONTEND_SRC_DETECTOR_COMMON_HPP
#define DIESEL_VISION_FRONTEND_SRC_DETECTOR_COMMON_HPP

// DualDetector 与 SingleDetector 共享的内部工具；不随包安装（不进 include/）。
//
// 抽取动机：单模型是对照实现，A/B 差异只能来自模型本身，不能混入预处理或
// NMS 的实现差异。这里的 prepare / suppress 与原 dual_detector.cpp 匿名命名
// 空间中的实现逐字一致，DualDetector 换用后输出数值不变。

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include <array>
#include <chrono>
#include <vector>

namespace diesel_vision_frontend {
namespace detail {

using Clock = std::chrono::steady_clock;

/// 从 begin 到现在的毫秒数。
double elapsed_ms(Clock::time_point begin);

/// 置信度门限（CONTRACT_single_model_v1 §3：0.25）。
constexpr float kConfidence = 0.25F;
/// 跨类 NMS 的 IoU 门限（CONTRACT_single_model_v1 §3：0.5）。
constexpr float kNmsIou = 0.5F;

/// 解码后的原始候选；points/visibility 仅 pose 类输出有效。
struct Candidate {
  cv::Rect2f box;
  float score = 0.0F;
  int cls = -1;
  std::array<cv::Point2f, 4> points{};
  std::array<float, 4> visibility{};
  float color_score = 0.0F;  ///< 颜色赢家概率（单模型解耦通道）
  float color_margin = 0.0F; ///< |p红 - p蓝|，用于不确定判定
};

/// 交并比；退化框返回 0。
float overlap(const cv::Rect2f &a, const cv::Rect2f &b);

/// 跨类 NMS：按 score 降序贪心保留，不看 cls（与双模型行为一致）。
std::vector<Candidate> suppress(std::vector<Candidate> candidates);

/// 等比缩放 + 左上对齐 pad(114) + RGB CHW /255（正方形输入）。
std::vector<float> prepare(const cv::Mat &bgr, float &scale, int side);

/// 矩形输入版本（H×W）；宽高比与模型一致时不会产生 padding。
std::vector<float> prepare(const cv::Mat &bgr, float &scale, int target_width,
                           int target_height);

/// intra_op_threads=0 沿用 ONNX Runtime 默认值；负数抛 std::invalid_argument。
Ort::SessionOptions session_options(int intra_op_threads);

} // namespace detail
} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_SRC_DETECTOR_COMMON_HPP
