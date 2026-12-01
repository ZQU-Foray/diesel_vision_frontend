#include "detector_common.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace diesel_vision_frontend {
namespace detail {

double elapsed_ms(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin)
      .count();
}

Ort::SessionOptions session_options(int intra_op_threads) {
  if (intra_op_threads < 0)
    throw std::invalid_argument("intra_op_threads must be nonnegative");
  Ort::SessionOptions options;
  if (intra_op_threads > 0)
    options.SetIntraOpNumThreads(intra_op_threads);
  return options;
}

float overlap(const cv::Rect2f &a, const cv::Rect2f &b) {
  const float area = (a & b).area();
  const float total = a.area() + b.area() - area;
  return total > 0.0F ? area / total : 0.0F;
}

// 原 dual_detector.cpp 的 suppress：跨类、按分数贪心，不受类别约束。
std::vector<Candidate> suppress(std::vector<Candidate> candidates) {
  std::sort(
      candidates.begin(), candidates.end(),
      [](const Candidate &a, const Candidate &b) { return a.score > b.score; });
  std::vector<Candidate> kept;
  for (const auto &candidate : candidates) {
    const bool duplicate =
        std::any_of(kept.begin(), kept.end(), [&](const Candidate &prior) {
          return overlap(candidate.box, prior.box) > kNmsIou;
        });
    if (!duplicate)
      kept.push_back(candidate);
  }
  return kept;
}

// 原 dual_detector.cpp 的 prepare：等比缩放、左上对齐 pad 114、RGB/CHW/255。
std::vector<float> prepare(const cv::Mat &bgr, float &scale, int target_width,
                           int target_height) {
  if (target_width <= 0 || target_height <= 0 || bgr.empty())
    throw std::invalid_argument(
        "prepare requires positive target size and nonempty image");
  scale = std::min(static_cast<float>(target_width) / bgr.cols,
                   static_cast<float>(target_height) / bgr.rows);
  cv::Mat resized, rgb;
  cv::resize(bgr, resized,
             cv::Size(cvRound(bgr.cols * scale), cvRound(bgr.rows * scale)));
  cv::Mat canvas(target_height, target_width, CV_8UC3,
                 cv::Scalar(114, 114, 114));
  resized.copyTo(canvas(cv::Rect(0, 0, resized.cols, resized.rows)));
  cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
  const std::size_t plane =
      static_cast<std::size_t>(target_width) * target_height;
  std::vector<float> tensor(3 * plane);
  float *red = tensor.data();
  float *green = red + plane;
  float *blue = green + plane;
  for (int y = 0; y < target_height; ++y) {
    const auto *row = rgb.ptr<cv::Vec3b>(y);
    const std::size_t offset = static_cast<std::size_t>(y) * target_width;
    for (int x = 0; x < target_width; ++x) {
      red[offset + x] = row[x][0] / 255.0F;
      green[offset + x] = row[x][1] / 255.0F;
      blue[offset + x] = row[x][2] / 255.0F;
    }
  }
  return tensor;
}

std::vector<float> prepare(const cv::Mat &bgr, float &scale, int side) {
  return prepare(bgr, scale, side, side);
}

} // namespace detail
} // namespace diesel_vision_frontend
