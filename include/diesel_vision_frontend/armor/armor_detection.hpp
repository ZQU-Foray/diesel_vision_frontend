#ifndef DIESEL_VISION_FRONTEND_ARMOR_DETECTION_HPP
#define DIESEL_VISION_FRONTEND_ARMOR_DETECTION_HPP

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <vector>

#include "diesel_vision_frontend/common/observation.hpp"

namespace diesel_vision_frontend {

/// 双模型唯一配对后的像素级检测结果；四角顺序为左上、右上、右下、左下。
struct ArmorDetection {
  std::vector<cv::Point2f> corners;
  int id = -1; ///< 目标类别：-1 无目标，0 哨兵，1 步兵，2 重装
  double confidence = 0.0;
  ArmorColor color = ArmorColor::Unknown;
};

/// 将模型输出的四个角点整理为 [左上, 右上, 右下, 左下]。
/// 顺序独立于模型输出顺序；水平/垂直旋转过大的图像仍需由上层核对。
inline std::array<cv::Point2f, 4>
sort_keypoints_tl_tr_br_bl(std::array<cv::Point2f, 4> points) {
  std::sort(
      points.begin(), points.end(),
      [](const cv::Point2f &a, const cv::Point2f &b) { return a.y < b.y; });
  std::sort(
      points.begin(), points.begin() + 2,
      [](const cv::Point2f &a, const cv::Point2f &b) { return a.x < b.x; });
  std::sort(
      points.begin() + 2, points.end(),
      [](const cv::Point2f &a, const cv::Point2f &b) { return a.x < b.x; });
  std::swap(points[2], points[3]);
  return points;
}

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_ARMOR_DETECTION_HPP
