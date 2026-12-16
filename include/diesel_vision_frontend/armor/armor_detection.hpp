#ifndef DIESEL_VISION_FRONTEND_ARMOR_DETECTION_HPP
#define DIESEL_VISION_FRONTEND_ARMOR_DETECTION_HPP

#include <opencv2/core.hpp>

#include <vector>

#include "diesel_vision_frontend/common/observation.hpp"

namespace diesel_vision_frontend {

/// 双模型唯一配对后的像素级检测结果；四角顺序为左上、右上、右下、左下。
struct ArmorDetection {
  std::vector<cv::Point2f> corners;
  int id = -1; ///< 目标类别：-1 无目标，0 哨兵，1 步兵，2 重装（预留）
  ArmorType type = ArmorType::Small;
  double confidence = 0.0;
  ArmorColor color = ArmorColor::Unknown;
};

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_ARMOR_DETECTION_HPP
