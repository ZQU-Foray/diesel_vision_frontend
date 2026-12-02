#ifndef DIESEL_VISION_FRONTEND_ARMOR_DETECTION_HPP
#define DIESEL_VISION_FRONTEND_ARMOR_DETECTION_HPP

#include <opencv2/core.hpp>

#include <vector>

namespace diesel_vision_frontend {

/// 装甲板规格，决定 PnP 使用的真实尺寸。
enum class ArmorType { Big, Small };

/// 装甲板灯光颜色。
enum class ArmorColor { Blue, Red };

/// 双模型唯一配对后的像素级检测结果；四角顺序为左上、右上、右下、左下。
struct ArmorDetection {
  std::vector<cv::Point2f> corners;
  int id = -1; ///< 目标类别：-1 无目标，0 哨兵，1 步兵，2 重装（预留）
  ArmorType type = ArmorType::Small;
  double confidence = 0.0;
  ArmorColor color = ArmorColor::Blue;
  /// 颜色判定的置信度（颜色两个通道里赢家的概率）。
  double color_confidence = 0.0;
  /// 颜色不确定：红蓝概率差小于门限。下游可据此保持上一帧颜色或不开火。
  bool color_uncertain = false;
};

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_ARMOR_DETECTION_HPP
