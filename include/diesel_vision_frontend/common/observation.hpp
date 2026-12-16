#ifndef DIESEL_VISION_FRONTEND_OBSERVATION_HPP
#define DIESEL_VISION_FRONTEND_OBSERVATION_HPP

#include <array>
#include <cstdint>
#include <optional>

#include <opencv2/core.hpp>

#include "diesel_vision_frontend/common/target_class.hpp"

namespace diesel_vision_frontend {

/// 装甲板外观属性；只描述检测结果，不包含跟踪器的局部板号。
enum class ArmorColor {
  Blue,
  Red,
  Unknown
}; ///< Unknown=红蓝不可靠，不得据此确认敌我
/// 板规格。`Big` 当前**没有任何来源**：模型不输出板规格，检测侧恒为
/// `Small`，枚举值保留供将来模型扩展，不代表已支持重装/英雄。
enum class ArmorType { Big, Small };

/// 前端输出的逐帧观测，是前端与后端之间唯一的逐帧契约。
///
/// 四角顺序与 `ArmorDetection` 一致：左上、右上、右下、左下。
///
/// 有效性分两层，**互相独立**，调用方禁止再用数值当哨兵：
///   * `pose_valid`：位置可用 —— PnP 成功、平移三个分量有限且深度为正。
///     false 时 `xyz_camera` 全 0；此时 `reprojection_error` 无意义，
///     "重投影误差 0" 不再表示"没解算"。
///   * `normal_valid`：法向可信 —— 需要 `pose_valid` 且 PnP 无镜像歧义
///     （`pnp_ambiguous=false`）；false 时 `normal_camera` 全 0、`yaw` 无意义。
/// 两层可以出现 `pose_valid=true` + `normal_valid=false`：位置解出来了、
/// 但板面朝向不唯一，下游应降级使用。
struct Observation {
  TargetClass target_class = TargetClass::Unknown;
  std::array<cv::Point2f, 4> corners{};   ///< 像素坐标，左上/右上/右下/左下
  cv::Vec3d xyz_camera{0.0, 0.0, 0.0};    ///< 目标中心，米
  cv::Vec3d normal_camera{0.0, 0.0, 0.0}; ///< 目标法向（单位向量），无效时全 0
  /// 位置是否可用（PnP 成功且非退化）；与 `normal_valid` 独立，见上方契约。
  bool pose_valid = false;
  bool normal_valid = false;
  double yaw = 0.0; ///< 目标朝向（rad，相机系）；不做朝向估计时为 0
  double confidence = 0.0;
  std::uint64_t stamp_ns = 0; ///< 该帧采样时刻；0 表示调用方尚未打时间戳
  std::uint8_t source = 0;    ///< 0=自身相机；1=队友共享（预留）
  int armor_id = -1; ///< 局部板号 0..3（与后端同口径）；单模型不识板号时
                     ///< -1，由跟踪按几何推断
  /// 目标兵种类型，与局部板号 `armor_id` **语义分离**（板号是几何/跟踪口径，
  /// 兵种是类别口径，两者不可互换）：
  ///   * `0` 哨兵 / `1` 步兵 —— **本期模型实际输出**（兵种分支只有这两个通道，
  ///     见 single_detector.cpp 的 ch6/ch7 解码）；
  ///   * `2` 重装 —— **协议预留值**：当前模型未训练该类，不会产生；
  ///     启用需重训模型（兵种分支扩成三通道）后改解码；
  ///   * `-1` 未知。
  int target_type = -1;
  std::optional<ArmorColor> armor_color; ///< 检测得到的灯色；非装甲板无值
  /// 检测得到的板规格；非装甲板无值。`Big` 当前无来源（模型未输出板规格、
  /// 检测侧恒为 `Small`），枚举保留供将来扩展。
  std::optional<ArmorType> armor_type;
  double reprojection_error = 0.0; ///< 像素；无 PnP 时为 0
};

/// Observation 的来源取值，避免各处写魔法数字。
enum class ObservationSource : std::uint8_t {
  OwnCamera = 0,
  AllyShared = 1,
};

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_OBSERVATION_HPP
