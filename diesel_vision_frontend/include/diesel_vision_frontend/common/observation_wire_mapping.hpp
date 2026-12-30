#ifndef DIESEL_VISION_FRONTEND_OBSERVATION_WIRE_MAPPING_HPP
#define DIESEL_VISION_FRONTEND_OBSERVATION_WIRE_MAPPING_HPP

#include <cstdint>
#include <optional>

#include "diesel_vision_frontend/common/observation.hpp"

namespace diesel_vision_frontend {

/// 内部 target_type（-1/0/1/2）与 VisionObservation 线缆枚举的映射。
/// 非法值一律 fail-closed 到 UNKNOWN(0)，不得当成步兵。
inline std::uint8_t target_type_to_wire(int target_type) {
  switch (target_type) {
  case 0:
    return 1; // SENTRY
  case 1:
    return 2; // INFANTRY
  case 2:
    return 3; // HEAVY
  default:
    return 0; // UNKNOWN
  }
}

/// 内部 TargetClass 与 VisionObservation 线缆枚举的映射。
/// RMUC 当前目标：装甲板/前哨站/基地；其余（含旧能量机关）fail-closed 到
/// UNKNOWN(0)。
inline std::uint8_t target_class_to_wire(TargetClass target_class) {
  switch (target_class) {
  case TargetClass::Armor:
    return 1;
  case TargetClass::Outpost:
    return 2;
  case TargetClass::Base:
    return 3;
  default:
    return 0;
  }
}

/// 内部 ArmorColor（Blue/Red/Unknown）与线缆颜色枚举的映射。
inline std::uint8_t wire_armor_color(const std::optional<ArmorColor> &color) {
  if (!color) {
    return 0;
  }
  switch (*color) {
  case ArmorColor::Red:
    return 1;
  case ArmorColor::Blue:
    return 2;
  default:
    return 0;
  }
}

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_OBSERVATION_WIRE_MAPPING_HPP
