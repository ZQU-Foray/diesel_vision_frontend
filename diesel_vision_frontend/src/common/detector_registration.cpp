#include "diesel_vision_frontend/common/detector_registry.hpp"

namespace diesel_vision_frontend {

// 显式初始化入口：把各检测器的注册 TU 钉进链接并触发注册。
// 共享库场景下这些 TU 的静态初始化本来就会跑，这里的幂等调用不改变行为。
void ensure_detectors_registered() {
  // 先触碰单例，避免"注册早于构造"的静态初始化顺序问题。
  DetectorRegistry::instance();
  register_armor_detector();
}

} // namespace diesel_vision_frontend
