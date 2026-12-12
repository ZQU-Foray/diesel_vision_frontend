#ifndef DIESEL_VISION_FRONTEND_CALIBRATION_CONFIG_HPP
#define DIESEL_VISION_FRONTEND_CALIBRATION_CONFIG_HPP

#include <optional>
#include <string>
#include <string_view>

namespace diesel_vision_frontend {

/// config/calibration.conf 里的一条取值。
struct CalibrationConfigValue {
  std::string value;       ///< 已解析过的路径（相对值按 conf 目录展开）
  std::string config_path; ///< 命中的 conf 文件，报错时告诉用户改哪个文件
};

/// 查找 calibration.conf，顺序：
///   1. 环境变量 DIESEL_CALIBRATION_CONF（旧名 FORAY_CALIBRATION_CONF
///   兼容）（显式指定，必须存在）；
///   2. ./config/calibration.conf（仓库根目录跑）；
///   3. ../config/calibration.conf（build/ 目录跑）；
///   4. 编译期默认 <package>/config/calibration.conf。
/// 都找不到时返回空串（工具按"没有默认标定"处理）。
std::string calibration_config_path();

/// 读 calibration.conf 的某个键（完整匹配，忽略 # 注释与行内空白）。
/// 缺文件、缺键或值为空都返回 nullopt。
/// 值若是相对路径，按**本 conf 所在目录**解析（不是当前工作目录）：
/// 配置跟着仓库走，换机器不用改。
std::optional<CalibrationConfigValue>
calibration_config_value(std::string_view key);

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_CALIBRATION_CONFIG_HPP
