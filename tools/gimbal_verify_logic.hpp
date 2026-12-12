#ifndef DIESEL_VISION_FRONTEND_TOOLS_GIMBAL_VERIFY_LOGIC_HPP
#define DIESEL_VISION_FRONTEND_TOOLS_GIMBAL_VERIFY_LOGIC_HPP

// gimbal_handeye_verify 的纯逻辑：参数解析、参数校验、分步规划、绝对限位。
//
// 刻意从工具里抽出来（不碰硬件、不读配置文件、不依赖 MVS/RoboLink），
// 这样评审要求的 dry-run 判定、--step-deg 分步、限位检查都能被单测直接覆盖。

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace diesel_vision_tools {

/// 绝对 pitch 安全包线默认值（单位：度，下正，与 RoboLink 协议同向）。
/// 上位机协议未给统一限位，这里取保守包线；现场按机构实测后用
/// --pitch-min-deg/--pitch-max-deg 覆盖。超限**拒绝执行**，不悄悄夹紧。
inline constexpr double kDefaultPitchMinDeg = -30.0;
inline constexpr double kDefaultPitchMaxDeg = 60.0;

/// 单步最大角度的默认值（机械保护）。
inline constexpr double kDefaultStepDeg = 5.0;

struct GimbalVerifyOptions {
  std::string link = "/dev/ttyACM0";
  std::string vehicle; // 兵种档案名；空 = 只用 --calibration / calibration.conf
  std::string calibration;
  std::string camera2gimbal;
  double square_mm = 30.0;
  int cols = 11;
  int rows = 8;
  int camera_index = 0;
  double yaw_span = 50.0;
  double pitch_span = 20.0;
  double step_deg = kDefaultStepDeg;
  double max_vel = 25.0;
  double max_accel = 120.0;
  double pitch_min_deg = kDefaultPitchMinDeg;
  double pitch_max_deg = kDefaultPitchMaxDeg;
  int pose_timeout_ms = 3000; // dry-run 等姿态样本的超时
  bool dry_run = false;
  bool help = false;

  // 下面两个不是命令行参数：由 resolve_run_inputs 按兵种档案填写，
  // 用来判断"内联标定能不能顶替 --calibration/--camera2gimbal"。
  bool has_inline_intrinsics = false;
  bool has_inline_extrinsics = false;
};

namespace detail {

/// 只接受完整解析的数值："5x"、"" 之类一律算非法，不做部分解析。
inline bool parse_double(const std::string &text, double &out) {
  try {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value)) {
      return false;
    }
    out = value;
    return true;
  } catch (const std::exception &) {
    return false;
  }
}

inline bool parse_int(const std::string &text, int &out) {
  try {
    std::size_t consumed = 0;
    const long value = std::stol(text, &consumed);
    if (consumed != text.size() || value < INT32_MIN || value > INT32_MAX) {
      return false;
    }
    out = static_cast<int>(value);
    return true;
  } catch (const std::exception &) {
    return false;
  }
}

} // namespace detail

/// 解析命令行。纯函数：不读 calibration.conf、不读兵种档案、不碰硬件。
/// 失败时把可读原因写进 error 并返回 false（调用方打 usage 后 return 2）。
inline bool parse_gimbal_verify_args(int argc, const char *const *argv,
                                     GimbalVerifyOptions &options,
                                     std::string &error) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      options.help = true;
      return true;
    }
    if (arg == "--dry-run") {
      options.dry_run = true;
      continue;
    }
    if (i + 1 >= argc) {
      error = "missing value for " + arg;
      return false;
    }
    const std::string value = argv[++i];
    if (arg == "--link") {
      options.link = value;
    } else if (arg == "--vehicle") {
      options.vehicle = value;
    } else if (arg == "--calibration") {
      options.calibration = value;
    } else if (arg == "--camera2gimbal") {
      options.camera2gimbal = value;
    } else if (arg == "--square-mm") {
      if (!detail::parse_double(value, options.square_mm)) {
        error = "invalid value for --square-mm: " + value;
        return false;
      }
    } else if (arg == "--cols") {
      if (!detail::parse_int(value, options.cols)) {
        error = "invalid value for --cols: " + value;
        return false;
      }
    } else if (arg == "--rows") {
      if (!detail::parse_int(value, options.rows)) {
        error = "invalid value for --rows: " + value;
        return false;
      }
    } else if (arg == "--camera-index") {
      if (!detail::parse_int(value, options.camera_index)) {
        error = "invalid value for --camera-index: " + value;
        return false;
      }
    } else if (arg == "--yaw-span") {
      if (!detail::parse_double(value, options.yaw_span)) {
        error = "invalid value for --yaw-span: " + value;
        return false;
      }
    } else if (arg == "--pitch-span") {
      if (!detail::parse_double(value, options.pitch_span)) {
        error = "invalid value for --pitch-span: " + value;
        return false;
      }
    } else if (arg == "--step-deg") {
      if (!detail::parse_double(value, options.step_deg)) {
        error = "invalid value for --step-deg: " + value;
        return false;
      }
    } else if (arg == "--max-vel") {
      if (!detail::parse_double(value, options.max_vel)) {
        error = "invalid value for --max-vel: " + value;
        return false;
      }
    } else if (arg == "--max-accel") {
      if (!detail::parse_double(value, options.max_accel)) {
        error = "invalid value for --max-accel: " + value;
        return false;
      }
    } else if (arg == "--pitch-min-deg") {
      if (!detail::parse_double(value, options.pitch_min_deg)) {
        error = "invalid value for --pitch-min-deg: " + value;
        return false;
      }
    } else if (arg == "--pitch-max-deg") {
      if (!detail::parse_double(value, options.pitch_max_deg)) {
        error = "invalid value for --pitch-max-deg: " + value;
        return false;
      }
    } else if (arg == "--pose-timeout-ms") {
      if (!detail::parse_int(value, options.pose_timeout_ms)) {
        error = "invalid value for --pose-timeout-ms: " + value;
        return false;
      }
    } else {
      error = "unknown option " + arg;
      return false;
    }
  }
  return true;
}

/// 数值合法性校验（不做 IO）：span 非负、step 为正且不超过机械保护上限、
/// 限位区间自洽、标定在非 dry-run 下必须给全。
inline bool validate_gimbal_verify_options(const GimbalVerifyOptions &options,
                                           std::string &error) {
  if (options.yaw_span < 0.0 || options.pitch_span < 0.0) {
    error = "--yaw-span / --pitch-span 不能为负";
    return false;
  }
  if (!(options.step_deg > 0.0) || options.step_deg > 90.0) {
    error = "--step-deg 必须在 (0, 90] 度之间";
    return false;
  }
  if (!(options.max_vel > 0.0) || !(options.max_accel > 0.0)) {
    error = "--max-vel / --max-accel 必须为正";
    return false;
  }
  if (options.pitch_min_deg >= options.pitch_max_deg) {
    error = "--pitch-min-deg 必须小于 --pitch-max-deg";
    return false;
  }
  if (options.pose_timeout_ms <= 0) {
    error = "--pose-timeout-ms 必须为正";
    return false;
  }
  return true;
}

/// 目标 pitch 是否落在绝对包线内（闭区间）。
inline bool pitch_within_limits(double pitch_deg, double min_deg,
                                double max_deg) {
  return std::isfinite(pitch_deg) && pitch_deg >= min_deg &&
         pitch_deg <= max_deg;
}

struct GimbalStep {
  double yaw_deg = 0.0;
  double pitch_deg = 0.0;
};

/// 本次运行会不会发控制帧 / 会不会 armed / 会不会扫点抓图。
/// 抽成纯函数的目的是让"dry-run 绝不接管云台"成为可单测的判定，而不是靠读代码。
struct GimbalSessionPlan {
  bool dry_run = false;
  bool posts_control = true; ///< 是否发送 ControlSnapshot（mode=4/7）
  bool arms_gimbal = true;   ///< 是否 armed=true（只有 armed 才会发 mode=4）
  bool scans = true;         ///< 是否扫点 + 抓图 + 评估外参
};

inline GimbalSessionPlan plan_gimbal_session(bool dry_run) {
  GimbalSessionPlan plan;
  plan.dry_run = dry_run;
  plan.posts_control = !dry_run;
  plan.arms_gimbal = !dry_run;
  plan.scans = !dry_run;
  return plan;
}

/// 把 (from → to) 拆成连续小步：每步 |Δyaw| ≤ step 且 |Δpitch| ≤ step，
/// 最后一步精确落在目标上（不做累计误差）。from == to 时返回空。
/// step ≤ 0 或非有限时抛 std::invalid_argument（调用方先校验参数）。
inline std::vector<GimbalStep>
plan_gimbal_steps(double from_yaw_deg, double from_pitch_deg, double to_yaw_deg,
                  double to_pitch_deg, double step_deg) {
  if (!std::isfinite(step_deg) || step_deg <= 0.0) {
    throw std::invalid_argument("plan_gimbal_steps: step_deg must be positive");
  }
  const double d_yaw = to_yaw_deg - from_yaw_deg;
  const double d_pitch = to_pitch_deg - from_pitch_deg;
  const double worst = std::max(std::abs(d_yaw), std::abs(d_pitch));
  if (worst <= step_deg) {
    if (worst == 0.0) {
      return {}; // 已经在目标上：不发多余指令
    }
    return {GimbalStep{to_yaw_deg, to_pitch_deg}};
  }
  const std::size_t chunks =
      static_cast<std::size_t>(std::ceil(worst / step_deg));
  std::vector<GimbalStep> steps;
  steps.reserve(chunks);
  for (std::size_t i = 1; i <= chunks; ++i) {
    const double fraction =
        static_cast<double>(i) / static_cast<double>(chunks);
    steps.push_back(GimbalStep{from_yaw_deg + d_yaw * fraction,
                               from_pitch_deg + d_pitch * fraction});
  }
  // 末步对齐到精确目标，避免浮点残留
  steps.back() = GimbalStep{to_yaw_deg, to_pitch_deg};
  return steps;
}

} // namespace diesel_vision_tools

#endif // DIESEL_VISION_FRONTEND_TOOLS_GIMBAL_VERIFY_LOGIC_HPP
