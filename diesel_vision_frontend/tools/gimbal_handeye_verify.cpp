// 手眼外参的"动云台"验证：给云台发世界系目标角，绕当前姿态小幅扫，
// 每个停稳点抓一帧、解出板在相机系的位姿，再用外参换到云台系/基座系。
// 同一个板在基座系应当重合——离散度就是外参的现场误差。
//
// 安全约束（硬编码默认值，可用命令行收窄）：
//   * 相对起始姿态 yaw ±span、pitch ±span；
//   * 扫点目标自动拆成 ≤ --step-deg 的连续小步，每步仍走最小 jerk 限速/限加速；
//   * 绝对 pitch 包线 [--pitch-min-deg, --pitch-max-deg] 越界直接拒绝执行；
//   * 结束时回起始姿态并撤销控制（mode=7）。100 ms
//   内没发新指令，下位机自己超时保护。
//   * --dry-run：不建立发送线程、不 armed、绝不发 mode=4，只读姿态后退出。
//
// 退出码：0 成功；1 运行期失败（姿态超时/有效点不足/FAIL）；2 参数错误；
//         3 内外参加载失败；4 目标超出绝对 pitch 包线。
#include "gimbal_verify_logic.hpp"
#include "mvs_camera.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "diesel/platform/link/robolink_host_link.hpp"
#include "diesel/platform/link/usb_cdc_port.hpp"

#include "diesel_vision_frontend/common/calibration_config.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"

namespace {

using diesel_vision_tools::GimbalStep;
using diesel_vision_tools::GimbalVerifyOptions;
using diesel_vision_tools::parse_gimbal_verify_args;
using diesel_vision_tools::pitch_within_limits;
using diesel_vision_tools::plan_gimbal_session;
using diesel_vision_tools::plan_gimbal_steps;
using diesel_vision_tools::validate_gimbal_verify_options;

// 退出码：集中定义，避免各分支写魔法数字。
constexpr int kExitOk = 0;
constexpr int kExitRuntime = 1;
constexpr int kExitUsage = 2;
constexpr int kExitCalibration = 3;
constexpr int kExitPitchLimit = 4;

void usage() {
  std::printf(
      "用法: gimbal_handeye_verify --calibration cam.yaml --camera2gimbal "
      "c2g.yaml\n"
      "        [--square-mm 30] [--yaw-span 50] [--pitch-span 20] "
      "[--step-deg %.0f]\n"
      "        [--max-vel 25] [--max-accel 120] [--link /dev/ttyACM0] "
      "[--vehicle standard3]\n"
      "        [--pitch-min-deg %.0f] [--pitch-max-deg %.0f] "
      "[--pose-timeout-ms 3000] [--dry-run]\n"
      "约束：相对起始姿态 yaw ±span、pitch ±span；扫点目标自动拆成每步 "
      "≤step-deg 的连续小步\n"
      "      （每步仍限速限加速），目标 pitch 越出绝对包线直接拒绝；"
      "结束时回原位并撤销。\n"
      "      --dry-run 不接管云台：不发 mode=4、不建立发送线程，"
      "读到姿态样本后退出 0。\n",
      diesel_vision_tools::kDefaultStepDeg,
      diesel_vision_tools::kDefaultPitchMinDeg,
      diesel_vision_tools::kDefaultPitchMaxDeg);
}

/// 命令行解析之外的路径补全：calibration.conf + 兵种档案。
/// 读配置属于 IO，和纯参数解析分开，便于单测只覆盖解析部分。
bool resolve_run_inputs(GimbalVerifyOptions &o, std::string &error) {
  auto config_value = [&](const char *key) -> std::string {
    const auto entry = diesel_vision_frontend::calibration_config_value(key);
    if (!entry.has_value()) {
      return {};
    }
    if (!std::filesystem::is_regular_file(entry->value)) {
      error = std::string("config/calibration.conf（") + entry->config_path +
              "）的 " + key + " 指向的文件读不到: " + entry->value +
              "（相对该 conf 目录解析）";
      return std::string{};
    }
    return entry->value;
  };
  if (o.calibration.empty())
    o.calibration = config_value("intrinsics");
  if (o.camera2gimbal.empty())
    o.camera2gimbal = config_value("camera2gimbal");
  if (!o.vehicle.empty()) {
    try {
      const auto profile =
          diesel_vision_frontend::load_vehicle_profile(o.vehicle);
      if (o.calibration.empty() &&
          profile.intrinsics_origin ==
              diesel_vision_frontend::IntrinsicsOrigin::File)
        o.calibration = profile.intrinsics_path;
      if (o.camera2gimbal.empty() &&
          profile.extrinsics_origin ==
              diesel_vision_frontend::ExtrinsicsOrigin::File)
        o.camera2gimbal = profile.extrinsics_path;
      // 内联值在加载时直接取，这里只需记住档案是否存在。
      o.has_inline_intrinsics = profile.has_intrinsics();
      o.has_inline_extrinsics = profile.has_extrinsics();
    } catch (const std::exception &failure) {
      error = std::string("兵种档案加载失败: ") + failure.what();
      return false;
    }
  }
  // dry-run 不碰标定：它只读姿态。
  if (!o.dry_run) {
    if ((o.calibration.empty() && !o.has_inline_intrinsics) ||
        (o.camera2gimbal.empty() && !o.has_inline_extrinsics)) {
      error = "--calibration / --camera2gimbal 必填，或用 --vehicle standard3 "
              "走档案内联值";
      return false;
    }
  }
  return true;
}

cv::Matx33d quat_to_mat(const std::array<float, 4> &q) {
  double w = q[0], x = q[1], y = q[2], z = q[3];
  const double n = std::sqrt(w * w + x * x + y * y + z * z);
  if (n < 1e-9)
    return cv::Matx33d::eye();
  w /= n;
  x /= n;
  y /= n;
  z /= n;
  return cv::Matx33d(
      1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
      2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
      2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y));
}

void quat_to_yaw_pitch(const std::array<float, 4> &q, double *yaw_deg,
                       double *pitch_deg) {
  double w = q[0], x = q[1], y = q[2], z = q[3];
  const double n = std::sqrt(w * w + x * x + y * y + z * z);
  if (n < 1e-9) {
    *yaw_deg = *pitch_deg = 0.0;
    return;
  }
  w /= n;
  x /= n;
  y /= n;
  z /= n;
  *yaw_deg = std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)) *
             180.0 / M_PI;
  *pitch_deg =
      std::asin(std::clamp(2.0 * (w * y - z * x), -1.0, 1.0)) * 180.0 / M_PI;
}

double now_ms() {
  return static_cast<double>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

/// 内参：档案内联优先（没有文件路径），否则读 --calibration /
/// calibration.conf。
void load_intrinsics_for_run(const GimbalVerifyOptions &options,
                             cv::Mat &camera_matrix, cv::Mat &distortion) {
  if (options.calibration.empty() && options.has_inline_intrinsics) {
    const auto profile =
        diesel_vision_frontend::load_vehicle_profile(options.vehicle);
    camera_matrix = profile.camera_matrix.clone();
    distortion = profile.distortion.clone();
    return;
  }
  cv::FileStorage file(options.calibration, cv::FileStorage::READ);
  if (!file.isOpened()) {
    throw std::runtime_error("内参文件读不到: " + options.calibration);
  }
  file["camera_matrix"] >> camera_matrix;
  file["distortion_coefficients"] >> distortion;
  if (camera_matrix.rows != 3 || camera_matrix.cols != 3 ||
      distortion.empty()) {
    throw std::runtime_error(
        "内参文件缺 3x3 camera_matrix / distortion_coefficients: " +
        options.calibration);
  }
}

/// 手眼外参：档案内联优先，否则读 --camera2gimbal / calibration.conf 指向的
/// YAML。
void load_extrinsics_for_run(const GimbalVerifyOptions &options,
                             cv::Matx33d &rotation, cv::Vec3d &translation) {
  if (options.camera2gimbal.empty() && options.has_inline_extrinsics) {
    const auto profile =
        diesel_vision_frontend::load_vehicle_profile(options.vehicle);
    rotation = profile.extrinsics_R;
    translation = profile.extrinsics_t;
    return;
  }
  cv::FileStorage file(options.camera2gimbal, cv::FileStorage::READ);
  if (!file.isOpened()) {
    throw std::runtime_error("手眼外参文件读不到: " + options.camera2gimbal);
  }
  cv::Mat rotation_mat;
  cv::Mat translation_mat;
  file["camera2gimbal_R"] >> rotation_mat;
  file["camera2gimbal_t"] >> translation_mat;
  if (rotation_mat.rows != 3 || rotation_mat.cols != 3 ||
      translation_mat.total() != 3) {
    throw std::runtime_error(
        "手眼外参缺 3x3 camera2gimbal_R / 3x1 camera2gimbal_t: " +
        options.camera2gimbal);
  }
  const cv::Mat translation_flat = translation_mat.reshape(1, 1);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      rotation(i, j) = rotation_mat.at<double>(i, j);
    }
    translation[i] = translation_flat.at<double>(0, i);
  }
}

int run_dry_run_impl(const GimbalVerifyOptions &options);

/// dry-run：只读姿态样本，不建立发送线程、不 armed、绝不 queue mode=4。
/// 不要求链路 Active（姿态帧到达即可），超时则报错退出 1。
int run_dry_run(const GimbalVerifyOptions &options) {
  try {
    return run_dry_run_impl(options);
  } catch (const std::exception &failure) {
    // 串口打不开之类的问题也要干净退出，不能让异常穿透成 abort。
    std::printf("dry-run 打开链路失败（%s）：%s\n", options.link.c_str(),
                failure.what());
    return kExitRuntime;
  }
}

int run_dry_run_impl(const GimbalVerifyOptions &options) {
  diesel::platform::link::UsbCdcPort port(options.link);
  diesel::platform::link::RoboLinkHostLink link(port);
  std::printf("dry-run：只读姿态，不发控制（不 armed、不发 mode=4）。\n");
  const double deadline =
      now_ms() + static_cast<double>(options.pose_timeout_ms);
  diesel::platform::link::HostLinkState state =
      diesel::platform::link::HostLinkState::Disconnected;
  int samples = 0;
  double yaw = 0.0, pitch = 0.0;
  while (now_ms() < deadline) {
    state = link.step(static_cast<std::uint64_t>(now_ms()));
    if (const auto &attitude = link.latest_attitude();
        attitude.has_value() && attitude->attitude.attitude_valid &&
        attitude->attitude.imu_state == 1) {
      quat_to_yaw_pitch(attitude->attitude.quaternion_wxyz, &yaw, &pitch);
      std::printf("  yaw=%.2f pitch=%.2f\n", yaw, pitch);
      if (++samples >= 3) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  std::printf("link state = %d (3=Active)，姿态样本 %d 个\n",
              static_cast<int>(state), samples);
  if (samples == 0) {
    std::printf("dry-run 超时：%d ms 内没等到有效姿态（检查串口/电控/线序）\n",
                options.pose_timeout_ms);
    return kExitRuntime;
  }
  std::printf("dry-run 结束：未接管云台，未发送任何控制帧。\n");
  return kExitOk;
}

/// 发送线程的 RAII 守卫：任何 return 路径（含外参加载失败 return 3、
/// 有效点不足 return 1）都会停线程并 join，不再走 std::thread 析构 abort。
struct SenderGuard {
  std::atomic<bool> stop{false};
  std::thread thread;
  SenderGuard() = default;
  SenderGuard(const SenderGuard &) = delete;
  SenderGuard &operator=(const SenderGuard &) = delete;
  ~SenderGuard() {
    stop.store(true);
    if (thread.joinable()) {
      thread.join();
    }
  }
};

} // namespace

int main(int argc, char **argv) {
  GimbalVerifyOptions o;
  std::string error;
  if (!parse_gimbal_verify_args(argc, argv, o, error)) {
    std::printf("%s\n", error.c_str());
    usage();
    return kExitUsage;
  }
  if (o.help) {
    usage();
    return kExitOk;
  }
  if (!validate_gimbal_verify_options(o, error)) {
    std::printf("%s\n", error.c_str());
    usage();
    return kExitUsage;
  }
  if (!resolve_run_inputs(o, error)) {
    std::printf("%s\n", error.c_str());
    usage();
    return kExitUsage;
  }

  // dry-run 在**任何**发送线程/接管动作之前返回：不碰相机、不碰 mode=4。
  // 判定来自纯函数 plan_gimbal_session()，单测钉住"dry-run 不 posts_control"。
  const diesel_vision_tools::GimbalSessionPlan session =
      plan_gimbal_session(o.dry_run);
  if (!session.posts_control) {
    return run_dry_run(o);
  }

  diesel::platform::link::UsbCdcPort port(o.link);
  diesel::platform::link::RoboLinkHostLink link(port);
  diesel_vision_tools::MvsCamera camera(o.camera_index);

  // ---- 等链路就绪 ----
  diesel::platform::link::HostLinkState state =
      diesel::platform::link::HostLinkState::Disconnected;
  for (int i = 0; i < 300; ++i) { // 最多 3 s
    state = link.step(static_cast<std::uint64_t>(now_ms()));
    if (state == diesel::platform::link::HostLinkState::Active)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  std::printf("link state = %d (3=Active)\n", static_cast<int>(state));
  if (state != diesel::platform::link::HostLinkState::Active) {
    std::printf(
        "链路没到 Active，退出（先确认电控在跑、串口没被别的程序占用）\n");
    return kExitRuntime;
  }

  // ---- 发送线程：100 Hz 持续发当前目标 ----
  // 注意：RoboLinkHostLink 只有一个收发通道，**只能由一个线程碰**。
  // 主线程要的姿态从下面这个快照里读，否则两个线程同时 step() 会把堆写坏。
  std::atomic<double> cmd_yaw{0.0}, cmd_pitch{0.0};
  std::atomic<bool> withdraw{true}; // 先按"撤销"发，等拿到起始姿态再 armed
  std::atomic<bool> armed{false};
  struct AttitudeSnap {
    bool valid = false;
    std::array<float, 4> q{};
    double gyro = 0.0;
    std::uint64_t seq = 0;
  };
  std::mutex att_mutex;
  AttitudeSnap att_snap;
  SenderGuard sender;
  sender.thread = std::thread([&] {
    while (!sender.stop.load()) {
      const auto ms = static_cast<std::uint64_t>(now_ms());
      link.step(ms);
      if (const auto &a = link.latest_attitude(); a.has_value() &&
                                                  a->attitude.attitude_valid &&
                                                  a->attitude.imu_state == 1) {
        std::lock_guard<std::mutex> lock(att_mutex);
        att_snap.q = a->attitude.quaternion_wxyz;
        att_snap.gyro =
            std::sqrt(a->attitude.gyro_rad_s[0] * a->attitude.gyro_rad_s[0] +
                      a->attitude.gyro_rad_s[1] * a->attitude.gyro_rad_s[1] +
                      a->attitude.gyro_rad_s[2] * a->attitude.gyro_rad_s[2]);
        att_snap.valid = true;
        ++att_snap.seq;
      }
      diesel::platform::link::ControlSnapshot snap;
      snap.source = 2;
      snap.validity_hint_ms = 100;
      if (withdraw.load() || !armed.load()) {
        snap.mode = 7;
        snap.flags = 0;
      } else {
        snap.mode = 4;
        snap.flags = 0x0002;
        snap.gimbal_yaw_rad = static_cast<float>(cmd_yaw.load() * M_PI / 180.0);
        snap.gimbal_pitch_rad =
            static_cast<float>(cmd_pitch.load() * M_PI / 180.0);
      }
      link.queue_control(snap, ms);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  });

  // ---- 起始姿态 ----
  double yaw0 = 0.0, pitch0 = 0.0;
  {
    bool got = false;
    for (int i = 0; i < 100 && !got; ++i) {
      {
        std::lock_guard<std::mutex> lock(att_mutex);
        if (att_snap.valid) {
          quat_to_yaw_pitch(att_snap.q, &yaw0, &pitch0);
          got = true;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!got) {
      std::printf("拿不到姿态，退出\n");
      return kExitRuntime;
    }
  }
  cmd_yaw.store(yaw0);
  cmd_pitch.store(pitch0);
  withdraw.store(false);
  armed.store(session.arms_gimbal);
  std::printf("起始姿态 yaw=%.2f° pitch=%.2f°（已接管，目标=当前）\n", yaw0,
              pitch0);
  std::printf(
      "允许范围 yaw ±%.0f°、pitch ±%.0f°，单步 ≤%.0f°（大目标自动拆步）\n",
      o.yaw_span, o.pitch_span, o.step_deg);
  std::printf("绝对 pitch 包线 [%.1f°, %.1f°]\n", o.pitch_min_deg,
              o.pitch_max_deg);
  if (!pitch_within_limits(pitch0, o.pitch_min_deg, o.pitch_max_deg)) {
    std::printf(
        "起始姿态 pitch=%.2f° 已在绝对包线外，拒绝继续（先人工确认机构）\n",
        pitch0);
    return kExitPitchLimit;
  }

  // ---- 加载内外参（档案内联值或外部 YAML）----
  cv::Mat K, D;
  cv::Matx33d R_c2g;
  cv::Vec3d t_c2g;
  try {
    load_intrinsics_for_run(o, K, D);
    load_extrinsics_for_run(o, R_c2g, t_c2g);
  } catch (const std::exception &failure) {
    std::printf("内外参加载失败: %s\n", failure.what());
    return kExitCalibration;
  }

  const cv::Size board(o.cols, o.rows);
  const double sq = o.square_mm / 1000.0;
  std::vector<cv::Point3f> obj;
  for (int y = 0; y < board.height; ++y)
    for (int x = 0; x < board.width; ++x)
      obj.emplace_back(static_cast<float>(x * sq), static_cast<float>(y * sq),
                       0.0F);

  // 五次最小 jerk 剖面：s(u)=10u^3-15u^4+6u^5，起止的速度/加速度都为 0。
  // 直接给阶跃目标时云台是"一顿一顿"的（速度突变），这里把它换成连续可导的轨迹。
  // 时长按峰值速度/加速度反推：min-jerk 的峰值速度 = 1.875*Δ/T，峰值加速度
  // = 5.77*Δ/T²。
  auto smooth_move = [&](double ty, double tp) {
    const double y0 = cmd_yaw.load(), p0 = cmd_pitch.load();
    double duration = 0.0;
    for (const double delta : {std::abs(ty - y0), std::abs(tp - p0)}) {
      if (delta < 1e-6)
        continue;
      duration = std::max(duration, 1.875 * delta / o.max_vel);
      duration = std::max(duration, std::sqrt(5.77 * delta / o.max_accel));
    }
    if (duration < 0.05) {
      cmd_yaw.store(ty);
      cmd_pitch.store(tp);
      return;
    }
    const int ticks = static_cast<int>(duration * 100.0); // 100 Hz 下发
    for (int i = 1; i <= ticks; ++i) {
      const double u = static_cast<double>(i) / ticks;
      const double s =
          10 * u * u * u - 15 * u * u * u * u + 6 * u * u * u * u * u;
      cmd_yaw.store(y0 + (ty - y0) * s);
      cmd_pitch.store(p0 + (tp - p0) * s);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    cmd_yaw.store(ty);
    cmd_pitch.store(tp);
  };

  /// 大目标拆成 ≤ step_deg 的连续小步，每步仍走 smooth_move（限速+限加速）。
  /// 返回 false 表示某一步越出绝对 pitch 包线（已打印原因）。
  auto move_in_steps = [&](double ty, double tp) {
    std::vector<GimbalStep> steps;
    try {
      steps = plan_gimbal_steps(cmd_yaw.load(), cmd_pitch.load(), ty, tp,
                                o.step_deg);
    } catch (const std::exception &failure) {
      std::printf("分步规划失败: %s\n", failure.what());
      return false;
    }
    for (const GimbalStep &step : steps) {
      if (!pitch_within_limits(step.pitch_deg, o.pitch_min_deg,
                               o.pitch_max_deg)) {
        std::printf(
            "分步目标 pitch=%.2f° 超出绝对包线 [%.1f, %.1f]°，拒绝执行\n",
            step.pitch_deg, o.pitch_min_deg, o.pitch_max_deg);
        return false;
      }
      smooth_move(step.yaw_deg, step.pitch_deg);
    }
    return true;
  };

  auto settle_and_capture = [&](double ty, double tp, cv::Vec3d *center_base,
                                double *achieved_yaw, double *achieved_pitch) {
    if (!move_in_steps(ty, tp)) {
      return false; // 限位拒绝：由调用方转成退出码 4
    }
    // 等姿态稳定：连续 0.4 s 变化 < 0.3°
    double last_y = 1e9, last_p = 1e9;
    double stable_since = now_ms();
    double y = 0, p = 0, gyro = 0;
    for (int i = 0; i < 300; ++i) {
      bool valid = false;
      {
        std::lock_guard<std::mutex> lock(att_mutex);
        if (att_snap.valid) {
          quat_to_yaw_pitch(att_snap.q, &y, &p);
          gyro = att_snap.gyro;
          valid = true;
        }
      }
      if (valid) {
        if (std::abs(y - last_y) > 0.3 || std::abs(p - last_p) > 0.3)
          stable_since = now_ms();
        last_y = y;
        last_p = p;
      }
      if (now_ms() - stable_since > 400.0 && gyro < 0.05)
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    *achieved_yaw = y;
    *achieved_pitch = p;

    // 抓一帧解板位姿，换到基座系
    cv::Mat image;
    unsigned int n = 0;
    for (int k = 0; k < 10; ++k) {
      if (!camera.read(image, n, 100))
        continue;
      cv::Mat gray;
      cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
      std::vector<cv::Point2f> corners;
      cv::Vec3d rvec, tvec;
      if (cv::findChessboardCornersSB(gray, board, corners,
                                      cv::CALIB_CB_EXHAUSTIVE |
                                          cv::CALIB_CB_ACCURACY) &&
          cv::solvePnP(obj, corners, K, D, rvec, tvec, false,
                       cv::SOLVEPNP_IPPE)) {
        cv::Matx33d Rc;
        cv::Rodrigues(rvec, Rc);
        // 相机系 -> 云台系
        const cv::Vec3d p_gimbal = R_c2g * tvec + t_c2g;
        // 云台系 -> 基座系（用当前实测姿态）
        cv::Matx33d R_g2b = cv::Matx33d::eye();
        {
          std::lock_guard<std::mutex> lock(att_mutex);
          if (att_snap.valid)
            R_g2b = quat_to_mat(att_snap.q);
        }
        *center_base = R_g2b * p_gimbal;
        return true;
      }
    }
    return false;
  };

  // ---- 扫点 ----
  const double ys = o.yaw_span;
  const double ps = o.pitch_span;
  std::vector<std::pair<double, double>> targets{
      {0, 0},         {+0.5 * ys, 0},         {+1.0 * ys, 0},
      {0, +1.0 * ps}, {0, -1.0 * ps},         {-0.5 * ys, +0.5 * ps},
      {-1.0 * ys, 0}, {+0.5 * ys, -0.5 * ps}, {0, 0}};

  std::vector<cv::Vec3d> centers;
  std::printf("\n%-6s %8s %8s %8s | %s\n", "#", "cmdY", "cmdP", "actErr",
              "板中心在基座系 (m)");
  int k = 0;
  for (const auto &[dy, dp] : targets) {
    const double ty = yaw0 + std::clamp(dy, -ys, ys);
    const double tp = pitch0 + std::clamp(dp, -ps, ps);
    if (!pitch_within_limits(tp, o.pitch_min_deg, o.pitch_max_deg)) {
      std::printf("扫点目标 pitch=%.2f° 超出绝对包线 [%.1f, %.1f]°，拒绝执行\n",
                  tp, o.pitch_min_deg, o.pitch_max_deg);
      return kExitPitchLimit;
    }
    cv::Vec3d c{0, 0, 0};
    double ay = 0, ap = 0;
    const bool ok = settle_and_capture(ty, tp, &c, &ay, &ap);
    const double err = std::hypot(ay - ty, ap - tp);
    std::printf("%-6d %8.2f %8.2f %8.2f | %s\n", k++, ty, tp, err,
                ok ? cv::format("%.4f %.4f %.4f", c[0], c[1], c[2]).c_str()
                   : "没抓到棋盘");
    if (ok)
      centers.push_back(c);
  }

  // ---- 回原位并撤销 ----
  cmd_yaw.store(yaw0);
  cmd_pitch.store(pitch0);
  std::this_thread::sleep_for(std::chrono::milliseconds(800));
  withdraw.store(true);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  sender.stop.store(true);
  if (sender.thread.joinable()) {
    sender.thread.join();
  }
  std::printf("\n已回起始姿态并撤销控制（mode=7）\n");

  if (centers.size() < 3) {
    std::printf("有效点不足 3 个，无法评估\n");
    return kExitRuntime;
  }
  cv::Vec3d mean{0, 0, 0};
  for (const auto &c : centers)
    mean += c;
  mean *= 1.0 / static_cast<double>(centers.size());
  double worst = 0.0, rms = 0.0;
  for (const auto &c : centers) {
    const double d = cv::norm(c - mean);
    worst = std::max(worst, d);
    rms += d * d;
  }
  rms = std::sqrt(rms / static_cast<double>(centers.size()));
  std::printf("板中心在基座系：均值 (%.4f, %.4f, %.4f) m\n", mean[0], mean[1],
              mean[2]);
  std::printf("离散：RMS %.2f mm，最大 %.2f mm（%zu 个点）\n", rms * 1000,
              worst * 1000, centers.size());
  const bool pass = worst * 1000 < 20.0;
  std::printf("%s\n", pass
                          ? "PASS：外参现场可用（<20 mm）"
                          : "FAIL：外参或姿态有问题，先查符号/时延/板是否被动");
  // MVS SDK 在静态析构阶段退出时偶发段错误（本工具已验证完结果，属收尾问题）。
  // 这里显式刷缓冲后直接退出，避开 SDK 的析构竞态。退出码跟随 PASS/FAIL。
  std::fflush(stdout);
  std::_Exit(pass ? kExitOk : kExitRuntime);
}
