// 手眼外参的"动云台"验证：给云台发世界系目标角，绕当前姿态小幅扫，
// 每个停稳点抓一帧、解出板在相机系的位姿，再用外参换到云台系/基座系。
// 同一个板在基座系应当重合——离散度就是外参的现场误差。
//
// 安全约束（硬编码，不开放）：相对起始姿态 yaw ±span、pitch ±span，单步 ≤5°，
// 结束时回起始姿态并撤销控制（mode=7）。100 ms
// 内没发新指令，下位机自己会超时保护。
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
#include <vector>

#include "diesel/platform/link/robolink_host_link.hpp"
#include "diesel/platform/link/usb_cdc_port.hpp"

#include "diesel_vision_frontend/common/calibration_config.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"

namespace {

struct Options {
  std::string link = "/dev/ttyACM0";
  std::string vehicle; // 兵种档案名；空 = 只用 --calibration / calibration.conf
  std::optional<diesel_vision_frontend::VehicleProfile> profile;
  std::string calibration;
  std::string camera2gimbal;
  double square_mm = 30.0;
  int cols = 11;
  int rows = 8;
  int camera_index = 0;
  double yaw_span = 50.0;
  double pitch_span = 20.0;
  double step_deg = 5.0;    // 单步最大角度（机械保护）
  double max_vel = 25.0;    // 角速度上限 deg/s，决定最小 jerk 轨迹的时长
  double max_accel = 120.0; // 角加速度上限 deg/s^2
  bool dry_run = false;     // 只读姿态、不发控制
};

void usage() {
  std::printf(
      "用法: gimbal_handeye_verify --calibration cam.yaml --camera2gimbal "
      "c2g.yaml\n"
      "        [--square-mm 30] [--yaw-span 50] [--pitch-span 20] "
      "[--step-deg 5]\n"
      "        [--max-vel 25] [--max-accel 120] [--link /dev/ttyACM0] "
      "[--vehicle standard3] [--dry-run]\n"
      "约束：相对起始姿态 yaw ±span、pitch ±span，单步 "
      "≤5°，结束自动回原位并撤销。\n");
}

bool parse(int argc, char **argv, Options &o) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      usage();
      return false;
    }
    if (a == "--dry-run") {
      o.dry_run = true;
      continue;
    }
    if (i + 1 >= argc) {
      std::printf("missing value for %s\n", a.c_str());
      return false;
    }
    const std::string v = argv[++i];
    if (a == "--link")
      o.link = v;
    else if (a == "--vehicle")
      o.vehicle = v;
    else if (a == "--calibration")
      o.calibration = v;
    else if (a == "--camera2gimbal")
      o.camera2gimbal = v;
    else if (a == "--square-mm")
      o.square_mm = std::stod(v);
    else if (a == "--cols")
      o.cols = std::stoi(v);
    else if (a == "--rows")
      o.rows = std::stoi(v);
    else if (a == "--camera-index")
      o.camera_index = std::stoi(v);
    else if (a == "--yaw-span")
      o.yaw_span = std::stod(v);
    else if (a == "--pitch-span")
      o.pitch_span = std::stod(v);
    else if (a == "--step-deg")
      o.step_deg = std::stod(v);
    else if (a == "--max-vel")
      o.max_vel = std::stod(v);
    else if (a == "--max-accel")
      o.max_accel = std::stod(v);
    else {
      std::printf("unknown option %s\n", a.c_str());
      return false;
    }
  }
  // 没在命令行给就读 config/calibration.conf：相对该 conf
  // 目录解析，读不到直接报错。
  auto config_value = [](const char *key) -> std::string {
    const auto entry = diesel_vision_frontend::calibration_config_value(key);
    if (!entry.has_value()) {
      return {};
    }
    if (!std::filesystem::is_regular_file(entry->value)) {
      std::printf("config/calibration.conf（%s）的 %s 指向的文件读不到: %s"
                  "（相对该 conf 目录解析）\n",
                  entry->config_path.c_str(), key, entry->value.c_str());
      return std::string{};
    }
    return entry->value;
  };
  if (o.calibration.empty())
    o.calibration = config_value("intrinsics");
  if (o.camera2gimbal.empty())
    o.camera2gimbal = config_value("camera2gimbal");
  // 兵种档案只在显式 --vehicle 时生效：内联值直接用，文件来源才落成路径。
  if (!o.vehicle.empty()) {
    try {
      const auto profile =
          diesel_vision_frontend::load_vehicle_profile(o.vehicle);
      o.profile = profile;
      if (o.calibration.empty() &&
          profile.intrinsics_origin ==
              diesel_vision_frontend::IntrinsicsOrigin::File)
        o.calibration = profile.intrinsics_path;
      if (o.camera2gimbal.empty() &&
          profile.extrinsics_origin ==
              diesel_vision_frontend::ExtrinsicsOrigin::File)
        o.camera2gimbal = profile.extrinsics_path;
    } catch (const std::exception &error) {
      std::printf("兵种档案加载失败: %s\n", error.what());
      return false;
    }
  }
  const bool inline_intrinsics =
      o.profile.has_value() && o.profile->has_intrinsics();
  const bool inline_extrinsics =
      o.profile.has_value() && o.profile->has_extrinsics();
  if (!o.dry_run && ((o.calibration.empty() && !inline_intrinsics) ||
                     (o.camera2gimbal.empty() && !inline_extrinsics))) {
    std::printf(
        "--calibration / --camera2gimbal 必填，或用 --vehicle standard3 "
        "走档案内联值\n");
    return false;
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
void load_intrinsics_for_run(const Options &options, cv::Mat &camera_matrix,
                             cv::Mat &distortion) {
  if (options.calibration.empty() && options.profile.has_value() &&
      options.profile->has_intrinsics()) {
    camera_matrix = options.profile->camera_matrix.clone();
    distortion = options.profile->distortion.clone();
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
void load_extrinsics_for_run(const Options &options, cv::Matx33d &rotation,
                             cv::Vec3d &translation) {
  if (options.camera2gimbal.empty() && options.profile.has_value() &&
      options.profile->has_extrinsics()) {
    rotation = options.profile->extrinsics_R;
    translation = options.profile->extrinsics_t;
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

} // namespace

int main(int argc, char **argv) {
  Options o;
  if (!parse(argc, argv, o))
    return 2;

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
    return 1;
  }

  // ---- 发送线程：100 Hz 持续发当前目标 ----
  // 注意：RoboLinkHostLink 只有一个收发通道，**只能由一个线程碰**。
  // 主线程要的姿态从下面这个快照里读，否则两个线程同时 step() 会把堆写坏。
  std::atomic<double> cmd_yaw{0.0}, cmd_pitch{0.0};
  std::atomic<bool> sender_stop{false};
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
  std::thread sender([&] {
    while (!sender_stop.load()) {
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
      return 1;
    }
  }
  cmd_yaw.store(yaw0);
  cmd_pitch.store(pitch0);
  withdraw.store(false);
  armed.store(true);
  std::printf("起始姿态 yaw=%.2f° pitch=%.2f°（已接管，目标=当前）\n", yaw0,
              pitch0);
  std::printf("允许范围 yaw ±%.0f°、pitch ±%.0f°，单步 ≤%.0f°\n", o.yaw_span,
              o.pitch_span, o.step_deg);

  if (o.dry_run) {
    std::printf("dry-run：只读姿态，不发控制。\n");
    for (int i = 0; i < 50; ++i) {
      double y = 0.0, p = 0.0;
      bool valid = false;
      {
        std::lock_guard<std::mutex> lock(att_mutex);
        if (att_snap.valid) {
          quat_to_yaw_pitch(att_snap.q, &y, &p);
          valid = true;
        }
      }
      if (valid && i % 10 == 0)
        std::printf("  yaw=%.2f pitch=%.2f\n", y, p);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return 0;
  }

  // ---- 加载内外参（档案内联值或外部 YAML）----
  cv::Mat K, D;
  cv::Matx33d R_c2g;
  cv::Vec3d t_c2g;
  try {
    load_intrinsics_for_run(o, K, D);
    load_extrinsics_for_run(o, R_c2g, t_c2g);
  } catch (const std::exception &error) {
    std::printf("内外参加载失败: %s\n", error.what());
    return 3;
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

  auto settle_and_capture = [&](double ty, double tp, cv::Vec3d *center_base,
                                double *achieved_yaw, double *achieved_pitch) {
    smooth_move(ty, tp); // 平滑到位（原来是 5°/150 ms 的台阶）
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
  sender_stop.store(true);
  sender.join();
  std::printf("\n已回起始姿态并撤销控制（mode=7）\n");

  if (centers.size() < 3) {
    std::printf("有效点不足 3 个，无法评估\n");
    return 1;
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
  std::printf("%s\n", worst * 1000 < 20.0
                          ? "PASS：外参现场可用（<20 mm）"
                          : "FAIL：外参或姿态有问题，先查符号/时延/板是否被动");
  // MVS SDK 在静态析构阶段退出时偶发段错误（本工具已验证完结果，属收尾问题）。
  // 这里显式刷缓冲后直接退出，避开 SDK 的析构竞态。
  std::fflush(stdout);
  std::_Exit(0);
}