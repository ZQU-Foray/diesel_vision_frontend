// 手眼标定（eye-in-hand）：棋盘钉死不动，云台转姿态。
//
// 关键点：记录的 yaw/pitch 是【云台实时反馈的真实姿态】（RoboLink 的
// GimbalAttitude 四元数），
// 不是我们让云台转到的目标角。照片与姿态严格配对：按空格的那一刻取同一帧的图像和同一时刻的四元数。
//
// 没有连接电控时可用 --commanded 走"按提示摆姿态 + 手填角度"的降级模式。
#include "mvs_camera.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef HAVE_ROBOLINK
#include "diesel/platform/link/robolink_host_link.hpp"
#include "diesel/platform/link/usb_cdc_port.hpp"
#endif

namespace {

constexpr const char *kWindowTitle = "HAND-EYE: 稳定后按 SPACE（q 结束）";

struct Options {
  std::string calibration;
  std::string out = "camera2gimbal.yaml";
  std::string csv;
  std::string link = "/dev/ttyACM0"; // 云台姿态反馈来源
  bool commanded = false;            // true = 不开链路，按提示摆姿态 + 手填角度
  double square_mm = 30.0;
  int cols = 11;
  int rows = 8;
  int camera_index = 0;
  int want = 12;            // 希望采到的组数
  double min_gap_deg = 1.5; // 只挡"几乎重复"的姿态；跨度靠屏幕提示引导
  std::string replay;       // 给了 csv 就不开相机，直接重解
  // 两轴几何：旧实现假设"yaw 轴、pitch 轴与光心近似相交"，平移全塞进 t。
  // 现在把机械偏移显式建进来：T_g2b = Rz(yaw)*T(a)*Ry(pitch)*T(c)
  cv::Vec3d yaw_to_pitch_mm{0, 0, 0}; // yaw 轴 -> pitch 轴（yaw 旋转后的系）
  cv::Vec3d pitch_to_cam_mm{0, 0,
                            0}; // pitch 轴 -> 相机光心（pitch 旋转后的系）
  bool rotation_only = false;   // true = 沿用旧模型（两个偏移按 0）
  std::string camera_name;      // 例如 "Hikrobot MV-CS016-10UC"
  std::string lens_name;        // 例如 "6mm C-mount"
  double yaw_sign = 1.0;
  double pitch_sign = 1.0;
  bool selftest = false;
};

void usage() {
  std::cout
      << "Usage: diesel_vision_frontend_handeye --calibration cam.yaml "
         "--square-mm 30 [--out camera2gimbal.yaml]\n"
         "       [--link /dev/ttyACM0] [--csv poses.csv] [--want 12] "
         "[--min-gap-deg 1.5]\n"
         "       [--cols 11 --rows 8] [--camera-index N]\n"
         "       [--replay poses.csv] [--selftest]\n"
         "       [--camera-name 'Hikrobot MV-CS016-10UC'] [--lens-name '6mm']\n"
         "       [--yaw-to-pitch x,y,z --pitch-to-cam x,y,z]  (mm, 两轴几何)\n"
         "       [--rotation-only]  沿用旧模型（两个偏移按 0，只有旋转）\n"
         "\n"
         "实时：从云台读真实姿态并显示；板稳了就按空格（图像与姿态同一帧）。\n"
         "      u=撤销  q=结束并求解。屏幕上的 span "
         "是已采姿态的最大两两夹角，\n"
         "      >=30° 且 10 组以上基本就够；--min-gap-deg "
         "只挡几乎重复的姿态。\n"
         "离线：--replay 读 CSV 重解，不开相机（CSV 里存了棋盘位姿）。\n"
         "自检：--selftest 用合成数据验证求解与符号约定。\n";
}

Options parse_args(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      usage();
      std::exit(0);
    }
    if (a == "--selftest") {
      o.selftest = true;
      continue;
    }
    if (a == "--rotation-only") {
      o.rotation_only = true;
      continue;
    }
    if (i + 1 >= argc)
      throw std::runtime_error("missing value for " + a);
    const std::string v = argv[++i];
    if (a == "--calibration")
      o.calibration = v;
    else if (a == "--out")
      o.out = v;
    else if (a == "--csv")
      o.csv = v;
    else if (a == "--link")
      o.link = v;
    else if (a == "--square-mm")
      o.square_mm = std::stod(v);
    else if (a == "--cols")
      o.cols = std::stoi(v);
    else if (a == "--rows")
      o.rows = std::stoi(v);
    else if (a == "--camera-index")
      o.camera_index = std::stoi(v);
    else if (a == "--want")
      o.want = std::stoi(v);
    else if (a == "--min-gap-deg")
      o.min_gap_deg = std::stod(v);
    else if (a == "--replay")
      o.replay = v;
    else if (a == "--camera-name")
      o.camera_name = v;
    else if (a == "--lens-name")
      o.lens_name = v;
    else if (a == "--yaw-to-pitch" || a == "--pitch-to-cam") {
      cv::Vec3d v3(0, 0, 0);
      std::stringstream ss(v);
      std::string cell;
      int k = 0;
      while (std::getline(ss, cell, ',') && k < 3)
        v3[k++] = std::stod(cell);
      if (a == "--yaw-to-pitch")
        o.yaw_to_pitch_mm = v3;
      else
        o.pitch_to_cam_mm = v3;
    } else if (a == "--yaw-sign")
      o.yaw_sign = std::stod(v);
    else if (a == "--pitch-sign")
      o.pitch_sign = std::stod(v);
    else
      throw std::runtime_error("unknown option: " + a);
  }
  if (!o.selftest && o.replay.empty() && o.calibration.empty())
    throw std::runtime_error("--calibration 必填（内参 yaml）");
  return o;
}

// ---------------- 旋转工具 ----------------

cv::Matx33d rot_z(double rad) {
  const double c = std::cos(rad), s = std::sin(rad);
  return cv::Matx33d(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0);
}
cv::Matx33d rot_y(double rad) {
  const double c = std::cos(rad), s = std::sin(rad);
  return cv::Matx33d(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c);
}

/// 四元数 (w,x,y,z) -> 旋转矩阵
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

double rot_angle_deg(const cv::Matx33d &a, const cv::Matx33d &b) {
  const cv::Matx33d d = a.t() * b;
  double c = (d(0, 0) + d(1, 1) + d(2, 2) - 1.0) * 0.5;
  c = std::clamp(c, -1.0, 1.0);
  return std::acos(c) * 180.0 / M_PI;
}

/// 四元数 -> (yaw, pitch)，ZYX 欧拉分解。
/// 这里【必须】沿用 vision_learn/相机学习/hikrobot_handeye_capture.py:239
/// 的公式：
///   yaw   = atan2(2(wz+xy), 1-2(y^2+z^2))
///   pitch = asin(2(wy-zx))
/// 之前我错误地用"光轴方向 atan2/asin"来算：姿态接近单位阵时光轴≈+z，
/// 于是 pitch 恒定在 90°、yaw 由数值噪声决定——表现就是"轻轻动一下 yaw 和 pitch
/// 都乱跳"。
void quat_to_yaw_pitch(const std::array<float, 4> &q, double *yaw_deg,
                       double *pitch_deg) {
  const double w = q[0], x = q[1], y = q[2], z = q[3];
  const double n = std::sqrt(w * w + x * x + y * y + z * z);
  if (n < 1e-9) {
    *yaw_deg = 0.0;
    *pitch_deg = 0.0;
    return;
  }
  const double W = w / n, X = x / n, Y = y / n, Z = z / n;
  const double yaw =
      std::atan2(2.0 * (W * Z + X * Y), 1.0 - 2.0 * (Y * Y + Z * Z));
  const double pitch = std::asin(std::clamp(2.0 * (W * Y - Z * X), -1.0, 1.0));
  *yaw_deg = yaw * 180.0 / M_PI;
  *pitch_deg = pitch * 180.0 / M_PI;
}

// ---------------- 采集记录 ----------------

struct Sample {
  cv::Matx33d R_g2b; // 云台系 -> 基座系（真实姿态）
  cv::Matx33d R_t2c; // 板 -> 相机
  cv::Vec3d t_t2c;
  double yaw_deg = 0.0;
  double pitch_deg = 0.0;
};

/// 角点质量自检：行内相邻角点间距应当接近（平面板 + 轻微透视）。
/// 检测器偶尔会把角点顺序排错或精修跑飞，这时间距的变异系数会明显变大。
bool corners_plausible(const std::vector<cv::Point2f> &corners, int cols) {
  if (static_cast<int>(corners.size()) < cols * 2)
    return false;
  std::vector<double> d;
  for (std::size_t i = 0; i + 1 < corners.size(); ++i)
    if (static_cast<int>(i) % cols != cols - 1)
      d.push_back(cv::norm(corners[i + 1] - corners[i]));
  if (d.empty())
    return false;
  double mean = 0.0;
  for (double v : d)
    mean += v;
  mean /= static_cast<double>(d.size());
  if (mean <= 1.0)
    return false;
  double var = 0.0;
  for (double v : d)
    var += (v - mean) * (v - mean);
  var /= static_cast<double>(d.size());
  return std::sqrt(var) / mean < 0.25;
}

/// 缩放到 scale 检测，再乘回去并在原分辨率上精修。
bool detect_at_scale(const cv::Mat &gray, const cv::Size &board, double scale,
                     std::vector<cv::Point2f> &corners) {
  cv::Mat small;
  cv::resize(gray, small, cv::Size(), scale, scale, cv::INTER_AREA);
  std::vector<cv::Point2f> found;
  if (!cv::findChessboardCornersSB(
          small, board, found, cv::CALIB_CB_EXHAUSTIVE | cv::CALIB_CB_ACCURACY))
    return false;
  corners.resize(found.size());
  for (std::size_t i = 0; i < found.size(); ++i)
    corners[i] = found[i] * static_cast<float>(1.0 / scale);
  cv::cornerSubPix(
      gray, corners, cv::Size(7, 7), cv::Size(-1, -1),
      cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30,
                       0.01));
  return corners_plausible(corners, board.width);
}

/// 实时预览用的角点检测。
///
/// findChessboardCornersSB 是扇区式检测器，**方格在 15~40 px 时最灵**。
/// 我们这块 12x9/30mm 的板在 1440x1080 下格宽约 80~100
/// px，正好落在它不擅长的区间： 实测全分辨率只检出 40%；缩到 1/4（格宽 20~25
/// px）反而 100% 检出，而且更快。
///   全分辨率        40%   54 ms
///   1/2             82%   22 ms
///   1/4 + EXHAUSTIVE 100%  21 ms
/// 所以主路径用 1/4，失败再试 1/2 与全分辨率。
bool find_corners_fast(const cv::Mat &gray, const cv::Size &board,
                       std::vector<cv::Point2f> &corners) {
  if (gray.cols >= 1000) {
    if (detect_at_scale(gray, board, 0.25, corners))
      return true;
    if (detect_at_scale(gray, board, 0.5, corners))
      return true;
  }
  if (cv::findChessboardCornersSB(gray, board, corners,
                                  cv::CALIB_CB_EXHAUSTIVE |
                                      cv::CALIB_CB_ACCURACY)) {
    cv::cornerSubPix(
        gray, corners, cv::Size(7, 7), cv::Size(-1, -1),
        cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30,
                         0.01));
    return corners_plausible(corners, board.width);
  }
  return false;
}

bool find_corners_capture(const cv::Mat &gray, const cv::Size &board,
                          std::vector<cv::Point2f> &corners) {
  if (cv::findChessboardCornersSB(gray, board, corners))
    return true;
  if (cv::findChessboardCornersSB(gray, board, corners,
                                  cv::CALIB_CB_EXHAUSTIVE |
                                      cv::CALIB_CB_ACCURACY))
    return true;
  cv::Mat half;
  cv::resize(gray, half, cv::Size(gray.cols / 2, gray.rows / 2), 0, 0,
             cv::INTER_AREA);
  std::vector<cv::Point2f> small;
  if (cv::findChessboardCornersSB(half, board, small,
                                  cv::CALIB_CB_EXHAUSTIVE |
                                      cv::CALIB_CB_ACCURACY)) {
    corners.resize(small.size());
    for (std::size_t i = 0; i < small.size(); ++i)
      corners[i] = small[i] * 2.0F;
    cv::cornerSubPix(
        gray, corners, cv::Size(7, 7), cv::Size(-1, -1),
        cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 30,
                         0.01));
    return true;
  }
  return false;
}

struct SolveResult {
  std::string method;
  cv::Matx33d R_c2g;
  cv::Vec3d t_c2g;
  double spread_mm = 0.0;
};

cv::Mat mat3(const cv::Matx33d &m) {
  cv::Mat out(3, 3, CV_64F);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      out.at<double>(i, j) = m(i, j);
  return out;
}
cv::Mat vec3(const cv::Vec3d &v) {
  cv::Mat out(3, 1, CV_64F);
  for (int i = 0; i < 3; ++i)
    out.at<double>(i, 0) = v[i];
  return out;
}

/// 云台系 -> 基座系的平移：T_g2b = Rz(yaw)*T(a)*Ry(pitch)*T(c)
/// a = yaw 轴到 pitch 轴的偏移，c = pitch
/// 轴到相机光心的偏移（都按各自的旋转后坐标系表达）。 两个都填 0
/// 时退化为旧模型（只有旋转）。
cv::Vec3d gimbal_translation(double yaw_deg, double pitch_deg, double yaw_sign,
                             double pitch_sign, const cv::Vec3d &a_m,
                             const cv::Vec3d &c_m) {
  const cv::Matx33d rz = rot_z(yaw_sign * yaw_deg * M_PI / 180.0);
  const cv::Matx33d ry = rot_y(pitch_sign * pitch_deg * M_PI / 180.0);
  return rz * a_m + rz * ry * c_m;
}

/// 板在基座系的中心在各姿态下应重合；离散度就是手眼误差的直接体现
double board_center_spread(const std::vector<Sample> &samples,
                           const cv::Matx33d &R_c2g, const cv::Vec3d &t_c2g,
                           const cv::Vec3d &a_m, const cv::Vec3d &c_m,
                           double yaw_sign, double pitch_sign) {
  if (samples.size() < 2)
    return 0.0;
  std::vector<cv::Vec3d> centers;
  for (const auto &s : samples) {
    const cv::Vec3d t_g2b = gimbal_translation(s.yaw_deg, s.pitch_deg, yaw_sign,
                                               pitch_sign, a_m, c_m);
    centers.push_back(s.R_g2b * (R_c2g * s.t_t2c + t_c2g) + t_g2b);
  }
  cv::Vec3d mean{0, 0, 0};
  for (const auto &c : centers)
    mean += c;
  mean *= 1.0 / static_cast<double>(centers.size());
  double worst = 0.0;
  for (const auto &c : centers)
    worst = std::max(worst, cv::norm(c - mean));
  return worst * 1000.0;
}

std::vector<SolveResult> solve_all(const std::vector<Sample> &samples,
                                   const cv::Vec3d &a_m = cv::Vec3d(0, 0, 0),
                                   const cv::Vec3d &c_m = cv::Vec3d(0, 0, 0),
                                   double yaw_sign = 1.0,
                                   double pitch_sign = 1.0) {
  std::vector<cv::Mat> R_g2b, t_g2b, R_t2c, t_t2c;
  for (const auto &s : samples) {
    R_g2b.push_back(mat3(s.R_g2b));
    // 旧模型（a=c=0）等价于这里给 0 平移；新模型把轴间偏移显式带上
    t_g2b.push_back(vec3(gimbal_translation(s.yaw_deg, s.pitch_deg, yaw_sign,
                                            pitch_sign, a_m, c_m)));
    R_t2c.push_back(mat3(s.R_t2c));
    t_t2c.push_back(vec3(s.t_t2c));
  }
  const std::array<std::pair<const char *, cv::HandEyeCalibrationMethod>, 5>
      methods{{{"TSAI", cv::CALIB_HAND_EYE_TSAI},
               {"PARK", cv::CALIB_HAND_EYE_PARK},
               {"HORAUD", cv::CALIB_HAND_EYE_HORAUD},
               {"ANDREFF", cv::CALIB_HAND_EYE_ANDREFF},
               {"DANIILIDIS", cv::CALIB_HAND_EYE_DANIILIDIS}}};
  std::vector<SolveResult> results;
  for (const auto &[name, method] : methods) {
    SolveResult r;
    r.method = name;
    try {
      cv::Mat R_out, t_out;
      cv::calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, R_out, t_out, method);
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
          r.R_c2g(i, j) = R_out.at<double>(i, j);
        r.t_c2g[i] = t_out.at<double>(i, 0);
      }
    } catch (const cv::Exception &) {
      continue;
    }
    r.spread_mm = board_center_spread(samples, r.R_c2g, r.t_c2g, a_m, c_m,
                                      yaw_sign, pitch_sign);
    results.push_back(r);
  }
  std::sort(results.begin(), results.end(),
            [](const SolveResult &a, const SolveResult &b) {
              return a.spread_mm < b.spread_mm;
            });
  return results;
}

void write_result(const std::string &path, const SolveResult &r,
                  const Options &o) {
  cv::FileStorage fs(path, cv::FileStorage::WRITE);
  if (!fs.isOpened())
    throw std::runtime_error("cannot write " + path);
  fs << "camera2gimbal_R" << mat3(r.R_c2g);
  fs << "camera2gimbal_t" << vec3(r.t_c2g);
  fs << "method" << r.method;
  fs << "spread_mm" << r.spread_mm;
  fs << "camera" << (o.camera_name.empty() ? "unknown" : o.camera_name);
  fs << "lens" << (o.lens_name.empty() ? "unknown" : o.lens_name);
  fs << "intrinsics_file" << o.calibration;
  fs << "gimbal_model"
     << (o.rotation_only ? "rotation_only(legacy)" : "rz(a)*ry(pitch)*t(c)");
  fs << "yaw_to_pitch_mm"
     << vec3(o.rotation_only ? cv::Vec3d(0, 0, 0) : o.yaw_to_pitch_mm * 0.001);
  fs << "pitch_to_cam_mm"
     << vec3(o.rotation_only ? cv::Vec3d(0, 0, 0) : o.pitch_to_cam_mm * 0.001);
  std::ostringstream note;
  note << "eye-in-hand, board " << o.cols << "x" << o.rows << " inner @ "
       << o.square_mm << "mm; poses from live RoboLink attitude";
  fs << "note" << note.str();
  fs.release();
}

/// 从采集 CSV 重建样本，便于脱离相机重解/剔除坏组。
bool load_csv(const std::string &path, std::vector<Sample> &out,
              bool *has_board) {
  std::ifstream in(path);
  if (!in)
    return false;
  std::string header;
  std::getline(in, header);
  *has_board = header.find("brx") != std::string::npos;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty())
      continue;
    std::vector<double> v;
    std::stringstream ss(line);
    std::string cell;
    while (std::getline(ss, cell, ','))
      v.push_back(cell.empty() ? 0.0 : std::stod(cell));
    if (v.size() < 14)
      continue;
    Sample s;
    s.yaw_deg = v[0];
    s.pitch_deg = v[1];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        s.R_g2b(i, j) = v[2 + i * 3 + j];
    s.t_t2c = cv::Vec3d(v[11], v[12], v[13]);
    if (*has_board && v.size() >= 17) {
      const cv::Vec3d rvec(v[14], v[15], v[16]);
      cv::Rodrigues(rvec, s.R_t2c);
    } else {
      s.R_t2c = cv::Matx33d::eye();
    }
    out.push_back(s);
  }
  return true;
}

// ---------------- 自检 ----------------

bool selftest(const Options &o) {
  const cv::Matx33d R_true = rot_y(0.03) * rot_z(-0.02);
  const cv::Vec3d t_true(0.05, -0.02, 0.08);
  const cv::Vec3d board_in_base(0.15, 0.05, 1.2);
  // 基座系随便换个朝向：只该影响表达，不该影响解
  const cv::Matx33d C = rot_z(0.7) * rot_y(-0.2);

  std::vector<double> yaws{0.0, 12.0, -9.0, 6.0, -15.0, 18.0, 3.0, -6.0, 9.0};
  std::vector<double> pitches{0.0, 7.0, -5.0, 11.0, -8.0, 4.0, -11.0, 9.0, 2.0};
  std::vector<Sample> samples;
  for (std::size_t i = 0; i < yaws.size(); ++i) {
    const cv::Matx33d R_g2b_true =
        rot_z(yaws[i] * M_PI / 180.0) * rot_y(pitches[i] * M_PI / 180.0);
    const cv::Matx33d R_base_cam = R_g2b_true * R_true;
    const cv::Vec3d t_base_cam = R_g2b_true * t_true;
    const cv::Matx33d R_cam_board = R_base_cam.t();
    const cv::Vec3d t_cam_board = R_cam_board * (board_in_base - t_base_cam);
    Sample s;
    s.R_g2b = C * R_g2b_true; // 记录的是"另一个基座系"下的姿态
    s.R_t2c = R_cam_board;
    s.t_t2c = t_cam_board;
    samples.push_back(s);
  }
  const auto results = solve_all(samples);
  if (results.empty()) {
    std::printf("selftest: 求解失败\n");
    return false;
  }
  const auto &best = results.front();
  const double t_err = cv::norm(best.t_c2g - C * t_true) * 1000.0;
  double r_err = 0.0;
  const cv::Matx33d R_expect = R_true; // 相机->云台 与基座系无关
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      r_err = std::max(r_err, std::abs(best.R_c2g(i, j) - R_expect(i, j)));
  std::printf("selftest: %s  t=(%.4f,%.4f,%.4f)  |t|=%.1f mm  spread=%.3f mm\n",
              best.method.c_str(), best.t_c2g[0], best.t_c2g[1], best.t_c2g[2],
              cv::norm(best.t_c2g) * 1000.0, best.spread_mm);
  std::printf("          |t| 真值 %.1f mm，R 元素误差 %.5f -> %s\n",
              cv::norm(t_true) * 1000.0, r_err, r_err < 0.01 ? "PASS" : "FAIL");
  return r_err < 0.01;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options o = parse_args(argc, argv);
    if (o.selftest)
      return selftest(o) ? 0 : 1;

    if (!o.replay.empty()) {
      std::vector<Sample> samples;
      bool has_board = false;
      if (!load_csv(o.replay, samples, &has_board))
        throw std::runtime_error("cannot read " + o.replay);
      std::printf("读入 %zu 组；姿态跨度统计：\n", samples.size());
      double worst = 0.0, sum = 0.0;
      int n = 0;
      for (std::size_t i = 0; i < samples.size(); ++i)
        for (std::size_t j = i + 1; j < samples.size(); ++j) {
          const double d = rot_angle_deg(samples[i].R_g2b, samples[j].R_g2b);
          worst = std::max(worst, d);
          sum += d;
          ++n;
        }
      std::printf(
          "  两两姿态角：最大 %.1f°，平均 %.1f°（越大越好，>25° 才算够）\n",
          worst, n > 0 ? sum / n : 0.0);
      if (!has_board) {
        std::printf("这份 CSV 是旧格式（没有板姿态 brx/bry/brz），只能看跨度，"
                    "不能重解。重新采一次即可拿到新格式。\n");
        return 0;
      }
      const cv::Vec3d a_m =
          o.rotation_only ? cv::Vec3d(0, 0, 0) : o.yaw_to_pitch_mm * 0.001;
      const cv::Vec3d c_m =
          o.rotation_only ? cv::Vec3d(0, 0, 0) : o.pitch_to_cam_mm * 0.001;
      const auto results = solve_all(samples, a_m, c_m);
      if (results.empty())
        throw std::runtime_error("重解失败");
      std::printf("\n%-12s %10s %10s %10s %12s %10s\n", "method", "tx(mm)",
                  "ty(mm)", "tz(mm)", "spread(mm)", "|t|(mm)");
      for (const auto &r : results)
        std::printf("%-12s %10.2f %10.2f %10.2f %12.2f %10.1f\n",
                    r.method.c_str(), r.t_c2g[0] * 1000.0, r.t_c2g[1] * 1000.0,
                    r.t_c2g[2] * 1000.0, r.spread_mm,
                    cv::norm(r.t_c2g) * 1000.0);
      std::printf("\n(out = '%s')\n", o.out.c_str());
      write_result(o.out, results.front(), o);
      std::printf("\n已写入 %s\n", o.out.c_str());
      return 0;
    }

    cv::Mat K, D;
    {
      cv::FileStorage fs(o.calibration, cv::FileStorage::READ);
      if (!fs.isOpened())
        throw std::runtime_error("cannot open " + o.calibration);
      fs["camera_matrix"] >> K;
      fs["distortion_coefficients"] >> D;
    }
    const cv::Size board(o.cols, o.rows);
    const double square_m = o.square_mm / 1000.0;
    std::vector<cv::Point3f> object_points;
    for (int y = 0; y < board.height; ++y)
      for (int x = 0; x < board.width; ++x)
        object_points.emplace_back(static_cast<float>(x * square_m),
                                   static_cast<float>(y * square_m), 0.0F);

#ifdef HAVE_ROBOLINK
    std::unique_ptr<diesel::platform::link::UsbCdcPort> port;
    std::unique_ptr<diesel::platform::link::RoboLinkHostLink> link;
    if (!o.commanded) {
      port = std::make_unique<diesel::platform::link::UsbCdcPort>(o.link);
      link = std::make_unique<diesel::platform::link::RoboLinkHostLink>(*port);
      std::printf("打开云台链路 %s ...\n", o.link.c_str());
    }
#else
    if (!o.commanded)
      throw std::runtime_error(
          "本次构建没有 RoboLink 支持（缺 diesel_platform_core）；"
          "请用 --commanded，或先装平台包再重新构建");
#endif

    diesel_vision_tools::MvsCamera camera(o.camera_index);
    cv::namedWindow(kWindowTitle, cv::WINDOW_NORMAL);

    std::vector<Sample> samples;
    cv::Matx33d last_R = cv::Matx33d::eye();
    bool have_last = false;
    double stable_s = 0.0;
    auto last_time = std::chrono::steady_clock::now();
    double fps = 0.0;
    int frames = 0;
    double fps_t0 = 0.0;
    const bool live_pose = !o.commanded;

    while (true) {
      cv::Mat image;
      unsigned int frame_no = 0;
      if (!camera.read(image, frame_no))
        continue;

      const auto now = std::chrono::steady_clock::now();
      const double dt = std::chrono::duration<double>(now - last_time).count();
      last_time = now;
      ++frames;
      fps_t0 += dt;
      if (fps_t0 > 0.5) {
        fps = frames / fps_t0;
        frames = 0;
        fps_t0 = 0.0;
      }

      // 真实姿态
      cv::Matx33d R_g2b = cv::Matx33d::eye();
      bool pose_ok = false;
      double yaw_deg = 0.0, pitch_deg = 0.0, gyro_norm = 0.0;
#ifdef HAVE_ROBOLINK
      if (live_pose) {
        const auto now_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count();
        link->step(static_cast<std::uint64_t>(now_ms));
        if (const auto &att = link->latest_attitude();
            att.has_value() && att->attitude.attitude_valid &&
            att->attitude.imu_state == 1) {
          R_g2b = quat_to_mat(att->attitude.quaternion_wxyz);
          pose_ok = true;
          quat_to_yaw_pitch(att->attitude.quaternion_wxyz, &yaw_deg,
                            &pitch_deg);
          gyro_norm = std::sqrt(
              att->attitude.gyro_rad_s[0] * att->attitude.gyro_rad_s[0] +
              att->attitude.gyro_rad_s[1] * att->attitude.gyro_rad_s[1] +
              att->attitude.gyro_rad_s[2] * att->attitude.gyro_rad_s[2]);
        }
      }
#endif
      if (!live_pose) {
        // 没有链路就拿不到真实姿态，identity 会把手眼解成垃圾，直接拒绝
        throw std::runtime_error(
            "--commanded 需要手填姿态，本版本未实现；请接 RoboLink（默认 "
            "/dev/ttyACM0）或不要加这个开关");
      }

      // 稳定判定：陀螺角速度足够小（沿用旧脚本的 gyro 门控思路），
      // 比"相邻帧旋转差"更抗噪声。
      if (pose_ok && gyro_norm < 0.05) // 0.05 rad/s ≈ 3 °/s
        stable_s += dt;
      else
        stable_s = 0.0;
      (void)have_last;
      (void)last_R;
      if (pose_ok) {
        last_R = R_g2b;
        have_last = true;
      }

      cv::Mat gray;
      cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
      std::vector<cv::Point2f> corners;
      cv::Vec3d rvec, tvec;
      bool solved = false;
      if (find_corners_fast(gray, board, corners) &&
          cv::solvePnP(object_points, corners, K, D, rvec, tvec, false,
                       cv::SOLVEPNP_IPPE)) {
        solved = true;
        cv::drawChessboardCorners(image, board, corners, true);
      }

      // 显示缩小一半：imshow 1440x1080 本身就要十几毫秒，缩了更跟手；
      // 但 PnP / 角点仍然用原图，精度不受影响。
      cv::Mat hud;
      const double disp_scale =
          image.cols > 960 ? 960.0 / static_cast<double>(image.cols) : 1.0;
      if (disp_scale < 1.0)
        cv::resize(image, hud, cv::Size(), disp_scale, disp_scale,
                   cv::INTER_LINEAR);
      else
        hud = image;

      // 当前姿态与已采样本的最小角度差：太近的话按空格会被拒
      double min_gap_now = 180.0;
      for (const auto &s : samples)
        min_gap_now = std::min(min_gap_now, rot_angle_deg(s.R_g2b, R_g2b));
      min_gap_now =
          std::min(min_gap_now,
                   rot_angle_deg(
                       samples.empty() ? R_g2b : samples.front().R_g2b, R_g2b));

      // 已采集合的跨度：最大两两夹角。它比"组数"更能说明够不够解。
      double span_now = 0.0;
      for (std::size_t i = 0; i < samples.size(); ++i)
        for (std::size_t j = i + 1; j < samples.size(); ++j)
          span_now = std::max(
              span_now, rot_angle_deg(samples[i].R_g2b, samples[j].R_g2b));

      std::ostringstream l1, l2, l3, l4, l5;
      l1 << std::fixed << std::setprecision(2) << "yaw=" << yaw_deg
         << "  pitch=" << pitch_deg << "  gyro=" << std::setprecision(3)
         << gyro_norm << " rad/s" << (pose_ok ? "" : "  [NO ATTITUDE]");
      l2 << "samples " << samples.size() << '/' << o.want
         << (stable_s > 0.2 ? "  [STABLE]" : "  [moving]")
         << std::setprecision(1) << "   span " << span_now << "deg"
         << (span_now >= 30.0 ? " [enough]" : " [need >=30]");
      l3 << (solved ? "BOARD OK" : "BOARD NOT FOUND") << "   "
         << std::setprecision(1) << fps << " fps   gap " << std::setprecision(1)
         << min_gap_now << "deg"
         << (min_gap_now >= o.min_gap_deg ? " [ok]" : " [too close]");
      l4 << "SPACE=save   u=undo   q=finish";
      l5 << "not found: keep whole board inside image, less tilt, more light";

      auto put = [&hud](const std::string &s, int y, cv::Scalar color,
                        double scale) {
        cv::putText(hud, s, {10, y}, cv::FONT_HERSHEY_SIMPLEX, scale, color, 2,
                    cv::LINE_AA);
      };
      put(l1.str(), 32,
          pose_ok ? cv::Scalar(0, 220, 255) : cv::Scalar(0, 0, 255), 0.7);
      put(l2.str(), 66,
          (stable_s > 0.2 && min_gap_now >= o.min_gap_deg)
              ? cv::Scalar(80, 230, 80)
              : cv::Scalar(0, 165, 255),
          0.65);
      put(l3.str(), 98,
          solved ? cv::Scalar(80, 230, 80) : cv::Scalar(0, 0, 255), 0.65);
      put(l4.str(), 128, cv::Scalar(200, 200, 200), 0.6);
      if (!solved)
        put(l5.str(), 152, cv::Scalar(0, 80, 255), 0.5);
      cv::imshow(kWindowTitle, hud);

      const int key = cv::waitKey(1) & 0xff;
      if (key == 'q' || key == 27)
        break;
      if (key == 'u' && !samples.empty()) {
        samples.pop_back();
        std::printf("撤销 -> 剩 %zu 组\n", samples.size());
        continue;
      }
      if (key == ' ' && pose_ok) {
        // 预览没识别到也别急：记录前用"记录级"检测再试一次（半 -> 全 ->
        // 全+EXHAUSTIVE）
        if (!solved) {
          std::vector<cv::Point2f> c2;
          if (find_corners_capture(gray, board, c2) &&
              cv::solvePnP(object_points, c2, K, D, rvec, tvec, false,
                           cv::SOLVEPNP_IPPE)) {
            corners = c2;
            solved = true;
            std::printf("（记录级检测救回一组：全分辨率/EXHAUSTIVE）\n");
          }
        }
      }
      if (key == ' ' && solved && pose_ok) {
        // 与已采姿态比一比，太像就不收（防止抖两下存一堆重复的）
        double worst = 1e9;
        for (const auto &s : samples)
          worst = std::min(worst, rot_angle_deg(s.R_g2b, R_g2b));
        if (worst < o.min_gap_deg) {
          std::printf("跳过：这一组与已采姿态只差 %.1f°（< %.1f°）\n", worst,
                      o.min_gap_deg);
          continue;
        }
        Sample s;
        s.R_g2b = R_g2b;
        cv::Matx33d Rc;
        cv::Rodrigues(rvec, Rc);
        s.R_t2c = Rc;
        s.t_t2c = tvec;
        s.yaw_deg = yaw_deg;
        s.pitch_deg = pitch_deg;
        samples.push_back(s);
        std::printf("记录 #%zu  yaw=%.1f pitch=%.1f  z=%.3f m\n",
                    samples.size(), yaw_deg, pitch_deg, tvec[2]);
        if (static_cast<int>(samples.size()) >= o.want)
          break;
      }
    }
    cv::destroyAllWindows();

    if (!o.csv.empty()) {
      std::ofstream out(o.csv);
      out << "yaw_deg,pitch_deg,r00,r01,r02,r10,r11,r12,r20,r21,r22,tx,ty,tz,"
             "brx,bry,brz\n";
      for (const auto &s : samples) {
        cv::Vec3d rvec;
        cv::Rodrigues(s.R_t2c, rvec);
        out << s.yaw_deg << ',' << s.pitch_deg;
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j)
            out << ',' << s.R_g2b(i, j);
        out << ',' << s.t_t2c[0] << ',' << s.t_t2c[1] << ',' << s.t_t2c[2]
            << ',' << rvec[0] << ',' << rvec[1] << ',' << rvec[2] << '\n';
      }
      std::printf("采集记录 -> %s\n", o.csv.c_str());
    }

    if (samples.size() < 3)
      throw std::runtime_error("有效姿态不足 3 组");
    const cv::Vec3d a_m =
        o.rotation_only ? cv::Vec3d(0, 0, 0) : o.yaw_to_pitch_mm * 0.001;
    const cv::Vec3d c_m =
        o.rotation_only ? cv::Vec3d(0, 0, 0) : o.pitch_to_cam_mm * 0.001;
    if (!o.rotation_only && (cv::norm(a_m) > 1e-9 || cv::norm(c_m) > 1e-9))
      std::printf("两轴几何：yaw->pitch (%.1f, %.1f, %.1f) mm, "
                  "pitch->cam (%.1f, %.1f, %.1f) mm\n",
                  a_m[0] * 1000, a_m[1] * 1000, a_m[2] * 1000, c_m[0] * 1000,
                  c_m[1] * 1000, c_m[2] * 1000);
    const auto results = solve_all(samples, a_m, c_m);
    if (results.empty())
      throw std::runtime_error("calibrateHandEye 全部失败");
    std::printf("\n%-12s %10s %10s %10s %12s %10s\n", "method", "tx(mm)",
                "ty(mm)", "tz(mm)", "spread(mm)", "|t|(mm)");
    for (const auto &r : results)
      std::printf("%-12s %10.2f %10.2f %10.2f %12.2f %10.1f\n",
                  r.method.c_str(), r.t_c2g[0] * 1000.0, r.t_c2g[1] * 1000.0,
                  r.t_c2g[2] * 1000.0, r.spread_mm, cv::norm(r.t_c2g) * 1000.0);
    const SolveResult &best = results.front();
    std::printf("\n最优 %s：离散 %.2f mm（%zu 组）\n", best.method.c_str(),
                best.spread_mm, samples.size());
    if (best.spread_mm > 20.0)
      std::printf("WARNING: 离散 > 20 mm，检查板有没有动、姿态范围是否够、"
                  "两轴与光心偏移是否大\n");
    write_result(o.out, best, o);
    std::printf("已写入 %s\n", o.out.c_str());
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "handeye error: " << e.what() << '\n';
    return 1;
  }
}