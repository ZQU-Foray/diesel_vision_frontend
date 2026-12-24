#pragma once

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace calibration_cli {
template <typename T>
T number(const std::string &option, const std::string &value) {
  std::size_t used = 0;
  T result{};
  try {
    if constexpr (std::is_same_v<T, int>)
      result = std::stoi(value, &used);
    else
      result = std::stod(value, &used);
  } catch (const std::logic_error &) {
    throw std::invalid_argument(option + ": invalid number " + value);
  }
  if (used != value.size() || !std::isfinite(result))
    throw std::invalid_argument(option + ": invalid number " + value);
  return result;
}

inline int inner_count(const std::string &option, const std::string &value) {
  const int count = number<int>(option, value);
  if (count < 2)
    throw std::invalid_argument(option + ": expected at least two squares");
  return count - 1;
}

struct Options {
  // 默认对应 12x9 方格、15 mm 的板：内角点 = 11x8
  int cols = 11;           // 内角点列数（不是方格数）
  int rows = 8;            // 内角点行数
  double square_mm = 15.0; // 格边长
  std::string images_dir;  // 给了就离线标定，不开相机
  std::string out = "camera_calibration.yaml";
  double max_error_px = 1.0; // 单视图重投影误差上限，超出的自动剔除
  int camera_index = 0;
  int min_views = 8;
  bool probe = false;    // 不标定，只探测这块板到底有几个内角点
  int auto_capture = 0;  // >0：自动抓这么多张，不用按空格
  double min_gap = 0.15; // 自动抓拍时，姿态之间至少差这么多（归一化）
  // 先多采后筛选：实时把检测到棋盘的画面和角点都存下来，离线再挑
  std::string collect_dir;
  double collect_interval = 0.5; // 秒，最多这么久存一张
  int collect_max = 400;
  std::string views_dir; // 离线：读 --collect 存下来的角点
  int select = 0;        // >0：贪心挑这么多个姿态最分散的视图
  // 定距离验证：拿已有内参直接量棋盘到相机的距离，不做标定
  bool measure_distance = false;
  std::string calibration;
  int measure_frames = 60;
};

inline void usage() {
  std::cout
      << "Usage: diesel_vision_frontend_camera_calibrate "
         "--squares-cols N --squares-rows M --square-mm S [--out FILE]\n"
         "         [--cols C --rows R] [--images DIR] [--max-error-px P] "
         "[--camera-index N] [--min-views N]\n"
         "默认按 12x9 方格 / 15 mm：--squares-cols 12 --squares-rows 9 "
         "--square-mm 15\n"
         "--cols/--rows 是【内角点】数量（= 方格数 - 1），与 --squares-* "
         "只能传一组。\n"
         "--probe：不标定，只拿一帧试各种 (列,行) "
         "组合，告诉这块板有几个内角点。\n"
         "--auto N：自动抓 N 张（板停稳才抓、姿态要有差异），收满即标定；q "
         "提前结束。\n"
         "--collect DIR：边识别边存（每 --collect-interval 秒最多一张，上限 "
         "--collect-max），先多采后筛选。\n"
         "--views DIR --select N：离线读 DIR 里的角点，贪心挑 N "
         "个最分散的再标。\n"
         "实时模式：空格拍一张（只在检测到棋盘时有效），u 撤销一张，q/ESC "
         "结束并标定。\n"
         "离线模式：--images DIR "
         "直接对目录里的图片做同样的检测与标定，不打开相机。\n";
}

inline Options parse_args(int argc, const char *const *argv) {
  Options o;
  bool squares_given = false;
  bool corners_given = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      usage();
      std::exit(0);
    }
    if (a == "--probe") { // 开关，不带值
      o.probe = true;
      continue;
    }
    if (a == "--measure-distance") { // 开关，不带值
      o.measure_distance = true;
      continue;
    }
    if (i + 1 >= argc || argv[i + 1][0] == 0 ||
        std::string(argv[i + 1]).rfind("--", 0) == 0 ||
        std::string(argv[i + 1]) == "-h")
      throw std::runtime_error("missing value for " + a);
    const std::string v = argv[++i];
    if (a == "--cols" || a == "--rows")
      corners_given = true;
    if (a == "--cols")
      o.cols = number<int>(a, v);
    else if (a == "--rows")
      o.rows = number<int>(a, v);
    else if (a == "--squares-cols") { // 直接给方格数，内部换算成内角点
      o.cols = inner_count(a, v);
      squares_given = true;
    } else if (a == "--squares-rows") {
      o.rows = inner_count(a, v);
      squares_given = true;
    } else if (a == "--square-mm")
      o.square_mm = number<double>(a, v);
    else if (a == "--images")
      o.images_dir = v;
    else if (a == "--out")
      o.out = v;
    else if (a == "--max-error-px")
      o.max_error_px = number<double>(a, v);
    else if (a == "--camera-index")
      o.camera_index = number<int>(a, v);
    else if (a == "--min-views")
      o.min_views = number<int>(a, v);
    else if (a == "--auto")
      o.auto_capture = number<int>(a, v);
    else if (a == "--min-gap")
      o.min_gap = number<double>(a, v);
    else if (a == "--collect")
      o.collect_dir = v;
    else if (a == "--collect-interval")
      o.collect_interval = number<double>(a, v);
    else if (a == "--collect-max")
      o.collect_max = number<int>(a, v);
    else if (a == "--views")
      o.views_dir = v;
    else if (a == "--select")
      o.select = number<int>(a, v);
    else if (a == "--calibration")
      o.calibration = v;
    else if (a == "--measure-frames")
      o.measure_frames = number<int>(a, v);
    else
      throw std::runtime_error("unknown option: " + a);
  }
  if (corners_given && squares_given)
    throw std::invalid_argument("cannot mix --cols/--rows with --squares-*");
  if (!o.probe && (o.cols < 3 || o.rows < 3))
    throw std::runtime_error("board must have at least 3x3 inner corners");
  // 最常见的错法：把方格数当内角点数传进来（12x9 方格 → 11x8 内角点）
  if (!o.probe && !squares_given && o.cols >= 11 && o.rows >= 8)
    std::cerr << "提示：--cols/--rows 是【内角点】个数；12x9 方格请用 "
                 "--squares-cols 12 --squares-rows 9（= 11x8 内角点）\n";
  if (!std::isfinite(o.square_mm) || o.square_mm <= 0.0)
    throw std::runtime_error("--square-mm must be positive");
  if (!std::isfinite(o.max_error_px) || o.max_error_px <= 0.0)
    throw std::runtime_error("--max-error-px must be positive");
  if (!o.images_dir.empty() && !std::filesystem::is_directory(o.images_dir))
    throw std::runtime_error("--images must be an existing directory");
  return o;
}

} // namespace calibration_cli
