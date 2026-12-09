// 棋盘格标定：实时采集（空格拍照）或离线一批图片，输出与 camera_debug 同 schema
// 的 YAML。 不控云台、不发指令；只读相机、只写标定文件。
#include "mvs_camera.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char *kWindowTitle =
    "Calibrate - SPACE capture / u undo / q finish";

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
  bool probe = false; // 不标定，只探测这块板到底有几个内角点
  int auto_capture = 0; // >0：自动抓这么多张，不用按空格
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

void usage() {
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

Options parse_args(int argc, char **argv) {
  Options o;
  bool squares_given = false;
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
    if (i + 1 >= argc)
      throw std::runtime_error("missing value for " + a);
    const std::string v = argv[++i];
    if (a == "--cols")
      o.cols = std::stoi(v);
    else if (a == "--rows")
      o.rows = std::stoi(v);
    else if (a == "--squares-cols") { // 直接给方格数，内部换算成内角点
      o.cols = std::stoi(v) - 1;
      squares_given = true;
    } else if (a == "--squares-rows") {
      o.rows = std::stoi(v) - 1;
      squares_given = true;
    } else if (a == "--square-mm")
      o.square_mm = std::stod(v);
    else if (a == "--images")
      o.images_dir = v;
    else if (a == "--out")
      o.out = v;
    else if (a == "--max-error-px")
      o.max_error_px = std::stod(v);
    else if (a == "--camera-index")
      o.camera_index = std::stoi(v);
    else if (a == "--min-views")
      o.min_views = std::stoi(v);
    else if (a == "--auto")
      o.auto_capture = std::stoi(v);
    else if (a == "--min-gap")
      o.min_gap = std::stod(v);
    else if (a == "--collect")
      o.collect_dir = v;
    else if (a == "--collect-interval")
      o.collect_interval = std::stod(v);
    else if (a == "--collect-max")
      o.collect_max = std::stoi(v);
    else if (a == "--views")
      o.views_dir = v;
    else if (a == "--select")
      o.select = std::stoi(v);
    else if (a == "--measure-distance")
      o.measure_distance = true;
    else if (a == "--calibration")
      o.calibration = v;
    else if (a == "--measure-frames")
      o.measure_frames = std::stoi(v);
    else if (a == "--auto") {
      o.auto_capture = std::stoi(v);
    } else if (a == "--min-gap")
      o.min_gap = std::stod(v);
    else
      throw std::runtime_error("unknown option: " + a);
  }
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

std::vector<std::string> list_images(const std::string &dir) {
  std::vector<std::string> files;
  for (const auto &e : std::filesystem::directory_iterator(dir)) {
    if (!e.is_regular_file())
      continue;
    const std::string ext = e.path().extension().string();
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp")
      files.push_back(e.path().string());
  }
  std::sort(files.begin(), files.end());
  return files;
}

struct View {
  std::vector<cv::Point2f> corners;
  std::string source;
};

/// 一帧检测结果的"姿态指纹"：画面位置、尺度、面内朝向。
/// 全是像素量，不需要内参，所以标定开始前就能判断"这张和之前那张像不像"。
struct Fingerprint {
  double u = 0.0;
  double v = 0.0;
  double s = 0.0;
  double angle = 0.0;
};

Fingerprint fingerprint(const std::vector<cv::Point2f> &corners,
                        cv::Size size) {
  Fingerprint f;
  const cv::Rect2f box = cv::boundingRect(corners);
  f.u = (box.x + box.width / 2.0) / size.width;
  f.v = (box.y + box.height / 2.0) / size.height;
  f.s = std::hypot(box.width, box.height) / std::hypot(size.width, size.height);
  f.angle =
      std::atan2(corners[1].y - corners[0].y, corners[1].x - corners[0].x);
  return f;
}

/// 两张姿态差多少；< min_gap 视为"没换姿势"，自动抓拍会跳过
double fingerprint_gap(const Fingerprint &a, const Fingerprint &b) {
  const double du = a.u - b.u;
  const double dv = a.v - b.v;
  const double ds = (a.s - b.s) * 2.0; // 尺度差加权，别只平移
  const double da = std::sin(a.angle - b.angle);
  return std::sqrt(du * du + dv * dv + ds * ds) + 0.5 * std::abs(da);
}

/// 存一张视图：JPEG（供人工复核）+ 同行数的角点
/// txt（离线标定直接读，不用再检测）
void save_view(const std::string &dir, int index, const cv::Mat &image,
               const std::vector<cv::Point2f> &corners) {
  char name[64];
  std::snprintf(name, sizeof(name), "view_%04d", index);
  const std::filesystem::path base(dir);
  cv::imwrite((base / (std::string(name) + ".jpg")).string(), image,
              {cv::IMWRITE_JPEG_QUALITY, 90});
  std::ofstream out((base / (std::string(name) + ".txt")).string());
  out << image.cols << ' ' << image.rows << '\n';
  for (const auto &c : corners)
    out << c.x << ' ' << c.y << '\n';
}

/// 读 --collect 存下来的角点；图只用于确认尺寸
std::vector<View> load_views_dir(const std::string &dir, cv::Size &size) {
  std::vector<std::string> files;
  for (const auto &e : std::filesystem::directory_iterator(dir))
    if (e.is_regular_file() && e.path().extension() == ".txt")
      files.push_back(e.path().string());
  std::sort(files.begin(), files.end());
  std::vector<View> views;
  for (const auto &file : files) {
    std::ifstream in(file);
    int w = 0, h = 0;
    if (!(in >> w >> h) || w <= 0 || h <= 0)
      continue;
    if (size.area() == 0)
      size = {w, h};
    if (size != cv::Size(w, h)) {
      std::cerr << "skip " << file << " (size differs)\n";
      continue;
    }
    std::vector<cv::Point2f> corners;
    double x = 0.0, y = 0.0;
    while (in >> x >> y)
      corners.emplace_back(static_cast<float>(x), static_cast<float>(y));
    if (corners.empty())
      continue;
    views.push_back({corners, std::filesystem::path(file).stem().string()});
  }
  return views;
}

/// 贪心最远点采样：先取离"平均姿态"最远的一张，然后每次取"离已选集合最远"的那张。
/// 结果是 k 个彼此差异最大的姿态——正好符合"保留不同角度不同方向"的诉求。
std::vector<int> select_diverse(const std::vector<Fingerprint> &prints,
                                std::size_t k) {
  const std::size_t n = prints.size();
  std::vector<int> chosen;
  if (n == 0 || k == 0)
    return chosen;
  k = std::min(k, n);
  Fingerprint mean;
  for (const auto &f : prints) {
    mean.u += f.u / n;
    mean.v += f.v / n;
    mean.s += f.s / n;
    mean.angle += f.angle / n;
  }
  int first = 0;
  double best = -1.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = fingerprint_gap(prints[i], mean);
    if (d > best) {
      best = d;
      first = static_cast<int>(i);
    }
  }
  chosen.push_back(first);
  std::vector<double> nearest(n, 1e9);
  while (chosen.size() < k) {
    int pick = -1;
    double pick_gap = -1.0;
    for (std::size_t i = 0; i < n; ++i) {
      for (int c : chosen)
        nearest[i] = std::min(
            nearest[i],
            fingerprint_gap(prints[i], prints[static_cast<std::size_t>(c)]));
      if (std::find(chosen.begin(), chosen.end(), static_cast<int>(i)) !=
          chosen.end())
        continue;
      if (nearest[i] > pick_gap) {
        pick_gap = nearest[i];
        pick = static_cast<int>(i);
      }
    }
    if (pick < 0)
      break;
    chosen.push_back(pick);
  }
  return chosen;
}

/// 板是否停稳：相邻两帧角点最大位移；手在抖时它很大
double max_corner_shift(const std::vector<cv::Point2f> &a,
                        const std::vector<cv::Point2f> &b) {
  if (a.size() != b.size() || a.empty())
    return 1e9;
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i)
    worst = std::max(worst, static_cast<double>(cv::norm(a[i] - b[i])));
  return worst;
}

/// SB 检测器自带亚像素，不需要再做 cornerSubPix。
bool find_corners(const cv::Mat &gray, const cv::Size &board,
                  std::vector<cv::Point2f> &out) {
  return cv::findChessboardCornersSB(
      gray, board, out, cv::CALIB_CB_EXHAUSTIVE | cv::CALIB_CB_ACCURACY);
}

void draw_hint(cv::Mat &image, const std::vector<cv::Point2f> &corners,
               bool found, std::size_t count) {
  std::ostringstream line;
  if (found) {
    cv::drawChessboardCorners(image, cv::Size(0, 0), corners, true);
    line << "FOUND  captured=" << count << "   SPACE=capture  u=undo  q=finish";
  } else {
    line << "no board   captured=" << count << "   move closer / add light";
  }
  cv::putText(image, line.str(), {10, 26}, cv::FONT_HERSHEY_SIMPLEX, 0.6,
              found ? cv::Scalar(80, 230, 80) : cv::Scalar(0, 80, 230), 2,
              cv::LINE_AA);
}

struct CalibrationResult {
  cv::Mat camera_matrix;
  cv::Mat distortion;
  double rms = 0.0;
  std::vector<double> per_view_px;
  std::vector<int> kept;
};

/// 先整体标一次，再按单视图重投影误差剔除离群视图重标一次。
CalibrationResult calibrate(const std::vector<View> &views,
                            const cv::Size &board, double square_m,
                            const cv::Size &image_size, double max_error_px) {
  std::vector<cv::Point3f> object_template;
  for (int y = 0; y < board.height; ++y)
    for (int x = 0; x < board.width; ++x)
      object_template.emplace_back(static_cast<float>(x * square_m),
                                   static_cast<float>(y * square_m), 0.0F);

  auto run = [&](const std::vector<int> &idx) {
    std::vector<std::vector<cv::Point3f>> object_points;
    std::vector<std::vector<cv::Point2f>> image_points;
    for (int i : idx) {
      object_points.push_back(object_template);
      image_points.push_back(views[static_cast<std::size_t>(i)].corners);
    }
    CalibrationResult result;
    std::vector<cv::Mat> rvecs, tvecs;
    result.rms = cv::calibrateCamera(object_points, image_points, image_size,
                                     result.camera_matrix, result.distortion,
                                     rvecs, tvecs, cv::CALIB_FIX_K3);
    result.per_view_px.resize(idx.size());
    for (std::size_t k = 0; k < idx.size(); ++k) {
      std::vector<cv::Point2f> projected;
      cv::projectPoints(object_points[k], rvecs[k], tvecs[k],
                        result.camera_matrix, result.distortion, projected);
      double sum = 0.0;
      for (std::size_t j = 0; j < projected.size(); ++j)
        sum += cv::norm(projected[j] - image_points[k][j]);
      result.per_view_px[k] = sum / static_cast<double>(projected.size());
    }
    result.kept = idx;
    return result;
  };

  std::vector<int> all(views.size());
  std::iota(all.begin(), all.end(), 0);
  CalibrationResult first = run(all);

  std::vector<int> keep;
  for (std::size_t k = 0; k < first.per_view_px.size(); ++k)
    if (first.per_view_px[k] <= max_error_px)
      keep.push_back(first.kept[k]);
  if (keep.size() >= 4 && keep.size() < all.size())
    return run(keep);
  return first;
}

void write_yaml(const std::string &path, const CalibrationResult &result,
                const cv::Size &image_size, const cv::Size &board,
                double square_mm) {
  cv::FileStorage fs(path, cv::FileStorage::WRITE);
  if (!fs.isOpened())
    throw std::runtime_error("cannot write " + path);
  fs << "image_width" << image_size.width;
  fs << "image_height" << image_size.height;
  fs << "camera_matrix" << result.camera_matrix;
  fs << "distortion_coefficients" << result.distortion;
  fs << "reprojection_error" << result.rms;
  std::ostringstream note;
  note << "board " << board.width << "x" << board.height << " inner corners, "
       << square_mm << "mm squares, " << result.kept.size() << " views";
  fs << "note" << note.str();
  fs.release();
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options o = parse_args(argc, argv);
    const cv::Size board(o.cols, o.rows);
    const double square_m = o.square_mm / 1000.0;

    if (o.measure_distance) {
      // 用已有内参量"棋盘到相机"的距离，用来核对内参 + 板尺寸是否自洽
      if (o.calibration.empty())
        throw std::runtime_error("--measure-distance 需要 --calibration FILE");
      cv::Mat K, D;
      {
        cv::FileStorage fs(o.calibration, cv::FileStorage::READ);
        if (!fs.isOpened())
          throw std::runtime_error("cannot open " + o.calibration);
        fs["camera_matrix"] >> K;
        fs["distortion_coefficients"] >> D;
      }
      diesel_vision_tools::MvsCamera camera(o.camera_index);
      std::vector<cv::Point3f> object_points;
      for (int y = 0; y < board.height; ++y)
        for (int x = 0; x < board.width; ++x)
          object_points.emplace_back(static_cast<float>(x * square_m),
                                     static_cast<float>(y * square_m), 0.0F);
      std::vector<double> zs, ranges;
      double bbox_px = 0.0;
      for (int i = 0; i < o.measure_frames * 3 &&
                      static_cast<int>(zs.size()) < o.measure_frames;
           ++i) {
        cv::Mat image;
        unsigned int n = 0;
        if (!camera.read(image, n))
          continue;
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        std::vector<cv::Point2f> corners;
        if (!find_corners(gray, board, corners))
          continue;
        cv::Vec3d rvec, tvec;
        if (!cv::solvePnP(object_points, corners, K, D, rvec, tvec, false,
                          cv::SOLVEPNP_IPPE))
          continue;
        zs.push_back(tvec[2]);
        ranges.push_back(cv::norm(tvec));
        if (bbox_px == 0.0) {
          const cv::Rect2f box = cv::boundingRect(corners);
          bbox_px = box.width; // 板在画面里的像素宽度，用来反查格宽
        }
      }
      if (zs.empty())
        throw std::runtime_error("没有检测到棋盘：确认板在画面里、光够亮");
      std::sort(zs.begin(), zs.end());
      std::sort(ranges.begin(), ranges.end());
      std::printf("\n检到 %zu 帧\n", zs.size());
      std::printf("  光轴距离 z  中位 %.4f m  (%.4f ~ %.4f)\n",
                  zs[zs.size() / 2], zs.front(), zs.back());
      std::printf("  欧氏距离 |t| 中位 %.4f m (%.4f ~ %.4f)\n",
                  ranges[ranges.size() / 2], ranges.front(), ranges.back());
      std::printf("  离散度 %.2f mm（同一位置的手持抖动）\n",
                  (zs.back() - zs.front()) * 500.0);
      if (bbox_px > 0.0) {
        const double z_med = zs[zs.size() / 2];
        // 反解：板宽 = 方格数 x 格边长；D = fx * 宽_米 / 宽_像素
        // 角点网格跨 board.width 个方格（内角点数是 board.width），别再 +1
        const double implied =
            z_med * bbox_px / (K.at<double>(0, 0) * board.width);
        std::printf(
            "  板在画面里宽 %.1f px -> 按当前内参反解出的格边长 ≈ %.2f mm\n",
            bbox_px, implied * 1000.0);
      }
      std::printf("\n判读：把测量值和卷尺读数对比；\n"
                  "  差一个【常数】= "
                  "量的是相机外壳/镜头前顶点，不是光心（几厘米量级，正常）；\n"
                  "  差一个【比例】= 板尺寸或内参有问题（要查）。\n");
      return 0;
    }

    if (o.probe) {
      // 只探测：抓一帧（或读第一张图），把所有能检测到的内角点组合打出来
      cv::Mat frame;
      if (!o.images_dir.empty()) {
        const auto files = list_images(o.images_dir);
        for (const auto &f : files) {
          frame = cv::imread(f, cv::IMREAD_COLOR);
          if (!frame.empty())
            break;
        }
      } else {
        diesel_vision_tools::MvsCamera camera(o.camera_index);
        unsigned int n = 0;
        for (int k = 0; k < 10 && frame.empty(); ++k)
          camera.read(frame, n);
      }
      if (frame.empty())
        throw std::runtime_error("probe: no frame available");
      cv::Mat gray;
      cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
      std::cout << "probing " << frame.cols << 'x' << frame.rows
                << " for inner-corner counts...\n";
      // 子棋盘也会被检测到（一张 11x8 的板能同时"像"5x4、8x6…），
      // 所以按【角点包围盒面积】排序：占画面最大的那个才是整块板。
      // 棋盘是自相似的：11x8 的板同时也能"像"6x5、8x6、11x5 等子棋盘。
      // 判据用【点数 x 格间距一致性】：真尺寸下，换行时跨的是一格；
      // 子棋盘换行时跨的是好几格，wrap 距离会明显大于行内步长。
      struct Hit {
        int cols;
        int rows;
        double area;
        double step_ratio; // wrap / row-step，真尺寸 ≈ 1
      };
      std::vector<Hit> hits;
      for (int c = 5; c <= 14; ++c) {
        for (int r = 4; r <= 11; ++r) {
          std::vector<cv::Point2f> corners;
          if (!cv::findChessboardCornersSB(gray, {c, r}, corners,
                                           cv::CALIB_CB_EXHAUSTIVE |
                                               cv::CALIB_CB_ACCURACY))
            continue;
          double row_step = 0.0;
          int row_n = 0;
          double wrap_step = 0.0;
          int wrap_n = 0;
          for (std::size_t i = 0; i + 1 < corners.size(); ++i) {
            const double d = cv::norm(corners[i + 1] - corners[i]);
            if (static_cast<int>(i) % c == c - 1) {
              wrap_step += d;
              ++wrap_n;
            } else {
              row_step += d;
              ++row_n;
            }
          }
          row_step = row_n > 0 ? row_step / row_n : 0.0;
          wrap_step = wrap_n > 0 ? wrap_step / wrap_n : row_step;
          const double ratio = row_step > 1e-6 ? wrap_step / row_step : 1e9;
          const cv::Rect2f box = cv::boundingRect(corners);
          hits.push_back({c, r, static_cast<double>(box.area()), ratio});
        }
      }
      // 点最多的是整块板；点一样多时（11x8 与 8x11 都是 88 点），
      // 按"与用户声明的板宽高比更接近"定，避免把转置索引当真。
      const double board_aspect =
          static_cast<double>(o.cols) / static_cast<double>(o.rows);
      std::sort(
          hits.begin(), hits.end(), [board_aspect](const Hit &a, const Hit &b) {
            if (a.cols * a.rows != b.cols * b.rows)
              return a.cols * a.rows > b.cols * b.rows;
            const double da =
                std::abs(static_cast<double>(a.cols) / a.rows - board_aspect);
            const double db =
                std::abs(static_cast<double>(b.cols) / b.rows - board_aspect);
            return da < db;
          });
      for (const auto &h : hits)
        std::cout << "  found " << h.cols << 'x' << h.rows
                  << " inner (= squares " << h.cols + 1 << 'x' << h.rows + 1
                  << ", wrap/step=" << std::fixed << std::setprecision(2)
                  << h.step_ratio << ", bbox " << static_cast<int>(h.area)
                  << "px2)\n";
      const int best_cols = hits.empty() ? 0 : hits.front().cols;
      const int best_rows = hits.empty() ? 0 : hits.front().rows;
      if (best_cols == 0) {
        std::cout << "  nothing found. 常见原因：棋盘不完整/太远/太暗/反光，"
                     "或者图里根本没有棋盘\n";
        return 1;
      }
      std::cout << "\nrecommended: --cols " << best_cols << " --rows "
                << best_rows << "   (或 --squares-cols " << best_cols + 1
                << " --squares-rows " << best_rows + 1 << ")\n";
      return 0;
    }

    std::vector<View> views;
    cv::Size image_size;

    if (!o.views_dir.empty()) {
      // ---- 离线：直接读 --collect 存下来的角点，不再跑检测 ----
      views = load_views_dir(o.views_dir, image_size);
      std::cout << "loaded " << views.size() << " views from " << o.views_dir
                << "\n";
      if (views.empty())
        throw std::runtime_error("no view_*.txt found in " + o.views_dir);
    } else if (!o.images_dir.empty()) {
      // ---- 离线：对目录里每张图找棋盘 ----
      const auto files = list_images(o.images_dir);
      if (files.empty())
        throw std::runtime_error("no images in " + o.images_dir);
      for (const auto &file : files) {
        const cv::Mat image = cv::imread(file, cv::IMREAD_COLOR);
        if (image.empty()) {
          std::cerr << "skip unreadable " << file << '\n';
          continue;
        }
        if (image_size.area() == 0)
          image_size = image.size();
        if (image.size() != image_size) {
          std::cerr << "skip " << file << " (size differs from first image)\n";
          continue;
        }
        std::vector<cv::Point2f> corners;
        if (!find_corners(image, board, corners)) {
          std::cerr << "no board: " << file << '\n';
          continue;
        }
        views.push_back(
            {corners, std::filesystem::path(file).filename().string()});
        std::cout << "found " << views.size() << ": " << views.back().source
                  << '\n';
      }
    } else {
      // ---- 实时：空格拍照；给了 --auto N 则自动抓 ----
      diesel_vision_tools::MvsCamera camera(o.camera_index);
      // 没有显示器（比如在服务器上跑）时降级为无窗口模式，靠 --auto
      // 收满或超时结束
      bool show_window = true;
      try {
        if (std::getenv("DISPLAY") == nullptr &&
            std::getenv("WAYLAND_DISPLAY") == nullptr)
          throw std::runtime_error("no display");
        cv::namedWindow(kWindowTitle, cv::WINDOW_NORMAL);
      } catch (const std::exception &) {
        show_window = false;
        std::cout << "无显示环境：以无窗口模式运行"
                  << (o.auto_capture > 0 ? "（--auto 收满自动结束）"
                                         : "（请用 --auto N 或 --images）")
                  << '\n';
        if (o.auto_capture <= 0 && o.collect_dir.empty())
          throw std::runtime_error(
              "headless 模式需要 --auto N、--collect DIR 或 "
              "--images DIR");
      }
      std::vector<Fingerprint> prints;
      std::vector<cv::Point2f> previous_corners;
      int collected = 0;
      double last_collect_s = -1e9;
      std::array<int, 9> cell_count{}; // 3x3 覆盖计数，用来提示"哪块还没采到"
      const auto started = std::chrono::steady_clock::now();
      while (true) {
        cv::Mat image;
        unsigned int frame_number = 0;
        if (!camera.read(image, frame_number)) {
          std::cerr << "camera frame timeout (check trigger / connection)\n";
          if (!show_window)
            break;
          const int key = cv::waitKey(1) & 0xff;
          if (key == 'q' || key == 27)
            break;
          continue;
        }
        if (image_size.area() == 0)
          image_size = image.size();
        std::vector<cv::Point2f> corners;
        const bool found = find_corners(image, board, corners);
        draw_hint(image, corners, found, views.size());
        if (!o.collect_dir.empty() && show_window) {
          std::ostringstream collect_line;
          collect_line << "COLLECT " << collected << '/' << o.collect_max
                       << "   move slowly, no need to stop";
          cv::putText(image, collect_line.str(), {10, 56},
                      cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 200, 255), 2,
                      cv::LINE_AA);
          // 九宫格覆盖提示：红=这一格还一张都没有，抓拍时优先补红格
          const int gw = image.cols / 3;
          const int gh = image.rows / 3;
          for (int gy = 0; gy < 3; ++gy)
            for (int gx = 0; gx < 3; ++gx) {
              const int n = cell_count[gy * 3 + gx];
              const cv::Scalar color =
                  n == 0 ? cv::Scalar(0, 0, 255)
                         : (n < 3 ? cv::Scalar(0, 165, 255)
                                  : cv::Scalar(120, 230, 120));
              std::ostringstream cell;
              cell << n;
              cv::putText(image, cell.str(),
                          {gx * gw + gw / 2 - 8, gy * gh + gh / 2 + 6},
                          cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv::LINE_AA);
            }
          for (int gx = 1; gx < 3; ++gx)
            cv::line(image, {gx * gw, 0}, {gx * gw, image.rows},
                     cv::Scalar(70, 70, 70), 1);
          for (int gy = 1; gy < 3; ++gy)
            cv::line(image, {0, gy * gh}, {image.cols, gy * gh},
                     cv::Scalar(70, 70, 70), 1);
        }
        if (o.auto_capture > 0 && show_window) {
          std::ostringstream auto_line;
          auto_line << "AUTO " << views.size() << '/' << o.auto_capture
                    << "   hold still at a new pose";
          cv::putText(image, auto_line.str(), {10, 56},
                      cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 200, 255), 2,
                      cv::LINE_AA);
        }
        if (show_window)
          cv::imshow(kWindowTitle, image);

        // 先多采后筛：只要检测到棋盘，每 collect_interval 秒存一张，不去重
        if (!o.collect_dir.empty() && found) {
          const double elapsed = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - started)
                                     .count();
          if (elapsed - last_collect_s >= o.collect_interval) {
            last_collect_s = elapsed;
            std::filesystem::create_directories(o.collect_dir);
            save_view(o.collect_dir, collected, image, corners);
            ++collected;
            const cv::Rect2f box = cv::boundingRect(corners);
            const int cx = std::clamp(
                static_cast<int>((box.x + box.width / 2) * 3 / image.cols), 0,
                2);
            const int cy = std::clamp(
                static_cast<int>((box.y + box.height / 2) * 3 / image.rows), 0,
                2);
            ++cell_count[static_cast<std::size_t>(cy * 3 + cx)];
            std::cout << "collected " << collected << '/' << o.collect_max
                      << "  t=" << std::fixed << std::setprecision(1) << elapsed
                      << "s\n";
            if (collected >= o.collect_max) {
              std::cout << "收满 " << o.collect_max << " 张，结束采集\n";
              break;
            }
          }
        }

        // 自动抓拍：板要停稳（相邻帧角点位移小）+ 姿态与已抓的不同
        if (o.auto_capture > 0 && found &&
            max_corner_shift(previous_corners, corners) < 3.0) {
          const Fingerprint now = fingerprint(corners, image.size());
          bool fresh = true;
          for (const auto &prior : prints)
            if (fingerprint_gap(now, prior) < o.min_gap) {
              fresh = false;
              break;
            }
          if (fresh) {
            views.push_back({corners, "auto"});
            prints.push_back(now);
            std::cout << "auto captured " << views.size() << '/'
                      << o.auto_capture << "  (u=" << std::fixed
                      << std::setprecision(2) << now.u << " v=" << now.v
                      << " s=" << now.s << ")\n";
            if (static_cast<int>(views.size()) >= o.auto_capture)
              break;
          }
        }
        previous_corners = found ? corners : std::vector<cv::Point2f>{};

        if (show_window) {
          const int key = cv::waitKey(1) & 0xff;
          if (key == ' ' && found) {
            views.push_back({corners, "live"});
            prints.push_back(fingerprint(corners, image.size()));
            std::cout << "captured " << views.size() << '\n';
          } else if (key == 'u' && !views.empty()) {
            views.pop_back();
            if (!prints.empty())
              prints.pop_back();
            std::cout << "undo -> " << views.size() << '\n';
          } else if (key == 'q' || key == 27) {
            break;
          }
        }
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          started)
                .count() > 900.0) {
          std::cout << "15 分钟到，结束采集\n";
          break;
        }
      }
      if (show_window)
        cv::destroyAllWindows();
      // --collect 只负责采数据，标定是下一步的离线动作，别在这里用 0 个视图去标
      if (!o.collect_dir.empty()) {
        std::cout << "\n采集结束：共 " << collected << " 张，存在 "
                  << o.collect_dir
                  << "\n下一步（不需要相机）：\n  "
                     "diesel_vision_frontend_camera_calibrate --views "
                  << o.collect_dir << " --select 40 --out camera.yaml\n";
        return 0;
      }
    }

    if (image_size.area() == 0)
      throw std::runtime_error("no valid view collected");

    // ---- 先多采后筛：挑姿态最分散的 N 个 ----
    if (o.select > 0 && static_cast<int>(views.size()) > o.select) {
      std::vector<Fingerprint> prints;
      prints.reserve(views.size());
      for (const auto &v : views)
        prints.push_back(fingerprint(v.corners, image_size));
      const std::vector<int> keep =
          select_diverse(prints, static_cast<std::size_t>(o.select));
      std::vector<View> picked;
      picked.reserve(keep.size());
      for (int i : keep)
        picked.push_back(views[static_cast<std::size_t>(i)]);
      std::cout << "筛选：从 " << views.size() << " 个视图里挑了 "
                << picked.size() << " 个姿态最分散的（--select " << o.select
                << "）\n";
      views.swap(picked);
    }
    std::cout << "\nviews = " << views.size()
              << "  image = " << image_size.width << 'x' << image_size.height
              << '\n';
    if (static_cast<int>(views.size()) < o.min_views)
      std::cout << "WARNING: fewer than " << o.min_views
                << " views; 结果只能当参考，不能当标定\n";
    if (views.size() < 4)
      throw std::runtime_error("need at least 4 views to calibrate");

    const CalibrationResult result =
        calibrate(views, board, square_m, image_size, o.max_error_px);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\nper-view reprojection error (px):\n";
    for (std::size_t k = 0; k < result.kept.size(); ++k) {
      const auto &v = views[static_cast<std::size_t>(result.kept[k])];
      std::cout << "  #" << result.kept[k] << "  " << v.source << "  "
                << result.per_view_px[k]
                << (result.per_view_px[k] > o.max_error_px
                        ? "   (over limit, kept: too few left)"
                        : "")
                << '\n';
    }
    std::cout << "\nRMS = " << result.rms << " px   kept " << result.kept.size()
              << "/" << views.size() << " views\n";
    const auto &k = result.camera_matrix;
    std::cout << "fx=" << k.at<double>(0, 0) << " fy=" << k.at<double>(1, 1)
              << " cx=" << k.at<double>(0, 2) << " cy=" << k.at<double>(1, 2)
              << '\n';
    if (result.rms > 1.0)
      std::cout << "WARNING: RMS > 1 px，通常意味着棋盘不平、运动模糊、"
                   "或某一批图对焦不好\n";

    write_yaml(o.out, result, image_size, board, o.square_mm);
    std::cout << "wrote " << o.out << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "calibrate error: " << e.what() << '\n';
    return 1;
  }
}
