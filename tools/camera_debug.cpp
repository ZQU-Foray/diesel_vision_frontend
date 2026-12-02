#include "diesel_vision_frontend/armor_pipeline.hpp"
#include "diesel_vision_frontend/dual_detector.hpp"
#include "diesel_vision_frontend/single_detector.hpp"

#include <MvCameraControl.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string pose_model;
  std::string pattern_model;
  std::string single_model;
  std::string calibration;
  float armor_width_mm = 0.0F;
  float armor_height_mm = 0.0F;
  int camera_index = 0;
  int threads = 0;
  int input_width = 640;
  int input_height = 640;
  double color_margin = 0.2;
  bool keep_auto_white_balance = false;
};

void check_mvs(int status, const char *action) {
  if (status != MV_OK) {
    std::ostringstream out;
    out << action << " failed: MVS error 0x" << std::hex
        << static_cast<unsigned int>(status);
    throw std::runtime_error(out.str());
  }
}

void print_usage() {
  std::cout
      << "Usage:\n"
         "  dual mode   : diesel_vision_frontend_camera_debug --pose-model "
         "FILE "
         "--pattern-model FILE [options]\n"
         "  single mode : diesel_vision_frontend_camera_debug --single-model "
         "FILE "
         "[options]\n"
         "\n"
         "--single-model is mutually exclusive with --pose-model/"
         "--pattern-model; pick exactly one mode.\n"
         "\n"
         "Options:\n"
         "  [--calibration FILE --armor-width-mm MM --armor-height-mm MM]\n"
         "  [--camera-index N] [--threads N]\n"
         "  [--input-width W --input-height H]  单模型输入尺寸，默认 "
         "640x640；\n"
         "                                       4:3 相机可用 768x576（无 "
         "padding）\n"
         "  [--color-margin M]  颜色不确定门限，默认 0.2（|p红-p蓝| "
         "小于它判为不确定）\n"
         "  [--keep-auto-white-balance]  不强制关闭自动白平衡（默认会关闭）\n"
         "  [--help]\n"
         "\n"
         "No serial port, gimbal command, tracking or firing is used. "
         "Press q/Esc to quit.\n";
}

Options parse_args(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help") {
      print_usage();
      std::exit(0);
    }
    if (i + 1 >= argc) {
      throw std::runtime_error("missing value for " + arg);
    }
    const std::string value = argv[++i];
    if (arg == "--pose-model")
      options.pose_model = value;
    else if (arg == "--pattern-model")
      options.pattern_model = value;
    else if (arg == "--single-model")
      options.single_model = value;
    else if (arg == "--calibration")
      options.calibration = value;
    else if (arg == "--armor-width-mm")
      options.armor_width_mm = std::stof(value);
    else if (arg == "--armor-height-mm")
      options.armor_height_mm = std::stof(value);
    else if (arg == "--camera-index")
      options.camera_index = std::stoi(value);
    else if (arg == "--threads")
      options.threads = std::stoi(value);
    else if (arg == "--input-width")
      options.input_width = std::stoi(value);
    else if (arg == "--input-height")
      options.input_height = std::stoi(value);
    else if (arg == "--color-margin")
      options.color_margin = std::stod(value);
    else if (arg == "--keep-auto-white-balance")
      options.keep_auto_white_balance = true;
    else
      throw std::runtime_error("unknown option: " + arg +
                               " (see --help for the two supported modes)");
  }
  const bool single_mode = !options.single_model.empty();
  const bool dual_mode =
      !options.pose_model.empty() || !options.pattern_model.empty();
  if (single_mode && dual_mode) {
    throw std::runtime_error(
        "--single-model is mutually exclusive with --pose-model/"
        "--pattern-model: choose single-model or the two-model pair");
  }
  if (!single_mode &&
      (options.pose_model.empty() || options.pattern_model.empty())) {
    throw std::runtime_error(
        "either --single-model FILE, or both --pose-model and "
        "--pattern-model are required");
  }
  if (options.camera_index < 0 || options.threads < 0 ||
      options.input_width <= 0 || options.input_height <= 0) {
    throw std::runtime_error("camera index/threads must be non-negative; input "
                             "size must be positive");
  }
  const bool has_size = std::isfinite(options.armor_width_mm) &&
                        std::isfinite(options.armor_height_mm) &&
                        options.armor_width_mm > 0.0F &&
                        options.armor_height_mm > 0.0F;
  if ((!options.calibration.empty() && !has_size) ||
      (options.calibration.empty() &&
       (options.armor_width_mm != 0.0F || options.armor_height_mm != 0.0F))) {
    throw std::runtime_error(
        "PnP needs calibration and both measured outer armor dimensions");
  }
  return options;
}

class Camera {
public:
  Camera(int index, bool keep_auto_white_balance) {
    try {
      check_mvs(MV_CC_Initialize(), "SDK initialize");
      initialized_ = true;
      MV_CC_DEVICE_INFO_LIST devices{};
      check_mvs(MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, &devices),
                "camera enumeration");
      if (static_cast<unsigned int>(index) >= devices.nDeviceNum) {
        throw std::runtime_error("camera index out of range; discovered " +
                                 std::to_string(devices.nDeviceNum));
      }
      check_mvs(MV_CC_CreateHandle(&handle_, devices.pDeviceInfo[index]),
                "create camera handle");
      check_mvs(MV_CC_OpenDevice(handle_, MV_ACCESS_Exclusive, 0),
                "open camera (close MVS preview if it owns the camera)");
      opened_ = true;
      // 某些 MVS 设备/SDK 不支持该策略；保持默认取流仍可安全调试。
      const int strategy_status =
          MV_CC_SetGrabStrategy(handle_, MV_GrabStrategy_LatestImagesOnly);
      if (strategy_status != MV_OK) {
        std::cerr
            << "Latest-frame strategy unsupported; using camera SDK default\n";
      }
      // 颜色判定是硬要求：默认关闭自动白平衡，避免画面色温漂移导致红蓝翻转。
      // 其余曝光/增益/分辨率保持相机当前配置。
      if (!keep_auto_white_balance) {
        const int wb_status =
            MV_CC_SetEnumValueByString(handle_, "BalanceWhiteAuto", "Off");
        if (wb_status == MV_OK)
          std::cout << "auto white balance: off\n";
        else
          std::cerr << "warning: cannot disable auto white balance; "
                       "check camera model/support\n";
      }
      check_mvs(MV_CC_StartGrabbing(handle_),
                "start grabbing (check trigger mode)");
      grabbing_ = true;
    } catch (...) {
      cleanup();
      throw;
    }
  }
  Camera(const Camera &) = delete;
  Camera &operator=(const Camera &) = delete;
  ~Camera() { cleanup(); }

  bool read(cv::Mat &image, unsigned int &frame_number) {
    MV_FRAME_OUT frame{};
    const int status = MV_CC_GetImageBuffer(handle_, &frame, 500);
    if (status != MV_OK)
      return false;
    try {
      const auto &info = frame.stFrameInfo;
      if (!frame.pBufAddr || info.nWidth == 0 || info.nHeight == 0 ||
          info.nWidth > 8192 || info.nHeight > 8192) {
        throw std::runtime_error("invalid camera frame size or buffer");
      }
      std::vector<unsigned char> bgr(static_cast<std::size_t>(info.nWidth) *
                                     info.nHeight * 3);
      MV_CC_PIXEL_CONVERT_PARAM_EX convert{};
      convert.nWidth = info.nWidth;
      convert.nHeight = info.nHeight;
      convert.enSrcPixelType = info.enPixelType;
      convert.pSrcData = frame.pBufAddr;
      convert.nSrcDataLen = info.nFrameLen;
      convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
      convert.pDstBuffer = bgr.data();
      convert.nDstBufferSize = static_cast<unsigned int>(bgr.size());
      check_mvs(MV_CC_ConvertPixelTypeEx(handle_, &convert),
                "convert camera frame to BGR");
      image = cv::Mat(static_cast<int>(info.nHeight),
                      static_cast<int>(info.nWidth), CV_8UC3, bgr.data())
                  .clone();
      frame_number = info.nFrameNum;
    } catch (...) {
      MV_CC_FreeImageBuffer(handle_, &frame);
      throw;
    }
    check_mvs(MV_CC_FreeImageBuffer(handle_, &frame), "release camera frame");
    return true;
  }

private:
  void cleanup() {
    if (grabbing_)
      MV_CC_StopGrabbing(handle_);
    if (opened_)
      MV_CC_CloseDevice(handle_);
    if (handle_)
      MV_CC_DestroyHandle(handle_);
    if (initialized_)
      MV_CC_Finalize();
    grabbing_ = false;
    opened_ = false;
    handle_ = nullptr;
    initialized_ = false;
  }
  void *handle_ = nullptr;
  bool initialized_ = false;
  bool opened_ = false;
  bool grabbing_ = false;
};

struct Calibration {
  cv::Mat camera_matrix;
  cv::Mat distortion;
  int width = 0;
  int height = 0;
};

Calibration load_calibration(const std::string &path) {
  cv::FileStorage file(path, cv::FileStorage::READ);
  if (!file.isOpened())
    throw std::runtime_error("cannot open calibration: " + path);
  Calibration cal;
  file["image_width"] >> cal.width;
  file["image_height"] >> cal.height;
  file["camera_matrix"] >> cal.camera_matrix;
  file["distortion_coefficients"] >> cal.distortion;
  if (cal.width <= 0 || cal.height <= 0 || cal.camera_matrix.rows != 3 ||
      cal.camera_matrix.cols != 3 || cal.camera_matrix.type() != CV_64F ||
      cal.distortion.empty() || cal.distortion.type() != CV_64F ||
      !cv::checkRange(cal.camera_matrix) || !cv::checkRange(cal.distortion)) {
    throw std::runtime_error(
        "invalid calibration dimensions/matrix/distortion");
  }
  return cal;
}

// 双模型与单模型的检测结果在这里归一成同一份显示数据源，
// 画框与 PnP 展示代码不必知道当前跑的是哪条前端。
struct DetectedView {
  std::string mode_label;
  std::vector<std::string> panel_lines;
  std::vector<diesel_vision_frontend::ArmorDetection> armors;
  double total_ms = 0.0;
};

DetectedView
from_dual(const diesel_vision_frontend::DualDetector::Frame &frame) {
  DetectedView view;
  view.mode_label = "dual model";
  view.armors = frame.armors;
  view.total_ms = frame.timing.total_ms;
  view.panel_lines.push_back("Mode: dual (pose + pattern)");
  view.panel_lines.push_back(
      "Pose candidates: " + std::to_string(frame.pose_candidates) +
      "  Pattern candidates: " + std::to_string(frame.pattern_candidates));
  view.panel_lines.push_back("Paired armors: " +
                             std::to_string(frame.armors.size()));
  return view;
}

DetectedView
from_single(const diesel_vision_frontend::SingleDetector::Frame &frame) {
  DetectedView view;
  view.mode_label = "single model";
  view.armors = frame.armors;
  view.total_ms = frame.timing.total_ms;
  std::ostringstream candidates;
  candidates << "Mode: single (color + pattern + corners)";
  view.panel_lines.push_back(candidates.str());
  view.panel_lines.push_back(
      "Candidates: " + std::to_string(frame.candidates) +
      "  nms suppressed: " + std::to_string(frame.suppressed));
  view.panel_lines.push_back(
      "Low visibility: " + std::to_string(frame.low_visibility) +
      "  invalid: " + std::to_string(frame.invalid) +
      "  below conf: " + std::to_string(frame.below_threshold));
  std::ostringstream stages;
  stages << std::fixed << std::setprecision(2)
         << "pre/inf/post: " << frame.timing.preprocess_ms << '/'
         << frame.timing.inference_ms << '/' << frame.timing.postprocess_ms
         << " ms";
  view.panel_lines.push_back(stages.str());
  return view;
}

void put_line(cv::Mat &image, const std::string &text, int line,
              cv::Scalar color) {
  cv::putText(image, text, cv::Point(8, 24 + line * 22),
              cv::FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv::LINE_AA);
}

std::string class_name(int id) {
  if (id == 0)
    return "sentry";
  if (id == 1)
    return "infantry";
  if (id == 2)
    return "heavy";
  return "unknown";
}

void draw(cv::Mat &image, const DetectedView &detected,
          const diesel_vision_frontend::VisionFrameResult *solved,
          unsigned int frame_number, const std::string &pnp_status) {
  const int panel_width = 360;
  cv::Mat canvas(image.rows, image.cols + panel_width, CV_8UC3,
                 cv::Scalar(28, 28, 28));
  image.copyTo(canvas(cv::Rect(0, 0, image.cols, image.rows)));
  const int panel_x = image.cols + 8;
  auto panel = [&](const std::string &text, int line,
                   cv::Scalar color = cv::Scalar(230, 230, 230)) {
    cv::putText(canvas, text, cv::Point(panel_x, 24 + line * 22),
                cv::FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv::LINE_AA);
  };
  panel("VISION CAMERA TEST - NO CONTROL", 0, cv::Scalar(0, 200, 255));
  panel("Frame: " + std::to_string(frame_number), 2);
  int line = 3;
  for (const auto &text : detected.panel_lines)
    panel(text, line++);
  panel("Armors: " + std::to_string(detected.armors.size()) + "  detect: " +
            std::to_string(static_cast<int>(detected.total_ms)) + " ms",
        line++);
  panel(detected.mode_label, line++, cv::Scalar(150, 200, 255));
  line++;
  panel(pnp_status, line++, cv::Scalar(0, 190, 255));
  panel("Coordinates: CAMERA frame only", line++);
  panel("Extrinsics unverified", line++, cv::Scalar(0, 190, 255));
  line++;
  panel("q/Esc: quit", line++);
  const int armor_line = line + 2;

  for (std::size_t i = 0; i < detected.armors.size(); ++i) {
    const auto &armor = detected.armors[i];
    if (armor.corners.size() != 4)
      continue;
    const cv::Scalar green(80, 230, 80);
    for (int j = 0; j < 4; ++j) {
      cv::line(canvas, armor.corners[j], armor.corners[(j + 1) % 4], green, 2);
      cv::circle(canvas, armor.corners[j], 4, cv::Scalar(0, 230, 255), -1);
      cv::putText(canvas, std::to_string(j),
                  armor.corners[j] + cv::Point2f(5, -5),
                  cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 230, 255), 1);
    }
    std::ostringstream label;
    label << i << ' ' << class_name(armor.id) << ' '
          << (armor.color == diesel_vision_frontend::ArmorColor::Red ? "red"
                                                                     : "blue")
          << " conf=" << std::fixed << std::setprecision(2) << armor.confidence;
    const int y = std::max(16, static_cast<int>(armor.corners[0].y) - 8);
    cv::putText(canvas, label.str(),
                cv::Point(std::max(0, static_cast<int>(armor.corners[0].x)), y),
                cv::FONT_HERSHEY_SIMPLEX, 0.42, green, 1);
    const int row = armor_line + static_cast<int>(i) * 3;
    panel(label.str(), row);
    if (solved && i < solved->pnp_by_detection.size()) {
      const auto &pose = solved->pnp_by_detection[i];
      if (pose.success) {
        std::ostringstream value;
        value << std::fixed << std::setprecision(2)
              << "cam xyz[m]=" << pose.tvec_in_camera[0] << ','
              << pose.tvec_in_camera[1] << ',' << pose.tvec_in_camera[2]
              << " err=" << pose.reprojection_error << "px";
        panel(value.str(), row + 1, cv::Scalar(100, 230, 100));
      } else {
        panel("PnP failed", row + 1, cv::Scalar(0, 0, 255));
      }
    }
  }
  image = std::move(canvas);
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options options = parse_args(argc, argv);
    const bool single_mode = !options.single_model.empty();
    const bool use_pnp = !options.calibration.empty();
    Calibration calibration;
    std::unique_ptr<diesel_vision_frontend::Solver> solver;
    diesel_vision_frontend::ArmorSize armor_size{};
    if (use_pnp) {
      calibration = load_calibration(options.calibration);
      // 只读取 Solver 的相机系结果；单位由毫米显式换成米，云台外参未验证。
      armor_size = {options.armor_width_mm / 1000.0F,
                    options.armor_height_mm / 1000.0F};
      const diesel_vision_frontend::Camera2gimbal identity{cv::Matx33d::eye(),
                                                           cv::Vec3d(0, 0, 0)};
      solver = std::make_unique<diesel_vision_frontend::Solver>(
          calibration.camera_matrix, calibration.distortion, identity);
    }
    std::unique_ptr<diesel_vision_frontend::DualDetector> dual_detector;
    std::unique_ptr<diesel_vision_frontend::SingleDetector> single_detector;
    if (single_mode) {
      std::cout << "Single-model mode: one YOLO-pose session -> color+pattern+"
                   "corners; PnP unchanged\n";
      single_detector =
          std::make_unique<diesel_vision_frontend::SingleDetector>(
              options.single_model, options.threads, options.input_width,
              options.input_height, options.color_margin);
    } else {
      dual_detector = std::make_unique<diesel_vision_frontend::DualDetector>(
          options.pose_model, options.pattern_model, options.threads);
    }
    Camera camera(options.camera_index, options.keep_auto_white_balance);
    cv::namedWindow("Foray Vision - camera only / NO CONTROL",
                    cv::WINDOW_NORMAL);
    unsigned int failures = 0;
    while (true) {
      cv::Mat image;
      unsigned int frame_number = 0;
      if (!camera.read(image, frame_number)) {
        if (++failures % 10 == 1)
          std::cerr << "Camera frame timeout (check trigger and connection)\n";
        const int key = cv::waitKey(1) & 0xff;
        if (key == 'q' || key == 27)
          break;
        continue;
      }
      failures = 0;
      DetectedView detected;
      if (single_detector)
        detected = from_single(single_detector->detect(image));
      else
        detected = from_dual(dual_detector->detect(image));
      diesel_vision_frontend::VisionFrameResult solved;
      const diesel_vision_frontend::VisionFrameResult *solved_ptr = nullptr;
      std::string status = "PnP OFF (no calibration + size)";
      if (use_pnp) {
        if (image.cols != calibration.width ||
            image.rows != calibration.height) {
          status = "PnP OFF: image/calibration SIZE MISMATCH";
        } else {
          // 两条前端共用同一个 PnP 段，A/B 对照只差检测来源。
          solved = diesel_vision_frontend::process_armor_solver(
              detected.armors, *solver, armor_size);
          solved_ptr = &solved;
          status = "PnP ON: outer W/H from CLI";
        }
      }
      draw(image, detected, solved_ptr, frame_number, status);
      cv::imshow("Foray Vision - camera only / NO CONTROL", image);
      const int key = cv::waitKey(1) & 0xff;
      if (key == 'q' || key == 27)
        break;
    }
    cv::destroyAllWindows();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Camera debug error: " << error.what() << '\n';
    return 1;
  }
}
