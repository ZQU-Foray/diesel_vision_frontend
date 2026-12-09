#include "diesel_vision_frontend/arm/color_marker.hpp"

#include <cmath>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace diesel_vision_frontend {
namespace {

// 颜色阈值来源：仿真合成纯色块（RGB 卦限），非真实颜色标定。
// 主通道下限/上限与非主通道上限共同框出一个卦限，抑制串色。
constexpr int kColorMainLow = 160;  ///< 仿真色块主通道下限
constexpr int kColorMainHigh = 255; ///< 主通道上限
constexpr int kColorOffHigh = 60;   ///< 非主通道上限（抑制串色）
// 轮廓面积下限：过滤仿真图像噪点；5 px² 为经验值，非真实标定。
constexpr double kMinContourAreaPx2 = 5.0;
// 重投影误差门限：1 px，仿真理想成像下的紧门限（来源：合成模型数值精度）。
constexpr double kMaxReprojectionPx = 1.0;
// 合成有效性占位：1.0 表示“几何有效”，非校准概率（下游勿当置信度用）。
constexpr double kSyntheticValidity = 1.0;

} // namespace

ColorMarkerResult detect_color_marker(const cv::Mat &image,
                                      const cv::Matx33d &k, double size,
                                      std::uint64_t stamp) {
  ColorMarkerResult out;
  out.reason = "invalid_input";
  if (image.empty() || image.type() != CV_8UC3 || !std::isfinite(size) ||
      size <= 0 || stamp == 0 || !cv::checkRange(cv::Mat(k)) || k(0, 0) <= 0 ||
      k(1, 1) <= 0)
    return out;
  // BGR 顺序：红 / 绿 / 蓝 / 黄 四个卦限。
  const std::array<cv::Scalar, 4> low = {
      cv::Scalar(0, 0, kColorMainLow), cv::Scalar(0, kColorMainLow, 0),
      cv::Scalar(kColorMainLow, 0, 0),
      cv::Scalar(0, kColorMainLow, kColorMainLow)};
  const std::array<cv::Scalar, 4> high = {
      cv::Scalar(kColorOffHigh, kColorOffHigh, kColorMainHigh),
      cv::Scalar(kColorOffHigh, kColorMainHigh, kColorOffHigh),
      cv::Scalar(kColorMainHigh, kColorOffHigh, kColorOffHigh),
      cv::Scalar(kColorOffHigh, kColorMainHigh, kColorMainHigh)};
  std::vector<cv::Point2d> pixels;
  for (int color = 0; color < 4; ++color) {
    cv::Mat mask;
    cv::inRange(image, low[color], high[color], mask);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);
    std::vector<cv::Point2d> points;
    for (const auto &contour : contours) {
      if (cv::contourArea(contour) < kMinContourAreaPx2)
        continue;
      const auto moments = cv::moments(contour);
      if (moments.m00 > 0)
        points.emplace_back(moments.m10 / moments.m00,
                            moments.m01 / moments.m00);
    }
    if (points.size() != 1) {
      out.reason = "missing_or_ambiguous_color=" + std::to_string(color);
      return out;
    }
    out.centers[color] = points.front();
    pixels.push_back(points.front());
  }
  const double half = size / 2;
  const std::vector<cv::Point3d> object = {
      {-half, half, 0}, {half, half, 0}, {half, -half, 0}, {-half, -half, 0}};
  cv::Vec3d rotation, translation;
  try {
    if (!cv::solvePnP(object, pixels, k, cv::Mat(), rotation, translation,
                      false, cv::SOLVEPNP_ITERATIVE)) {
      out.reason = "pnp_failed";
      return out;
    }
    cv::Matx33d matrix;
    cv::Rodrigues(rotation, matrix);
    std::vector<cv::Point2d> projected;
    cv::projectPoints(object, rotation, translation, k, cv::Mat(), projected);
    double squared = 0;
    for (int i = 0; i < 4; ++i) {
      const auto error = projected[i] - pixels[i];
      squared += error.dot(error);
      if ((matrix * cv::Vec3d(object[i].x, object[i].y, 0) + translation)[2] <=
          0) {
        out.reason = "behind_camera";
        return out;
      }
    }
    const double reprojection = std::sqrt(squared / 4);
    if (!std::isfinite(reprojection) || reprojection > kMaxReprojectionPx) {
      out.reason = "reprojection_exceeded";
      return out;
    }
    out.observation = {matrix,       translation, stamp, kSyntheticValidity,
                       reprojection, true};
    if (!valid_arm_observation(out.observation)) {
      out.observation.valid = false;
      out.reason = "invalid_pose";
      return out;
    }
    out.reason = "ok";
  } catch (const cv::Exception &) {
    out.reason = "pnp_exception";
  }
  return out;
}
} // namespace diesel_vision_frontend
