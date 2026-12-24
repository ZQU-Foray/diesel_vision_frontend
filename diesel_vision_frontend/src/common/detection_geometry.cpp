#include "diesel_vision_frontend/common/detection_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace diesel_vision_frontend {
namespace {

/// 与仓库其余日志一致：固定 6 位小数打印 scale，便于和档案行逐字对照。
std::string fixed6(double value) {
  std::ostringstream out;
  out.setf(std::ios::fixed);
  out.precision(6);
  out << value;
  return out.str();
}

} // namespace

float LetterboxPlan::to_input_x(float x) const {
  return static_cast<float>(static_cast<double>(x) * scale) +
         static_cast<float>(pad_x);
}

float LetterboxPlan::to_input_y(float y) const {
  return static_cast<float>(static_cast<double>(y) * scale) +
         static_cast<float>(pad_y);
}

float LetterboxPlan::to_image_x(float x) const {
  // 先减 padding 再除 scale；pad=0 时等价于旧实现的 x / scale（逐位相同）。
  return (x - static_cast<float>(pad_x)) / static_cast<float>(scale);
}

float LetterboxPlan::to_image_y(float y) const {
  return (y - static_cast<float>(pad_y)) / static_cast<float>(scale);
}

std::string LetterboxPlan::describe() const {
  std::ostringstream out;
  out << "scale=" << fixed6(scale) << " content=" << content_w << "x"
      << content_h << " pad=" << pad_x << "," << pad_y;
  return out.str();
}

LetterboxPlan LetterboxGeometry::resolve(int frame_w, int frame_h) const {
  LetterboxPlan plan;
  if (!valid() || frame_w <= 0 || frame_h <= 0) {
    return plan;
  }
  const double scale_x =
      static_cast<double>(input_w) / static_cast<double>(frame_w);
  const double scale_y =
      static_cast<double>(input_h) / static_cast<double>(frame_h);
  plan.scale = std::min(scale_x, scale_y);
  // 与 vehicle_profile.cpp 的 derive_letterbox 同一条公式与取整方式，
  // 帧尺寸等于档案 camera.width/height 时结果逐位相同。
  plan.content_w =
      static_cast<int>(std::lround(static_cast<double>(frame_w) * plan.scale));
  plan.content_h =
      static_cast<int>(std::lround(static_cast<double>(frame_h) * plan.scale));
  if (center) {
    plan.pad_x = (input_w - plan.content_w) / 2;
    plan.pad_y = (input_h - plan.content_h) / 2;
  }
  return plan;
}

std::string LetterboxGeometry::describe() const {
  std::ostringstream out;
  out << "input=" << input_w << "x" << input_h
      << (center ? " center" : " topleft");
  return out.str();
}

LetterboxGeometry letterbox_from_profile(const VehicleProfile &profile) {
  LetterboxGeometry geometry;
  geometry.input_w = profile.model_input_w;
  geometry.input_h = profile.model_input_h;
  geometry.center = true;
  return geometry;
}

LetterboxGeometry legacy_letterbox(int side) {
  LetterboxGeometry geometry;
  geometry.input_w = side;
  geometry.input_h = side;
  geometry.center = false;
  return geometry;
}

} // namespace diesel_vision_frontend
