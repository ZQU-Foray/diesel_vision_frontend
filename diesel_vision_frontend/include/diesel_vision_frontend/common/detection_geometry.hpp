#ifndef DIESEL_VISION_FRONTEND_DETECTION_GEOMETRY_HPP
#define DIESEL_VISION_FRONTEND_DETECTION_GEOMETRY_HPP

#include <opencv2/core.hpp>

#include <string>

#include "diesel_vision_frontend/common/vehicle_profile.hpp"

namespace diesel_vision_frontend {

/// 一帧图像按 letterbox 规则映射到模型输入区域后的具体数值。
///
/// 全部由帧尺寸 + LetterboxGeometry 算出来：检测器只读这份结果，不再自己猜
/// 640 或 padding 位置。
struct LetterboxPlan {
  double scale = 0.0; ///< min(input_w/frame_w, input_h/frame_h)，只缩不放
  int content_w = 0;  ///< 缩放后的画面宽（像素）
  int content_h = 0;
  int pad_x = 0; ///< 内容左上角在模型输入区域里的列偏移
  int pad_y = 0;

  bool operator==(const LetterboxPlan &other) const {
    return scale == other.scale && content_w == other.content_w &&
           content_h == other.content_h && pad_x == other.pad_x &&
           pad_y == other.pad_y;
  }
  bool operator!=(const LetterboxPlan &other) const {
    return !(*this == other);
  }

  /// 原图像素 -> 模型输入区域像素（画布坐标）。
  float to_input_x(float x) const;
  float to_input_y(float y) const;
  /// 模型输入区域像素 -> 原图像素：先减 padding 再除 scale。
  /// pad=0 时与旧实现 `x / scale` 逐位相同。
  float to_image_x(float x) const;
  float to_image_y(float y) const;

  /// "scale=0.444444 content=640x480 pad=0,0"
  std::string describe() const;
};

/// letterbox 配置：模型输入区域尺寸 + 填充对齐方式。
///
/// 来源只有两个：
///   * `from_profile`：档案的 `model.input_w/input_h`，居中填充；
///   * `legacy_letterbox`：旧的方画布（左上对齐、不填充），保住老调用方行为。
/// 换兵种 = 换档案，不改代码。
struct LetterboxGeometry {
  int input_w = 0;    ///< 模型输入区域宽（档案 model.input_w）
  int input_h = 0;    ///< 模型输入区域高（档案 model.input_h）
  bool center = true; ///< true = 居中填充；false = 左上对齐（旧行为）

  bool valid() const { return input_w > 0 && input_h > 0; }

  /// 按实际帧尺寸解析 scale / 内容尺寸 / padding。
  /// 帧尺寸等于档案的 camera.width/height 时，结果与 VehicleProfile 的
  /// letterbox_scale/letterbox_width/letterbox_pad_* 完全一致（有单测钉住）。
  LetterboxPlan resolve(int frame_w, int frame_h) const;

  /// "input=640x480 center"
  std::string describe() const;
};

/// 档案派生：模型输入区域 = model.input_w/h，居中填充。
LetterboxGeometry letterbox_from_profile(const VehicleProfile &profile);

/// 旧行为：边长 side 的方画布，内容贴左上角、不做居中填充。
LetterboxGeometry legacy_letterbox(int side);

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_DETECTION_GEOMETRY_HPP
