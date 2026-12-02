#ifndef DIESEL_VISION_FRONTEND_SINGLE_DETECTOR_HPP
#define DIESEL_VISION_FRONTEND_SINGLE_DETECTOR_HPP

#include "diesel_vision_frontend/armor_detection.hpp"

#include <opencv2/core.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace diesel_vision_frontend {

// 单模型对照前端（见 docs/CONTRACT_single_model_v1.md）：
// 一份 YOLO-pose 权重同时输出颜色 + 图案 + 装甲板外轮廓四角，
// 解码后直接得到 ArmorDetection，与 DualDetector 去配对后的语义等价。
// 本类是对照实现，不替换 DualDetector 及其默认入口。

/// 下游最终类别：class_id = 2 * color + pattern（与双模型 ArmorDetection 语义一致）。
/// 单模型输出通道本身是解耦的：[红, 蓝, 哨兵, 步兵]，由解码函数组合成 ArmorClass。
struct ArmorClass {
  ArmorColor color = ArmorColor::Red; ///< color：0 红、1 蓝
  int id = 0;                         ///< pattern：0 哨兵、1 步兵
};

/// 4 类全覆盖：0 红哨兵、1 红步兵、2 蓝哨兵、3 蓝步兵。
/// 非法类别（<0 或 >3）显式抛 std::invalid_argument，不做静默降级。
ArmorClass decode_armor_class(int class_id);

/// letterbox 几何：等比缩放后左上对齐，只在右下补 pad，因此只有 scale 没有偏移。
struct Letterbox {
  int target_width = 0;
  int target_height = 0;
  float scale = 0.0F;
  int resized_width = 0;
  int resized_height = 0;
};

/// 纯函数；宽高或目标尺寸非正时抛 std::invalid_argument。
Letterbox letterbox_geometry(int width, int height, int target_width,
                             int target_height);
/// 正方形输入的便捷重载。
Letterbox letterbox_geometry(int width, int height, int side);

/// 与 DualDetector 完全一致的预处理：等比缩放 + 左上对齐 pad(114) + RGB CHW /255。
/// 目标宽高比与图像一致时（例如 4:3 图像 + 4:3 输入）不会产生 padding。
std::vector<float> letterbox_to_tensor(const cv::Mat &bgr, Letterbox &letterbox,
                                       int target_width, int target_height);
std::vector<float> letterbox_to_tensor(const cv::Mat &bgr, Letterbox &letterbox,
                                       int side);

/// 关键点可见性门限：任一角点低于该值的目标不进 armors（与 DualDetector 一致）。
constexpr float kArmorVisibilityThreshold = 0.5F;

/// 单模型输出行数契约：4(box) + 4(cls) + 4 关键点 × 3 = 20。
constexpr std::int64_t kSinglePoseRows = 20;

/// 单模型类别数（nc = 4）。
constexpr int kSinglePoseClasses = 4;

/// 解码结果与显式丢弃计数；armors 只含可见性达标的四点目标。
struct ArmorDecodeResult {
  std::vector<ArmorDetection> armors;
  std::size_t candidates = 0;      ///< 跨类 NMS 后保留的候选数（含低可见性）
  std::size_t suppressed = 0;      ///< 被跨类 NMS 抑制
  std::size_t low_visibility = 0;  ///< NMS 保留但因角点不可见被剔除
  std::size_t below_threshold = 0; ///< score 低于 0.25 被剔除
  std::size_t invalid = 0;         ///< 非有限值、坏框或非法类被剔除
};

/// 解码 [rows, count] 行主序输出（rows 必须为 20），坐标 /scale 回原图像素。
/// data 为空、rows 非 20、count 非正、scale 非正时抛 std::invalid_argument。
ArmorDecodeResult decode_armor_pose_output(const float *data, std::int64_t rows,
                                           std::int64_t count, float scale,
                                           double color_margin = 0.2);

/// 单 ORT Session 的单模型装甲板检测器。
class SingleDetector {
public:
  /// intra_op_threads=0 沿用 ONNX Runtime 默认值；side 为正方形输入边长（默认 640）。
  explicit SingleDetector(const std::string &model_path,
                          int intra_op_threads = 0, int side = 640,
                          double color_margin = 0.2);
  /// 矩形输入（H×W），用于 576×768 这类与相机画面同比的模型。
  SingleDetector(const std::string &model_path, int intra_op_threads,
                 int width, int height, double color_margin = 0.2);
  ~SingleDetector();
  SingleDetector(const SingleDetector &) = delete;
  SingleDetector &operator=(const SingleDetector &) = delete;

  /// 单帧阶段耗时（毫秒）。
  struct Timing {
    double preprocess_ms = 0.0;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_ms = 0.0;
  };

  struct Frame {
    std::vector<ArmorDetection> armors; ///< 仅四点可用、可见性达标的装甲板
    std::size_t candidates = 0;         ///< NMS 后候选数（含低可见性）
    std::size_t suppressed = 0;
    std::size_t low_visibility = 0;
    std::size_t below_threshold = 0;
    std::size_t invalid = 0;
    Timing timing;
  };

  /// 单帧检测；输入必须是非空 CV_8UC3 BGR 图。
  Frame detect(const cv::Mat &bgr_image);

  /// 模型输入尺寸。
  int width() const { return width_; }
  int height() const { return height_; }
  int side() const { return width_; }

private:
  class Model;
  std::unique_ptr<Model> model_;
  int width_ = 640;
  int height_ = 640;
  double color_margin_ = 0.2;
};

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_SINGLE_DETECTOR_HPP
