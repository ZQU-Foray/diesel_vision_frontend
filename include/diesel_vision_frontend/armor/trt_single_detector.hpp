#ifndef DIESEL_VISION_FRONTEND_ARMOR_TRT_SINGLE_DETECTOR_HPP
#define DIESEL_VISION_FRONTEND_ARMOR_TRT_SINGLE_DETECTOR_HPP

#include <memory>
#include <string>

#include "diesel_vision_frontend/armor/single_detector.hpp"

namespace diesel_vision_frontend {

/// TensorRT 推理参数（Jetson 部署）；解码与 ONNX 版共用
/// detail::decode_pose_output。
struct TrtSingleDetectorOptions {
  std::string engine;
  int input_w = 640;
  int input_h = 480;
  float conf_thres = 0.30F;
  float iou_thres = 0.5F;
  float color_margin = 0.15F;
  bool confirm_color = false;
  bool use_cuda_graph = true;
  int warmup = 30;
};

/// 原生 TensorRT 单模型检测器；接口与 SingleDetector 对齐，返回相同的 Frame。
/// 仅在 DIESEL_VISION_BUILD_TENSORRT=ON 的构建里可用；否则构造会抛错。
class TrtSingleDetector {
public:
  explicit TrtSingleDetector(const TrtSingleDetectorOptions &options);
  ~TrtSingleDetector();
  TrtSingleDetector(const TrtSingleDetector &) = delete;
  TrtSingleDetector &operator=(const TrtSingleDetector &) = delete;

  SingleDetector::Frame detect(const cv::Mat &bgr_image);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_ARMOR_TRT_SINGLE_DETECTOR_HPP
