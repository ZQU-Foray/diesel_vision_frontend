#include "diesel_vision_frontend/dual_detector.hpp"

#include "detector_common.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <stdexcept>
#include <vector>

namespace diesel_vision_frontend {

ArmorColor pose_class_to_armor_color(int class_id) {
  if (class_id == 0)
    return ArmorColor::Red;
  if (class_id == 1)
    return ArmorColor::Blue;
  throw std::invalid_argument("Pose color class must be 0 (red) or 1 (blue)");
}

// prepare / NMS / 计时 / SessionOptions 已抽到 detector_common（单模型共用），
// 本文件解码循环与配对逻辑保持原有数值行为。
using detail::Candidate;
using detail::Clock;
using detail::elapsed_ms;
using detail::kConfidence;
using detail::prepare;
using detail::session_options;
using detail::suppress;

class DualDetector::Model {
public:
  struct Output {
    std::vector<Candidate> candidates;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
  };

  Model(const std::string &path, int rows, int intra_op_threads, int side)
      : env_(ORT_LOGGING_LEVEL_WARNING, "diesel_dual_detector"),
        session_(env_, path.c_str(), session_options(intra_op_threads)),
        rows_(rows), side_(side) {
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1)
      throw std::runtime_error("DualDetector expects one input and one output");
    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
    // TypeInfo 必须活到读取形状之后；不能从临时 TypeInfo 留下悬空视图。
    const auto input_type = session_.GetInputTypeInfo(0);
    const auto output_type = session_.GetOutputTypeInfo(0);
    const auto input = input_type.GetTensorTypeAndShapeInfo();
    const auto output = output_type.GetTensorTypeAndShapeInfo();
    const auto shape = output.GetShape();
    if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        input.GetShape() != std::vector<int64_t>({1, 3, side_, side_}) ||
        output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        shape.size() != 3 || shape[0] != 1 || shape[1] != rows_ ||
        shape[2] <= 0)
      throw std::runtime_error("DualDetector model tensor contract mismatch");
  }

  Output run(std::vector<float> &input, float scale) {
    const std::array<int64_t, 4> input_shape{1, 3, side_, side_};
    auto memory =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor =
        Ort::Value::CreateTensor<float>(memory, input.data(), input.size(),
                                        input_shape.data(), input_shape.size());
    const char *input_name = input_name_.c_str();
    const char *output_name = output_name_.c_str();
    const auto inference_started = Clock::now();
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, &input_name, &tensor,
                                1, &output_name, 1);
    const double inference_ms = elapsed_ms(inference_started);
    const auto postprocess_started = Clock::now();
    if (outputs.size() != 1 || !outputs[0].IsTensor())
      throw std::runtime_error("DualDetector did not return one tensor");
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        shape.size() != 3 || shape[0] != 1 || shape[1] != rows_ ||
        shape[2] <= 0 ||
        info.GetElementCount() != static_cast<std::size_t>(rows_ * shape[2]))
      throw std::runtime_error("DualDetector runtime output shape mismatch");
    const float *data = outputs[0].GetTensorData<float>();
    const auto count = shape[2];
    const auto at = [&](int row, int64_t col) {
      return data[row * count + col];
    };
    std::vector<Candidate> candidates;
    for (int64_t i = 0; i < count; ++i) {
      const float a = at(4, i), b = at(5, i);
      const int cls = a >= b ? 0 : 1;
      const float score = std::max(a, b);
      if (!std::isfinite(score) || score < kConfidence)
        continue;
      const float cx = at(0, i), cy = at(1, i), w = at(2, i), h = at(3, i);
      if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) ||
          !std::isfinite(h) || w <= 0 || h <= 0)
        continue;
      Candidate candidate;
      candidate.box = {(cx - w / 2) / scale, (cy - h / 2) / scale, w / scale,
                       h / scale};
      candidate.score = score;
      candidate.cls = cls;
      if (rows_ == 18) {
        bool valid_points = true;
        for (int k = 0; k < 4; ++k) {
          const float x = at(6 + 3 * k, i), y = at(7 + 3 * k, i);
          candidate.visibility[k] = at(8 + 3 * k, i);
          if (!std::isfinite(x) || !std::isfinite(y) ||
              !std::isfinite(candidate.visibility[k]))
            valid_points = false;
          candidate.points[k] = {x / scale, y / scale};
        }
        if (!valid_points)
          continue;
      }
      candidates.push_back(candidate);
    }
    return {suppress(std::move(candidates)), inference_ms,
            elapsed_ms(postprocess_started)};
  }

private:
  Ort::Env env_;
  Ort::Session session_;
  int rows_;
  std::string input_name_, output_name_;
  int side_;
};

DualDetector::DualDetector(const std::string &color_pose_model,
                           const std::string &pattern_model,
                           int intra_op_threads, int pose_side,
                           int pattern_side)
    : pose_(std::make_unique<Model>(color_pose_model, 18, intra_op_threads,
                                    pose_side)),
      pattern_(std::make_unique<Model>(pattern_model, 6, intra_op_threads,
                                       pattern_side)),
      pose_side_(pose_side), pattern_side_(pattern_side) {
  if (pose_side <= 0 || pattern_side <= 0)
    throw std::invalid_argument("DualDetector input sides must be positive");
}

DualDetector::~DualDetector() = default;

DualDetector::Frame DualDetector::detect(const cv::Mat &bgr_image) {
  const auto started = Clock::now();
  if (bgr_image.empty() || bgr_image.type() != CV_8UC3)
    throw std::invalid_argument(
        "DualDetector requires a nonempty CV_8UC3 BGR image");
  // 两个模型输入边长相同才共用一次预处理；不同则各自预处理（多约 1-2ms）
  // 两次输出都按各自 scale 映射回原图像素坐标，配对契约不受影响。
  const bool share_preprocess = pose_side_ == pattern_side_;
  float scale = 0.0F;
  std::vector<float> input;
  std::vector<float> pattern_input;
  float pattern_scale = 0.0F;
  if (share_preprocess) {
    input = prepare(bgr_image, scale, pose_side_);
  } else {
    input = prepare(bgr_image, scale, pose_side_);
    pattern_input = prepare(bgr_image, pattern_scale, pattern_side_);
  }
  const float &run_scale = share_preprocess ? scale : pattern_scale;
  DualDetector::Frame frame;
  frame.timing.preprocess_ms = elapsed_ms(started);
  // 两个独立 Session 可并行推理。input 在两个任务完成前保持有效；
  // future.get() 还会把模型异常带回调用线程，避免静默丢帧。
  auto pattern_task = std::async(std::launch::async, [&] {
    return pattern_->run(share_preprocess ? input : pattern_input, run_scale);
  });
  const auto pose_output = pose_->run(input, scale);
  const auto pattern_output = pattern_task.get();
  const auto &poses = pose_output.candidates;
  const auto &patterns = pattern_output.candidates;
  frame.timing.pose_inference_ms = pose_output.inference_ms;
  frame.timing.pose_postprocess_ms = pose_output.postprocess_ms;
  frame.timing.pattern_inference_ms = pattern_output.inference_ms;
  frame.timing.pattern_postprocess_ms = pattern_output.postprocess_ms;
  const auto match_started = Clock::now();
  std::vector<cv::Rect2f> pose_boxes, pattern_boxes;
  for (const auto &pose : poses)
    pose_boxes.push_back(pose.box);
  for (const auto &pattern : patterns)
    pattern_boxes.push_back(pattern.box);
  frame.pose_candidates = poses.size();
  frame.pattern_candidates = patterns.size();
  frame.matches = match_pattern_centers(pose_boxes, pattern_boxes);
  for (std::size_t i = 0; i < poses.size(); ++i) {
    const auto match = frame.matches.armor_to_pattern[i];
    if (match.state != MatchState::Matched)
      continue;
    const auto &pose = poses[i];
    // 可见性低的角点不能偷偷送入 PnP；侧板/出画面后续需单独策略。
    if (std::any_of(pose.visibility.begin(), pose.visibility.end(),
                    [](float value) { return value < 0.5F; }))
      continue;
    ArmorDetection armor{};
    armor.corners.assign(pose.points.begin(), pose.points.end());
    armor.color = pose_class_to_armor_color(pose.cls);
    armor.color_confidence = pose.score; // 双模型没有解耦颜色通道，用检测分数
    armor.color_uncertain = false;
    armor.id = patterns[match.index]
                   .cls; // 图案模型：0 哨兵、1 步兵；重装=2 暂无模型输出
    armor.type = ArmorType::Small;
    armor.confidence = std::min(pose.score, patterns[match.index].score);
    frame.armors.push_back(std::move(armor));
  }
  frame.timing.match_ms = elapsed_ms(match_started);
  frame.timing.total_ms = elapsed_ms(started);
  return frame;
}

} // namespace diesel_vision_frontend
