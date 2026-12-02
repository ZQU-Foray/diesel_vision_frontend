#include "diesel_vision_frontend/single_detector.hpp"

#include "detector_common.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace diesel_vision_frontend {

ArmorClass decode_armor_class(int class_id) {
  if (class_id < 0 || class_id >= kSinglePoseClasses)
    throw std::invalid_argument(
        "Single-model armor class must be 0..3 (2*color+pattern)");
  // 契约：color = cls >> 1（0 红 1 蓝），id = cls & 1（0 哨兵 1 步兵）。
  return ArmorClass{class_id >> 1 == 0 ? ArmorColor::Red : ArmorColor::Blue,
                    class_id & 1};
}

Letterbox letterbox_geometry(int width, int height, int target_width,
                             int target_height) {
  if (width <= 0 || height <= 0 || target_width <= 0 || target_height <= 0)
    throw std::invalid_argument(
        "letterbox requires positive image and target sizes");
  Letterbox letterbox;
  letterbox.target_width = target_width;
  letterbox.target_height = target_height;
  letterbox.scale = std::min(static_cast<float>(target_width) / width,
                             static_cast<float>(target_height) / height);
  letterbox.resized_width = cvRound(width * letterbox.scale);
  letterbox.resized_height = cvRound(height * letterbox.scale);
  return letterbox;
}

Letterbox letterbox_geometry(int width, int height, int side) {
  return letterbox_geometry(width, height, side, side);
}

std::vector<float> letterbox_to_tensor(const cv::Mat &bgr, Letterbox &letterbox,
                                       int target_width, int target_height) {
  if (bgr.empty() || bgr.type() != CV_8UC3)
    throw std::invalid_argument(
        "letterbox_to_tensor requires a nonempty CV_8UC3 BGR image");
  letterbox = letterbox_geometry(bgr.cols, bgr.rows, target_width, target_height);
  // prepare 是双模型共用的实现，scale 以它为准，避免两处几何算法漂移。
  float scale = 0.0F;
  std::vector<float> tensor =
      detail::prepare(bgr, scale, target_width, target_height);
  letterbox.scale = scale;
  return tensor;
}

std::vector<float> letterbox_to_tensor(const cv::Mat &bgr, Letterbox &letterbox,
                                       int side) {
  return letterbox_to_tensor(bgr, letterbox, side, side);
}

ArmorDecodeResult decode_armor_pose_output(const float *data, std::int64_t rows,
                                           std::int64_t count, float scale,
                                           double color_margin) {
  if (data == nullptr)
    throw std::invalid_argument(
        "decode_armor_pose_output requires non-null tensor data");
  if (rows != kSinglePoseRows)
    throw std::invalid_argument(
        "single-model output must have 20 rows (4 box + 4 cls + 12 keypoint)");
  if (count <= 0)
    throw std::invalid_argument("single-model output must have N > 0 anchors");
  if (!std::isfinite(scale) || scale <= 0.0F)
    throw std::invalid_argument(
        "single-model decode scale must be positive and finite");

  ArmorDecodeResult result;
  std::vector<detail::Candidate> candidates;
  candidates.reserve(static_cast<std::size_t>(count));
  const auto at = [&](int row, std::int64_t col) {
    return data[row * count + col];
  };
  for (std::int64_t i = 0; i < count; ++i) {
    // 解耦契约：4 个通道 = [红, 蓝, 哨兵, 步兵]，各自是独立二分类概率。
    // 颜色取 p(红)/p(蓝) 的赢家，兵种取 p(哨兵)/p(步兵) 的赢家；
    // 候选置信度取两个赢家概率的较小值（两个问题都要有把握才算检出）。
    const float red = at(4, i);
    const float blue = at(5, i);
    const float sentry = at(6, i);
    const float infantry = at(7, i);
    if (!std::isfinite(red) || !std::isfinite(blue) ||
        !std::isfinite(sentry) || !std::isfinite(infantry)) {
      ++result.invalid; // 非有限类别分数：显式丢弃并计数
      continue;
    }
    const bool is_red = red >= blue;
    const bool is_sentry = sentry >= infantry;
    const float color_score = is_red ? red : blue;
    const float kind_score = is_sentry ? sentry : infantry;
    const float score = std::min(color_score, kind_score);
    const int cls = (is_red ? 0 : 2) + (is_sentry ? 0 : 1);
    if (score < detail::kConfidence) {
      ++result.below_threshold;
      continue;
    }
    const float cx = at(0, i), cy = at(1, i), w = at(2, i), h = at(3, i);
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) ||
        !std::isfinite(h) || w <= 0.0F || h <= 0.0F) {
      ++result.invalid; // 非有限坐标或坏框
      continue;
    }
    detail::Candidate candidate;
    candidate.box = {(cx - w / 2) / scale, (cy - h / 2) / scale, w / scale,
                     h / scale};
    candidate.score = score;
    candidate.cls = cls;
    candidate.color_score = color_score;
    candidate.color_margin = std::abs(red - blue);
    bool valid_points = true;
    for (int k = 0; k < 4; ++k) {
      const float x = at(4 + kSinglePoseClasses + 3 * k, i);
      const float y = at(5 + kSinglePoseClasses + 3 * k, i);
      const float visibility = at(6 + kSinglePoseClasses + 3 * k, i);
      if (!std::isfinite(x) || !std::isfinite(y) ||
          !std::isfinite(visibility))
        valid_points = false;
      candidate.points[k] = {x / scale, y / scale};
      candidate.visibility[k] = visibility;
    }
    if (!valid_points) {
      ++result.invalid;
      continue;
    }
    candidates.push_back(candidate);
  }

  const std::size_t before_nms = candidates.size();
  std::vector<detail::Candidate> kept = detail::suppress(std::move(candidates));
  result.candidates = kept.size();
  result.suppressed = before_nms - kept.size();
  for (const auto &candidate : kept) {
    // 与双模型一致：可见性不足的目标不进入 armors，只留在 candidates 计数里。
    if (std::any_of(candidate.visibility.begin(), candidate.visibility.end(),
                    [](float value) { return value < kArmorVisibilityThreshold; })) {
      ++result.low_visibility;
      continue;
    }
    // 非法类在这里抛出，不静默当成红哨兵（argmax 正常不会越界，作为兜底）。
    const ArmorClass armor_class = decode_armor_class(candidate.cls);
    ArmorDetection armor;
    armor.corners.assign(candidate.points.begin(), candidate.points.end());
    armor.color = armor_class.color;
    armor.id = armor_class.id;
    armor.color_confidence = candidate.color_score;
    armor.color_uncertain = candidate.color_margin < color_margin;
    armor.type = ArmorType::Small;
    armor.confidence = candidate.score;
    result.armors.push_back(std::move(armor));
  }
  return result;
}

class SingleDetector::Model {
public:
  struct Output {
    ArmorDecodeResult decode;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
  };

  Model(const std::string &path, int intra_op_threads, int width, int height,
        double color_margin)
      : env_(ORT_LOGGING_LEVEL_WARNING, "foray_single_detector"),
        session_(env_, path.c_str(), detail::session_options(intra_op_threads)),
        width_(width), height_(height), color_margin_(color_margin) {
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1)
      throw std::runtime_error("SingleDetector expects one input and one output");
    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
    // TypeInfo 必须活到读取形状之后；不能从临时 TypeInfo 留下悬空视图。
    const auto input_type = session_.GetInputTypeInfo(0);
    const auto output_type = session_.GetOutputTypeInfo(0);
    const auto input = input_type.GetTensorTypeAndShapeInfo();
    const auto output = output_type.GetTensorTypeAndShapeInfo();
    const auto input_shape = input.GetShape();
    const auto output_shape = output.GetShape();
    const bool input_ok =
        input.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        input_shape == std::vector<int64_t>({1, 3, height_, width_});
    const bool output_ok =
        output.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        output_shape.size() == 3 && output_shape[0] == 1 &&
        output_shape[1] == kSinglePoseRows && output_shape[2] > 0;
    if (!input_ok || !output_ok) {
      std::string reason = "SingleDetector model tensor contract mismatch: need "
                           "input [1,3," +
                           std::to_string(height_) + "," +
                           std::to_string(width_) +
                           "] float32 and output [1,20,N] float32";
      throw std::runtime_error(reason);
    }
  }

  Output run(std::vector<float> &input, float scale) {
    const std::array<int64_t, 4> input_shape{1, 3, height_, width_};
    if (input.size() !=
        static_cast<std::size_t>(3) * width_ * height_)
      throw std::runtime_error("SingleDetector input tensor size mismatch");
    auto memory =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor =
        Ort::Value::CreateTensor<float>(memory, input.data(), input.size(),
                                        input_shape.data(), input_shape.size());
    const char *input_name = input_name_.c_str();
    const char *output_name = output_name_.c_str();
    const auto inference_started = detail::Clock::now();
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, &input_name, &tensor,
                                1, &output_name, 1);
    const double inference_ms = detail::elapsed_ms(inference_started);
    const auto postprocess_started = detail::Clock::now();
    if (outputs.size() != 1 || !outputs[0].IsTensor())
      throw std::runtime_error("SingleDetector did not return one tensor");
    const auto info = outputs[0].GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        shape.size() != 3 || shape[0] != 1 ||
        shape[1] != kSinglePoseRows || shape[2] <= 0 ||
        info.GetElementCount() !=
            static_cast<std::size_t>(kSinglePoseRows * shape[2]))
      throw std::runtime_error("SingleDetector runtime output shape mismatch");
    const float *data = outputs[0].GetTensorData<float>();
    ArmorDecodeResult decode = decode_armor_pose_output(
        data, shape[1], shape[2], scale, color_margin_);
    return {std::move(decode), inference_ms,
            detail::elapsed_ms(postprocess_started)};
  }

private:
  Ort::Env env_;
  Ort::Session session_;
  int width_;
  int height_;
  double color_margin_ = 0.2;
  std::string input_name_, output_name_;
};

SingleDetector::SingleDetector(const std::string &model_path,
                               int intra_op_threads, int side,
                               double color_margin)
    : SingleDetector(model_path, intra_op_threads, side, side, color_margin) {}

SingleDetector::SingleDetector(const std::string &model_path,
                               int intra_op_threads, int width, int height,
                               double color_margin)
    : width_(width), height_(height), color_margin_(color_margin) {
  if (width <= 0 || height <= 0)
    throw std::invalid_argument(
        "SingleDetector input width/height must be positive");
  if (!std::isfinite(color_margin) || color_margin < 0.0)
    throw std::invalid_argument(
        "SingleDetector color_margin must be finite and nonnegative");
  model_ = std::make_unique<Model>(model_path, intra_op_threads, width, height,
                                   color_margin);
}

SingleDetector::~SingleDetector() = default;

SingleDetector::Frame SingleDetector::detect(const cv::Mat &bgr_image) {
  const auto started = detail::Clock::now();
  if (bgr_image.empty() || bgr_image.type() != CV_8UC3)
    throw std::invalid_argument(
        "SingleDetector requires a nonempty CV_8UC3 BGR image");
  float scale = 0.0F;
  std::vector<float> input =
      detail::prepare(bgr_image, scale, width_, height_);
  Frame frame;
  frame.timing.preprocess_ms = detail::elapsed_ms(started);
  Model::Output output = model_->run(input, scale);
  frame.timing.inference_ms = output.inference_ms;
  frame.timing.postprocess_ms = output.postprocess_ms;
  frame.armors = std::move(output.decode.armors);
  frame.candidates = output.decode.candidates;
  frame.suppressed = output.decode.suppressed;
  frame.low_visibility = output.decode.low_visibility;
  frame.below_threshold = output.decode.below_threshold;
  frame.invalid = output.decode.invalid;
  frame.timing.total_ms = detail::elapsed_ms(started);
  return frame;
}

} // namespace diesel_vision_frontend
