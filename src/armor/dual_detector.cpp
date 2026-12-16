#include "diesel_vision_frontend/armor/dual_detector.hpp"

#include <onnxruntime_cxx_api.h>
#include <opencv2/imgproc.hpp>

// 旧链路实现单元：本 TU 必须引用自身已标 [[deprecated]] 的类型
// （DualDetector / ArmorObservation / VisionFrameResult），此处在**本文件**内
// 压掉 -Wdeprecated-declarations，不全局关闭告警。
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <sstream>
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

namespace {

constexpr float kConfidence = 0.25F;
constexpr float kNmsIou = 0.5F;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin)
      .count();
}

Ort::SessionOptions session_options(int intra_op_threads) {
  if (intra_op_threads < 0)
    throw std::invalid_argument("intra_op_threads must be nonnegative");
  Ort::SessionOptions options;
  if (intra_op_threads > 0)
    options.SetIntraOpNumThreads(intra_op_threads);
  return options;
}

struct Candidate {
  cv::Rect2f box;
  float score = 0.0F;
  int cls = -1;
  std::array<cv::Point2f, 4> points{};
  std::array<float, 4> visibility{};
};

float overlap(const cv::Rect2f &a, const cv::Rect2f &b) {
  const float area = (a & b).area();
  const float total = a.area() + b.area() - area;
  return total > 0.0F ? area / total : 0.0F;
}

std::vector<Candidate> suppress(std::vector<Candidate> candidates) {
  std::sort(
      candidates.begin(), candidates.end(),
      [](const Candidate &a, const Candidate &b) { return a.score > b.score; });
  std::vector<Candidate> kept;
  for (const auto &candidate : candidates) {
    const bool duplicate =
        std::any_of(kept.begin(), kept.end(), [&](const Candidate &prior) {
          return overlap(candidate.box, prior.box) > kNmsIou;
        });
    if (!duplicate)
      kept.push_back(candidate);
  }
  return kept;
}

/// 预处理：按档案几何缩放到 content_w×content_h，居中放进画布，再归一化。
/// 画布尺寸由权重张量决定（>= 档案 model.input_*）；多出来的行列保持 114 灰。
std::vector<float> prepare(const cv::Mat &bgr, const LetterboxPlan &plan,
                           int canvas_w, int canvas_h) {
  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(plan.content_w, plan.content_h));
  cv::Mat canvas(canvas_h, canvas_w, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(
      canvas(cv::Rect(plan.pad_x, plan.pad_y, resized.cols, resized.rows)));
  cv::Mat rgb;
  cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
  std::vector<float> tensor(static_cast<std::size_t>(3) * canvas_w * canvas_h);
  const std::size_t plane = static_cast<std::size_t>(canvas_w) * canvas_h;
  float *red = tensor.data();
  float *green = red + plane;
  float *blue = green + plane;
  for (int y = 0; y < canvas_h; ++y) {
    const auto *row = rgb.ptr<cv::Vec3b>(y);
    const std::size_t offset = static_cast<std::size_t>(y) * canvas_w;
    for (int x = 0; x < canvas_w; ++x) {
      red[offset + x] = row[x][0] / 255.0F;
      green[offset + x] = row[x][1] / 255.0F;
      blue[offset + x] = row[x][2] / 255.0F;
    }
  }
  return tensor;
}

} // namespace

class DualDetector::Model {
public:
  struct Output {
    std::vector<Candidate> candidates;
    double inference_ms = 0.0;
    double postprocess_ms = 0.0;
  };

  Model(const std::string &path, int rows, int intra_op_threads,
        const LetterboxGeometry &geometry, const char *label)
      : env_(ORT_LOGGING_LEVEL_WARNING, "diesel_dual_detector"),
        session_(env_, path.c_str(), session_options(intra_op_threads)),
        rows_(rows), label_(label) {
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
    const auto input_shape = input.GetShape();
    const auto shape = output.GetShape();
    if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        input_shape.size() != 4 || input_shape[0] != 1 || input_shape[1] != 3 ||
        input_shape[2] <= 0 || input_shape[3] <= 0) {
      throw std::runtime_error("DualDetector model tensor contract mismatch");
    }
    canvas_h_ = static_cast<int>(input_shape[2]);
    canvas_w_ = static_cast<int>(input_shape[3]);
    if (output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        shape.size() != 3 || shape[0] != 1 || shape[1] != rows_ ||
        shape[2] <= 0)
      throw std::runtime_error("DualDetector model tensor contract mismatch");
    // 档案的 letterbox 输入区域必须放得进权重画布，否则就是拿错权重/档案。
    if (geometry.input_w > canvas_w_ || geometry.input_h > canvas_h_) {
      std::ostringstream out;
      out << "DualDetector " << label_ << " letterbox input "
          << geometry.input_w << "x" << geometry.input_h << " 放不进权重画布 "
          << canvas_w_ << "x" << canvas_h_
          << "（核对 model.input_w/h 或换成匹配的权重）";
      throw std::invalid_argument(out.str());
    }
    if (geometry.input_w != canvas_w_ || geometry.input_h != canvas_h_) {
      std::cerr << "[detect][WARN] " << label_ << " 权重画布 " << canvas_w_
                << "x" << canvas_h_ << " 与档案 model.input "
                << geometry.input_w << "x" << geometry.input_h
                << " 不一致：letterbox 内容按档案放置，多出的行列仍为 114 "
                   "填充；换匹配权重后自动一致\n";
    }
  }

  int canvas_width() const { return canvas_w_; }
  int canvas_height() const { return canvas_h_; }

  Output run(std::vector<float> &input, const LetterboxPlan &plan) {
    const std::array<int64_t, 4> input_shape{1, 3, canvas_h_, canvas_w_};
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
    // 去 letterbox：先减档案几何的 padding 再除 scale（pad=0
    // 时与旧实现逐位相同）。
    const float scale = static_cast<float>(plan.scale);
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
      candidate.box = {plan.to_image_x(cx - w / 2), plan.to_image_y(cy - h / 2),
                       w / scale, h / scale};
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
          candidate.points[k] = {plan.to_image_x(x), plan.to_image_y(y)};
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
  int canvas_w_ = 0;
  int canvas_h_ = 0;
  std::string label_;
};

DualDetector::DualDetector(const DualDetectorOptions &options)
    : pose_(std::make_unique<Model>(options.pose_model, 18,
                                    options.intra_op_threads,
                                    options.pose_geometry, "pose")),
      pattern_(std::make_unique<Model>(options.pattern_model, 6,
                                       options.intra_op_threads,
                                       options.pattern_geometry, "pattern")),
      pose_geometry_(options.pose_geometry),
      pattern_geometry_(options.pattern_geometry) {
  if (!pose_geometry_.valid() || !pattern_geometry_.valid())
    throw std::invalid_argument("DualDetector input sides must be positive");
}

DualDetector::DualDetector(const std::string &color_pose_model,
                           const std::string &pattern_model,
                           int intra_op_threads, int pose_side,
                           int pattern_side)
    : DualDetector([&] {
        DualDetectorOptions options;
        options.pose_model = color_pose_model;
        options.pattern_model = pattern_model;
        options.intra_op_threads = intra_op_threads;
        options.pose_geometry = legacy_letterbox(pose_side);
        options.pattern_geometry = legacy_letterbox(pattern_side);
        return options;
      }()) {}

DualDetector::~DualDetector() = default;

DualDetector::Frame DualDetector::detect(const cv::Mat &bgr_image) {
  const auto started = Clock::now();
  if (bgr_image.empty() || bgr_image.type() != CV_8UC3)
    throw std::invalid_argument(
        "DualDetector requires a nonempty CV_8UC3 BGR image");
  const LetterboxPlan pose_plan =
      pose_geometry_.resolve(bgr_image.cols, bgr_image.rows);
  const LetterboxPlan pattern_plan =
      pattern_geometry_.resolve(bgr_image.cols, bgr_image.rows);
  if (!(pose_plan.scale > 0.0) || !(pattern_plan.scale > 0.0))
    throw std::invalid_argument("DualDetector letterbox scale is degenerate");
  if (!plan_logged_) {
    plan_logged_ = true;
    std::cerr << "[detect] frame " << bgr_image.cols << "x" << bgr_image.rows
              << " pose " << pose_plan.describe()
              << " canvas=" << pose_->canvas_width() << "x"
              << pose_->canvas_height();
    if (pose_plan != pattern_plan ||
        pose_->canvas_width() != pattern_->canvas_width())
      std::cerr << " pattern " << pattern_plan.describe()
                << " canvas=" << pattern_->canvas_width() << "x"
                << pattern_->canvas_height();
    std::cerr << "\n";
  }
  if (pose_plan.pad_x + pose_plan.content_w > pose_->canvas_width() ||
      pose_plan.pad_y + pose_plan.content_h > pose_->canvas_height() ||
      pattern_plan.pad_x + pattern_plan.content_w > pattern_->canvas_width() ||
      pattern_plan.pad_y + pattern_plan.content_h > pattern_->canvas_height())
    throw std::invalid_argument(
        "DualDetector letterbox content does not fit the model canvas");
  // 两个模型几何相同（含画布）才共用一次预处理；不同则各自预处理（多约 1-2ms）
  // 两次输出都按各自 scale/pad 映射回原图像素坐标，配对契约不受影响。
  const bool share_preprocess =
      pose_plan == pattern_plan &&
      pose_->canvas_width() == pattern_->canvas_width() &&
      pose_->canvas_height() == pattern_->canvas_height();
  std::vector<float> input;
  std::vector<float> pattern_input;
  if (share_preprocess) {
    input = prepare(bgr_image, pose_plan, pose_->canvas_width(),
                    pose_->canvas_height());
  } else {
    input = prepare(bgr_image, pose_plan, pose_->canvas_width(),
                    pose_->canvas_height());
    pattern_input = prepare(bgr_image, pattern_plan, pattern_->canvas_width(),
                            pattern_->canvas_height());
  }
  DualDetector::Frame frame;
  frame.pose_plan = pose_plan;
  frame.pattern_plan = pattern_plan;
  frame.timing.preprocess_ms = elapsed_ms(started);
  // 两个独立 Session 可并行推理。input 在两个任务完成前保持有效；
  // future.get() 还会把模型异常带回调用线程，避免静默丢帧。
  auto pattern_task = std::async(std::launch::async, [&] {
    return pattern_->run(share_preprocess ? input : pattern_input,
                         pattern_plan);
  });
  const auto pose_output = pose_->run(input, pose_plan);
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
