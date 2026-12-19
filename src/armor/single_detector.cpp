#include "diesel_vision_frontend/armor/single_detector.hpp"

#include <onnxruntime_cxx_api.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace diesel_vision_frontend {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin)
      .count();
}

struct Candidate {
  cv::Rect2f box;
  float score = 0.0F;
  int kind = 0; // 0 哨兵 1 步兵 2 重装
  ArmorColor color = ArmorColor::Blue;
  std::array<cv::Point2f, 4> corners{};
};

/// 已知模型契约的输出通道数：
///   20 = 4 框 + 4 分类（红/蓝/哨兵/步兵）+ 12 关键点（旧权重）；
///   21 = 4 框 + 5 分类（红/蓝/哨兵/步兵/重装）+ 12 关键点。
constexpr std::int64_t kOutputChannelsLegacy = 20;
constexpr std::int64_t kOutputChannelsWithHeavy = 21;

/// 形状转文本，只用于报错与 WARN（`[1, 21, 84]`）。
std::string describe_shape(const std::vector<std::int64_t> &dims) {
  std::string text = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (i != 0)
      text += ", ";
    text += std::to_string(dims[i]);
  }
  text += "]";
  return text;
}

/// 角点可见度阈值：沿用旧双模型链路的既有口径——dual_detector.cpp 里
/// 「任一 vis < 0.5 就整块丢弃」；侧板/出画面/被遮挡时角点会被盖住，硬送
/// PnP 会把位姿带偏。当前不做遮挡降级策略，先按不可信整体拒绝。
constexpr float kMinKeypointVisibility = 0.5F;

float overlap(const cv::Rect2f &a, const cv::Rect2f &b) {
  const float area = (a & b).area();
  const float total = a.area() + b.area() - area;
  return total > 0.0F ? area / total : 0.0F;
}

std::vector<Candidate> suppress(std::vector<Candidate> candidates, float iou) {
  std::sort(
      candidates.begin(), candidates.end(),
      [](const Candidate &a, const Candidate &b) { return a.score > b.score; });
  std::vector<Candidate> kept;
  for (const auto &candidate : candidates) {
    const bool duplicate =
        std::any_of(kept.begin(), kept.end(), [&](const Candidate &prior) {
          return overlap(candidate.box, prior.box) > iou;
        });
    if (!duplicate)
      kept.push_back(candidate);
  }
  return kept;
}

/// 居中 letterbox：按已经校验过的几何等比缩放到画布内，空白填 114，再转
/// RGB、归一化。调用方必须先过 detail::plan_letterbox 并检查 fit.ok。
std::vector<float> prepare(const cv::Mat &bgr, const detail::LetterboxFit &fit,
                           int canvas_w, int canvas_h) {
  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(fit.content_w, fit.content_h));
  cv::Mat canvas(canvas_h, canvas_w, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(
      canvas(cv::Rect(fit.pad_x, fit.pad_y, fit.content_w, fit.content_h)));
  cv::Mat rgb;
  cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
  std::vector<float> tensor(static_cast<std::size_t>(3) * canvas_w * canvas_h);
  const std::size_t plane = static_cast<std::size_t>(canvas_w) * canvas_h;
  float *r = tensor.data();
  float *g = r + plane;
  float *b = g + plane;
  for (int y = 0; y < canvas_h; ++y) {
    const auto *row = rgb.ptr<cv::Vec3b>(y);
    const std::size_t offset = static_cast<std::size_t>(y) * canvas_w;
    for (int x = 0; x < canvas_w; ++x) {
      r[offset + x] = row[x][0] / 255.0F;
      g[offset + x] = row[x][1] / 255.0F;
      b[offset + x] = row[x][2] / 255.0F;
    }
  }
  return tensor;
}

} // namespace

namespace detail {

LetterboxFit plan_letterbox(int frame_w, int frame_h, int canvas_w,
                            int canvas_h) {
  LetterboxFit fit;
  // 退化输入直接拒绝：0 宽/0 高既不能做除数，也只会算出 inf/NaN。
  if (frame_w <= 0 || frame_h <= 0 || canvas_w <= 0 || canvas_h <= 0)
    return fit;
  fit.scale = std::min(static_cast<double>(canvas_w) / frame_w,
                       static_cast<double>(canvas_h) / frame_h);
  if (!std::isfinite(fit.scale) || !(fit.scale > 0.0))
    return fit;
  // lround 的舍入可能让内容尺寸比画布多 1 像素，夹回去以免 copyTo 越界。
  fit.content_w =
      std::min(static_cast<int>(std::lround(frame_w * fit.scale)), canvas_w);
  fit.content_h =
      std::min(static_cast<int>(std::lround(frame_h * fit.scale)), canvas_h);
  if (fit.content_w <= 0 || fit.content_h <= 0)
    return fit;
  fit.pad_x = (canvas_w - fit.content_w) / 2;
  fit.pad_y = (canvas_h - fit.content_h) / 2;
  fit.ok = true;
  return fit;
}

OutputLayout detect_output_layout(const std::vector<std::int64_t> &dims) {
  OutputLayout layout;
  if (dims.size() != 3)
    return layout;
  // 只认已知模型契约的 20/21 通道。不再用 dims[1] <= 32 猜方向：channel-last 的
  // N 若恰好 <= 32 会被猜成 channel-first，N == 20 时甚至能骗过 "rows == 20"
  // 检查，把布局错误静默放过去。
  const auto is_channel_count = [](std::int64_t value) {
    return value == kOutputChannelsLegacy || value == kOutputChannelsWithHeavy;
  };
  const bool first_is_channels = is_channel_count(dims[1]);
  const bool last_is_channels = is_channel_count(dims[2]);
  if (!first_is_channels && !last_is_channels)
    return layout; // 两者都不是 20/21：不满足契约，调用方必须报错
  layout.ambiguous = first_is_channels && last_is_channels;
  // 歧义（N == 20/21）时按训练契约取 channel-first：[1, 20/21, N]。
  layout.channel_first = first_is_channels;
  layout.rows = static_cast<int>(layout.channel_first ? dims[1] : dims[2]);
  const std::int64_t candidate_count = layout.channel_first ? dims[2] : dims[1];
  if (candidate_count < 0 || candidate_count > std::numeric_limits<int>::max())
    return layout; // 候选数越界：形状不可信，按未命中契约处理
  layout.count = static_cast<int>(candidate_count);
  layout.ok = true;
  return layout;
}

std::vector<ArmorDetection>
decode_pose_output(const float *data, int rows, int count, bool channel_first,
                   double scale, int pad_x, int pad_y, float conf_thres,
                   float iou_thres, float color_margin, bool confirm_color) {
  if (rows != kOutputChannelsLegacy && rows != kOutputChannelsWithHeavy)
    throw std::invalid_argument(
        "decode_pose_output expects 20 (legacy) or 21 (heavy) output channels");
  const bool has_heavy = rows == kOutputChannelsWithHeavy;
  const int keypoint_base = rows - 12; // 20 -> 8, 21 -> 9
  auto at = [&](int channel, int index) {
    return channel_first ? data[channel * count + index]
                         : data[index * rows + channel];
  };
  std::vector<Candidate> candidates;
  for (int i = 0; i < count; ++i) {
    // 解耦头（实测确认，非联合四类）：ch4=红 ch5=蓝 为颜色分支；ch6=哨兵
    // ch7=步兵（+ch8=重装，仅 21 通道契约）为兵种分支。每帧一个颜色通道 +
    // 一个兵种通道同时高；联合 argmax 会把红步兵判成哨兵。
    const float red = at(4, i);
    const float blue = at(5, i);
    const float sentry = at(6, i);
    const float infantry = at(7, i);
    const float heavy = has_heavy ? at(8, i) : 0.0F;
    // 先判有限性再比阈值（issue #7 P1.1）：NaN 显式拒绝。
    if (!std::isfinite(red) || !std::isfinite(blue) || !std::isfinite(sentry) ||
        !std::isfinite(infantry) || (has_heavy && !std::isfinite(heavy)))
      continue;
    const float color_score = std::max(red, blue);
    const float kind_score = std::max(sentry, std::max(infantry, heavy));
    const float score = std::min(color_score, kind_score);
    if (score < conf_thres)
      continue;
    Candidate candidate;
    candidate.score = score;
    // 当前模型高分颜色仍会错；只有独立验收后显式打开颜色确认（confirm_color）。
    candidate.color = !confirm_color || std::abs(red - blue) < color_margin
                          ? ArmorColor::Unknown
                          : (red >= blue ? ArmorColor::Red : ArmorColor::Blue);
    // 兵种分支：20 通道契约 ch6 哨兵 / ch7 步兵；21 通道再含 ch8 重装。
    // 逐通道 argmax（平局沿用哨兵 >= 步兵的既有口径）。
    candidate.kind = 0;
    float best_kind = sentry;
    if (infantry > best_kind) {
      best_kind = infantry;
      candidate.kind = 1;
    }
    if (has_heavy && heavy > best_kind)
      candidate.kind = 2;
    const float cx = static_cast<float>((at(0, i) - pad_x) / scale);
    const float cy = static_cast<float>((at(1, i) - pad_y) / scale);
    const float w = static_cast<float>(at(2, i) / scale);
    const float h = static_cast<float>(at(3, i) / scale);
    // 坏框（非有限/非正宽高）按非法拒绝，不静默降级。
    if (!std::isfinite(cx) || !std::isfinite(cy) || !(w > 0.0F) || !(h > 0.0F))
      continue;
    candidate.box = cv::Rect2f(cx - w / 2.0F, cy - h / 2.0F, w, h);
    // 每个关键点三通道 (x, y, vis)：
    //   * x/y 逐个查有限性——NaN/Inf 坐标一旦进 Observation.corners，下游 PnP
    //     与跟踪都会拿到脏数据，按非法候选整体拒绝，不 clamp、不置 0；
    //   * vis 是训练侧给的可见度，之前整条被忽略，遮挡角点照样送 PnP；现在
    //     任一 vis < kMinKeypointVisibility 即丢候选（vis 非有限同样丢）。
    bool corners_usable = true;
    for (int k = 0; k < 4; ++k) {
      const float x =
          static_cast<float>((at(keypoint_base + 3 * k, i) - pad_x) / scale);
      const float y = static_cast<float>(
          (at(keypoint_base + 3 * k + 1, i) - pad_y) / scale);
      const float vis = at(keypoint_base + 3 * k + 2, i);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(vis) ||
          vis < kMinKeypointVisibility) {
        corners_usable = false;
        break;
      }
      candidate.corners[k] = cv::Point2f(x, y);
    }
    if (!corners_usable)
      continue;
    candidates.push_back(candidate);
  }
  std::vector<ArmorDetection> armors;
  for (const auto &candidate : suppress(std::move(candidates), iou_thres)) {
    ArmorDetection armor;
    armor.corners.assign(candidate.corners.begin(), candidate.corners.end());
    armor.id = candidate.kind;
    armor.confidence = candidate.score;
    armor.color = candidate.color;
    armors.push_back(armor);
  }
  return armors;
}

} // namespace detail

class SingleDetector::Impl {
public:
  explicit Impl(const SingleDetectorOptions &options)
      : env_(ORT_LOGGING_LEVEL_WARNING, "diesel_single_detector"),
        session_(env_, options.model.c_str(),
                 make_options(options.intra_op_threads)),
        input_w_(options.input_w), input_h_(options.input_h),
        conf_(options.conf_thres), iou_(options.iou_thres),
        color_margin_(options.color_margin),
        confirm_color_(options.confirm_color) {
    Ort::AllocatorWithDefaultOptions allocator;
    const auto name = session_.GetInputNameAllocated(0, allocator);
    input_name_ = name.get();
    const auto shape =
        session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() == 4 && shape[2] > 0 && shape[3] > 0) {
      input_h_ = static_cast<int>(shape[2]);
      input_w_ = static_cast<int>(shape[3]);
    }
  }

  Frame run(const cv::Mat &bgr) {
    Frame frame;
    // 空帧不是可推理输入：不除零、不 lround(inf)，直接返回空 Frame。
    if (bgr.empty() || bgr.cols <= 0 || bgr.rows <= 0) {
      if (!warned_empty_frame_) {
        warned_empty_frame_ = true;
        std::cerr << "[single_detector][WARN] 收到空帧（cols=" << bgr.cols
                  << " rows=" << bgr.rows << "），跳过推理，返回空 Frame\n";
      }
      return frame;
    }
    const detail::LetterboxFit fit =
        detail::plan_letterbox(bgr.cols, bgr.rows, input_w_, input_h_);
    if (!fit.ok) {
      if (!warned_empty_frame_) {
        warned_empty_frame_ = true;
        std::cerr << "[single_detector][WARN] 帧 " << bgr.cols << "x"
                  << bgr.rows << " 与画布 " << input_w_ << "x" << input_h_
                  << " 无法构成合法 letterbox，跳过推理，返回空 Frame\n";
      }
      return frame;
    }
    const double scale = fit.scale;
    const int pad_x = fit.pad_x;
    const int pad_y = fit.pad_y;
    const auto begin = Clock::now();
    std::vector<float> tensor = prepare(bgr, fit, input_w_, input_h_);
    const std::array<int64_t, 4> shape{1, 3, input_h_, input_w_};
    Ort::MemoryInfo info =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input = Ort::Value::CreateTensor<float>(
        info, tensor.data(), tensor.size(), shape.data(), shape.size());
    const char *names[] = {input_name_.c_str()};
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, names, &input, 1,
                                output_names_.data(), output_names_.size());
    frame.inference_ms = elapsed_ms(begin);
    const auto post = Clock::now();
    const auto info_out = outputs[0].GetTensorTypeAndShapeInfo();
    const auto dims = info_out.GetShape();
    if (dims.size() != 3)
      throw std::runtime_error("single detector expects a 3-D output");
    // 布局按 20/21 通道显式判定：channel-first = [1, rows, N]，channel-last =
    // [1, N, rows]。两个维度都不是 20/21 就报错，不用 <= 32 猜、也不静默通过。
    const detail::OutputLayout layout = detail::detect_output_layout(dims);
    if (!layout.ok)
      throw std::runtime_error(
          "single detector model contract: expected 20 or 21 output channels "
          "(20 = 4 box + 4 class + 12 keypoint; 21 = 4 box + 5 class + 12 "
          "keypoint) "
          "in dims[1] or dims[2], got " +
          describe_shape(dims));
    if (layout.ambiguous && !warned_ambiguous_layout_) {
      // N == 20/21 时两种布局在形状上不可区分：按训练契约取 channel-first，
      // 但要说清楚，别让换了权重的人以为已经核对过。
      warned_ambiguous_layout_ = true;
      std::cerr << "[single_detector][WARN] 输出形状 " << describe_shape(dims)
                << " 的 dims[1] 与 dims[2] "
                   "都是合法通道数（20/21），布局有歧义；按训练契约取"
                   " channel-first（[1, rows, N]）解码\n";
    }
    const bool channel_first = layout.channel_first;
    const int rows = layout.rows;
    const int count = layout.count;
    frame.armors = detail::decode_pose_output(
        outputs[0].GetTensorData<float>(), rows, count, channel_first, scale,
        pad_x, pad_y, conf_, iou_, color_margin_, confirm_color_);
    frame.postprocess_ms = elapsed_ms(post);
    frame.pose_candidates = frame.armors.size();
    frame.pattern_candidates = 0;
    frame.timing.total_ms = frame.inference_ms + frame.postprocess_ms;
    return frame;
  }

private:
  static Ort::SessionOptions make_options(int threads) {
    Ort::SessionOptions options;
    if (threads > 0)
      options.SetIntraOpNumThreads(threads);
    return options;
  }

  Ort::Env env_;
  Ort::Session session_;
  std::string input_name_;
  std::vector<const char *> output_names_{"output0"};
  int input_w_;
  int input_h_;
  float conf_;
  float iou_;
  float color_margin_;
  bool confirm_color_;
  bool warned_empty_frame_ = false;
  bool warned_ambiguous_layout_ = false;
};

SingleDetector::SingleDetector(const SingleDetectorOptions &options)
    : impl_(std::make_unique<Impl>(options)) {}

SingleDetector::~SingleDetector() = default;

SingleDetector::Frame SingleDetector::detect(const cv::Mat &bgr_image) {
  return impl_->run(bgr_image);
}

} // namespace diesel_vision_frontend
