#include "diesel_vision_frontend/armor/single_detector.hpp"

#include <onnxruntime_cxx_api.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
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
  int kind = 0; // 0 哨兵 1 步兵
  ArmorColor color = ArmorColor::Blue;
  std::array<cv::Point2f, 4> corners{};
};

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

std::vector<ArmorDetection>
decode_pose_output(const float *data, int rows, int count, bool channel_first,
                   double scale, int pad_x, int pad_y, float conf_thres,
                   float iou_thres, float color_margin, bool confirm_color) {
  auto at = [&](int channel, int index) {
    return channel_first ? data[channel * count + index]
                         : data[index * rows + channel];
  };
  std::vector<Candidate> candidates;
  for (int i = 0; i < count; ++i) {
    // 解耦头（实测确认，非联合四类）：ch4=红 ch5=蓝 为颜色分支，ch6=哨兵
    // ch7=步兵 为兵种分支。 每帧一个颜色通道 + 一个兵种通道同时高；联合 argmax
    // 会把红步兵误判成哨兵。
    const float red = at(4, i);
    const float blue = at(5, i);
    const float sentry = at(6, i);
    const float infantry = at(7, i);
    // 先判有限性再比阈值（issue #7 P1.1）：NaN 显式拒绝。
    if (!std::isfinite(red) || !std::isfinite(blue) || !std::isfinite(sentry) ||
        !std::isfinite(infantry))
      continue;
    const float color_score = std::max(red, blue);
    const float kind_score = std::max(sentry, infantry);
    const float score = std::min(color_score, kind_score);
    if (score < conf_thres)
      continue;
    Candidate candidate;
    candidate.score = score;
    // 当前模型高分颜色仍会错；只有独立验收后显式打开颜色确认（confirm_color）。
    candidate.color = !confirm_color || std::abs(red - blue) < color_margin
                          ? ArmorColor::Unknown
                          : (red >= blue ? ArmorColor::Red : ArmorColor::Blue);
    // 兵种分支当前只有 sentry(ch6)/infantry(ch7) 两个通道，所以这里必然落在
    // 0 哨兵 / 1 步兵。重装/英雄（target_type=2）需要重训模型把兵种分支扩成
    // 三通道后再改这里；契约见 observation.hpp 的 target_type 注释。
    candidate.kind = sentry >= infantry ? 0 : 1;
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
      const float x = static_cast<float>((at(8 + 3 * k, i) - pad_x) / scale);
      const float y = static_cast<float>((at(9 + 3 * k, i) - pad_y) / scale);
      const float vis = at(10 + 3 * k, i);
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
    // 模型不输出板规格，检测侧恒为 Small；ArmorType::Big 目前无来源（见
    // observation.hpp），保留枚举只为将来扩展，不改这里的赋值口径。
    armor.type = ArmorType::Small;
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
    const bool channel_first = dims[1] <= 32;
    const int rows = static_cast<int>(channel_first ? dims[1] : dims[2]);
    const int count = static_cast<int>(channel_first ? dims[2] : dims[1]);
    // 模型契约检查：本前端按 20 行（4框+4类别+12关键点）解码；换权重输出布局
    // 形状检查；类别语义另按已验收权重的联合四类契约解码。
    if (rows != 20)
      throw std::runtime_error(
          "single detector model contract: expected 20 output rows "
          "(4 box + 4 class + 12 keypoint), got " +
          std::to_string(rows));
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
};

SingleDetector::SingleDetector(const SingleDetectorOptions &options)
    : impl_(std::make_unique<Impl>(options)) {}

SingleDetector::~SingleDetector() = default;

SingleDetector::Frame SingleDetector::detect(const cv::Mat &bgr_image) {
  return impl_->run(bgr_image);
}

} // namespace diesel_vision_frontend
