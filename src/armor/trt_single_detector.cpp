#include "diesel_vision_frontend/armor/trt_single_detector.hpp"

#include <chrono>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#ifdef DIESEL_VISION_HAVE_TENSORRT
#include <NvInfer.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime_api.h>
#include <fstream>
#include <vector>
#endif

namespace diesel_vision_frontend {

#ifdef DIESEL_VISION_HAVE_TENSORRT
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point begin) {
  return std::chrono::duration<double, std::milli>(Clock::now() - begin)
      .count();
}

class Logger : public nvinfer1::ILogger {
  void log(Severity severity, const char *msg) noexcept override {
    if (severity <= Severity::kWARNING)
      std::fprintf(stderr, "[TRT] %s\n", msg);
  }
} g_logger;

#define DIESEL_CUDA_CHECK(call)                                                \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess)                                                  \
      throw std::runtime_error(std::string("CUDA error: ") +                   \
                               cudaGetErrorString(err__));                     \
  } while (0)

} // namespace

class TrtSingleDetector::Impl {
public:
  explicit Impl(const TrtSingleDetectorOptions &options)
      : conf_(options.conf_thres), iou_(options.iou_thres),
        color_margin_(options.color_margin),
        confirm_color_(options.confirm_color),
        use_graph_(options.use_cuda_graph) {
    if (options.engine.empty())
      throw std::invalid_argument("TensorRT engine path required");
    if (options.input_w <= 0 || options.input_h <= 0)
      throw std::invalid_argument("TensorRT input size must be positive");
    if (!std::isfinite(options.conf_thres) ||
        !std::isfinite(options.iou_thres) ||
        !std::isfinite(options.color_margin))
      throw std::invalid_argument("TensorRT thresholds must be finite");

    std::ifstream file(options.engine, std::ios::binary);
    if (!file)
      throw std::runtime_error("cannot open TensorRT engine: " +
                               options.engine);
    std::vector<char> blob((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    runtime_ = nvinfer1::createInferRuntime(g_logger);
    if (!runtime_)
      throw std::runtime_error("createInferRuntime failed");
    engine_ = runtime_->deserializeCudaEngine(blob.data(), blob.size());
    if (!engine_)
      throw std::runtime_error("deserializeCudaEngine failed");
    context_ = engine_->createExecutionContext();
    if (!context_)
      throw std::runtime_error("createExecutionContext failed");

    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
      const char *name = engine_->getIOTensorName(i);
      if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        input_name_ = name;
      else
        output_name_ = name;
    }
    if (input_name_.empty() || output_name_.empty())
      throw std::runtime_error(
          "TensorRT engine must have one input and one output tensor");

    input_w_ = options.input_w;
    input_h_ = options.input_h;
    bool dynamic_input = false;
    const auto input_dims = engine_->getTensorShape(input_name_.c_str());
    if (input_dims.nbDims == 4) {
      if (input_dims.d[0] > 0 && input_dims.d[0] != 1)
        throw std::runtime_error("TensorRT input batch must be 1");
      if (input_dims.d[1] > 0 && input_dims.d[1] != 3)
        throw std::runtime_error("TensorRT input must have 3 channels");
      if (input_dims.d[2] > 0)
        input_h_ = static_cast<int>(input_dims.d[2]);
      else
        dynamic_input = true;
      if (input_dims.d[3] > 0)
        input_w_ = static_cast<int>(input_dims.d[3]);
      else
        dynamic_input = true;
    } else {
      throw std::runtime_error("TensorRT input must be [1,3,H,W]");
    }
    if (input_w_ <= 0 || input_h_ <= 0)
      throw std::runtime_error("TensorRT input dimensions must be positive");
    if (dynamic_input &&
        !context_->setInputShape(input_name_.c_str(),
                                 nvinfer1::Dims4{1, 3, input_h_, input_w_}))
      throw std::runtime_error("setInputShape failed");

    const auto output_dims = context_->getTensorShape(output_name_.c_str());
    if (output_dims.nbDims != 3)
      throw std::runtime_error(
          "TensorRT output must be 3-D [1, rows, N] or [1, N, rows]");
    const std::vector<std::int64_t> dims{output_dims.d[0], output_dims.d[1],
                                         output_dims.d[2]};
    const detail::OutputLayout layout = detail::detect_output_layout(dims);
    if (!layout.ok)
      throw std::runtime_error("TensorRT output must have 20 or 21 channels");
    rows_ = layout.rows;
    count_ = layout.count;
    channel_first_ = layout.channel_first;

    in_bytes_ =
        static_cast<std::size_t>(3) * input_w_ * input_h_ * sizeof(float);
    out_bytes_ = static_cast<std::size_t>(rows_) * count_ * sizeof(float);
    DIESEL_CUDA_CHECK(cudaMalloc(&device_in_, in_bytes_));
    DIESEL_CUDA_CHECK(cudaMalloc(&device_out_, out_bytes_));
    context_->setTensorAddress(input_name_.c_str(), device_in_);
    context_->setTensorAddress(output_name_.c_str(), device_out_);
    DIESEL_CUDA_CHECK(
        cudaMallocHost(reinterpret_cast<void **>(&host_in_), in_bytes_));
    DIESEL_CUDA_CHECK(
        cudaMallocHost(reinterpret_cast<void **>(&host_out_), out_bytes_));
    DIESEL_CUDA_CHECK(cudaStreamCreate(&stream_));

    std::memset(host_in_, 0, in_bytes_);
    for (int i = 0; i < std::max(1, options.warmup); ++i) {
      DIESEL_CUDA_CHECK(cudaMemcpyAsync(device_in_, host_in_, in_bytes_,
                                        cudaMemcpyHostToDevice, stream_));
      if (!context_->enqueueV3(stream_))
        throw std::runtime_error("enqueueV3 failed during warmup");
      DIESEL_CUDA_CHECK(cudaMemcpyAsync(host_out_, device_out_, out_bytes_,
                                        cudaMemcpyDeviceToHost, stream_));
      DIESEL_CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    if (use_graph_) {
      DIESEL_CUDA_CHECK(
          cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
      DIESEL_CUDA_CHECK(cudaMemcpyAsync(device_in_, host_in_, in_bytes_,
                                        cudaMemcpyHostToDevice, stream_));
      if (!context_->enqueueV3(stream_))
        throw std::runtime_error("enqueueV3 failed during capture");
      DIESEL_CUDA_CHECK(cudaMemcpyAsync(host_out_, device_out_, out_bytes_,
                                        cudaMemcpyDeviceToHost, stream_));
      DIESEL_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_));
      DIESEL_CUDA_CHECK(cudaGraphInstantiate(&graph_exec_, graph_, 0));
    }
  }

  ~Impl() {
    if (graph_exec_)
      cudaGraphExecDestroy(graph_exec_);
    if (graph_)
      cudaGraphDestroy(graph_);
    if (host_in_)
      cudaFreeHost(host_in_);
    if (host_out_)
      cudaFreeHost(host_out_);
    if (device_in_)
      cudaFree(device_in_);
    if (device_out_)
      cudaFree(device_out_);
    if (stream_)
      cudaStreamDestroy(stream_);
    delete context_;
    delete engine_;
    delete runtime_;
  }

  SingleDetector::Frame run(const cv::Mat &bgr) {
    SingleDetector::Frame frame;
    if (bgr.empty() || bgr.cols <= 0 || bgr.rows <= 0)
      return frame;
    if (bgr.type() != CV_8UC3)
      throw std::invalid_argument(
          "TrtSingleDetector requires a nonempty CV_8UC3 BGR image");
    const auto started = Clock::now();
    const detail::LetterboxFit fit = prepare_into(bgr);
    if (!fit.ok)
      return frame;
    const auto inference_begin = Clock::now();
    if (use_graph_ && graph_exec_) {
      DIESEL_CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream_));
    } else {
      DIESEL_CUDA_CHECK(cudaMemcpyAsync(device_in_, host_in_, in_bytes_,
                                        cudaMemcpyHostToDevice, stream_));
      if (!context_->enqueueV3(stream_))
        throw std::runtime_error("enqueueV3 failed");
      DIESEL_CUDA_CHECK(cudaMemcpyAsync(host_out_, device_out_, out_bytes_,
                                        cudaMemcpyDeviceToHost, stream_));
    }
    DIESEL_CUDA_CHECK(cudaStreamSynchronize(stream_));
    const auto post_begin = Clock::now();
    frame.armors = detail::decode_pose_output(
        host_out_, rows_, count_, channel_first_, fit.scale, fit.pad_x,
        fit.pad_y, conf_, iou_, color_margin_, confirm_color_);
    const auto done = Clock::now();
    frame.inference_ms = elapsed_ms(inference_begin);
    frame.postprocess_ms = elapsed_ms(post_begin);
    frame.pose_candidates = frame.armors.size();
    frame.pattern_candidates = 0;
    frame.timing.total_ms = elapsed_ms(started);
    return frame;
  }

private:
  detail::LetterboxFit prepare_into(const cv::Mat &bgr) {
    const detail::LetterboxFit fit =
        detail::plan_letterbox(bgr.cols, bgr.rows, input_w_, input_h_);
    if (!fit.ok)
      return fit;
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(fit.content_w, fit.content_h));
    cv::Mat canvas(input_h_, input_w_, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(
        canvas(cv::Rect(fit.pad_x, fit.pad_y, fit.content_w, fit.content_h)));
    const std::size_t plane = static_cast<std::size_t>(input_w_) * input_h_;
    float *r = host_in_;
    float *g = r + plane;
    float *b = g + plane;
    constexpr float kInv = 1.0F / 255.0F;
    for (int y = 0; y < input_h_; ++y) {
      const cv::Vec3b *row = canvas.ptr<cv::Vec3b>(y);
      const std::size_t offset = static_cast<std::size_t>(y) * input_w_;
      for (int x = 0; x < input_w_; ++x) {
        const cv::Vec3b &pixel = row[x];
        r[offset + x] = pixel[2] * kInv;
        g[offset + x] = pixel[1] * kInv;
        b[offset + x] = pixel[0] * kInv;
      }
    }
    return fit;
  }

  int input_w_ = 640;
  int input_h_ = 480;
  int rows_ = 0;
  int count_ = 0;
  bool channel_first_ = true;
  float conf_ = 0.30F;
  float iou_ = 0.5F;
  float color_margin_ = 0.15F;
  bool confirm_color_ = false;
  bool use_graph_ = true;
  std::size_t in_bytes_ = 0;
  std::size_t out_bytes_ = 0;
  std::string input_name_;
  std::string output_name_;
  nvinfer1::IRuntime *runtime_ = nullptr;
  nvinfer1::ICudaEngine *engine_ = nullptr;
  nvinfer1::IExecutionContext *context_ = nullptr;
  void *device_in_ = nullptr;
  void *device_out_ = nullptr;
  float *host_in_ = nullptr;
  float *host_out_ = nullptr;
  cudaStream_t stream_ = nullptr;
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr;
};

TrtSingleDetector::TrtSingleDetector(const TrtSingleDetectorOptions &options)
    : impl_(std::make_unique<Impl>(options)) {}

TrtSingleDetector::~TrtSingleDetector() = default;

SingleDetector::Frame TrtSingleDetector::detect(const cv::Mat &bgr_image) {
  return impl_->run(bgr_image);
}

#else

class TrtSingleDetector::Impl {};

TrtSingleDetector::TrtSingleDetector(const TrtSingleDetectorOptions &) {
  throw std::runtime_error("TensorRT backend not built; configure with "
                           "-DDIESEL_VISION_BUILD_TENSORRT=ON");
}

TrtSingleDetector::~TrtSingleDetector() = default;

SingleDetector::Frame TrtSingleDetector::detect(const cv::Mat &) {
  throw std::runtime_error("TensorRT backend not built");
}

#endif

} // namespace diesel_vision_frontend
