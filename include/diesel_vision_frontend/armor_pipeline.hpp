#ifndef DIESEL_VISION_FRONTEND_ARMOR_PIPELINE
#define DIESEL_VISION_FRONTEND_ARMOR_PIPELINE

#include "diesel_vision_frontend/dual_detector.hpp"
#include "diesel_vision_frontend/pnp_solver.hpp"
#include "diesel_vision_frontend/single_detector.hpp"
namespace diesel_vision_frontend {
// 装甲板识别结果
struct ArmorObservation {
  ArmorDetection detection; // detect 层结果
  PnPResult pose;           // pnp 层结果
};
// 每一帧结果
struct VisionFrameResult {
  std::vector<ArmorObservation> armors; // 仅 PnP 成功的装甲板，供下游使用
  std::vector<ArmorDetection> detections; // 全部检测结果，保留原始顺序供连调
  std::vector<PnPResult>
      pnp_by_detection; // 与 detections 同下标；失败时 success=false
};
// 整合 detector 和 pnp

VisionFrameResult process_armor_solver(const std::vector<ArmorDetection> &det,
                                       const Solver &solver,
                                       const ArmorSize &small_armor_size);

VisionFrameResult process_armor_frame(DualDetector &detector,
                                      const Solver &solver,
                                      const ArmorSize &small_armor_size,
                                      const cv::Mat &bgr_img);

// 单模型对照入口：SingleDetector 已直接解出 color/id/corners，
// 不再需要同帧配对；PnP 与 DualDetector 入口共用 process_armor_solver。
VisionFrameResult process_armor_frame(SingleDetector &detector,
                                      const Solver &solver,
                                      const ArmorSize &small_armor_size,
                                      const cv::Mat &bgr_img);

// images 级等价入口：与上面两个 process_armor_frame 语义完全一致，
// 仅提供按“图像列表/图像入口”命名的调用点，内部直接转发。
VisionFrameResult process_armor_images(SingleDetector &detector,
                                       const Solver &solver,
                                       const ArmorSize &small_armor_size,
                                       const cv::Mat &bgr_img);

// 后续优化的(装甲板类型 全小!)(时间戳的采集)

} // namespace diesel_vision_frontend

#endif
