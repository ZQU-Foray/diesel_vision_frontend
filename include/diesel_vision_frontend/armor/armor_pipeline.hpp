#ifndef DIESEL_VISION_FRONTEND_ARMOR_PIPELINE
#define DIESEL_VISION_FRONTEND_ARMOR_PIPELINE

#include "diesel_vision_frontend/armor/dual_detector.hpp"
#include "diesel_vision_frontend/armor/pnp_solver.hpp"
namespace diesel_vision_frontend {
// 本头内的结构互相引用（VisionFrameResult 持有 ArmorObservation），
// 声明期用 push/ignore/pop 自压告警；调用方在自己的 TU 里仍会收到
// deprecated 警告，抑制范围不会外溢。
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
// 历史双模型链路的中间结果。
//
// 迁移期保留（测试与历史工具在用），**新代码不要用**：唯一公开入口是
// `SingleDetector` + `Solver` + `Observation`。
// 装甲板识别结果
struct [[deprecated(
    "use SingleDetector + Solver + Observation")]] ArmorObservation {
  ArmorDetection detection; // detect 层结果
  PnPResult pose;           // pnp 层结果
};
// 每一帧结果（历史双模型链路，迁移期保留）
struct [[deprecated(
    "use SingleDetector + Solver + Observation")]] VisionFrameResult {
  std::vector<ArmorObservation> armors; // 仅 PnP 成功的装甲板，供下游使用
  std::vector<ArmorDetection> detections; // 全部检测结果，保留原始顺序供连调
  std::vector<PnPResult>
      pnp_by_detection; // 与 detections 同下标；失败时 success=false
};
// 整合 detector 和 pnp

[[deprecated("use SingleDetector + Solver + Observation")]] VisionFrameResult
process_armor_solver(const std::vector<ArmorDetection> &det,
                     const Solver &solver, const ArmorSize &small_armor_size);

[[deprecated("use SingleDetector + Solver + Observation")]] VisionFrameResult
process_armor_frame(DualDetector &detector, const Solver &solver,
                    const ArmorSize &small_armor_size, const cv::Mat &bgr_img);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

// 后续优化的(装甲板类型 全小!)(时间戳的采集)

} // namespace diesel_vision_frontend

#endif
