#ifndef DIESEL_VISION_FRONTEND_VEHICLE_PROFILE_HPP
#define DIESEL_VISION_FRONTEND_VEHICLE_PROFILE_HPP

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <opencv2/core.hpp>

namespace diesel_vision_frontend {

/// 缺省兵种：配置驱动的默认档案，数值等于 2026-12-01 定稿的 1440x1080 相机。
inline constexpr const char *kDefaultVehicleName = "standard3";

/// 兵种档案的加载/校验错误。消息里带文件路径、行号与冲突的数值。
class VehicleProfileError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// 内参来源：内联在 conf 里（仓库可复现），或外部 OpenCV FileStorage 文件。
enum class IntrinsicsOrigin { None, Inline, File };

/// 外参来源：内联（rvec/tvec 或 4x4）或外部文件。
enum class ExtrinsicsOrigin { None, Inline, File };

/// 一个兵种（车）的相机 / 内参 / 外参 / 模型输入 / 装甲板尺寸档案。
///
/// 全部字段来自 \`config/vehicles/<name>.conf\`（key =
/// value），派生量在加载时算好， 下游只读不猜。换兵种 = 换一个 conf，不改代码。
///
/// 内参/外参都支持"内联（写在本 conf 里）"和"外部文件路径（相对本 conf
/// 目录）"两种
/// 写法，二选一：同时给会报错，避免悄悄选一个。仓库里的档案只用内联值，
/// 不写本机绝对路径，保证任一 tag 在干净机器上可复现。
struct VehicleProfile {
  // ---- 身份 ----
  std::string name;    ///< vehicle.name，与文件名一致
  std::string display; ///< vehicle.display，给人看的名字

  // ---- 相机 ----
  std::string camera_model;
  std::string camera_interface;
  int camera_width = 0;
  int camera_height = 0;
  double pixel_um = 0.0;

  // ---- 内参 / 外参 ----
  std::string intrinsics_path; ///< 仅 intrinsics_origin == File 时非空
  std::string extrinsics_path; ///< 仅 extrinsics_origin == File 时非空
  bool calibrated = false;
  std::string intrinsics_status; ///< 配置原文：calibrated | uncalibrated
  IntrinsicsOrigin intrinsics_origin = IntrinsicsOrigin::None;
  ExtrinsicsOrigin extrinsics_origin = ExtrinsicsOrigin::None;

  // ---- 检测模型输入 ----
  int model_input_w = 0;
  int model_input_h = 0;

  // ---- 装甲板（外轮廓，米）----
  double armor_width_m = 0.0;
  double armor_height_m = 0.0;

  // ---- 曝光 ----
  double exposure_us = 0.0; ///< 0 表示自动/未定
  double gain = 0.0;        ///< 0 表示自动/未定

  // ---- 可选 ----
  std::optional<double> lens_focal_mm; ///< 标称焦距，只用于 uncalibrated 估 FOV

  // ---- 内参内容（intrinsics_origin != None 时有效）----
  cv::Mat camera_matrix; ///< 3x3 CV_64F
  cv::Mat distortion;    ///< 1xN CV_64F，缺省全 0
  int intrinsics_width = 0;
  int intrinsics_height = 0;
  std::optional<double> rms_px;

  // ---- 外参内容（extrinsics_origin != None 时有效）：相机系 -> 云台系 ----
  cv::Matx33d extrinsics_R = cv::Matx33d::eye();
  cv::Vec3d extrinsics_t{0.0, 0.0, 0.0};

  // ---- 派生量 ----
  double sensor_width_mm = 0.0;
  double sensor_height_mm = 0.0;
  double letterbox_scale = 0.0; ///< min(model_w/w, model_h/h)，只缩放不裁剪
  int letterbox_width = 0;      ///< 缩放后的相机画面宽
  int letterbox_height = 0;
  int letterbox_pad_x = 0; ///< 左侧填充列数（居中）
  int letterbox_pad_y = 0;
  std::optional<double> fov_h_deg; ///< 水平视场角；无内参且无标称焦距时为空
  std::optional<double> fov_v_deg;
  bool fov_is_nominal =
      false; ///< true = 由 lens.focal_mm 估的标称值，不是标定值

  std::vector<std::string> warnings; ///< 加载时收集的提示（uncalibrated 等）

  /// 内参是否可用（来源存在且矩阵已加载）。
  bool has_intrinsics() const {
    return intrinsics_origin != IntrinsicsOrigin::None &&
           !camera_matrix.empty();
  }

  /// 外参是否可用（来源存在且 R/t 已加载）。
  bool has_extrinsics() const {
    return extrinsics_origin != ExtrinsicsOrigin::None;
  }

  /// 内参来源文字：\`inline\` / \`file=<绝对路径>\` / \`未提供\`。
  std::string intrinsics_description() const;

  /// 外参来源文字：\`inline\` / \`file=<绝对路径>\` / \`未提供\`。
  std::string extrinsics_description() const;

  /// fx（像素）；无内参时为空。
  std::optional<double> focal_px() const;

  /// plate_px(d) = fx * armor.width_m / d：d 米处装甲板在相机像素上的期望宽度。
  /// 无内参或 d <= 0 时返回空（uncalibrated 不臆造像素数）。
  std::optional<double> plate_px(double distance_m) const;

  /// 解析结果的可读文本（demo 与工具日志共用）。
  std::string describe() const;

  /// 把 warnings 拼成多行文本；没有 warning 时为空串。
  std::string warning_text() const;
};

/// 档案目录的来源。解析顺序固定：环境变量 → 安装 share 目录 → 源码树兜底。
enum class VehicleDirSource { Environment, InstallShare, SourceTree };

/// 一个候选目录及其来源（纯数据，便于单测构造）。
struct VehicleDirCandidate {
  std::string dir;
  VehicleDirSource source = VehicleDirSource::SourceTree;
};

struct VehicleDirResolution {
  std::string dir; ///< 命中的目录
  VehicleDirSource source = VehicleDirSource::SourceTree;
  std::vector<std::string> attempts; ///< 全部尝试过的路径（含未命中）
};

/// 纯函数：按给定顺序返回第一个存在的候选目录；全部不存在时抛
/// VehicleProfileError，消息里列出所有尝试路径（不再静默使用坏路径）。
/// 不读环境变量、不碰全局状态，可直接单测。
VehicleDirResolution
choose_vehicle_dir(const std::vector<VehicleDirCandidate> &candidates);

/// 纯函数：由本库/可执行文件路径反推安装期 share 目录，认两种布局：
///   * \`<prefix>/lib/libdiesel_vision_frontend.so\` →
///     \`<prefix>/share/diesel_vision_frontend/config/vehicles\`
///   * Debian 多架构 \`<prefix>/lib/<multiarch>/libdiesel_vision_frontend.so\`
///     （如 \`lib/x86_64-linux-gnu\`）→ 同样落到
///     \`<prefix>/share/diesel_vision_frontend/config/vehicles\`
/// 只做路径字符串判断，不依赖真实文件系统。路径为空或无父目录时返回空串
/// （调用方按未命中处理）。
std::string install_vehicle_dir_from_library(const std::string &library_path);

/// 车种配置目录。解析顺序：
///   ① 环境变量 DIESEL_VEHICLE_DIR（旧名 FORAY_VEHICLE_DIR 兼容；显式覆盖，
///      不检查存在性，保持既有部署行为）；
///   ② 安装期 share 目录（由本库真实路径推出，不再把源码绝对路径编进库）；
///   ③ 源码树目录 \`<package>/config/vehicles\`，仅在开发机命中，命中时打一次
///      警告；
///   ④ 全都不存在时抛 VehicleProfileError 并列出全部尝试路径。
std::string vehicle_profile_dir();

/// 车种配置文件路径：\`<dir>/<name>.conf\`。name 含路径分隔符时抛
/// VehicleProfileError（不允许跳出配置目录）。
std::string vehicle_profile_path(std::string_view name);

/// 读取兵种档案。name 为空 -> kDefaultVehicleName。
/// 缺文件、缺必填键、键重复/未知、数值非法、内参/外参来源冲突、分辨率与配置
/// 不一致都抛 VehicleProfileError；uncalibrated 只记 warning，不抛。
/// @param print_warnings true 时把 warning 打到 stderr（工具日志用）；
///        demo 自己排版时传 false，避免同一句 warning 出现两次
VehicleProfile load_vehicle_profile(std::string_view name = {},
                                    bool print_warnings = true);

/// 同上，但直接读一个 conf 文件（不查目录）。不打印 warning，便于测试。
VehicleProfile load_vehicle_profile_from_file(const std::string &path);

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_VEHICLE_PROFILE_HPP
