#ifndef DIESEL_VISION_FRONTEND_VEHICLE_PLATE_MODEL_HPP
#define DIESEL_VISION_FRONTEND_VEHICLE_PLATE_MODEL_HPP

#include <array>
#include <optional>

#include <opencv2/core.hpp>

namespace diesel_vision_frontend {

/// 四板整车的几何参数，与后端 `TargetState` 的 r / l / h 同口径：
///
///   板 k 的内法向 = (cos(a + k*pi/2), sin(a + k*pi/2))
///   板 k 的板心   = 车心 - radius_k * 内法向 + height_k * 竖直向上
///
/// 奇数板（1、3）的半径再加 `radius_delta_m`、高度再加 `height_delta_m`；
/// 靶车四板等距等高时两者都为 0。内法向指向"板→车心"，外法向是它的反向——
/// 这一条与 PnP 里"只看到板的正面"的判据必须一致，否则画出来的四板会整体翻 180
/// 度。
///
/// 本仓是 L3、后端是 L4，因此这里保留一份同口径的纯几何，不反向依赖后端。
struct VehiclePlateModel {
  double radius_m = 0.0;       ///< r：0/2 号板到车心的水平半径
  double radius_delta_m = 0.0; ///< l：奇数板相对 0/2 号的水平半径差
  double height_delta_m = 0.0; ///< h：奇数板相对 0/2 号的高度差
  double plate_width_m = 0.0;  ///< 板外轮廓宽（与 PnP 用的尺寸同一份）
  double plate_height_m = 0.0; ///< 板外轮廓高
  /// 半径与板尺寸必须为正且全部有限；不满足时不产出任何板，宁可空白也不画假几何。
  bool usable() const;
};

/// 车体在"相机式坐标系"下的位姿。
///
/// 坐标约定：右手系、y 轴向下、地面为 x–z 平面、竖直向上 = (0,-1,0)。
/// 本仓 PnP 输出的相机系就是这个约定；要换到云台系，由调用方先做外参变换。
struct VehiclePose {
  cv::Vec3d center{0.0, 0.0, 0.0}; ///< 车体中心
  double heading_rad = 0.0;        ///< a：车体朝向，决定 0 号板落在哪个方向
};

/// 一块板的 3D 四边形。
struct PlateQuad {
  int id = -1;                ///< 0..3，局部板号，不是机器人编号
  cv::Vec3d center{};         ///< 板心
  cv::Vec3d outward_normal{}; ///< 外法向（单位向量，指向车外）
  std::array<cv::Vec3d, 4>
      corners{}; ///< 左上、右上、右下、左下，与 PnP 角点顺序一致
};

/// 由车体位姿正推四块板。
/// @return 4 个四边形；`model.usable()` 为 false 或位姿含非有限值时返回空
std::optional<std::array<PlateQuad, 4>>
predict_four_plates(const VehiclePose &pose, const VehiclePlateModel &model);

/// 由一块已 PnP 的板反推车心与朝向，供没有 Tracker 的纯相机调试使用。
///
/// @param plate_center 该板板心（与 PnP 的 tvec 同一坐标系）
/// @param outward_normal 该板外法向，取自 R*(0,0,1)；无需归一化
/// @param plate_id 该板编号；不知道时传 -1，按 0 号处理——几何仍然正确，
///        但编号会随换板跳动，读数时只看几何不看编号
/// @return
/// 车体位姿；外法向与地面垂直（板朝天/朝地，水平分量退化）或参数不可用时返回空
std::optional<VehiclePose>
estimate_vehicle_pose(const cv::Vec3d &plate_center,
                      const cv::Vec3d &outward_normal, int plate_id,
                      const VehiclePlateModel &model);

/// 板是否朝向相机：外法向 · (相机原点 - 板心) > 0。背面板返回 false。
bool plate_faces_camera(const PlateQuad &plate);

/// 把四个 3D 角点投到像素；内参与畸变必须与 PnP 用的是同一份。
std::array<cv::Point2f, 4> project_plate_corners(const PlateQuad &plate,
                                                 const cv::Mat &camera_matrix,
                                                 const cv::Mat &distortion);

} // namespace diesel_vision_frontend

#endif // DIESEL_VISION_FRONTEND_VEHICLE_PLATE_MODEL_HPP
