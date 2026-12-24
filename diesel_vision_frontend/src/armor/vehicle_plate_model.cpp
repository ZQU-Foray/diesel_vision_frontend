#include "diesel_vision_frontend/armor/vehicle_plate_model.hpp"

#include <cmath>
#include <vector>

#include <opencv2/calib3d.hpp>

namespace diesel_vision_frontend {
namespace {

// 相机式坐标下的"竖直向上"。这是显式假设：相机大致水平、没有横滚。
// 一旦装上真实云台外参，这个常量就该由外参算出来，而不是写死。
const cv::Vec3d kUp{0.0, -1.0, 0.0};

bool finite3(const cv::Vec3d &value) {
  return std::isfinite(value[0]) && std::isfinite(value[1]) &&
         std::isfinite(value[2]);
}

/// 板 k 的内法向（板→车心）的地面单位向量
cv::Vec3d inward_normal(double heading_rad, int id) {
  const double angle = heading_rad + static_cast<double>(id) * M_PI / 2.0;
  return cv::Vec3d(std::cos(angle), 0.0, std::sin(angle));
}

double plate_radius(const VehiclePlateModel &model, int id) {
  return model.radius_m + (id % 2 != 0 ? model.radius_delta_m : 0.0);
}

double plate_height(const VehiclePlateModel &model, int id) {
  return id % 2 != 0 ? model.height_delta_m : 0.0;
}

} // namespace

bool VehiclePlateModel::usable() const {
  return std::isfinite(radius_m) && radius_m > 0.0 &&
         std::isfinite(radius_delta_m) && std::isfinite(height_delta_m) &&
         std::isfinite(plate_width_m) && plate_width_m > 0.0 &&
         std::isfinite(plate_height_m) && plate_height_m > 0.0 &&
         radius_m + radius_delta_m > 0.0;
}

std::optional<std::array<PlateQuad, 4>>
predict_four_plates(const VehiclePose &pose, const VehiclePlateModel &model) {
  if (!model.usable() || !finite3(pose.center) ||
      !std::isfinite(pose.heading_rad)) {
    return std::nullopt;
  }
  std::array<PlateQuad, 4> plates{};
  for (int id = 0; id < 4; ++id) {
    const cv::Vec3d inward = inward_normal(pose.heading_rad, id);
    // 板心 = 车心 - 半径 * 内法向 + 高度差 * 竖直向上
    const cv::Vec3d center = pose.center - plate_radius(model, id) * inward +
                             plate_height(model, id) * kUp;
    const cv::Vec3d outward = -inward;
    // 板面 x 轴（看着板时的"右"）：上 × 外法向；y 轴取竖直向上。
    // 这样四个角点顺序与 PnP 的 object_points{-w/2,+h/2 ... } 完全对应。
    const cv::Vec3d right = kUp.cross(outward);
    const cv::Vec3d up = kUp;
    const double half_width = 0.5 * model.plate_width_m;
    const double half_height = 0.5 * model.plate_height_m;

    PlateQuad &plate = plates[static_cast<std::size_t>(id)];
    plate.id = id;
    plate.center = center;
    plate.outward_normal = outward;
    plate.corners[0] = center - half_width * right + half_height * up;
    plate.corners[1] = center + half_width * right + half_height * up;
    plate.corners[2] = center + half_width * right - half_height * up;
    plate.corners[3] = center - half_width * right - half_height * up;
  }
  return plates;
}

std::optional<VehiclePose>
estimate_vehicle_pose(const cv::Vec3d &plate_center,
                      const cv::Vec3d &outward_normal, int plate_id,
                      const VehiclePlateModel &model) {
  if (!model.usable() || !finite3(plate_center) || !finite3(outward_normal)) {
    return std::nullopt;
  }
  const double norm = std::sqrt(outward_normal.dot(outward_normal));
  if (!std::isfinite(norm) || norm < 1e-9) {
    return std::nullopt;
  }
  const cv::Vec3d outward_scaled = outward_normal / norm;
  // 内法向 = -外法向，只保留地面分量：外法向竖直时几何退化，直接放弃。
  cv::Vec3d inward(-outward_scaled[0], 0.0, -outward_scaled[2]);
  const double ground = std::sqrt(inward.dot(inward));
  if (!std::isfinite(ground) || ground < 1e-6) {
    return std::nullopt;
  }
  inward /= ground;

  const int id = (plate_id >= 0 && plate_id < 4) ? plate_id : 0;
  // 该板角位置 = a + id*pi/2 ⇒ a = 角位置 - id*pi/2
  const double plate_angle = std::atan2(inward[2], inward[0]);
  VehiclePose pose;
  pose.heading_rad = std::remainder(
      plate_angle - static_cast<double>(id) * M_PI / 2.0, 2.0 * M_PI);
  // 板心 = 车心 - 半径*内法向 + 高度*上 ⇒ 车心 = 板心 + 半径*内法向 - 高度*上
  pose.center = plate_center + plate_radius(model, id) * inward -
                plate_height(model, id) * kUp;
  if (!finite3(pose.center) || !std::isfinite(pose.heading_rad)) {
    return std::nullopt;
  }
  return pose;
}

bool plate_faces_camera(const PlateQuad &plate) {
  // 相机在原点：板→相机 = -板心。外法向与它同向才是正面。
  return plate.outward_normal.dot(-plate.center) > 0.0;
}

std::array<cv::Point2f, 4> project_plate_corners(const PlateQuad &plate,
                                                 const cv::Mat &camera_matrix,
                                                 const cv::Mat &distortion) {
  std::array<cv::Point2f, 4> pixels{};
  std::vector<cv::Point3d> object_points;
  object_points.reserve(4);
  for (const auto &corner : plate.corners) {
    if (!finite3(corner)) {
      for (auto &pixel : pixels) {
        pixel = cv::Point2f(std::nanf(""), std::nanf(""));
      }
      return pixels;
    }
    object_points.emplace_back(corner[0], corner[1], corner[2]);
  }
  std::vector<cv::Point2d> projected;
  // rvec/tvec 全 0：角点已经是相机系坐标，只需要投影，不再做一次刚体变换。
  cv::projectPoints(object_points, cv::Vec3d(0.0, 0.0, 0.0),
                    cv::Vec3d(0.0, 0.0, 0.0), camera_matrix, distortion,
                    projected);
  for (std::size_t i = 0; i < projected.size() && i < pixels.size(); ++i) {
    pixels[i] = cv::Point2f(static_cast<float>(projected[i].x),
                            static_cast<float>(projected[i].y));
  }
  return pixels;
}

} // namespace diesel_vision_frontend
