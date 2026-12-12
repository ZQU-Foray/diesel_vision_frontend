#include <gtest/gtest.h>

#include <cmath>

#include "diesel_vision_frontend/armor/vehicle_plate_model.hpp"

namespace {

using diesel_vision_frontend::estimate_vehicle_pose;
using diesel_vision_frontend::plate_faces_camera;
using diesel_vision_frontend::PlateQuad;
using diesel_vision_frontend::predict_four_plates;
using diesel_vision_frontend::project_plate_corners;
using diesel_vision_frontend::VehiclePlateModel;
using diesel_vision_frontend::VehiclePose;

constexpr double kPi = 3.14159265358979323846;

VehiclePlateModel make_model() {
  VehiclePlateModel model;
  model.radius_m = 0.2;
  model.plate_width_m = 0.135;
  model.plate_height_m = 0.125;
  return model;
}

void expect_vec_near(const cv::Vec3d &actual, const cv::Vec3d &expected,
                     double tolerance) {
  EXPECT_NEAR(actual[0], expected[0], tolerance);
  EXPECT_NEAR(actual[1], expected[1], tolerance);
  EXPECT_NEAR(actual[2], expected[2], tolerance);
}

// 四块板必须落在半径 r 的圆周上、间隔 90 度、内外法向反号。
TEST(VehiclePlateModelTest, LaysFourPlatesOnQuarterTurns) {
  const VehiclePlateModel model = make_model();
  const VehiclePose pose{{0.0, 0.0, 3.0}, 0.0};
  const auto plates = predict_four_plates(pose, model);
  ASSERT_TRUE(plates.has_value());
  expect_vec_near((*plates)[0].center, {0.0 - 0.2, 0.0, 3.0}, 1e-12);
  expect_vec_near((*plates)[1].center, {0.0, 0.0, 3.0 - 0.2}, 1e-12);
  expect_vec_near((*plates)[2].center, {0.0 + 0.2, 0.0, 3.0}, 1e-12);
  expect_vec_near((*plates)[3].center, {0.0, 0.0, 3.0 + 0.2}, 1e-12);
  for (int id = 0; id < 4; ++id) {
    EXPECT_EQ((*plates)[static_cast<std::size_t>(id)].id, id);
    // 外法向必须是单位向量，且与内法向（板→车心）反号
    const cv::Vec3d outward =
        (*plates)[static_cast<std::size_t>(id)].outward_normal;
    EXPECT_NEAR(cv::norm(outward), 1.0, 1e-12);
    const cv::Vec3d inward =
        pose.center - (*plates)[static_cast<std::size_t>(id)].center;
    EXPECT_LT(outward.dot(inward), 0.0);
  }
}

// 板宽高决定四边形边长：对角线长 = hypot(w, h)，角点顺序不能乱。
TEST(VehiclePlateModelTest, SizesQuadByPlateDimensions) {
  const VehiclePlateModel model = make_model();
  const auto plates = predict_four_plates({{0.0, 0.0, 3.0}, 0.0}, model);
  ASSERT_TRUE(plates.has_value());
  for (const auto &plate : *plates) {
    EXPECT_NEAR(cv::norm(plate.corners[1] - plate.corners[0]),
                model.plate_width_m, 1e-12);
    EXPECT_NEAR(cv::norm(plate.corners[3] - plate.corners[0]),
                model.plate_height_m, 1e-12);
    EXPECT_NEAR(cv::norm(plate.corners[2] - plate.corners[0]),
                std::hypot(model.plate_width_m, model.plate_height_m), 1e-12);
  }
}

// 由单板反推车心必须能回到原值，且四块板逐个都能反推。
TEST(VehiclePlateModelTest, BackProjectsCenterFromAnyPlate) {
  const VehiclePlateModel model = make_model();
  const VehiclePose truth{{0.13, -0.02, 3.4}, 0.7};
  const auto plates = predict_four_plates(truth, model);
  ASSERT_TRUE(plates.has_value());
  for (int id = 0; id < 4; ++id) {
    const auto &plate = (*plates)[static_cast<std::size_t>(id)];
    const auto estimated =
        estimate_vehicle_pose(plate.center, plate.outward_normal, id, model);
    ASSERT_TRUE(estimated.has_value()) << "plate " << id;
    expect_vec_near(estimated->center, truth.center, 1e-9);
    EXPECT_NEAR(
        std::remainder(estimated->heading_rad - truth.heading_rad, 2.0 * kPi),
        0.0, 1e-9);
  }
}

// 不知道板号时按 0 号处理：几何一致（车心对），朝向差整数个 90 度。
TEST(VehiclePlateModelTest, UnknownPlateIdStillFindsCenter) {
  const VehiclePlateModel model = make_model();
  const VehiclePose truth{{0.0, 0.0, 3.0}, 0.0};
  const auto plates = predict_four_plates(truth, model);
  ASSERT_TRUE(plates.has_value());
  const auto &plate = (*plates)[2]; // 实际是 2 号板，但调用方不知道
  const auto estimated =
      estimate_vehicle_pose(plate.center, plate.outward_normal, -1, model);
  ASSERT_TRUE(estimated.has_value());
  // 按 0 号处理时把 2 号板的半径方向当成 0 号方向 → 车心仍在同一点，朝向差 -pi
  expect_vec_near(estimated->center, truth.center, 1e-9);
  EXPECT_NEAR(std::abs(std::remainder(estimated->heading_rad, kPi / 2.0)), 0.0,
              1e-9);
}

// 车体朝向转 90 度，四块板整体跟着转 90 度（板号到方向的映射不变）。
TEST(VehiclePlateModelTest, HeadingRotatesTheWholeRing) {
  const VehiclePlateModel model = make_model();
  const auto base = predict_four_plates({{0.0, 0.0, 3.0}, 0.0}, model);
  const auto turned = predict_four_plates({{0.0, 0.0, 3.0}, kPi / 2.0}, model);
  ASSERT_TRUE(base.has_value());
  ASSERT_TRUE(turned.has_value());
  // 0 号板转到原来 1 号板的位置
  expect_vec_near((*turned)[0].center, (*base)[1].center, 1e-12);
  expect_vec_near((*turned)[1].center, (*base)[2].center, 1e-12);
}

// 奇数板的半径差 l 与高度差 h 必须只作用在 1、3 号板上。
TEST(VehiclePlateModelTest, OddPlatesUseRadiusAndHeightDelta) {
  VehiclePlateModel model = make_model();
  model.radius_delta_m = 0.03;
  model.height_delta_m = 0.05;
  const auto plates = predict_four_plates({{0.0, 0.0, 3.0}, 0.0}, model);
  ASSERT_TRUE(plates.has_value());
  EXPECT_NEAR(cv::norm((*plates)[0].center - cv::Vec3d(0.0, 0.0, 3.0)), 0.2,
              1e-12);
  // 1 号板：半径 0.23 且抬高 0.05（相机系里"上"是 -y）
  expect_vec_near((*plates)[1].center, {0.0, -0.05, 3.0 - 0.23}, 1e-12);
  EXPECT_NEAR(cv::norm((*plates)[2].center - cv::Vec3d(0.0, 0.0, 3.0)), 0.2,
              1e-12);
  expect_vec_near((*plates)[3].center, {0.0, -0.05, 3.0 + 0.23}, 1e-12);
}

// 朝向相机的板算正面，背面的板要被标成背面（不画实线）。
TEST(VehiclePlateModelTest, OnlyFrontFacingPlatesAreVisible) {
  const VehiclePlateModel model = make_model();
  // 朝向 pi/2 让 0 号板的外法向指向 -z，即正对相机
  const auto plates = predict_four_plates({{0.0, 0.0, 3.0}, kPi / 2.0}, model);
  ASSERT_TRUE(plates.has_value());
  EXPECT_TRUE(plate_faces_camera((*plates)[0]));
  EXPECT_FALSE(plate_faces_camera((*plates)[2]));
}

// 投影必须保持"左上<右上、左上<左下"的像素顺序，y 向下为正。
TEST(VehiclePlateModelTest, ProjectionKeepsCornerOrder) {
  const VehiclePlateModel model = make_model();
  const auto plates = predict_four_plates({{0.0, 0.0, 3.0}, kPi / 2.0}, model);
  ASSERT_TRUE(plates.has_value());
  cv::Mat camera_matrix = (cv::Mat_<double>(3, 3) << 600.0, 0.0, 320.0, 0.0,
                           600.0, 240.0, 0.0, 0.0, 1.0);
  cv::Mat distortion = (cv::Mat_<double>(1, 5) << 0.0, 0.0, 0.0, 0.0, 0.0);
  const auto pixels =
      project_plate_corners((*plates)[0], camera_matrix, distortion);
  for (const auto &pixel : pixels) {
    EXPECT_TRUE(std::isfinite(pixel.x));
    EXPECT_TRUE(std::isfinite(pixel.y));
  }
  EXPECT_LT(pixels[0].x, pixels[1].x);         // 左上在右上左边
  EXPECT_LT(pixels[0].y, pixels[3].y);         // 左上在左下上边（y 向下）
  EXPECT_NEAR(pixels[0].y, pixels[1].y, 1e-6); // 上边水平
}

// 参数不合格时必须空，不允许画出凭空的四块板。
TEST(VehiclePlateModelTest, RejectsUnusableModel) {
  VehiclePlateModel model = make_model();
  model.radius_m = 0.0;
  EXPECT_FALSE(model.usable());
  EXPECT_FALSE(predict_four_plates({{0.0, 0.0, 3.0}, 0.0}, model).has_value());

  VehiclePlateModel no_size = make_model();
  no_size.plate_width_m = 0.0;
  EXPECT_FALSE(no_size.usable());

  VehiclePlateModel nan_radius = make_model();
  nan_radius.radius_delta_m = std::nan("");
  EXPECT_FALSE(nan_radius.usable());
}

// 外法向竖直（板朝天/朝地）时水平分量退化，必须拒绝而不是猜一个朝向。
TEST(VehiclePlateModelTest, RejectsDegenerateNormal) {
  const VehiclePlateModel model = make_model();
  EXPECT_FALSE(
      estimate_vehicle_pose({0.0, 0.0, 3.0}, {0.0, -1.0, 0.0}, 0, model)
          .has_value());
  EXPECT_FALSE(estimate_vehicle_pose({0.0, 0.0, 3.0}, {0.0, 0.0, 0.0}, 0, model)
                   .has_value());
}

} // namespace
