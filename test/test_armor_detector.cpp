#include <gtest/gtest.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "diesel_vision_frontend/armor/armor_detector.hpp"

namespace diesel_vision_frontend {
namespace {

/// 与 config/vehicles/heavy.conf 同口径：1440x1080 标定内参。
cv::Mat calibration_matrix_1440x1080() {
  return (cv::Mat_<double>(3, 3) << 1797.315527, 0.0, 726.771347, 0.0,
          1797.554863, 524.882206, 0.0, 0.0, 1.0);
}

cv::Mat zero_distortion() { return cv::Mat::zeros(1, 5, CV_64F); }

ArmorDetectorOptions fixture_options() {
  ArmorDetectorOptions options;
  const char *pose = std::getenv("DIESEL_TEST_POSE_ONNX");
  const char *pattern = std::getenv("DIESEL_TEST_PATTERN_ONNX");
  options.pose_model = pose ? pose : "";
  options.pattern_model = pattern ? pattern : "";
  const char *threads_text = std::getenv("DIESEL_TEST_INTRA_THREADS");
  options.intra_op_threads = threads_text ? std::stoi(threads_text) : 0;
  return options;
}

} // namespace

// 评审 P2-5：这是"只有内参没畸变"的配置级错误，不该被 fixture 拖成 SKIP。
// 成对校验已前移到加载模型之前（ArmorDetector 先把 options_ 校验完再建 ORT
// 会话），所以这里**故意不给模型路径**，无模型环境也能测到。
TEST(ArmorDetectorTest, RejectsHalfCalibration) {
  ArmorDetectorOptions options;
  options.camera_matrix = (cv::Mat_<double>(3, 3) << 800.0, 0.0, 640.0, 0.0,
                           800.0, 512.0, 0.0, 0.0, 1.0);
  // 只有内参没有畸变 → 构造期就要报错，不能等到第一帧
  EXPECT_THROW(ArmorDetector{options}, std::invalid_argument);
}

// 前置校验不能误伤：成对给齐时不该被 "不成对" 拒绝（缺模型会在 ORT 建会话
// 处失败，那是另一个错误，这里只断言不是 invalid_argument）。
TEST(ArmorDetectorTest, PairedCalibrationIsNotRejectedByPrecheck) {
  ArmorDetectorOptions options;
  options.camera_matrix = (cv::Mat_<double>(3, 3) << 800.0, 0.0, 640.0, 0.0,
                           800.0, 512.0, 0.0, 0.0, 1.0);
  options.distortion = zero_distortion();
  try {
    const ArmorDetector detector{options};
    (void)detector;
  } catch (const std::invalid_argument &error) {
    FAIL() << "内参与畸变成对给齐时不该被前置校验拒绝: " << error.what();
  } catch (const std::exception &) {
    // 期望路径：没有模型文件，ORT 建会话时报错；不属于本用例的检查范围。
  }
}

TEST(ArmorDetectorTest,
     ProducesObservationsFromRealModelsWhenFixtureIsProvided) {
  ArmorDetectorOptions options = fixture_options();
  const char *image = std::getenv("DIESEL_TEST_IMAGE");
  if (options.pose_model.empty() || options.pattern_model.empty() || !image) {
    GTEST_SKIP() << "Set model and image fixture paths";
  }
  const cv::Mat bgr = cv::imread(image);
  ASSERT_FALSE(bgr.empty());

  ArmorDetector detector(options);
  EXPECT_EQ(detector.target_class(), TargetClass::Armor);

  const auto observations = detector.detect(bgr, 123456U);
  ASSERT_FALSE(observations.empty());
  EXPECT_EQ(detector.last_frame().armors.size(), observations.size());
  for (std::size_t i = 0; i < observations.size(); ++i) {
    const Observation &observation = observations[i];
    const ArmorDetection &detection = detector.last_frame().armors[i];
    EXPECT_EQ(observation.target_class, TargetClass::Armor);
    EXPECT_EQ(observation.stamp_ns, 123456U);
    EXPECT_EQ(observation.source,
              static_cast<std::uint8_t>(ObservationSource::OwnCamera));
    EXPECT_GE(observation.confidence, 0.0);
    EXPECT_LE(observation.confidence, 1.0);
    ASSERT_TRUE(observation.armor_color.has_value());
    ASSERT_TRUE(observation.armor_type.has_value());
    EXPECT_EQ(*observation.armor_color, detection.color);
    EXPECT_EQ(*observation.armor_type, detection.type);
    // 无标定时只保证像素四角，位置/法向必须显式标记无效
    EXPECT_FALSE(observation.pose_valid);
    EXPECT_FALSE(observation.normal_valid);
    EXPECT_DOUBLE_EQ(observation.xyz_camera[2], 0.0);
  }
}

// 评审③（真 bug）：detect() 直接用构造期的 camera_matrix 建 Solver，完全不看
// bgr_image.size()，降采样帧会把距离算错。这里先钉住纯缩放口径。
TEST(ArmorDetectorTest, ScalesIntrinsicsToDownsampledFrame) {
  const cv::Mat calib = calibration_matrix_1440x1080();
  const detail::IntrinsicsFit fit =
      detail::fit_camera_matrix(calib, 1440, 1080, 720, 540);
  ASSERT_TRUE(fit.valid);
  ASSERT_TRUE(fit.scaled);
  EXPECT_TRUE(fit.resolution_known);
  EXPECT_DOUBLE_EQ(fit.scale_x, 0.5);
  EXPECT_DOUBLE_EQ(fit.scale_y, 0.5);
  // fx/fy/cx/cy 全部减半，末行保持 [0,0,1]
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(0, 0), 1797.315527 * 0.5);
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(1, 1), 1797.554863 * 0.5);
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(0, 2), 726.771347 * 0.5);
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(1, 2), 524.882206 * 0.5);
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(0, 1), 0.0);
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(1, 0), 0.0);
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(2, 0), 0.0);
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(2, 1), 0.0);
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(2, 2), 1.0);
}

TEST(ArmorDetectorTest, KeepsIntrinsicsWhenFrameMatchesCalibration) {
  const cv::Mat calib = calibration_matrix_1440x1080();
  const detail::IntrinsicsFit fit =
      detail::fit_camera_matrix(calib, 1440, 1080, 1440, 1080);
  ASSERT_TRUE(fit.valid);
  EXPECT_FALSE(fit.scaled); // 尺寸一致：零开销，直接用原内参
  EXPECT_DOUBLE_EQ(fit.scale_x, 1.0);
  EXPECT_DOUBLE_EQ(fit.scale_y, 1.0);
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(0, 0), 1797.315527);
}

// 评审 P2-2：两轴比例不同（裁剪或非等比降采样）时 fx/fy 缩放不一致，PnP
// 距离会有系统性偏差。纯函数只标事实（non_uniform），由 solver_for_frame 首次
// 遇到时打一次 WARN——不拒绝，因为裁剪可能是有意的。
TEST(ArmorDetectorTest, FlagsNonUniformIntrinsicsScaling) {
  const cv::Mat calib = calibration_matrix_1440x1080();
  // 等比降采样：1440x1080 → 720x540
  const detail::IntrinsicsFit uniform =
      detail::fit_camera_matrix(calib, 1440, 1080, 720, 540);
  ASSERT_TRUE(uniform.valid);
  EXPECT_TRUE(uniform.scaled);
  EXPECT_FALSE(uniform.non_uniform);
  // 只缩宽不缩高：1440x1080 → 720x1080
  const detail::IntrinsicsFit non_uniform =
      detail::fit_camera_matrix(calib, 1440, 1080, 720, 1080);
  ASSERT_TRUE(non_uniform.valid);
  EXPECT_TRUE(non_uniform.scaled);
  EXPECT_TRUE(non_uniform.non_uniform);
  EXPECT_DOUBLE_EQ(non_uniform.scale_x, 0.5);
  EXPECT_DOUBLE_EQ(non_uniform.scale_y, 1.0);
  // 尺寸一致与"标定分辨率未知"都不该报非等比：前者 sx=sy=1，后者根本没算比例
  EXPECT_FALSE(
      detail::fit_camera_matrix(calib, 1440, 1080, 1440, 1080).non_uniform);
  EXPECT_FALSE(detail::fit_camera_matrix(calib, 0, 0, 720, 1080).non_uniform);
}

// 标定分辨率未知时不许瞎猜比例：只如实报告 resolution_known=false。
TEST(ArmorDetectorTest, UnknownCalibrationResolutionIsNotGuessed) {
  const cv::Mat calib = calibration_matrix_1440x1080();
  const detail::IntrinsicsFit fit =
      detail::fit_camera_matrix(calib, 0, 0, 720, 540);
  ASSERT_TRUE(fit.valid);
  EXPECT_FALSE(fit.resolution_known);
  EXPECT_FALSE(fit.scaled);
  EXPECT_DOUBLE_EQ(fit.scale_x, 1.0);
  EXPECT_DOUBLE_EQ(fit.scale_y, 1.0);
  EXPECT_DOUBLE_EQ(fit.camera_matrix.at<double>(0, 0), 1797.315527);
}

TEST(ArmorDetectorTest, RejectsUnusableIntrinsicsOrFrame) {
  const cv::Mat calib = calibration_matrix_1440x1080();
  // 空帧尺寸
  EXPECT_FALSE(detail::fit_camera_matrix(calib, 1440, 1080, 0, 540).valid);
  EXPECT_FALSE(detail::fit_camera_matrix(calib, 1440, 1080, 720, 0).valid);
  // 非 3x3
  const cv::Mat bad_shape = cv::Mat::eye(4, 4, CV_64F);
  EXPECT_FALSE(
      detail::fit_camera_matrix(bad_shape, 1440, 1080, 720, 540).valid);
  // fx 非有限
  cv::Mat bad_fx = calibration_matrix_1440x1080();
  bad_fx.at<double>(0, 0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(detail::fit_camera_matrix(bad_fx, 1440, 1080, 720, 540).valid);
  // fx <= 0
  cv::Mat zero_fx = calibration_matrix_1440x1080();
  zero_fx.at<double>(0, 0) = 0.0;
  EXPECT_FALSE(detail::fit_camera_matrix(zero_fx, 1440, 1080, 720, 540).valid);
  // 空矩阵
  EXPECT_FALSE(
      detail::fit_camera_matrix(cv::Mat(), 1440, 1080, 720, 540).valid);
}

// 评审③的核心断言：同一块板在 1440x1080 与 720x540 两帧里解出的距离必须同量级。
// 用缩放前的全分辨率内参去解半分辨率角点，距离会成倍放大——这正是原 bug。
TEST(ArmorDetectorTest, ScaledIntrinsicsKeepSolvedDepth) {
  const cv::Mat calib = calibration_matrix_1440x1080();
  const cv::Mat distortion = zero_distortion();
  const ArmorSize armor_size{0.135F, 0.125F};
  const std::vector<cv::Point3f> object_points{
      {-armor_size.width / 2.0F, armor_size.height / 2.0F, 0.0F},
      {armor_size.width / 2.0F, armor_size.height / 2.0F, 0.0F},
      {armor_size.width / 2.0F, -armor_size.height / 2.0F, 0.0F},
      {-armor_size.width / 2.0F, -armor_size.height / 2.0F, 0.0F}};
  // 3 m、轻微倾斜，避免正对相机的退化位姿
  const cv::Vec3d rvec{0.05, -0.08, 0.02};
  const cv::Vec3d tvec{0.02, -0.01, 3.0};
  std::vector<cv::Point2f> full_corners;
  cv::projectPoints(object_points, rvec, tvec, calib, distortion, full_corners);
  ASSERT_EQ(full_corners.size(), 4U);
  std::vector<cv::Point2f> half_corners;
  half_corners.reserve(full_corners.size());
  for (const cv::Point2f &point : full_corners)
    half_corners.emplace_back(point.x * 0.5F, point.y * 0.5F);

  const Camera2gimbal camera_to_gimbal{};
  const Solver full_solver(calib, distortion, camera_to_gimbal);
  const PnPResult full =
      full_solver.solve(ArmorCorners{full_corners[0], full_corners[1],
                                     full_corners[2], full_corners[3]},
                        armor_size);
  ASSERT_TRUE(full.success);
  EXPECT_NEAR(full.tvec_in_camera[2], 3.0, 0.05);

  const detail::IntrinsicsFit fit =
      detail::fit_camera_matrix(calib, 1440, 1080, 720, 540);
  ASSERT_TRUE(fit.valid);
  ASSERT_TRUE(fit.scaled);
  const Solver scaled_solver(fit.camera_matrix, distortion, camera_to_gimbal);
  const PnPResult scaled =
      scaled_solver.solve(ArmorCorners{half_corners[0], half_corners[1],
                                       half_corners[2], half_corners[3]},
                          armor_size);
  ASSERT_TRUE(scaled.success);
  // 缩放后与全分辨率解出的距离一致（同量级且几乎相同）
  EXPECT_NEAR(scaled.tvec_in_camera[2], full.tvec_in_camera[2], 1e-3);
  EXPECT_NEAR(scaled.tvec_in_camera[0], full.tvec_in_camera[0], 1e-3);
  EXPECT_NEAR(scaled.tvec_in_camera[1], full.tvec_in_camera[1], 1e-3);

  // 反例：拿未缩放的全分辨率内参去解 720x540 的角点 → 距离翻倍
  const PnPResult wrong =
      full_solver.solve(ArmorCorners{half_corners[0], half_corners[1],
                                     half_corners[2], half_corners[3]},
                        armor_size);
  ASSERT_TRUE(wrong.success);
  EXPECT_NEAR(wrong.tvec_in_camera[2], 2.0 * scaled.tvec_in_camera[2], 0.2);
}

TEST(ArmorDetectorTest, ConfigWithoutModelsFailsAtAssembly) {
  DetectorConfig config;
  config.name = "armor";
  EXPECT_THROW(ArmorDetectorOptions::from_config(config),
               std::invalid_argument);
}

} // namespace diesel_vision_frontend
