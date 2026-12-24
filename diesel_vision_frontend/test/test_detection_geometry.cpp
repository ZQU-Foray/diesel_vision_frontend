// Q-14：检测/PnP 消费 VehicleProfile 的几何与内参。
//
// 这一组测试钉住三件事：
//   1. 档案派生的 letterbox（scale/内容尺寸/pad）与 VehicleProfile 逐位一致；
//   2. 不带档案时的几何与 Q-14 之前完全相同（默认行为不变）；
//   3. uncalibrated 档案禁用 PnP，且不留下任何占位内参。
#include "diesel_vision_frontend/armor/armor_detection.hpp"
#include "diesel_vision_frontend/armor/armor_detector.hpp"
#include "diesel_vision_frontend/common/detection_geometry.hpp"
#include "diesel_vision_frontend/common/detector_registry.hpp"
#include "diesel_vision_frontend/common/vehicle_profile.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <string>

namespace {

using diesel_vision_frontend::ArmorDetectorOptions;
using diesel_vision_frontend::DetectorConfig;
using diesel_vision_frontend::legacy_letterbox;
using diesel_vision_frontend::letterbox_from_profile;
using diesel_vision_frontend::LetterboxGeometry;
using diesel_vision_frontend::LetterboxPlan;
using diesel_vision_frontend::load_vehicle_profile;
using diesel_vision_frontend::VehicleProfile;

/// 临时改 FORAY_VEHICLE_DIR，析构时恢复；避免测试之间互相污染。
class ScopedVehicleDir {
public:
  explicit ScopedVehicleDir(const std::string &dir) {
    const char *previous = std::getenv("FORAY_VEHICLE_DIR");
    had_previous_ = previous != nullptr;
    if (had_previous_) {
      previous_ = previous;
    }
    setenv("FORAY_VEHICLE_DIR", dir.c_str(), 1);
  }
  ~ScopedVehicleDir() {
    if (had_previous_) {
      setenv("FORAY_VEHICLE_DIR", previous_.c_str(), 1);
    } else {
      unsetenv("FORAY_VEHICLE_DIR");
    }
  }
  ScopedVehicleDir(const ScopedVehicleDir &) = delete;
  ScopedVehicleDir &operator=(const ScopedVehicleDir &) = delete;

private:
  bool had_previous_ = false;
  std::string previous_;
};

DetectorConfig fixture_config() {
  DetectorConfig config;
  config.name = "armor";
  config.params["pose_model"] = "/tmp/q14_fixture_pose.onnx";
  config.params["pattern_model"] = "/tmp/q14_fixture_pattern.onnx";
  return config;
}

// ① 档案派生的 letterbox 与 VehicleProfile 的派生量逐位一致
TEST(DetectionGeometry, ProfileGeometryMatchesProfileDerivedNumbers) {
  ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);
  const VehicleProfile standard3 = load_vehicle_profile("standard3");
  const LetterboxGeometry geometry = letterbox_from_profile(standard3);
  EXPECT_EQ(geometry.input_w, 640);
  EXPECT_EQ(geometry.input_h, 480);
  EXPECT_TRUE(geometry.center);

  const LetterboxPlan plan =
      geometry.resolve(standard3.camera_width, standard3.camera_height);
  EXPECT_DOUBLE_EQ(plan.scale, standard3.letterbox_scale);
  EXPECT_EQ(plan.content_w, standard3.letterbox_width);
  EXPECT_EQ(plan.content_h, standard3.letterbox_height);
  EXPECT_EQ(plan.pad_x, standard3.letterbox_pad_x);
  EXPECT_EQ(plan.pad_y, standard3.letterbox_pad_y);
  // 1440x1080 -> 640x480 正好 4/9，不产生 padding
  EXPECT_DOUBLE_EQ(plan.scale, 4.0 / 9.0);
  EXPECT_EQ(plan.pad_x, 0);
  EXPECT_EQ(plan.pad_y, 0);
  EXPECT_EQ(plan.describe(), "scale=0.444444 content=640x480 pad=0,0");
}

// ② 不带档案的旧方画布在 standard3 的帧尺寸下给出同一组数值：
//    默认行为不变的数学依据（端到端逐位一致见 Q-14 报告里的 diff）
TEST(DetectionGeometry, LegacyGeometryIsIdenticalAtStandard3Size) {
  const LetterboxPlan legacy = legacy_letterbox(640).resolve(1440, 1080);
  EXPECT_DOUBLE_EQ(legacy.scale, 4.0 / 9.0);
  EXPECT_EQ(legacy.content_w, 640);
  EXPECT_EQ(legacy.content_h, 480);
  EXPECT_EQ(legacy.pad_x, 0);
  EXPECT_EQ(legacy.pad_y, 0);
}

// ③ hero 为非 4:3 测试档案，上下居中 padding；sentry 使用 CS016 的 1440x1080
// 标定，无 padding。
TEST(DetectionGeometry, HeroPadIsCenteredAndSentryUsesStandardLetterbox) {
  ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);
  const auto hero = load_vehicle_profile("hero");
  const auto sentry = load_vehicle_profile("sentry");
  const LetterboxPlan hero_plan = letterbox_from_profile(hero).resolve(
      hero.camera_width, hero.camera_height);
  const LetterboxPlan sentry_plan = letterbox_from_profile(sentry).resolve(
      sentry.camera_width, sentry.camera_height);
  EXPECT_DOUBLE_EQ(hero_plan.scale, 1.0 / 3.0);
  EXPECT_EQ(hero_plan.content_w, 640);
  EXPECT_EQ(hero_plan.content_h, 400);
  EXPECT_EQ(hero_plan.pad_x, 0);
  EXPECT_EQ(hero_plan.pad_y, 40);
  EXPECT_DOUBLE_EQ(sentry_plan.scale, 4.0 / 9.0);
  EXPECT_EQ(sentry_plan.content_w, 640);
  EXPECT_EQ(sentry_plan.content_h, 480);
  EXPECT_EQ(sentry_plan.pad_x, 0);
  EXPECT_EQ(sentry_plan.pad_y, 0);
  // 与档案自己算的派生值一致（换兵种只改 conf）
  EXPECT_DOUBLE_EQ(hero_plan.scale, hero.letterbox_scale);
  EXPECT_EQ(hero_plan.pad_y, hero.letterbox_pad_y);
  EXPECT_DOUBLE_EQ(sentry_plan.scale, sentry.letterbox_scale);
  EXPECT_EQ(sentry_plan.pad_x, sentry.letterbox_pad_x);
}

// ④ 旧方画布在非 4:3 帧上仍然贴左上角（Q-14 之前的行为），档案才居中
TEST(DetectionGeometry, LegacyKeepsTopLeftWhileProfileCenters) {
  LetterboxGeometry profile_style;
  profile_style.input_w = 640;
  profile_style.input_h = 480;
  profile_style.center = true;
  const LetterboxPlan legacy = legacy_letterbox(640).resolve(800, 400);
  const LetterboxPlan centered = profile_style.resolve(800, 400);
  EXPECT_DOUBLE_EQ(legacy.scale, 0.8);
  EXPECT_EQ(legacy.content_w, 640);
  EXPECT_EQ(legacy.content_h, 320);
  EXPECT_EQ(legacy.pad_x, 0);
  EXPECT_EQ(legacy.pad_y, 0);
  EXPECT_EQ(centered.pad_y, 80); // 640x480 输入区域里居中
}

// ⑤ 坐标映射可逆：模型输入像素去 padding 后回到原图像素
TEST(DetectionGeometry, PlanMappingRoundTrip) {
  LetterboxGeometry geometry;
  geometry.input_w = 640;
  geometry.input_h = 480;
  geometry.center = true;
  const LetterboxPlan plan = geometry.resolve(800, 400);
  for (const float x : {0.0F, 123.5F, 639.0F}) {
    EXPECT_NEAR(plan.to_image_x(plan.to_input_x(x)), x, 1e-3);
  }
  // 内容区左上角（pad 处）正好是原图 (0,0)；填充分区落在图像之外。
  EXPECT_EQ(plan.pad_y, 80);
  EXPECT_NEAR(plan.to_image_x(static_cast<float>(plan.pad_x)), 0.0F, 1e-6);
  EXPECT_NEAR(plan.to_image_y(static_cast<float>(plan.pad_y)), 0.0F, 1e-6);
}

// ⑥ standard3 档案把内参与板尺寸交给 PnP，letterbox 交给检测
TEST(ArmorDetectorOptions, Standard3ProfileFeedsIntrinsicsAndArmorSize) {
  ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);
  const VehicleProfile standard3 = load_vehicle_profile("standard3");
  const ArmorDetectorOptions options =
      ArmorDetectorOptions::from_config(fixture_config(), standard3);
  EXPECT_FALSE(options.pnp_disabled);
  ASSERT_TRUE(options.camera_matrix.has_value());
  ASSERT_TRUE(options.distortion.has_value());
  // Q-21 起 standard3 用内联内参（6 位小数）：与原始 YAML 差 ≤3e-7 px，
  // 对 PnP 的影响远小于手眼离散度，容差放到 1e-6。
  EXPECT_NEAR(options.camera_matrix->at<double>(0, 0), 1797.315527, 1e-6);
  EXPECT_FLOAT_EQ(options.armor_size.width, 0.135F);
  EXPECT_FLOAT_EQ(options.armor_size.height, 0.125F);
  ASSERT_TRUE(options.pose_geometry.has_value());
  EXPECT_EQ(options.pose_geometry->input_w, 640);
  EXPECT_EQ(options.pose_geometry->input_h, 480);
  EXPECT_EQ(options.camera_width, 1440);
  EXPECT_EQ(options.camera_height, 1080);
  // 启动日志要能一眼看到实际消费的 scale/pad/fx
  const std::string text = options.describe_consumption();
  EXPECT_NE(text.find("scale=0.444444"), std::string::npos) << text;
  EXPECT_NE(text.find("pad=0,0"), std::string::npos) << text;
  EXPECT_NE(text.find("fx=1797.316"), std::string::npos) << text;
}

// ⑦ uncalibrated：PnP 禁用，且不给任何占位内参
TEST(ArmorDetectorOptions,
     UncalibratedProfileDisablesPnpWithoutFakeIntrinsics) {
  ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);
  const VehicleProfile hero = load_vehicle_profile("hero");
  const ArmorDetectorOptions options =
      ArmorDetectorOptions::from_config(fixture_config(), hero);
  EXPECT_TRUE(options.pnp_disabled);
  EXPECT_FALSE(options.camera_matrix.has_value());
  EXPECT_FALSE(options.distortion.has_value());
  EXPECT_NE(options.pnp_note.find("uncalibrated"), std::string::npos);
  // 板尺寸仍然来自档案（不是硬编码 135/125 以外的默认值）
  EXPECT_FLOAT_EQ(options.armor_size.width, 0.135F);
  EXPECT_FLOAT_EQ(options.armor_size.height, 0.125F);
  EXPECT_NE(options.describe_consumption().find("pnp=DISABLED"),
            std::string::npos);
}

// ⑧ 配置里不点名兵种时，装配结果与 Q-14 之前一致（方画布、无档案内参）
TEST(ArmorDetectorOptions, ConfigWithoutVehicleKeepsLegacyGeometry) {
  const ArmorDetectorOptions options =
      ArmorDetectorOptions::from_config(fixture_config());
  EXPECT_TRUE(options.vehicle.empty());
  EXPECT_FALSE(options.pose_geometry.has_value());
  EXPECT_FALSE(options.camera_matrix.has_value());
  EXPECT_FALSE(options.pnp_disabled);
  const LetterboxPlan plan =
      options.resolved_pose_geometry().resolve(1440, 1080);
  EXPECT_DOUBLE_EQ(plan.scale, 4.0 / 9.0);
  EXPECT_EQ(plan.content_w, 640);
  EXPECT_EQ(plan.content_h, 480);
  EXPECT_EQ(plan.pad_x, 0);
  EXPECT_EQ(plan.pad_y, 0);
}

// ⑨ 注册表路径：配置里点名兵种就按档案装配（不需要额外 API 调用）
TEST(ArmorDetectorOptions, ConfigVehicleKeyLoadsProfile) {
  ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);
  DetectorConfig config = fixture_config();
  config.params["vehicle"] = "hero";
  const ArmorDetectorOptions options =
      ArmorDetectorOptions::from_config(config);
  EXPECT_EQ(options.vehicle, "hero");
  EXPECT_TRUE(options.pnp_disabled);
  EXPECT_FALSE(options.camera_matrix.has_value());
  ASSERT_TRUE(options.pose_geometry.has_value());
  EXPECT_EQ(options.pose_geometry->input_w, 640);
  EXPECT_EQ(options.pose_geometry->input_h, 480);
  EXPECT_EQ(options.camera_width, 1920);
  EXPECT_EQ(options.camera_height, 1200);
}

// ⑩ 同一份配置 + 档案内参与 armor.calibration
// 指向不同文件：必须报错，不能静默选一个
TEST(ArmorDetectorOptions, ConflictingIntrinsicsSourcesAreRejected) {
  ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);
  const VehicleProfile standard3 = load_vehicle_profile("standard3");
  DetectorConfig config = fixture_config();
  config.params["calibration"] = "/tmp/q14_other_calibration.yaml";
  EXPECT_THROW(ArmorDetectorOptions::from_config(config, standard3),
               std::invalid_argument);
}

TEST(ArmorDetectorOptions, LightbarPnpOverrideUsesKeypointGeometry) {
  ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);
  const VehicleProfile sentry = load_vehicle_profile("sentry");
  DetectorConfig config = fixture_config();
  config.params["pnp_width_m"] = "0.135";
  config.params["pnp_height_m"] = "0.056";
  const ArmorDetectorOptions options =
      ArmorDetectorOptions::from_config(config, sentry);
  EXPECT_FLOAT_EQ(options.armor_size.width, 0.135F);
  EXPECT_FLOAT_EQ(options.armor_size.height, 0.056F);
  EXPECT_NE(options.describe_consumption().find("armor=0.135x0.056m"),
            std::string::npos)
      << options.describe_consumption();
}

TEST(ArmorDetectorOptions, RejectsNonPositivePnpKeypointSize) {
  ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);
  const VehicleProfile sentry = load_vehicle_profile("sentry");
  DetectorConfig config = fixture_config();
  config.params["pnp_width_m"] = "0.135";
  config.params["pnp_height_m"] = "0";
  EXPECT_THROW(ArmorDetectorOptions::from_config(config, sentry),
               std::invalid_argument);
}

TEST(ArmorDetection, KeypointsAreSortedToTlTrBrBl) {
  const std::array<cv::Point2f, 4> raw{
      cv::Point2f(640.1F, 964.7F), cv::Point2f(627.8F, 808.9F),
      cv::Point2f(2.8F, 819.0F), cv::Point2f(7.0F, 946.7F)};
  const auto sorted = diesel_vision_frontend::sort_keypoints_tl_tr_br_bl(raw);
  EXPECT_FLOAT_EQ(sorted[0].x, 2.8F);
  EXPECT_FLOAT_EQ(sorted[0].y, 819.0F);
  EXPECT_FLOAT_EQ(sorted[1].x, 627.8F);
  EXPECT_FLOAT_EQ(sorted[2].x, 640.1F);
  EXPECT_FLOAT_EQ(sorted[3].x, 7.0F);
}

TEST(ArmorDetection, KeypointsAreSortedWithinDocumentedRollLimit) {
  constexpr double kPi = 3.14159265358979323846;
  const double c = std::cos(15.0 * kPi / 180.0);
  const double s = std::sin(15.0 * kPi / 180.0);
  auto rotate = [c, s](double x, double y) {
    return cv::Point2f(static_cast<float>(x * c - y * s),
                       static_cast<float>(x * s + y * c));
  };
  const std::array<cv::Point2f, 4> raw{rotate(-67.5, -28.0),
                                       rotate(67.5, -28.0), rotate(67.5, 28.0),
                                       rotate(-67.5, 28.0)};
  const auto sorted = diesel_vision_frontend::sort_keypoints_tl_tr_br_bl(raw);
  const auto tl = rotate(-67.5, -28.0);
  const auto tr = rotate(67.5, -28.0);
  const auto br = rotate(67.5, 28.0);
  const auto bl = rotate(-67.5, 28.0);
  EXPECT_NEAR(sorted[0].x, tl.x, 1e-4F);
  EXPECT_NEAR(sorted[0].y, tl.y, 1e-4F);
  EXPECT_NEAR(sorted[1].x, tr.x, 1e-4F);
  EXPECT_NEAR(sorted[2].x, br.x, 1e-4F);
  EXPECT_NEAR(sorted[3].x, bl.x, 1e-4F);
}

} // namespace
