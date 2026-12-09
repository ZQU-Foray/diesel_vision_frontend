#include "diesel_vision_frontend/common/vehicle_profile.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using diesel_vision_frontend::ExtrinsicsOrigin;
using diesel_vision_frontend::IntrinsicsOrigin;
using diesel_vision_frontend::load_vehicle_profile;
using diesel_vision_frontend::load_vehicle_profile_from_file;
using diesel_vision_frontend::vehicle_profile_path;
using diesel_vision_frontend::VehicleProfileError;

/// 临时改 FORAY_VEHICLE_DIR，析构时恢复；避免测试之间互相污染。
class ScopedVehicleDir {
public:
  explicit ScopedVehicleDir(const std::string &dir) {
    const char *previous = std::getenv("FORAY_VEHICLE_DIR");
    had_previous_ = previous != nullptr;
    if (had_previous_) {
      previous_ = previous;
    }
    if (dir.empty()) {
      unsetenv("FORAY_VEHICLE_DIR");
    } else {
      setenv("FORAY_VEHICLE_DIR", dir.c_str(), 1);
    }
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

std::string fixture(const std::string &name) {
  return std::string(DIESEL_TEST_FIXTURE_DIR) + "/vehicles/" + name;
}

// ① 三个兵种都能加载，派生量自洽
TEST(VehicleProfile, ThreeVehicleProfilesLoadWithDerivedParams) {
  ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);

  const auto standard3 = load_vehicle_profile("standard3");
  std::cout << "----- 解析结果（派生参数）-----\n" << standard3.describe();
  EXPECT_EQ(standard3.name, "standard3");
  EXPECT_TRUE(standard3.calibrated);
  EXPECT_TRUE(standard3.has_intrinsics());
  EXPECT_EQ(standard3.camera_width, 1440);
  EXPECT_EQ(standard3.camera_height, 1080);
  ASSERT_FALSE(standard3.camera_matrix.empty());
  // Q-21：standard3 的内参/外参都是内联值，不引用任何本机文件
  EXPECT_EQ(standard3.intrinsics_origin, IntrinsicsOrigin::Inline);
  EXPECT_TRUE(standard3.intrinsics_path.empty());
  EXPECT_TRUE(standard3.has_extrinsics());
  EXPECT_EQ(standard3.extrinsics_origin, ExtrinsicsOrigin::Inline);
  EXPECT_NEAR(standard3.camera_matrix.at<double>(0, 0), 1797.3155, 1e-3);
  EXPECT_NEAR(standard3.letterbox_scale, 4.0 / 9.0, 1e-9);
  EXPECT_EQ(standard3.letterbox_width, 640);
  EXPECT_EQ(standard3.letterbox_height, 480);
  EXPECT_EQ(standard3.letterbox_pad_x, 0);
  EXPECT_EQ(standard3.letterbox_pad_y, 0);
  ASSERT_TRUE(standard3.plate_px(2.0).has_value());
  EXPECT_NEAR(*standard3.plate_px(2.0), 121.319, 1e-2);
  EXPECT_NEAR(*standard3.plate_px(4.0), *standard3.plate_px(2.0) / 2.0, 1e-9);
  ASSERT_TRUE(standard3.fov_h_deg.has_value());
  ASSERT_TRUE(standard3.fov_v_deg.has_value());
  EXPECT_NEAR(*standard3.fov_h_deg, 43.7, 0.5);
  EXPECT_NEAR(*standard3.fov_v_deg, 33.4, 0.5);
  EXPECT_FALSE(standard3.fov_is_nominal);
  EXPECT_TRUE(standard3.warnings.empty()) << standard3.warning_text();

  const auto hero = load_vehicle_profile("hero");
  std::cout << hero.describe();
  EXPECT_EQ(hero.name, "hero");
  EXPECT_FALSE(hero.has_intrinsics());
  EXPECT_EQ(hero.camera_width, 1920);
  EXPECT_EQ(hero.camera_height, 1200);
  EXPECT_NEAR(hero.letterbox_scale, 1.0 / 3.0, 1e-9);
  EXPECT_EQ(hero.letterbox_width, 640);
  EXPECT_EQ(hero.letterbox_height, 400);
  EXPECT_EQ(hero.letterbox_pad_y, 40);
  EXPECT_FALSE(hero.plate_px(2.0).has_value());

  const auto sentry = load_vehicle_profile("sentry");
  std::cout << sentry.describe() << "----- end -----\n";
  EXPECT_EQ(sentry.name, "sentry");
  EXPECT_FALSE(sentry.has_intrinsics());
  EXPECT_NEAR(sentry.letterbox_scale, 0.46875, 1e-9);
  EXPECT_EQ(sentry.letterbox_width, 600);
  EXPECT_EQ(sentry.letterbox_height, 480);
  EXPECT_EQ(sentry.letterbox_pad_x, 20);
  EXPECT_FALSE(sentry.plate_px(2.0).has_value());

  // 默认名 = standard3：不传名字与传 standard3 完全等价
  const auto default_profile = load_vehicle_profile();
  EXPECT_EQ(default_profile.name, "standard3");
  EXPECT_EQ(default_profile.intrinsics_origin, IntrinsicsOrigin::Inline);
  EXPECT_DOUBLE_EQ(default_profile.camera_matrix.at<double>(0, 0),
                   standard3.camera_matrix.at<double>(0, 0));
}

// ② 内参分辨率与配置不一致 -> 明确报错，且两边的数值都在消息里
TEST(VehicleProfile, IntrinsicsResolutionMismatchReportsBothSides) {
  const std::string path = fixture("mismatch.conf");
  try {
    const auto profile = load_vehicle_profile_from_file(path);
    FAIL() << "应报错，实际加载成功: " << profile.describe();
  } catch (const VehicleProfileError &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("1440x1080"), std::string::npos) << message;
    EXPECT_NE(message.find("1280x1024"), std::string::npos) << message;
    EXPECT_NE(message.find("不一致"), std::string::npos) << message;
    // 相对路径按 conf 目录解析过
    EXPECT_NE(message.find("fixtures/calib/camera_1280x1024.yaml"),
              std::string::npos)
        << message;
  }
}

// ③ 缺必填键 -> 明确报错并列出缺失的键
TEST(VehicleProfile, MissingRequiredKeysAreListed) {
  const std::string path = fixture("missing.conf");
  try {
    const auto profile = load_vehicle_profile_from_file(path);
    FAIL() << "应报错，实际加载成功: " << profile.describe();
  } catch (const VehicleProfileError &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("缺少必填键 4 个"), std::string::npos) << message;
    EXPECT_NE(message.find("camera.height"), std::string::npos) << message;
    EXPECT_NE(message.find("intrinsics_status"), std::string::npos) << message;
    EXPECT_NE(message.find("armor.width_m"), std::string::npos) << message;
    EXPECT_NE(message.find("gain"), std::string::npos) << message;
  }
}

// ④ uncalibrated：不崩、跳过内参校验、给 warning，letterbox/FOV 仍可算
TEST(VehicleProfile, UncalibratedProfileWarnsAndStillDerives) {
  ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);
  const auto hero = load_vehicle_profile("hero");
  ASSERT_FALSE(hero.warnings.empty());
  const std::string warnings = hero.warning_text();
  EXPECT_NE(warnings.find("uncalibrated"), std::string::npos) << warnings;
  EXPECT_NE(warnings.find("intrinsics"), std::string::npos) << warnings;
  EXPECT_FALSE(hero.has_intrinsics());
  EXPECT_FALSE(hero.plate_px(2.0).has_value());
  EXPECT_TRUE(hero.fov_is_nominal);
  ASSERT_TRUE(hero.fov_h_deg.has_value());
  EXPECT_GT(*hero.fov_h_deg, 0.0);
  EXPECT_NE(hero.describe().find("UNCALIBRATED"), std::string::npos);
}

// ⑤ FORAY_VEHICLE_DIR 覆盖配置目录；默认名仍解析到 standard3.conf
TEST(VehicleProfile, VehicleDirOverrideAndDefaultName) {
  {
    ScopedVehicleDir guard(DIESEL_TEST_FIXTURE_DIR);
    EXPECT_EQ(vehicle_profile_path("mismatch"),
              std::string(DIESEL_TEST_FIXTURE_DIR) + "/mismatch.conf");
    try {
      const auto profile = load_vehicle_profile("standard3");
      FAIL() << "夹具目录里没有 standard3，应报错: " << profile.describe();
    } catch (const VehicleProfileError &error) {
      EXPECT_NE(std::string(error.what()).find("standard3.conf"),
                std::string::npos)
          << error.what();
    }
  }
  {
    ScopedVehicleDir guard(DIESEL_TEST_VEHICLE_DIR);
    EXPECT_EQ(vehicle_profile_path(""), vehicle_profile_path("standard3"));
    EXPECT_EQ(load_vehicle_profile().name, "standard3");
  }
  EXPECT_THROW(vehicle_profile_path("../etc/passwd"), VehicleProfileError);
}

// ⑥ uncalibrated 且没有标称焦距：不给 FOV 角度，但 letterbox 仍然算出来
TEST(VehicleProfile, UncalibratedWithoutFocalHasNoFovButKeepsLetterbox) {
  const auto profile =
      load_vehicle_profile_from_file(fixture("uncal_nofocal.conf"));
  ASSERT_FALSE(profile.has_intrinsics());
  EXPECT_FALSE(profile.fov_h_deg.has_value());
  EXPECT_FALSE(profile.fov_v_deg.has_value());
  EXPECT_NE(profile.warning_text().find("lens.focal_mm"), std::string::npos);
  EXPECT_EQ(profile.letterbox_width, 600);
  EXPECT_EQ(profile.letterbox_height, 480);
  EXPECT_EQ(profile.letterbox_pad_x, 20);
  EXPECT_EQ(profile.letterbox_pad_y, 0);
}

// ⑦ Q-21：内联内参不依赖外部文件，矩阵与派生量都正确
TEST(VehicleProfile, InlineIntrinsicsLoadWithoutFiles) {
  const auto profile =
      load_vehicle_profile_from_file(fixture("inline_ok.conf"));
  EXPECT_EQ(profile.intrinsics_origin, IntrinsicsOrigin::Inline);
  EXPECT_TRUE(profile.has_intrinsics());
  EXPECT_TRUE(profile.intrinsics_path.empty());
  ASSERT_FALSE(profile.camera_matrix.empty());
  EXPECT_DOUBLE_EQ(profile.camera_matrix.at<double>(0, 0), 1000.0);
  EXPECT_DOUBLE_EQ(profile.camera_matrix.at<double>(1, 1), 1002.0);
  EXPECT_DOUBLE_EQ(profile.camera_matrix.at<double>(0, 2), 640.0);
  EXPECT_DOUBLE_EQ(profile.camera_matrix.at<double>(1, 2), 512.0);
  ASSERT_EQ(profile.distortion.total(), 5U);
  EXPECT_DOUBLE_EQ(profile.distortion.at<double>(0, 0), 0.0);
  EXPECT_EQ(profile.intrinsics_width, 1280);
  EXPECT_EQ(profile.intrinsics_height, 1024);
  ASSERT_TRUE(profile.rms_px.has_value());
  EXPECT_NEAR(*profile.rms_px, 0.25, 1e-12);
  // 1000 px * 0.135 m / 2 m = 67.5 px
  ASSERT_TRUE(profile.plate_px(2.0).has_value());
  EXPECT_NEAR(*profile.plate_px(2.0), 67.5, 1e-9);
  EXPECT_EQ(profile.letterbox_width, 600);
  EXPECT_EQ(profile.letterbox_pad_x, 20);
}

// ⑧ Q-21：内联内参分辨率与 camera.width/height 不一致 -> 报错并打印两边数值
TEST(VehicleProfile, InlineIntrinsicsResolutionMismatchReportsBothSides) {
  try {
    const auto profile =
        load_vehicle_profile_from_file(fixture("inline_mismatch.conf"));
    FAIL() << "应报错，实际加载成功: " << profile.describe();
  } catch (const VehicleProfileError &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("不一致"), std::string::npos) << message;
    EXPECT_NE(message.find("1440x1080"), std::string::npos) << message;
    EXPECT_NE(message.find("1280x1024"), std::string::npos) << message;
    EXPECT_NE(message.find("内联 intrinsics.image_width/image_height"),
              std::string::npos)
        << message;
  }
}

// ⑨ Q-21：内联与外部文件同时给内参 -> 报错并点名两种来源
TEST(VehicleProfile, BothIntrinsicsSourcesAreRejected) {
  try {
    const auto profile =
        load_vehicle_profile_from_file(fixture("both_sources.conf"));
    FAIL() << "应报错，实际加载成功: " << profile.describe();
  } catch (const VehicleProfileError &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("内参来源冲突"), std::string::npos) << message;
    EXPECT_NE(message.find("camera_1280x1024.yaml"), std::string::npos)
        << message;
    EXPECT_NE(message.find("intrinsics.fx"), std::string::npos) << message;
  }
}

// ⑩ Q-21：intrinsics 的相对路径按 conf 所在目录解析，而不是当前工作目录
TEST(VehicleProfile, RelativeIntrinsicsPathResolvesAgainstConfDir) {
  const auto profile =
      load_vehicle_profile_from_file(fixture("relative_ok.conf"));
  EXPECT_EQ(profile.intrinsics_origin, IntrinsicsOrigin::File);
  EXPECT_TRUE(profile.has_intrinsics());
  const std::string expected =
      std::string(DIESEL_TEST_FIXTURE_DIR) + "/calib/camera_1280x1024.yaml";
  EXPECT_EQ(profile.intrinsics_path, expected);
  ASSERT_FALSE(profile.camera_matrix.empty());
  EXPECT_DOUBLE_EQ(profile.camera_matrix.at<double>(0, 0), 1000.0);
}

// ⑪ Q-21：内联外参（4x4，行优先）能读出 R/t
TEST(VehicleProfile, InlineExtrinsicsMatrixIsParsed) {
  const auto profile =
      load_vehicle_profile_from_file(fixture("inline_extrinsics.conf"));
  EXPECT_EQ(profile.extrinsics_origin, ExtrinsicsOrigin::Inline);
  EXPECT_TRUE(profile.has_extrinsics());
  EXPECT_DOUBLE_EQ(profile.extrinsics_R(0, 0), 1.0);
  EXPECT_DOUBLE_EQ(profile.extrinsics_R(2, 2), 1.0);
  EXPECT_NEAR(profile.extrinsics_t[0], 0.04, 1e-12);
  EXPECT_NEAR(profile.extrinsics_t[1], 0.006, 1e-12);
  EXPECT_NEAR(profile.extrinsics_t[2], -0.043, 1e-12);
}

// ⑫ Q-21：外参文件与内联同时给 -> 报错
TEST(VehicleProfile, BothExtrinsicsSourcesAreRejected) {
  try {
    const auto profile =
        load_vehicle_profile_from_file(fixture("both_extrinsics.conf"));
    FAIL() << "应报错，实际加载成功: " << profile.describe();
  } catch (const VehicleProfileError &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("外参来源冲突"), std::string::npos) << message;
    EXPECT_NE(message.find("extrinsics.rvec"), std::string::npos) << message;
  }
}

} // namespace
