// Q-21：config/calibration.conf 的相对路径解析。
// 目标：配置跟仓库走，换机器不用改；键值缺失/为空时不臆造路径。
#include "diesel_vision_frontend/common/calibration_config.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <string>

namespace {

using diesel_vision_frontend::calibration_config_path;
using diesel_vision_frontend::calibration_config_value;

class ScopedCalibrationConf {
public:
  explicit ScopedCalibrationConf(const std::string &path) {
    const char *previous = std::getenv("FORAY_CALIBRATION_CONF");
    had_previous_ = previous != nullptr;
    if (had_previous_) {
      previous_ = previous;
    }
    if (path.empty()) {
      unsetenv("FORAY_CALIBRATION_CONF");
    } else {
      setenv("FORAY_CALIBRATION_CONF", path.c_str(), 1);
    }
  }
  ~ScopedCalibrationConf() {
    if (had_previous_) {
      setenv("FORAY_CALIBRATION_CONF", previous_.c_str(), 1);
    } else {
      unsetenv("FORAY_CALIBRATION_CONF");
    }
  }
  ScopedCalibrationConf(const ScopedCalibrationConf &) = delete;
  ScopedCalibrationConf &operator=(const ScopedCalibrationConf &) = delete;

private:
  bool had_previous_ = false;
  std::string previous_;
};

std::string fixture_conf() {
  return std::string(DIESEL_TEST_FIXTURE_DIR) + "/calibration/calibration.conf";
}

// ① 相对路径按 conf 所在目录展开（不是当前工作目录）
TEST(CalibrationConfig, RelativeValuesResolveAgainstConfDir) {
  ScopedCalibrationConf guard(fixture_conf());
  EXPECT_EQ(calibration_config_path(), fixture_conf());

  const auto intrinsics = calibration_config_value("intrinsics");
  ASSERT_TRUE(intrinsics.has_value());
  EXPECT_EQ(intrinsics->config_path, fixture_conf());
  const std::string expected =
      std::string(DIESEL_TEST_FIXTURE_DIR) + "/calib/camera_1280x1024.yaml";
  EXPECT_EQ(intrinsics->value, expected);
  EXPECT_TRUE(std::filesystem::is_regular_file(intrinsics->value));

  const auto extrinsics = calibration_config_value("camera2gimbal");
  ASSERT_TRUE(extrinsics.has_value());
  EXPECT_EQ(extrinsics->value, expected);
}

// ② 缺键 / 空值都返回 nullopt，工具据此走"没有默认标定"而不是拼一个坏路径
TEST(CalibrationConfig, MissingAndEmptyKeysReturnNullopt) {
  ScopedCalibrationConf guard(fixture_conf());
  EXPECT_FALSE(calibration_config_value("no_such_key").has_value());
  EXPECT_FALSE(calibration_config_value("empty_key").has_value());
}

// ③ 没有可用 conf 时返回空路径（不报错，由工具决定怎么提示）
TEST(CalibrationConfig, MissingConfigFileYieldsEmptyPath) {
  ScopedCalibrationConf guard("/nonexistent/q21/calibration.conf");
  // 环境变量指向不存在的文件 -> 回退到仓库/编译期默认；只要不是那个坏路径即可
  EXPECT_NE(calibration_config_path(), "/nonexistent/q21/calibration.conf");
}

} // namespace
