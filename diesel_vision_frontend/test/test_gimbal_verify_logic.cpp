#include <gtest/gtest.h>

#include "gimbal_verify_logic.hpp"

#include <string>
#include <vector>

namespace {

using diesel_vision_tools::GimbalStep;
using diesel_vision_tools::GimbalVerifyOptions;
using diesel_vision_tools::parse_gimbal_verify_args;
using diesel_vision_tools::pitch_within_limits;
using diesel_vision_tools::plan_gimbal_session;
using diesel_vision_tools::plan_gimbal_steps;
using diesel_vision_tools::validate_gimbal_verify_options;

// 参数解析：合法值、缺值、非法数字、未知选项都要有确定行为。
TEST(GimbalVerifyArgsTest, ParsesValidArguments) {
  const char *argv[] = {
      "prog",     "--link",          "/dev/ttyACM1", "--vehicle",
      "infantry", "--yaw-span",      "30",           "--pitch-span",
      "10",       "--step-deg",      "2.5",          "--max-vel",
      "40",       "--max-accel",     "200",          "--pitch-min-deg",
      "-10",      "--pitch-max-deg", "45",           "--pose-timeout-ms",
      "1500",     "--dry-run"};
  GimbalVerifyOptions options;
  std::string error;
  ASSERT_TRUE(parse_gimbal_verify_args(22, argv, options, error)) << error;
  EXPECT_EQ(options.link, "/dev/ttyACM1");
  EXPECT_EQ(options.vehicle, "infantry");
  EXPECT_DOUBLE_EQ(options.yaw_span, 30.0);
  EXPECT_DOUBLE_EQ(options.pitch_span, 10.0);
  EXPECT_DOUBLE_EQ(options.step_deg, 2.5);
  EXPECT_DOUBLE_EQ(options.max_vel, 40.0);
  EXPECT_DOUBLE_EQ(options.max_accel, 200.0);
  EXPECT_DOUBLE_EQ(options.pitch_min_deg, -10.0);
  EXPECT_DOUBLE_EQ(options.pitch_max_deg, 45.0);
  EXPECT_EQ(options.pose_timeout_ms, 1500);
  EXPECT_TRUE(options.dry_run);
  EXPECT_FALSE(options.help);
}

TEST(GimbalVerifyArgsTest, HelpFlagDoesNotNeedOtherValues) {
  const char *argv[] = {"prog", "--help"};
  GimbalVerifyOptions options;
  std::string error;
  ASSERT_TRUE(parse_gimbal_verify_args(2, argv, options, error)) << error;
  EXPECT_TRUE(options.help);
}

TEST(GimbalVerifyArgsTest, MissingValueIsReportedNotSilentlyAccepted) {
  const char *argv[] = {"prog", "--yaw-span"};
  GimbalVerifyOptions options;
  std::string error;
  EXPECT_FALSE(parse_gimbal_verify_args(2, argv, options, error));
  EXPECT_NE(error.find("missing value"), std::string::npos) << error;
}

TEST(GimbalVerifyArgsTest, GarbageNumberIsRejectedWithoutThrowing) {
  // std::stod 裸调用会抛异常并 abort；这里必须返回 false 让 main 走 usage+2。
  const char *argv[] = {"prog", "--step-deg", "5deg"};
  GimbalVerifyOptions options;
  std::string error;
  EXPECT_FALSE(parse_gimbal_verify_args(3, argv, options, error));
  EXPECT_NE(error.find("--step-deg"), std::string::npos) << error;
}

TEST(GimbalVerifyArgsTest, UnknownOptionIsRejected) {
  const char *argv[] = {"prog", "--nope", "1"};
  GimbalVerifyOptions options;
  std::string error;
  EXPECT_FALSE(parse_gimbal_verify_args(3, argv, options, error));
  EXPECT_NE(error.find("unknown option"), std::string::npos) << error;
}

// 参数校验：step 必须为正且不超过机械保护上限，限位区间必须自洽。
TEST(GimbalVerifyOptionsTest, RejectsNonPositiveStep) {
  GimbalVerifyOptions options;
  options.step_deg = 0.0;
  std::string error;
  EXPECT_FALSE(validate_gimbal_verify_options(options, error));
  EXPECT_NE(error.find("--step-deg"), std::string::npos) << error;
}

TEST(GimbalVerifyOptionsTest, RejectsInvertedPitchLimits) {
  GimbalVerifyOptions options;
  options.pitch_min_deg = 30.0;
  options.pitch_max_deg = -10.0;
  std::string error;
  EXPECT_FALSE(validate_gimbal_verify_options(options, error));
  EXPECT_NE(error.find("--pitch-min-deg"), std::string::npos) << error;
}

TEST(GimbalVerifyOptionsTest, DefaultsPassValidation) {
  GimbalVerifyOptions options;
  std::string error;
  EXPECT_TRUE(validate_gimbal_verify_options(options, error)) << error;
}

// dry-run 判定（评审 P0-1 的验收点）：dry-run 下绝不发控制帧、绝不 armed。
TEST(GimbalSessionPlanTest, DryRunNeverPostsControlNorArms) {
  const auto plan = plan_gimbal_session(/*dry_run=*/true);
  EXPECT_TRUE(plan.dry_run);
  EXPECT_FALSE(plan.posts_control) << "dry-run 不允许发 mode=4/7";
  EXPECT_FALSE(plan.arms_gimbal) << "dry-run 必须保持 armed=false";
  EXPECT_FALSE(plan.scans) << "dry-run 不扫点、不抓图";
}

TEST(GimbalSessionPlanTest, NormalRunPostsAndArms) {
  const auto plan = plan_gimbal_session(/*dry_run=*/false);
  EXPECT_FALSE(plan.dry_run);
  EXPECT_TRUE(plan.posts_control);
  EXPECT_TRUE(plan.arms_gimbal);
  EXPECT_TRUE(plan.scans);
}

// 绝对 pitch 包线：闭区间语义，NaN 一律拒绝。
TEST(GimbalPitchLimitTest, InclusiveBoundsAndNaN) {
  EXPECT_TRUE(pitch_within_limits(-30.0, -30.0, 60.0));
  EXPECT_TRUE(pitch_within_limits(60.0, -30.0, 60.0));
  EXPECT_FALSE(pitch_within_limits(-30.01, -30.0, 60.0));
  EXPECT_FALSE(pitch_within_limits(60.01, -30.0, 60.0));
  EXPECT_FALSE(pitch_within_limits(std::numeric_limits<double>::quiet_NaN(),
                                   -30.0, 60.0));
}

// 分步规划：大目标拆成 ≤step 的连续小步，末步精确命中，步数符合上限。
TEST(GimbalStepPlanTest, SplitsLargeMoveIntoBoundedSteps) {
  const std::vector<GimbalStep> steps =
      plan_gimbal_steps(0.0, 0.0, 50.0, 0.0, 5.0);
  ASSERT_EQ(steps.size(), 10U); // 50° / 5° = 10 步
  double previous_yaw = 0.0;
  for (const GimbalStep &step : steps) {
    EXPECT_LE(std::abs(step.yaw_deg - previous_yaw), 5.0 + 1e-9);
    previous_yaw = step.yaw_deg;
  }
  EXPECT_DOUBLE_EQ(steps.back().yaw_deg, 50.0);
  EXPECT_DOUBLE_EQ(steps.back().pitch_deg, 0.0);
}

TEST(GimbalStepPlanTest, DiagonalMoveStaysWithinStepPerAxis) {
  const std::vector<GimbalStep> steps =
      plan_gimbal_steps(10.0, -5.0, -20.0, 15.0, 4.0);
  ASSERT_FALSE(steps.empty());
  double previous_yaw = 10.0;
  double previous_pitch = -5.0;
  for (const GimbalStep &step : steps) {
    EXPECT_LE(std::abs(step.yaw_deg - previous_yaw), 4.0 + 1e-9);
    EXPECT_LE(std::abs(step.pitch_deg - previous_pitch), 4.0 + 1e-9);
    previous_yaw = step.yaw_deg;
    previous_pitch = step.pitch_deg;
  }
  EXPECT_DOUBLE_EQ(steps.back().yaw_deg, -20.0);
  EXPECT_DOUBLE_EQ(steps.back().pitch_deg, 15.0);
}

TEST(GimbalStepPlanTest, MoveWithinOneStepIsSingleStep) {
  const std::vector<GimbalStep> steps =
      plan_gimbal_steps(0.0, 0.0, 2.0, 3.0, 5.0);
  ASSERT_EQ(steps.size(), 1U);
  EXPECT_DOUBLE_EQ(steps.front().yaw_deg, 2.0);
  EXPECT_DOUBLE_EQ(steps.front().pitch_deg, 3.0);
}

TEST(GimbalStepPlanTest, ZeroMoveProducesNoStep) {
  EXPECT_TRUE(plan_gimbal_steps(7.0, -3.0, 7.0, -3.0, 5.0).empty());
}

TEST(GimbalStepPlanTest, NonPositiveStepIsRejected) {
  EXPECT_THROW(plan_gimbal_steps(0.0, 0.0, 10.0, 0.0, 0.0),
               std::invalid_argument);
}

} // namespace
