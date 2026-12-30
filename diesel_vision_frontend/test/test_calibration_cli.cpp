#include "../tools/calibration_cli.hpp"
#include <gtest/gtest.h>
#include <initializer_list>

namespace {
auto parse(std::initializer_list<const char *> args) {
  return calibration_cli::parse_args(static_cast<int>(args.size()),
                                     args.begin());
}

TEST(CalibrationCli, ConvertsSquaresToInnerCorners) {
  const auto o = parse({"calibrate", "--squares-cols", "12", "--squares-rows",
                        "9", "--square-mm", "12.5"});
  EXPECT_EQ(o.cols, 11);
  EXPECT_EQ(o.rows, 8);
  EXPECT_DOUBLE_EQ(o.square_mm, 12.5);
}

TEST(CalibrationCli, RejectsMalformedCounts) {
  for (auto value : {"abc", "12abc", "3.5", "99999999999999999999"}) {
    SCOPED_TRACE(value);
    EXPECT_THROW(parse({"calibrate", "--cols", value}), std::invalid_argument);
  }
}

TEST(CalibrationCli, RejectsInvalidIntervals) {
  for (auto value : {"NaN", "inf", "1e999", "0.5s"}) {
    SCOPED_TRACE(value);
    EXPECT_THROW(parse({"calibrate", "--collect-interval", value}),
                 std::invalid_argument);
  }
}

TEST(CalibrationCli, RejectsUnderflowBeforeConversion) {
  EXPECT_THROW(parse({"calibrate", "--squares-rows", "-2147483648"}),
               std::invalid_argument);
}

TEST(CalibrationCli, RejectsMissingOrUnknownArguments) {
  EXPECT_THROW(parse({"calibrate", "--out", ""}), std::runtime_error);
  EXPECT_THROW(parse({"calibrate", "--cols", ""}), std::runtime_error);
  EXPECT_THROW(parse({"calibrate", "--cols"}), std::runtime_error);
  EXPECT_THROW(parse({"calibrate", "--unknown", "1"}), std::runtime_error);
}

TEST(CalibrationCli, ProbeDoesNotConsumeNextOption) {
  const auto o = parse({"calibrate", "--probe", "--camera-index", "2"});
  EXPECT_TRUE(o.probe);
  EXPECT_EQ(o.camera_index, 2);
}
TEST(CalibrationCli, RejectsMixedBoardUnitsInEitherOrder) {
  EXPECT_THROW(parse({"calibrate", "--cols", "11", "--squares-rows", "9"}),
               std::invalid_argument);
  EXPECT_THROW(parse({"calibrate", "--squares-cols", "12", "--cols", "11"}),
               std::invalid_argument);
}

} // namespace
