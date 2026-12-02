#include <gtest/gtest.h>
#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

#include "diesel_vision_frontend/armor_pipeline.hpp"
#include "diesel_vision_frontend/single_detector.hpp"

namespace diesel_vision_frontend {
namespace {

constexpr std::int64_t kRows = kSinglePoseRows; // 20
// 行布局（CONTRACT_single_model_v1 §3）：0-3 box，4-7 四类分数，8-19 四关键点。
constexpr int kBoxRow = 0;
constexpr int kClassRow = 4;
constexpr int kKeypointRow = 8;

struct Synthetic {
  std::int64_t count = 1;
  std::vector<float> data;

  explicit Synthetic(std::int64_t anchors)
      : count(anchors), data(static_cast<std::size_t>(kRows * anchors), 0.0F) {}

  float &at(int row, std::int64_t anchor) {
    return data[static_cast<std::size_t>(row * count + anchor)];
  }

  // 写一个完整候选；默认四类分数全 0，由调用方覆盖。
  void box(std::int64_t anchor, float cx, float cy, float w, float h) {
    at(kBoxRow + 0, anchor) = cx;
    at(kBoxRow + 1, anchor) = cy;
    at(kBoxRow + 2, anchor) = w;
    at(kBoxRow + 3, anchor) = h;
  }

  // 解耦契约：4 通道 = [红, 蓝, 哨兵, 步兵]，各自是独立二分类概率。
  void factors(std::int64_t anchor, float red, float blue, float sentry,
               float infantry) {
    at(kClassRow + 0, anchor) = red;
    at(kClassRow + 1, anchor) = blue;
    at(kClassRow + 2, anchor) = sentry;
    at(kClassRow + 3, anchor) = infantry;
  }

  // 用联合类别 + 单一置信度写 4 个通道，便于旧用例表达“这是第 c 类”。
  void class_score(std::int64_t anchor, int cls, float score) {
    factors(anchor, cls < 2 ? score : 0.1F, cls >= 2 ? score : 0.1F,
            (cls % 2 == 0) ? score : 0.1F, (cls % 2 == 1) ? score : 0.1F);
  }

  void keypoint(std::int64_t anchor, int index, float x, float y,
                float visibility) {
    at(kKeypointRow + 3 * index + 0, anchor) = x;
    at(kKeypointRow + 3 * index + 1, anchor) = y;
    at(kKeypointRow + 3 * index + 2, anchor) = visibility;
  }

  void visible_quad(std::int64_t anchor, float left, float top,
                    float right, float bottom, float visibility = 0.9F) {
    keypoint(anchor, 0, left, top, visibility);     // 左上
    keypoint(anchor, 1, right, top, visibility);    // 右上
    keypoint(anchor, 2, right, bottom, visibility); // 右下
    keypoint(anchor, 3, left, bottom, visibility);  // 左下
  }
};

} // namespace

TEST(SingleDetectorTest, ArmorClassMappingCoversAllFourClasses) {
  // 契约：class_id = 2 * color + pattern，color 0 红 1 蓝，pattern 0 哨兵 1 步兵。
  const ArmorClass red_sentry = decode_armor_class(0);
  EXPECT_EQ(red_sentry.color, ArmorColor::Red);
  EXPECT_EQ(red_sentry.id, 0);
  const ArmorClass red_infantry = decode_armor_class(1);
  EXPECT_EQ(red_infantry.color, ArmorColor::Red);
  EXPECT_EQ(red_infantry.id, 1);
  const ArmorClass blue_sentry = decode_armor_class(2);
  EXPECT_EQ(blue_sentry.color, ArmorColor::Blue);
  EXPECT_EQ(blue_sentry.id, 0);
  const ArmorClass blue_infantry = decode_armor_class(3);
  EXPECT_EQ(blue_infantry.color, ArmorColor::Blue);
  EXPECT_EQ(blue_infantry.id, 1);
}

TEST(SingleDetectorTest, ArmorClassMappingRejectsIllegalClasses) {
  EXPECT_THROW(decode_armor_class(-1), std::invalid_argument);
  EXPECT_THROW(decode_armor_class(4), std::invalid_argument);
  EXPECT_THROW(decode_armor_class(99), std::invalid_argument);
  EXPECT_THROW(decode_armor_class(std::numeric_limits<int>::min()),
               std::invalid_argument);
  EXPECT_THROW(decode_armor_class(std::numeric_limits<int>::max()),
               std::invalid_argument);
}

TEST(SingleDetectorTest, LetterboxGeometryIsEqualToScaleWithLeftTopPad) {
  const Letterbox wide = letterbox_geometry(1280, 720, 640);
  EXPECT_FLOAT_EQ(wide.scale, 0.5F);
  EXPECT_EQ(wide.resized_width, 640);
  EXPECT_EQ(wide.resized_height, 360);
  const Letterbox tall = letterbox_geometry(720, 1280, 640);
  EXPECT_FLOAT_EQ(tall.scale, 0.5F);
  EXPECT_EQ(tall.resized_width, 360);
  EXPECT_EQ(tall.resized_height, 640);
  const Letterbox square = letterbox_geometry(640, 640, 640);
  EXPECT_FLOAT_EQ(square.scale, 1.0F);
  const Letterbox upscaled = letterbox_geometry(320, 240, 640);
  EXPECT_FLOAT_EQ(upscaled.scale, 2.0F);
  EXPECT_EQ(upscaled.resized_width, 640);
  EXPECT_EQ(upscaled.resized_height, 480);
  EXPECT_THROW(letterbox_geometry(0, 720, 640), std::invalid_argument);
  EXPECT_THROW(letterbox_geometry(1280, -1, 640), std::invalid_argument);
  EXPECT_THROW(letterbox_geometry(1280, 720, 0), std::invalid_argument);
}

TEST(SingleDetectorTest, LetterboxSupportsRectangularTargetWithoutPadding) {
  // 1440x1080 与 768x576 同为 4:3：scale=0.5333，缩放后正好铺满，没有 pad。
  const Letterbox same = letterbox_geometry(1440, 1080, 768, 576);
  EXPECT_NEAR(same.scale, 768.0F / 1440.0F, 1e-6F);
  EXPECT_EQ(same.resized_width, 768);
  EXPECT_EQ(same.resized_height, 576);
  EXPECT_EQ(same.target_width, 768);
  EXPECT_EQ(same.target_height, 576);
  // 16:9 图像进 4:3 模型仍要 pad（高度方向）。
  const Letterbox mismatch = letterbox_geometry(1920, 1080, 768, 576);
  EXPECT_NEAR(mismatch.scale, 0.4F, 1e-6F);
  EXPECT_EQ(mismatch.resized_width, 768);
  EXPECT_EQ(mismatch.resized_height, 432);
  EXPECT_THROW(letterbox_geometry(1440, 1080, 0, 576), std::invalid_argument);
  EXPECT_THROW(letterbox_geometry(1440, 1080, 768, -1), std::invalid_argument);
}

TEST(SingleDetectorTest, LetterboxTensorIsRgbChwWith114PadOnBottomRight) {
  // 16x8 纯色 BGR (10,20,30) 缩到 side=8：scale=0.5 -> 8x4 有效区，其余为 114 pad。
  const cv::Mat bgr(8, 16, CV_8UC3, cv::Scalar(10, 20, 30));
  Letterbox letterbox;
  const std::vector<float> tensor = letterbox_to_tensor(bgr, letterbox, 8);
  ASSERT_EQ(tensor.size(), static_cast<std::size_t>(3 * 8 * 8));
  EXPECT_FLOAT_EQ(letterbox.scale, 0.5F);
  EXPECT_EQ(letterbox.resized_width, 8);
  EXPECT_EQ(letterbox.resized_height, 4);
  const std::size_t plane = 8 * 8;
  auto value = [&](int channel, int y, int x) {
    return tensor[static_cast<std::size_t>(channel) * plane +
                  static_cast<std::size_t>(y) * 8 + x];
  };
  // CHW 且 RGB：R 来自 BGR 的第三通道。
  EXPECT_NEAR(value(0, 0, 0), 30.0F / 255.0F, 1e-6);
  EXPECT_NEAR(value(1, 0, 0), 20.0F / 255.0F, 1e-6);
  EXPECT_NEAR(value(2, 0, 0), 10.0F / 255.0F, 1e-6);
  // 左上对齐：第 3 行仍是图像，第 4 行起是 pad 114。
  EXPECT_NEAR(value(0, 3, 7), 30.0F / 255.0F, 1e-6);
  EXPECT_NEAR(value(0, 4, 0), 114.0F / 255.0F, 1e-6);
  EXPECT_NEAR(value(2, 7, 7), 114.0F / 255.0F, 1e-6);
  Letterbox recycled;
  EXPECT_THROW(letterbox_to_tensor(cv::Mat(), recycled, 8),
               std::invalid_argument);
}

TEST(SingleDetectorTest, DecodeMapsLetterboxCoordinatesBackToSourcePixels) {
  Synthetic output(2);
  // anchor 0：scale=0.5 的 letterbox 坐标；期望回映射后翻倍。
  output.box(0, 320.0F, 240.0F, 100.0F, 60.0F);
  output.class_score(0, 3, 0.9F); // 蓝 / 步兵
  output.visible_quad(0, 250.0F, 220.0F, 350.0F, 260.0F);
  // anchor 1：阈值下的锚点，不应产生 armors。
  output.box(1, 100.0F, 100.0F, 20.0F, 20.0F);
  output.class_score(1, 0, 0.1F);
  output.visible_quad(1, 90.0F, 90.0F, 110.0F, 110.0F);

  const ArmorDecodeResult decoded =
      decode_armor_pose_output(output.data.data(), kRows, output.count, 0.5F);
  EXPECT_EQ(decoded.below_threshold, 1U);
  EXPECT_EQ(decoded.invalid, 0U);
  EXPECT_EQ(decoded.candidates, 1U);
  ASSERT_EQ(decoded.armors.size(), 1U);
  const ArmorDetection &armor = decoded.armors.front();
  ASSERT_EQ(armor.corners.size(), 4U);
  // 顺序：左上、右上、右下、左下。
  EXPECT_NEAR(armor.corners[0].x, 500.0F, 1e-4);
  EXPECT_NEAR(armor.corners[0].y, 440.0F, 1e-4);
  EXPECT_NEAR(armor.corners[1].x, 700.0F, 1e-4);
  EXPECT_NEAR(armor.corners[1].y, 440.0F, 1e-4);
  EXPECT_NEAR(armor.corners[2].x, 700.0F, 1e-4);
  EXPECT_NEAR(armor.corners[2].y, 520.0F, 1e-4);
  EXPECT_NEAR(armor.corners[3].x, 500.0F, 1e-4);
  EXPECT_NEAR(armor.corners[3].y, 520.0F, 1e-4);
  EXPECT_EQ(armor.color, ArmorColor::Blue);
  EXPECT_EQ(armor.id, 1);
  EXPECT_EQ(armor.type, ArmorType::Small);
  EXPECT_NEAR(armor.confidence, 0.9, 1e-6);
}

TEST(SingleDetectorTest, DecodeReadsColorAndKindFromSeparateChannels) {
  Synthetic output(1);
  output.box(0, 320.0F, 320.0F, 100.0F, 80.0F);
  // 红 0.80 / 蓝 0.20 → 红；哨兵 0.30 / 步兵 0.70 → 步兵；置信度取 min = 0.70。
  output.factors(0, 0.80F, 0.20F, 0.30F, 0.70F);
  output.visible_quad(0, 270.0F, 280.0F, 370.0F, 360.0F);
  const ArmorDecodeResult decoded =
      decode_armor_pose_output(output.data.data(), kRows, output.count, 1.0F);
  ASSERT_EQ(decoded.armors.size(), 1U);
  EXPECT_EQ(decoded.armors.front().color, ArmorColor::Red);
  EXPECT_EQ(decoded.armors.front().id, 1);
  EXPECT_NEAR(decoded.armors.front().confidence, 0.70F, 1e-6);

  // 两个问题都低于阈值（0.2/0.1 与 0.1/0.2）时不进候选。
  Synthetic weak(1);
  weak.box(0, 320.0F, 320.0F, 100.0F, 80.0F);
  weak.factors(0, 0.20F, 0.10F, 0.10F, 0.20F);
  weak.visible_quad(0, 270.0F, 280.0F, 370.0F, 360.0F);
  const ArmorDecodeResult weak_decoded =
      decode_armor_pose_output(weak.data.data(), kRows, weak.count, 1.0F);
  EXPECT_EQ(weak_decoded.armors.size(), 0U);
  EXPECT_EQ(weak_decoded.below_threshold, 1U);
}

TEST(SingleDetectorTest, DecodeFlagsCloseColorProbabilitiesAsUncertain) {
  Synthetic output(2);
  // 红 0.60 / 蓝 0.55：差距 0.05 < 0.2 -> 颜色不确定，但仍然给出当前赢家（红）。
  output.box(0, 320.0F, 320.0F, 100.0F, 80.0F);
  output.factors(0, 0.60F, 0.55F, 0.90F, 0.10F);
  output.visible_quad(0, 270.0F, 280.0F, 370.0F, 360.0F);
  // 红 0.80 / 蓝 0.20：差距 0.6 -> 确定。
  output.box(1, 100.0F, 100.0F, 40.0F, 40.0F);
  output.factors(1, 0.80F, 0.20F, 0.30F, 0.70F);
  output.visible_quad(1, 80.0F, 80.0F, 120.0F, 120.0F);

  const ArmorDecodeResult decoded =
      decode_armor_pose_output(output.data.data(), kRows, output.count, 1.0F);
  ASSERT_EQ(decoded.armors.size(), 2U);
  // NMS 按 score 降序：0.60 vs 0.70 -> 第二个先。
  const ArmorDetection &uncertain = decoded.armors[1];
  EXPECT_EQ(uncertain.color, ArmorColor::Red);
  EXPECT_TRUE(uncertain.color_uncertain);
  EXPECT_NEAR(uncertain.color_confidence, 0.60, 1e-6);
  const ArmorDetection &certain = decoded.armors[0];
  EXPECT_EQ(certain.color, ArmorColor::Red);
  EXPECT_FALSE(certain.color_uncertain);
  EXPECT_NEAR(certain.color_confidence, 0.80, 1e-6);
}

TEST(SingleDetectorTest, DecodeSuppressesDuplicatesAcrossClasses) {
  Synthetic output(3);
  // 两个不同类的同框候选：跨类 NMS 必须只留高分那个（0.9 的类 2）。
  output.box(0, 320.0F, 320.0F, 100.0F, 80.0F);
  output.class_score(0, 0, 0.8F);
  output.visible_quad(0, 270.0F, 280.0F, 370.0F, 360.0F);
  output.box(1, 322.0F, 321.0F, 100.0F, 80.0F);
  output.class_score(1, 2, 0.9F);
  output.visible_quad(1, 272.0F, 281.0F, 372.0F, 361.0F);
  // 远处另一个类别框必须保留（NMS 不按类丢弃非重叠目标）。
  output.box(2, 40.0F, 40.0F, 40.0F, 30.0F);
  output.class_score(2, 1, 0.6F);
  output.visible_quad(2, 20.0F, 25.0F, 60.0F, 55.0F);

  const ArmorDecodeResult decoded =
      decode_armor_pose_output(output.data.data(), kRows, output.count, 1.0F);
  EXPECT_EQ(decoded.suppressed, 1U);
  EXPECT_EQ(decoded.candidates, 2U);
  ASSERT_EQ(decoded.armors.size(), 2U);
  EXPECT_EQ(decoded.armors[0].color, ArmorColor::Blue); // 0.9 的类 2 先保留
  EXPECT_EQ(decoded.armors[0].id, 0);
  EXPECT_NEAR(decoded.armors[0].confidence, 0.9, 1e-6);
  EXPECT_EQ(decoded.armors[1].color, ArmorColor::Red); // 类 1
  EXPECT_EQ(decoded.armors[1].id, 1);
}

TEST(SingleDetectorTest, DecodeKeepsLowVisibilityOutOfArmorsButCountsCandidates) {
  Synthetic output(2);
  // 可见性 0.4 的候选：进 candidates 计数，但不进 armors（与双模型一致）。
  output.box(0, 320.0F, 320.0F, 100.0F, 80.0F);
  output.class_score(0, 0, 0.8F);
  output.visible_quad(0, 270.0F, 280.0F, 370.0F, 360.0F, 0.4F);
  output.box(1, 100.0F, 100.0F, 40.0F, 40.0F);
  output.class_score(1, 3, 0.7F);
  output.visible_quad(1, 80.0F, 80.0F, 120.0F, 120.0F, 0.5F);

  const ArmorDecodeResult decoded =
      decode_armor_pose_output(output.data.data(), kRows, output.count, 1.0F);
  EXPECT_EQ(decoded.candidates, 2U);
  EXPECT_EQ(decoded.low_visibility, 1U);
  ASSERT_EQ(decoded.armors.size(), 1U); // 0.5 恰好达标
  EXPECT_EQ(decoded.armors.front().color, ArmorColor::Blue);
  EXPECT_EQ(decoded.armors.front().id, 1);
}

TEST(SingleDetectorTest, DecodeDropsNonFiniteAndBadBoxesExplicitly) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  Synthetic output(4);
  // 非有限类别分数。
  output.box(0, 320.0F, 320.0F, 100.0F, 80.0F);
  output.class_score(0, 1, nan);
  output.visible_quad(0, 270.0F, 280.0F, 370.0F, 360.0F);
  // 零宽坏框。
  output.box(1, 320.0F, 320.0F, 0.0F, 80.0F);
  output.class_score(1, 1, 0.9F);
  output.visible_quad(1, 270.0F, 280.0F, 370.0F, 360.0F);
  // 非有限关键点。
  output.box(2, 100.0F, 100.0F, 40.0F, 40.0F);
  output.class_score(2, 0, 0.9F);
  output.keypoint(2, 0, inf, 90.0F, 0.9F);
  output.keypoint(2, 1, 110.0F, 90.0F, 0.9F);
  output.keypoint(2, 2, 110.0F, 110.0F, 0.9F);
  output.keypoint(2, 3, 90.0F, 110.0F, 0.9F);
  // 正常候选。
  output.box(3, 200.0F, 200.0F, 40.0F, 40.0F);
  output.class_score(3, 2, 0.9F);
  output.visible_quad(3, 180.0F, 180.0F, 220.0F, 220.0F);

  const ArmorDecodeResult decoded =
      decode_armor_pose_output(output.data.data(), kRows, output.count, 1.0F);
  EXPECT_EQ(decoded.invalid, 3U); // 非有限分数 + 零宽框 + 非有限关键点
  EXPECT_EQ(decoded.candidates, 1U);
  ASSERT_EQ(decoded.armors.size(), 1U);
  EXPECT_EQ(decoded.armors.front().color, ArmorColor::Blue);
}

TEST(SingleDetectorTest, DecodeRejectsContractViolations) {
  Synthetic output(1);
  output.box(0, 320.0F, 320.0F, 100.0F, 80.0F);
  output.class_score(0, 0, 0.9F);
  output.visible_quad(0, 270.0F, 280.0F, 370.0F, 360.0F);
  // 18 行（双模型 pose 输出）与 21 行都必须被拒绝，不静默按前缀解码。
  EXPECT_THROW(decode_armor_pose_output(output.data.data(), 18, output.count,
                                        1.0F),
               std::invalid_argument);
  EXPECT_THROW(decode_armor_pose_output(output.data.data(), 21, output.count,
                                        1.0F),
               std::invalid_argument);
  EXPECT_THROW(decode_armor_pose_output(output.data.data(), kRows, 0, 1.0F),
               std::invalid_argument);
  EXPECT_THROW(decode_armor_pose_output(output.data.data(), kRows, output.count,
                                        0.0F),
               std::invalid_argument);
  EXPECT_THROW(decode_armor_pose_output(nullptr, kRows, output.count, 1.0F),
               std::invalid_argument);
}

TEST(SingleDetectorTest, FrameArmorsFollowArmorDetectionSemantics) {
  // 单模型 Frame.armors 的语义：四类全覆盖 + 角点顺序 + 置信度 = score，
  // 低可见性只进 candidates 计数，不进 armors。
  Synthetic output(5);
  for (int cls = 0; cls < 4; ++cls) {
    // 四个类各占一块互不重叠的框，避免自己触发 NMS。
    const float offset = 120.0F * static_cast<float>(cls);
    output.box(cls, 100.0F + offset, 100.0F, 40.0F, 30.0F);
    output.class_score(cls, cls, 0.7F + 0.05F * static_cast<float>(cls));
    output.visible_quad(cls, 80.0F + offset, 85.0F, 120.0F + offset, 115.0F);
  }
  output.box(4, 400.0F, 400.0F, 40.0F, 30.0F);
  output.class_score(4, 0, 0.95F);
  output.visible_quad(4, 380.0F, 385.0F, 420.0F, 415.0F, 0.1F);

  const ArmorDecodeResult decoded =
      decode_armor_pose_output(output.data.data(), kRows, output.count, 1.0F);
  EXPECT_EQ(decoded.candidates, 5U);
  EXPECT_EQ(decoded.low_visibility, 1U);
  ASSERT_EQ(decoded.armors.size(), 4U);
  // NMS 按分数降序保留，四类分数递增 -> armors 顺序为类 3/2/1/0。
  for (std::size_t i = 0; i < decoded.armors.size(); ++i) {
    const ArmorDetection &armor = decoded.armors[i];
    const int expected_cls = 3 - static_cast<int>(i);
    const ArmorClass expected = decode_armor_class(expected_cls);
    EXPECT_EQ(armor.color, expected.color);
    EXPECT_EQ(armor.id, expected.id);
    EXPECT_EQ(armor.type, ArmorType::Small);
    ASSERT_EQ(armor.corners.size(), 4U);
    // 左上 < 右上、右下、左下；右下在右上下方。顺序错位会被这里抓住。
    EXPECT_LT(armor.corners[0].x, armor.corners[1].x);
    EXPECT_NEAR(armor.corners[0].y, armor.corners[1].y, 1e-4);
    EXPECT_NEAR(armor.corners[2].x, armor.corners[1].x, 1e-4);
    EXPECT_GT(armor.corners[2].y, armor.corners[1].y);
    EXPECT_NEAR(armor.corners[3].x, armor.corners[0].x, 1e-4);
    EXPECT_NEAR(armor.corners[3].y, armor.corners[2].y, 1e-4);
    EXPECT_NEAR(armor.confidence,
                0.7 + 0.05 * static_cast<double>(expected_cls), 1e-6);
  }
}

TEST(SingleDetectorTest, RealOnnxShapeAndInference) {
  const char *model = std::getenv("FORAY_TEST_SINGLE_ONNX");
  if (!model || *model == '\0')
    GTEST_SKIP() << "Set FORAY_TEST_SINGLE_ONNX to a local [1,20,N] YOLO-pose "
                    "onnx to run the real-model test";
  const char *threads_text = std::getenv("FORAY_TEST_INTRA_THREADS");
  const int intra_op_threads = threads_text ? std::stoi(threads_text) : 0;

  const char *width_text = std::getenv("FORAY_TEST_SINGLE_WIDTH");
  const char *height_text = std::getenv("FORAY_TEST_SINGLE_HEIGHT");
  const int width = width_text ? std::stoi(width_text) : 640;
  const int height = height_text ? std::stoi(height_text) : 640;
  SingleDetector detector(model, intra_op_threads, width, height);
  EXPECT_EQ(detector.width(), width);
  EXPECT_EQ(detector.height(), height);
  // 输入尺寸与权重不符必须拒绝，而不是跑到第一帧才炸。
  EXPECT_THROW(SingleDetector(model, 0, width == 320 ? 640 : 320), std::runtime_error);

  cv::Mat image;
  if (const char *image_path = std::getenv("FORAY_TEST_IMAGE"))
    image = cv::imread(image_path);
  if (image.empty())
    image = cv::Mat(720, 1280, CV_8UC3, cv::Scalar(40, 40, 40)); // 合成黑图
  ASSERT_FALSE(image.empty());
  EXPECT_THROW(detector.detect(cv::Mat()), std::invalid_argument);
  EXPECT_THROW(detector.detect(cv::Mat(8, 8, CV_32FC3)), std::invalid_argument);

  const auto frame = detector.detect(image);
  EXPECT_EQ(frame.timing.total_ms >= frame.timing.inference_ms, true);
  EXPECT_EQ(frame.candidates,
            frame.armors.size() + frame.low_visibility);
  for (const auto &armor : frame.armors) {
    EXPECT_EQ(armor.corners.size(), 4U);
    EXPECT_GE(armor.id, 0);
    EXPECT_LE(armor.id, 1);
    EXPECT_GE(armor.confidence, 0.25);
    EXPECT_LE(armor.confidence, 1.0);
    EXPECT_EQ(armor.type, ArmorType::Small);
    for (const auto &corner : armor.corners) {
      EXPECT_TRUE(std::isfinite(corner.x));
      EXPECT_TRUE(std::isfinite(corner.y));
    }
  }
  const auto repeated = detector.detect(image);
  EXPECT_EQ(repeated.candidates, frame.candidates);
  ASSERT_EQ(repeated.armors.size(), frame.armors.size());
  for (std::size_t i = 0; i < frame.armors.size(); ++i) {
    EXPECT_EQ(repeated.armors[i].id, frame.armors[i].id);
    EXPECT_EQ(repeated.armors[i].color, frame.armors[i].color);
    EXPECT_NEAR(repeated.armors[i].confidence, frame.armors[i].confidence, 1e-5);
  }

  // 双模型的 18 行 pose 权重必须被单模型前端拒绝。
  if (const char *pose = std::getenv("FORAY_TEST_POSE_ONNX")) {
    if (*pose != '\0')
      EXPECT_THROW(SingleDetector(pose, 0), std::runtime_error);
  }
}

} // namespace diesel_vision_frontend
