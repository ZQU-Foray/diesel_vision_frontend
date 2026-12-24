#include "diesel_vision_frontend/armor/single_detector.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

namespace fe = diesel_vision_frontend;

namespace {

// 20 行输出：box(4) + 解耦颜色(ch4红/ch5蓝)+兵种(ch6哨兵/ch7步兵) + 4x(x, y,
// vis)
std::vector<float> make_channel_first(int count) {
  return std::vector<float>(static_cast<std::size_t>(20) * count, 0.0F);
}

// 21 行输出：box(4) + 解耦颜色(ch4红/ch5蓝) + 兵种(ch6哨兵/ch7步兵/ch8重装)
// + 4x(x, y, vis)（从 ch9 开始）。
std::vector<float> make_channel_first_heavy(int count) {
  return std::vector<float>(static_cast<std::size_t>(21) * count, 0.0F);
}

void set_row(std::vector<float> &data, int count, int row, int index,
             float value) {
  data[static_cast<std::size_t>(row) * count + index] = value;
}

/// 四角可见度（ch10/13/16/19）：绝大多数用例只关心颜色/兵种/框，不显式
/// 给 vis 就会吃到「vis=0 → 丢候选」的默认拒绝。
void set_visible_corners(std::vector<float> &data, int count, int index,
                         float vis = 1.0F) {
  for (int k = 0; k < 4; ++k)
    set_row(data, count, 10 + 3 * k, index, vis);
}

/// 一条完全合法的候选：框 100x50 @ (150,125)、红 0.9 + 哨兵 0.9、四角可见。
void set_valid_candidate(std::vector<float> &data, int count, int index) {
  set_row(data, count, 0, index, 150.0F); // cx
  set_row(data, count, 1, index, 125.0F); // cy
  set_row(data, count, 2, index, 100.0F); // w
  set_row(data, count, 3, index, 50.0F);  // h
  set_row(data, count, 4, index, 0.90F);  // 红
  set_row(data, count, 5, index, 0.10F);  // 蓝
  set_row(data, count, 6, index, 0.90F);  // 哨兵
  set_row(data, count, 7, index, 0.20F);  // 步兵
  set_row(data, count, 8, index, 100.0F);
  set_row(data, count, 9, index, 100.0F);
  set_row(data, count, 11, index, 200.0F);
  set_row(data, count, 12, index, 100.0F);
  set_row(data, count, 14, index, 200.0F);
  set_row(data, count, 15, index, 150.0F);
  set_row(data, count, 17, index, 100.0F);
  set_row(data, count, 18, index, 150.0F);
  set_visible_corners(data, count, index);
}

} // namespace

TEST(SingleDetectorDecode, DecodesColorKindCorners) {
  const int count = 3;
  auto data = make_channel_first(count);
  // 第 0 行：红、哨兵、置信度 0.9；输入画布上四角
  // (100,100)(200,100)(200,150)(100,150)
  set_row(data, count, 0, 0, 150.0F); // cx
  set_row(data, count, 1, 0, 125.0F); // cy
  set_row(data, count, 2, 0, 100.0F); // w
  set_row(data, count, 3, 0, 50.0F);  // h
  set_row(data, count, 4, 0, 0.90F);  // 红
  set_row(data, count, 5, 0, 0.10F);  // 蓝
  set_row(data, count, 6, 0, 0.90F);  // 哨兵
  set_row(data, count, 7, 0, 0.20F);  // 步兵
  set_row(data, count, 8, 0, 100.0F);
  set_row(data, count, 9, 0, 100.0F);
  set_row(data, count, 10, 0, 1.0F);
  set_row(data, count, 11, 0, 200.0F);
  set_row(data, count, 12, 0, 100.0F);
  set_row(data, count, 13, 0, 1.0F);
  set_row(data, count, 14, 0, 200.0F);
  set_row(data, count, 15, 0, 150.0F);
  set_row(data, count, 16, 0, 1.0F);
  set_row(data, count, 17, 0, 100.0F);
  set_row(data, count, 18, 0, 150.0F);
  set_row(data, count, 19, 0, 1.0F);

  // 第 1 行：置信度不足，必须被过滤
  set_row(data, count, 4, 1, 0.10F);
  set_row(data, count, 5, 1, 0.10F);
  set_row(data, count, 6, 1, 0.10F);
  set_row(data, count, 7, 1, 0.10F);

  // 第 2 行：与第 0 行完全重叠（复制全部 20 行，含 vis），NMS 后只剩一个。
  // 整行复制是刻意的：否则 vis 全 0 会先被可见度筛掉，NMS 就没被覆盖到。
  for (int row = 0; row < 20; ++row)
    set_row(data, count, row, 2, data[row * count + 0]);

  const auto armors = fe::detail::decode_pose_output(
      data.data(), 20, count, true,
      /*scale=*/0.5, /*pad_x=*/0, /*pad_y=*/0,
      /*conf=*/0.25F, /*iou=*/0.5F,
      /*color_margin=*/0.15F, /*confirm_color=*/true);
  ASSERT_EQ(armors.size(), 1U);
  EXPECT_EQ(armors[0].id, 0); // 哨兵
  EXPECT_EQ(armors[0].color, fe::ArmorColor::Red);
  EXPECT_NEAR(armors[0].confidence, 0.9F, 1e-5F);
  ASSERT_EQ(armors[0].corners.size(), 4U);
  EXPECT_NEAR(armors[0].corners[0].x, 200.0F, 1e-3F);
  EXPECT_NEAR(armors[0].corners[0].y, 200.0F, 1e-3F);
  EXPECT_NEAR(armors[0].corners[2].x, 400.0F, 1e-3F);
  EXPECT_NEAR(armors[0].corners[2].y, 300.0F, 1e-3F);
}

TEST(SingleDetectorDecode, HonoursPaddingAndChannelLast) {
  const int count = 1;
  std::vector<float> data(20, 0.0F); // channel-last: [count][rows]
  auto set = [&](int channel, float v) { data[channel] = v; };
  set(0, 320.0F);
  set(1, 240.0F);
  set(2, 40.0F);
  set(3, 20.0F);
  set(4, 0.1F); // 红
  set(5, 0.9F); // 蓝
  set(6, 0.2F); // 哨兵
  set(7, 0.9F); // 步兵
  // 四角（画布坐标）：(320,240)(360,240)(360,260)(320,260)，减去 pad(20,10)
  set(8, 320.0F);
  set(9, 240.0F);
  set(10, 1.0F);
  set(11, 360.0F);
  set(12, 240.0F);
  set(13, 1.0F);
  set(14, 360.0F);
  set(15, 260.0F);
  set(16, 1.0F);
  set(17, 320.0F);
  set(18, 260.0F);
  set(19, 1.0F);
  const auto armors = fe::detail::decode_pose_output(
      data.data(), 20, count, false,
      /*scale=*/1.0, /*pad_x=*/20, /*pad_y=*/10, 0.25F, 0.5F, 0.15F, true);
  ASSERT_EQ(armors.size(), 1U);
  EXPECT_EQ(armors[0].id, 1);
  EXPECT_EQ(armors[0].color, fe::ArmorColor::Blue);
  EXPECT_NEAR(armors[0].corners[0].x, 300.0F, 1e-3F);
  EXPECT_NEAR(armors[0].corners[0].y, 230.0F, 1e-3F);
}

TEST(SingleDetectorDecode, RejectsNonFiniteScoreAsInvalid) {
  const int count = 1;
  auto data = make_channel_first(count);
  // 框合法，但颜色/兵种分数为 NaN：必须被显式拒绝，不能因比较副作用漏过。
  set_row(data, count, 0, 0, 150.0F);
  set_row(data, count, 1, 0, 125.0F);
  set_row(data, count, 2, 0, 100.0F);
  set_row(data, count, 3, 0, 50.0F);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  set_row(data, count, 4, 0, nan);
  set_row(data, count, 5, 0, nan);
  set_row(data, count, 6, 0, nan);
  set_row(data, count, 7, 0, nan);
  const auto armors = fe::detail::decode_pose_output(
      data.data(), 20, count, true, 0.5, 0, 0, 0.25F, 0.5F);
  EXPECT_TRUE(armors.empty());
}

TEST(SingleDetectorDecode, RejectsBadBox) {
  const int count = 1;
  auto data = make_channel_first(count);
  set_row(data, count, 4, 0, 0.9F);
  set_row(data, count, 5, 0, 0.1F);
  set_row(data, count, 6, 0, 0.8F);
  set_row(data, count, 7, 0, 0.2F);
  set_row(data, count, 0, 0, 150.0F);
  set_row(data, count, 1, 0, 125.0F);
  set_row(data, count, 2, 0, -10.0F); // 负宽：坏框
  set_row(data, count, 3, 0, 50.0F);
  set_visible_corners(data, count, 0);
  const auto armors = fe::detail::decode_pose_output(
      data.data(), 20, count, true, 0.5, 0, 0, 0.25F, 0.5F);
  EXPECT_TRUE(armors.empty());
}

// 评审⑥：prepare 直接拿空 Mat 的 cols/rows 相除 → canvas_w/0 = inf →
// lround(inf) 未定义行为。退化输入必须在纯几何函数这一层就被拒掉。
TEST(SingleDetectorDecode, PlanLetterboxRejectsDegenerateInput) {
  for (const auto &fit : {fe::detail::plan_letterbox(0, 0, 640, 480),
                          fe::detail::plan_letterbox(0, 1080, 640, 480),
                          fe::detail::plan_letterbox(1440, 0, 640, 480),
                          fe::detail::plan_letterbox(-4, -4, 640, 480),
                          fe::detail::plan_letterbox(1440, 1080, 0, 480),
                          fe::detail::plan_letterbox(1440, 1080, 640, 0)}) {
    EXPECT_FALSE(fit.ok);
    EXPECT_EQ(fit.content_w, 0);
    EXPECT_EQ(fit.content_h, 0);
    EXPECT_EQ(fit.pad_x, 0);
    EXPECT_EQ(fit.pad_y, 0);
    // 关键：scale 不许被写成 inf 或 NaN
    EXPECT_TRUE(std::isfinite(fit.scale));
  }
}

TEST(SingleDetectorDecode, PlanLetterboxCentresContent) {
  const auto fit = fe::detail::plan_letterbox(1280, 1024, 640, 480);
  ASSERT_TRUE(fit.ok);
  EXPECT_NEAR(fit.scale, 0.46875, 1e-9);
  EXPECT_EQ(fit.content_w, 600);
  EXPECT_EQ(fit.content_h, 480);
  EXPECT_EQ(fit.pad_x, 20);
  EXPECT_EQ(fit.pad_y, 0);
  // 内容不得越过画布（lround 舍入后 copyTo 会越界）
  EXPECT_LE(fit.pad_x + fit.content_w, 640);
  EXPECT_LE(fit.pad_y + fit.content_h, 480);
}

// 评审⑤：框已经查过有限性，角点没有；NaN 角点会一路进 Observation.corners。
TEST(SingleDetectorDecode, RejectsNonFiniteCorner) {
  const int count = 1;
  auto data = make_channel_first(count);
  set_row(data, count, 0, 0, 150.0F);
  set_row(data, count, 1, 0, 125.0F);
  set_row(data, count, 2, 0, 100.0F);
  set_row(data, count, 3, 0, 50.0F);
  set_row(data, count, 4, 0, 0.90F); // 红
  set_row(data, count, 6, 0, 0.90F); // 哨兵
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  // 前三个角点合法，第四个角点 x = NaN
  set_row(data, count, 8, 0, 100.0F);
  set_row(data, count, 9, 0, 100.0F);
  set_row(data, count, 11, 0, 200.0F);
  set_row(data, count, 12, 0, 100.0F);
  set_row(data, count, 14, 0, 200.0F);
  set_row(data, count, 15, 0, 150.0F);
  set_visible_corners(data, count, 0); // 可见度全部达标，唯一拒绝理由是 NaN
  set_row(data, count, 17, 0, nan);
  set_row(data, count, 18, 0, 150.0F);
  EXPECT_TRUE(fe::detail::decode_pose_output(data.data(), 20, count, true, 1.0,
                                             0, 0, 0.25F, 0.5F)
                  .empty());
  // 换 y = +Inf 同样拒绝
  set_row(data, count, 17, 0, 100.0F);
  set_row(data, count, 18, 0, inf);
  EXPECT_TRUE(fe::detail::decode_pose_output(data.data(), 20, count, true, 1.0,
                                             0, 0, 0.25F, 0.5F)
                  .empty());
}

// 评审④：输出契约是 4x(x, y, vis)，之前只读 x/y，第 3 个值 vis 整条被忽略，
// 遮挡角点照样进 Observation → PnP。现在任一 vis < 0.5 就丢候选。
TEST(SingleDetectorDecode, RejectsCandidateWithOccludedCorner) {
  const int count = 1;
  auto data = make_channel_first(count);
  set_valid_candidate(data, count, 0);
  // 第三个角点（右下）被遮挡：vis=0.4 < 0.5
  set_row(data, count, 16, 0, 0.4F);
  EXPECT_TRUE(fe::detail::decode_pose_output(data.data(), 20, count, true, 1.0,
                                             0, 0, 0.25F, 0.5F)
                  .empty());
  // 阈值线本身保留（0.5 不满足 < 0.5），口径钉死
  set_row(data, count, 16, 0, 0.5F);
  EXPECT_EQ(fe::detail::decode_pose_output(data.data(), 20, count, true, 1.0, 0,
                                           0, 0.25F, 0.5F)
                .size(),
            1U);
  // 四个角点都 0.9：保留
  set_visible_corners(data, count, 0, 0.9F);
  EXPECT_EQ(fe::detail::decode_pose_output(data.data(), 20, count, true, 1.0, 0,
                                           0, 0.25F, 0.5F)
                .size(),
            1U);
  // vis 是 NaN：不可信，同样丢
  const float nan = std::numeric_limits<float>::quiet_NaN();
  set_row(data, count, 13, 0, nan);
  EXPECT_TRUE(fe::detail::decode_pose_output(data.data(), 20, count, true, 1.0,
                                             0, 0, 0.25F, 0.5F)
                  .empty());
}

TEST(SingleDetectorDecode, AmbiguousColorIsUnknown) {
  const int count = 1;
  auto data = make_channel_first(count);
  set_row(data, count, 0, 0, 150.0F);
  set_row(data, count, 1, 0, 125.0F);
  set_row(data, count, 2, 0, 100.0F);
  set_row(data, count, 3, 0, 50.0F);
  set_row(data, count, 4, 0, 0.50F); // 红
  set_row(data, count, 5, 0, 0.45F); // 蓝：差 0.05 < 0.15
  set_row(data, count, 6, 0, 0.80F); // 哨兵
  set_row(data, count, 7, 0, 0.20F); // 步兵
  set_visible_corners(data, count, 0);
  const auto armors = fe::detail::decode_pose_output(
      data.data(), 20, count, true, 0.5, 0, 0, 0.30F, 0.5F, 0.15F, true);
  ASSERT_EQ(armors.size(), 1U);
  EXPECT_EQ(armors[0].color, fe::ArmorColor::Unknown);
}

// 评审 P2-1：布局判据原本用 dims[1] <= 32 猜 channel-first，channel-last 的
// N 恰好 <= 32 会误判、N == 20 时还能静默通过 "rows == 20"。现在按 20/21 通道
// 显式判定，三种形状各自钉死。
TEST(SingleDetectorOutputLayout, ExplicitTwentyChannelsChannelFirst) {
  const fe::detail::OutputLayout layout =
      fe::detail::detect_output_layout({1, 20, 84});
  ASSERT_TRUE(layout.ok);
  EXPECT_TRUE(layout.channel_first);
  EXPECT_FALSE(layout.ambiguous);
  EXPECT_EQ(layout.rows, 20);
  EXPECT_EQ(layout.count, 84);
}

TEST(SingleDetectorOutputLayout, DetectsChannelLastEvenWhenCountBelow32) {
  // N=8 < 32：旧判据会把 dims[1]=8 当成通道数（channel-first）并报 rows != 20
  const fe::detail::OutputLayout small =
      fe::detail::detect_output_layout({1, 8, 20});
  ASSERT_TRUE(small.ok);
  EXPECT_FALSE(small.channel_first);
  EXPECT_EQ(small.rows, 20);
  EXPECT_EQ(small.count, 8);
  const fe::detail::OutputLayout large =
      fe::detail::detect_output_layout({1, 84, 20});
  ASSERT_TRUE(large.ok);
  EXPECT_FALSE(large.channel_first);
  EXPECT_EQ(large.count, 84);
}

TEST(SingleDetectorOutputLayout, RejectsShapeWithoutTwentyChannels) {
  for (const std::vector<std::int64_t> &dims :
       {std::vector<std::int64_t>{1, 32, 84},
        std::vector<std::int64_t>{1, 84, 32},
        std::vector<std::int64_t>{1, 0, 0},
        std::vector<std::int64_t>{1, 22, 84}}) {
    const fe::detail::OutputLayout layout =
        fe::detail::detect_output_layout(dims);
    EXPECT_FALSE(layout.ok) << "dims[0]=" << dims[0] << " dims[1]=" << dims[1]
                            << " dims[2]=" << dims[2];
  }
  // 非 3-D 输出同样不满足契约
  EXPECT_FALSE(fe::detail::detect_output_layout({1, 20, 84, 1}).ok);
  EXPECT_FALSE(fe::detail::detect_output_layout({20, 84}).ok);
}

TEST(SingleDetectorOutputLayout, FlagsAmbiguousShapeAndPrefersContract) {
  // dims[1] == dims[2] == 20：形状分不清方向，按训练契约取 channel-first 并置
  // ambiguous，让调用方打一次 WARN。
  const fe::detail::OutputLayout layout =
      fe::detail::detect_output_layout({1, 20, 20});
  ASSERT_TRUE(layout.ok);
  EXPECT_TRUE(layout.ambiguous);
  EXPECT_TRUE(layout.channel_first);
  EXPECT_EQ(layout.rows, 20);
  EXPECT_EQ(layout.count, 20);
}

TEST(SingleDetectorDecode, HighScoreColorRemainsUnknownByDefault) {
  auto data = make_channel_first(1);
  set_row(data, 1, 0, 0, 150.0F);
  set_row(data, 1, 1, 0, 125.0F);
  set_row(data, 1, 2, 0, 100.0F);
  set_row(data, 1, 3, 0, 50.0F);
  set_row(data, 1, 4, 0, 0.95F); // 红
  set_row(data, 1, 6, 0, 0.95F); // 哨兵
  set_visible_corners(data, 1, 0);
  const auto armors = fe::detail::decode_pose_output(data.data(), 20, 1, true,
                                                     1.0, 0, 0, 0.30F, 0.5F);
  ASSERT_EQ(armors.size(), 1U);
  EXPECT_EQ(armors[0].color, fe::ArmorColor::Unknown);
  EXPECT_EQ(armors[0].id, 0);
  EXPECT_NEAR(armors[0].confidence, 0.95F, 1e-5F);
}

TEST(SingleDetectorOutputLayout, AcceptsTwentyOneChannelsChannelFirstAndLast) {
  const auto cf = fe::detail::detect_output_layout({1, 21, 84});
  ASSERT_TRUE(cf.ok);
  EXPECT_TRUE(cf.channel_first);
  EXPECT_FALSE(cf.ambiguous);
  EXPECT_EQ(cf.rows, 21);
  EXPECT_EQ(cf.count, 84);

  const auto cl = fe::detail::detect_output_layout({1, 84, 21});
  ASSERT_TRUE(cl.ok);
  EXPECT_FALSE(cl.channel_first);
  EXPECT_FALSE(cl.ambiguous);
  EXPECT_EQ(cl.rows, 21);
  EXPECT_EQ(cl.count, 84);

  const auto amb = fe::detail::detect_output_layout({1, 21, 21});
  ASSERT_TRUE(amb.ok);
  EXPECT_TRUE(amb.channel_first);
  EXPECT_TRUE(amb.ambiguous);
  EXPECT_EQ(amb.rows, 21);
  EXPECT_EQ(amb.count, 21);
}

TEST(SingleDetectorDecode, DecodesHeavyKindFrom21Channels) {
  const int count = 1;
  auto data = make_channel_first_heavy(count);
  // 框 100x50 @ (150,125)；红 0.9 / 蓝 0.1；哨兵 0.2 / 步兵 0.3 / 重装 0.8
  set_row(data, count, 0, 0, 150.0F);
  set_row(data, count, 1, 0, 125.0F);
  set_row(data, count, 2, 0, 100.0F);
  set_row(data, count, 3, 0, 50.0F);
  set_row(data, count, 4, 0, 0.90F); // 红
  set_row(data, count, 5, 0, 0.10F); // 蓝
  set_row(data, count, 6, 0, 0.20F); // 哨兵
  set_row(data, count, 7, 0, 0.30F); // 步兵
  set_row(data, count, 8, 0, 0.80F); // 重装
  // 关键点从 ch9 开始：(100,100)(200,100)(200,150)(100,150)
  set_row(data, count, 9, 0, 100.0F);
  set_row(data, count, 10, 0, 100.0F);
  set_row(data, count, 11, 0, 1.0F);
  set_row(data, count, 12, 0, 200.0F);
  set_row(data, count, 13, 0, 100.0F);
  set_row(data, count, 14, 0, 1.0F);
  set_row(data, count, 15, 0, 200.0F);
  set_row(data, count, 16, 0, 150.0F);
  set_row(data, count, 17, 0, 1.0F);
  set_row(data, count, 18, 0, 100.0F);
  set_row(data, count, 19, 0, 150.0F);
  set_row(data, count, 20, 0, 1.0F);

  const auto armors = fe::detail::decode_pose_output(
      data.data(), 21, count, true,
      /*scale=*/0.5, /*pad_x=*/0, /*pad_y=*/0,
      /*conf=*/0.25F, /*iou=*/0.5F,
      /*color_margin=*/0.15F, /*confirm_color=*/true);
  ASSERT_EQ(armors.size(), 1U);
  EXPECT_EQ(armors[0].id, 2); // 重装
  EXPECT_EQ(armors[0].color, fe::ArmorColor::Red);
  EXPECT_NEAR(armors[0].confidence, 0.8F, 1e-5F); // min(颜色, 重装)
  ASSERT_EQ(armors[0].corners.size(), 4U);
  EXPECT_NEAR(armors[0].corners[0].x, 200.0F, 1e-3F);
  EXPECT_NEAR(armors[0].corners[0].y, 200.0F, 1e-3F);
}
