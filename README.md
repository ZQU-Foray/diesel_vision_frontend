# diesel_vision_frontend

> **L3** · owner 角色：视觉

视觉前端：装甲板检测 + PnP 几何

对外输出逐帧 `Observation`（相机系位置、板法向、板号、置信度）；多源融合、跟踪与 `WorldSnapshot` 生成归 `diesel_vision_backend`。

---

## 快速开始

> 已搭建双模型装甲板检测、PnP 解算与逐板处理调用链，并完成本地构建及单元测试；真实相机标定和实机闭环仍待验证。

双模型入口对同帧图像只预处理一次，并行运行颜色/角点和图案两个独立 ONNX Runtime Session；仍保持同帧配对。当前仅使用现有 CPU 推理后端，性能需按部署设备复测。

当前 Pose 训练标签契约为 **0=红、1=蓝**（图案模型类别另行定义）。2026-11-08 已纠正本地训练配置、当前 `best.pt`/`best.onnx` 的类别名称和 `DualDetector` 的数字→颜色映射；换用其他 Pose 权重前必须核对该权重自身的标签数字约定，不能仅凭显示名称推断。

正式图像入口 `process_armor_frame(DualDetector&, Solver&, ArmorSize, image)` 只接受双模型：颜色/外轮廓四角与图案唯一配对后，用外轮廓四角直接做 PnP。旧 `[1,26,N]` 单模型前端已移除；`sp_lightbar_geometry` 仅是历史仿真适配工具，真实链路不使用灯条端点。独立的海康 MVS 相机调试工具只采图、检测并可选显示相机系 PnP，不接串口、Tracker、云台控制或开火；实机外参与时间对齐尚未验证。

## 多目标检测抽象

前端按「一类目标 = 一个 `Detector` 实现」组织：`TargetClass` 声明类别（装甲板、能量机关、前哨站、基地、未知），
`Detector` 接口只要求 `target_class()` 与 `detect(bgr, stamp_ns) → std::vector<Observation>`，
`Observation` 是前后端之间唯一的逐帧契约（类别、像素四角、相机系位置、法向、置信度、时间戳、来源、板号、重投影误差）。

装配由 `config/vision.conf` 驱动（最小 `key=value` 格式，不引入 YAML 依赖）：

```
enabled = armor
armor.pose_model = /path/pose.onnx
armor.pattern_model = /path/pattern.onnx
```

**新增一类目标只需要三处改动**：一个继承 `Detector` 的实现文件、一行 `DIESEL_REGISTER_DETECTOR("名字", 类别, 工厂)`、
一段 `enabled` + `<名字>.*` 配置。核心流水线、`DetectorRegistry` 与后端消费代码都不改；
`test/test_detector_registry.cpp` 用假检测器把这条契约钉成回归测试（未注册名、重复注册、重复键、非法数字都直接报错，不静默降级）。

装甲板是首个实现 `ArmorDetector`：内部仍是 `DualDetector` 双模型 + `PnP`，无标定时只输出像素四角并显式置 `normal_valid=false`，
不会伪造位置。

### 实车相机只读调试

安装海康 MVS SDK 后，构建会额外生成 `diesel_vision_frontend_camera_debug`。先关闭占用相机的 MVS 预览，确认相机处于连续采集模式。仅测试检测时运行：

```bash
source /opt/ros/humble/setup.bash
cd /home/user/work/diesel_ws
colcon build --packages-select diesel_vision_frontend --cmake-args -DCMAKE_BUILD_TYPE=Release
./install/diesel_vision_frontend/lib/diesel_vision_frontend/diesel_vision_frontend_camera_debug \
  --pose-model /path/to/pose.onnx --pattern-model /path/to/pattern.onnx --threads 8
```

要看 PnP，再传入与**当前图像分辨率一致**的标定文件，以及**本次目标外轮廓实测**宽高（毫米）：

```bash
./install/diesel_vision_frontend/lib/diesel_vision_frontend/diesel_vision_frontend_camera_debug \
  --pose-model /path/to/pose.onnx --pattern-model /path/to/pattern.onnx \
  --calibration /path/to/camera_calibration.yaml \
  --armor-width-mm <实测宽> --armor-height-mm <实测高> --threads 8
```

窗口绿色为双模型唯一配对后的装甲板、黄色小点数字 0–3 为外轮廓角点顺序，右侧显示两模型候选数、配对数、类别、置信度、相机系 `xyz`（米）与 PnP 重投影误差。`q`/Esc 退出。未配对候选仅计数，不画框；无外轮廓实测尺寸时只做检测，不报告距离。相机分辨率与标定不符会禁用 PnP。此入口没有任何云台控制链路。

```bash
# 1. 拉取（仓齐备后改为从元仓 diesel_ws 一键拉取）
git clone git@github.com:ZQU-Foray/diesel_vision_frontend.git
cd diesel_vision_frontend

# 2. 依赖安装
rosdep install -y -r --from-paths . --ignore-src --rosdistro humble

# 3. 构建
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release

# 4. 运行
# （待装配根就绪后补充）
```

## 依赖

| 类型 | 依赖 |
|---|---|
| **自研仓** | X2、L1、L2、L3 |
| **第三方** | OpenCV · TensorRT · ROS 2 Humble |

## 接口

| 产出 | 内容 |
|---|---|
| `WorldSnapshot` | 区域级抽象状态（**非**原始传感器数据）· 纯函数 · 定长 |
| 目标感知 | 装甲板检测/跟踪结果 |
| 融合态势 | 多源去重 / 坐标统一 / 时间对齐 / 置信度仲裁 |

`WorldSnapshot` 字段分区（详见 `diesel_interfaces`）：A `self` · B `allies[2]` · C `enemies[3]` ·
D `game` · E `context` · F `temporal`。

## `WorldSnapshot` 四条设计原则（违反任何一条都会破坏下游）



1. **定长**——不用变长数组（RL 需固定输入）；缺失用 `valid` 标志

2. **区域离散化优先**——用 `region_id` 代替原始坐标

   > 这是**关键耦合**：区域化状态 → 轻量对局仿真成为可能 → 红队 RL 可行

3. **带 `age` 与 `confidence`**——让决策器知道信息**多旧**、**多可信**

4. **纯函数、零 ROS 依赖**——可单元测试、可被仿真与实车共用



## 纪律



- `WorldSnapshot` 的 schema **必须与仿真输出完全一致**，否则离线闭环断裂

- 本仓是态势的**唯一权威来源**；其他仓不得自行拼凑世界状态

- 自瞄的目标感知细节在 `diesel_auto_aim`，本仓只提供**装甲板级**的原始感知

## 上下游

| 方向 | 对象 |
|---|---|
| **上游**（本仓依赖谁） | `diesel_interfaces` · `diesel_platform` · `diesel_localization` |
| **下游**（谁依赖本仓） | `diesel_auto_aim` · `diesel_decision` · `diesel_robots` · `diesel_ws` |

## 参考

- [算法结构](https://github.com/ZQU-Foray/foray_docs/blob/main/algorithm_structure.md)
- [仓库结构](https://github.com/ZQU-Foray/foray_docs/blob/main/repository_structure.md)
- [组织贡献指南](https://github.com/ZQU-Foray/.github/blob/main/CONTRIBUTING.md)

## 单模型入口（解耦版，对照实现）

本分支新增 SingleDetector：一份 YOLO-pose 权重同时输出颜色与兵种，默认不替换 DualDetector。

### 输出契约

ONNX 输出形状仍为 [1,20,N]：通道 0..3 是框，4..7 是四个独立二分类概率 [红, 蓝, 哨兵, 步兵]，
8..19 是四个角点 (x,y,visibility)。解码时颜色取 p(红)/p(蓝) 的赢家，兵种取 p(哨兵)/p(步兵) 的赢家，
候选置信度取两个赢家概率的较小值；class_id = 2*color + kind，与 ArmorDetection 语义保持一致。

### 输入尺寸

构造函数支持矩形输入：SingleDetector(model, threads, width, height)。
宽高比与模型一致时（例如 1440x1080 相机画面配 768x576 输入）letterbox 退化为普通缩放，不产生 padding。
相机调试工具新增 --input-width/--input-height。

### 训练侧

颜色/兵种解耦由 02_train/factorized_loss.py 覆写 PoseLoss26 的分类损失实现；
框与角点分配仍使用 4 类联合标签，box/pose/dfl 损失不变。详见 docs/CONTRACT_factorized_v2.md。


### 768x576（4:3）模型契约

相机画面 1440x1080 / 720x540 都是 4:3；输入改成 768x576 后等比缩放可铺满，不产生灰边。

- 模型输入：[1,3,576,768] float32，RGB /255；输出仍为 [1,20,N]。
- 前端：SingleDetector(model, threads, 768, 576)，或相机工具 --input-width 768 --input-height 576。
- 训练：02_train/train_factorized.py --width 768 --height 576。

实测（433 张验证图、648 GT、IoU 0.5 一对一匹配）：

| 指标 | 640x640 解耦 | 768x576 解耦 |
|---|---:|---:|
| 匹配召回 | 97.07% | 97.22% |
| 4 类准确率 | **95.39%** | 92.70% |
| 颜色准确率 | **97.93%** | 96.98% |
| 兵种准确率 | **97.46%** | 93.02% |
| 角点均值 px | 3.35 | 3.28 |
| CPU 中位耗时 ms | 22.0 | 21.2 |

结论：768x576 的几何与耗时略好，但分类指标在这批数据上反而下降（4 类 -2.7pp，兵种 -4.4pp）。
当前不改默认部署，继续用 640x640 解耦权重；768x576 作为已验证可用的备选，等补数据或调训练后再评估。


### 颜色不确定门限（2026-12-02）

SingleDetector 新增 color_margin（默认 0.2）：当 |p(红) − p(蓝)| 小于门限时，
该目标的 color_uncertain 置 true，同时仍给出当前赢家颜色与 color_confidence。
下游可以据此保持上一帧颜色、不切换目标或不开火，把「颜色判错」变成「颜色不确定」。

相机调试工具新增 --color-margin，并在打开相机后默认关闭自动白平衡（--keep-auto-white-balance 可跳过），
避免色温漂移导致红蓝翻转。

验证（颜色损失权重 2.0 的权重，433 张验证图、629 个匹配目标）：

- 颜色准确率 97.93% → 99.68%（错误 13 → 2）；
- 两个颜色错误的目标，|p红−p蓝| 都小于 0.05，会被 0.2 门限标记为不确定；
- 门限以上（≥0.2）的 624 个目标颜色全部正确；不确定样本只有 5 个（0.8%），代价可接受。

