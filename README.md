# diesel_vision_frontend

## 2026-12-01 四板叠加（相机调试台）

`armor/vehicle_plate_model`：四板整车的纯几何，与后端 `TargetState` 的 r / l / h 同口径；
可由一块已 PnP 的板反推车心，再正推四块板。
`tools/camera_debug` 用 `--vehicle-radius-mm` 打开叠加：绿框=识别到的板、灰白框=由车心推出来的四块板、紫十字=车心。不画板号、朝向箭头或坐标。
竖直向上按"相机 -Y"假设，尚未接云台外参，不代表实测标定；半径不给就不画。

## 2026-11-21 模拟相机标记板识别

arm/color_marker：识别BGR图像上红/绿/蓝/黄色圆标中心，已知中心间距，PnP输出ArmObservation。
只用于专用彩色标记板仿真验证，不替代真实物体YOLO识别；需四标完整、各颜色唯一、正深度、内参和重投影检查。
src/arm/marker_sim_bridge.cpp提供图像文件与内参输入，输出相机系位姿与标注图；不读取仿真物体坐标，不做基座变换。

## src按业务分区（2026-11-14）

```text
src/
├── armor/   装甲板相关接口（单模型为当前入口，双模型仅供历史对照）
├── arm/     机械臂目标观测校验（尚无真实识别器）
└── common/  多业务检测器注册与配置装配
```

公共include已按arm/armor/common分区，仓内调用方已同步更新；**历史灯条几何仍仅为仿真辅助，未加入真实检测链。**

> ⚠️ **BREAKING**：公共头从 `include/diesel_vision_frontend/xxx.hpp` 迁到 `include/diesel_vision_frontend/armor/xxx.hpp` 或 `common/xxx.hpp`，**不保留转发头**。下游按老路径 `#include` 会直接编译失败，需同步改路径。

## 机械臂观测预研（2026-11-14）

新增机械臂观测契约 `arm/observation.hpp`：相机系目标完整旋转/平移、采样纳秒戳、有效位、重投影误差与置信度。纯校验函数拒绝非有限、反射/非正交旋转、无效深度和未打戳观测；不实现尚无数据/相机支持的识别器，不注册假检测器。PnP仍归前端，坐标转换与运动学归后端。此接口为待评审C++草案，尚非interfaces冻结消息。

> **L3** · owner 角色：视觉

视觉前端：装甲板、机械臂目标等业务的识别与 PnP 几何。装甲板检测已实现，机械臂当前仅建立观测接口。

对外输出逐帧 `Observation`（相机系位置、板法向、置信度）；多源融合、跟踪与 `WorldSnapshot` 生成归 `diesel_vision_backend`。
单模型输出提供兵种候选 `target_type`，不提供稳定局部板号，因此 `armor_id=-1`；后端按几何关联。颜色未经独立验收时为 `Unknown`。
`target_type` 取值为 `0` 哨兵 / `1` 步兵 / `2` 重装，`-1` 为未知。哨兵、步兵、重装统一使用小装甲板，见 [config/vehicles/README.md](diesel_vision_frontend/config/vehicles/README.md)。
位置与法向均在相机坐标系输出；PnP 的相机系旋转先求法向，云台外参只用于独立的云台系结果，不能混用。

---

## 快速开始

> 当前正式入口为单模型装甲板检测、PnP、后端跟踪和干跑角度输出；双模型保留历史对照。

关于模型输出的历史描述已更正，详见 [2026-12-11 决策记录](decision.md#output-contract-correction)。
当前模型颜色默认输出 `Unknown`，`auto_aim --arm` 会拒绝启动；无 MCU 干跑仍可验证检测、PnP、跟踪与角度输出。

当前 Pose 训练标签契约为 **0=红、1=蓝**（图案模型类别另行定义）。2026-11-08 已纠正本地训练配置、当前 `best.pt`/`best.onnx` 的类别名称和 `DualDetector` 的数字→颜色映射；换用其他 Pose 权重前必须核对该权重自身的标签数字约定，不能仅凭显示名称推断。

## 唯一公开入口与迁移（2026-12-12）

**唯一公开入口**：`SingleDetector`（检测）+ `Solver`（PnP）+ `Observation`（逐帧契约）。
新代码只依赖这三样。

历史双模型链路（`DualDetector`、`ArmorPipeline`、`ArmorObservation`、`VisionFrameResult`、
`process_armor_solver/frame`）已标注 `[[deprecated("use SingleDetector + Solver + Observation")]]`：

- **保留不删**：图案模型对照实验与历史调试工具仍在用，删掉会断掉迁移期证据；
- **新代码引入即编译告警**（`-Wdeprecated-declarations`），CI 与本地都能看到；
- 告警抑制只发生在旧链路自身的实现 TU（文件内 `#pragma`）与两个旧链路测试目标
  （`-Wno-deprecated-declarations`），没有全局关闭。
- **后续清理建议**：迁移期结束后，旧链路应当用**编译开关**（例如
  `-DDIESEL_ENABLE_DEPRECATED_DUAL_DETECTOR=OFF`）整块剔出构建，而不是长期只靠
  `[[deprecated]]` 告警——告警只约束新代码，旧工具与旧测试目标还会一直把代码留在
  构建里。

`sp_lightbar_geometry` 仅是历史仿真适配工具，真实链路不使用灯条端点。海康相机调试工具只采图、检测并可选显示相机系 PnP；实机外参与时间对齐仍需验收。

### 单模型输出契约（解耦头，非联合四类）

模型输出 `[1, 21, N]`，每列 = 4 个框参数 + 5 个类别分 + 4×3 关键点：

| 通道 | 含义 |
|---|---|
| ch4 / ch5 | **颜色分支**：红 / 蓝 |
| ch6 / ch7 / ch8 | **兵种分支**：哨兵 / 步兵 / 重装 |

- 颜色与兵种**各自 argmax**，不是各通道联合 argmax（联合 argmax 会把红步兵判成哨兵）；兵种逐通道 argmax（sentry / infantry / heavy → `0/1/2`）；
- **兼容旧权重**：`[1, 20, N]`（4 框 + 4 类别分 + 12 关键点，兵种只有 ch6 哨兵 / ch7 步兵）仍按原布局解码，只输出 `target_type` 0/1；21 通道权重支持重装 `2`；
- 候选置信度 = `min(颜色分, 兵种分)`，默认候选阈值 **0.30**（`SingleDetectorOptions::conf_thres`）；
- 颜色默认输出 **`Unknown`**：当前权重高点颜色仍会错，只有显式打开
  `confirm_color=true`（需先独立验收颜色）才输出红/蓝；
- 局部板号不提供（`armor_id=-1`），由后端按几何关联。

#### 张量契约与路径解析（换权重前必须核对）

- **输出名固定 `output0`**（`single_detector.cpp` 的 `output_names_`）：模型导出时
  名字不是 `output0` 就拿不到输出。
- **输入几何**：默认 **640×480**；写了 `armor.vehicle` 时按档案的
  `model.input_w` / `model.input_h`（优先级高于 `armor.pose_side`）。帧按**等比**
  缩放后居中 letterbox，空白补 **114**，再转 RGB 并归一化到 `[0, 1]`。
- **输出布局判定**（见 `detail::detect_output_layout`）：
  `dims[1] == 20/21` → channel-first `[1, rows, N]`；`dims[2] == 20/21` →
  channel-last `[1, N, rows]`；两个维度都不是 20/21 → 直接抛 `runtime_error` 并打印
  实际形状（**不再**用 `dims[1] <= 32` 猜方向）；两者同时为 20/21（即 N == rows）→
  按训练契约取 channel-first，并打一次 WARN 说明布局有歧义。
- **相对模型路径**：`armor.pose_model` 给相对路径时按**当前工作目录（CWD）**
  解析——默认前缀 `models/`，可用环境变量 `DIESEL_MODEL_DIR` 覆盖；**不是**相对
  包目录、也不是相对 `vision.conf` 所在目录。换启动目录会直接找不到权重，部署
  建议用绝对路径。

## 多目标检测抽象

前端按「一类目标 = 一个 `Detector` 实现」组织：`TargetClass` 声明类别（装甲板、能量机关、前哨站、基地、未知），
`Detector` 接口只要求 `target_class()` 与 `detect(bgr, stamp_ns) → std::vector<Observation>`，
`Observation` 是前后端之间唯一的逐帧契约（类别、像素四角、相机系位置、法向、置信度、时间戳、来源、板号、重投影误差）。

装配由 `config/vision.conf` 驱动（最小 `key=value` 格式，不引入 YAML 依赖）：

```
enabled = armor
armor.pose_model = /path/pose.onnx
```

**新增一类目标只需要三处改动**：一个继承 `Detector` 的实现文件、一行 `DIESEL_REGISTER_DETECTOR("名字", 类别, 工厂)`、
一段 `enabled` + `<名字>.*` 配置。核心流水线、`DetectorRegistry` 与后端消费代码都不改；
`test/test_detector_registry.cpp` 用假检测器把这条契约钉成回归测试（未注册名、重复注册、重复键、非法数字都直接报错，不静默降级）。

装甲板是首个实现 `ArmorDetector`：内部使用 `SingleDetector` + `PnP`。

`Observation` 的有效性分两层、互相独立（禁止再用"重投影误差 0"当哨兵）：

| 字段 | 语义 | 置 false 时 |
|---|---|---|
| `pose_valid` | 位置可用：PnP 成功、平移有限且深度为正 | `xyz_camera` 全 0，重投影误差无意义 |
| `normal_valid` | 法向可信：还需 PnP 无镜像歧义（`pnp_ambiguous=false`） | `normal_camera` 全 0、`yaw` 无意义 |

判定口径由纯函数 `classify_pose_validity(PnPResult)` 统一给出，检测器只做搬运，
单测钉住"PnP 失败 → 两个都 false"与"成功但镜像歧义 → `pose_valid=true` /
`normal_valid=false`"两组边界。

### 档案目录解析顺序

`vehicle_profile_dir()` 不再依赖编进库里的源码绝对路径，顺序为：

1. 环境变量 `DIESEL_VEHICLE_DIR`（旧名 `FORAY_VEHICLE_DIR` 兼容）——显式覆盖，不检查存在性；
2. 安装期 share 目录 `<prefix>/share/diesel_vision_frontend/config/vehicles`——由本库真实
   路径（`dladdr`）推出，移动/只读部署也能命中；
3. 源码树 `<package>/config/vehicles`——**仅开发机兜底**，命中时向 stderr 打一次警告；
4. 全都不存在时抛 `VehicleProfileError`，消息里列出**所有**尝试路径。

解析逻辑拆成纯函数 `choose_vehicle_dir()` / `install_vehicle_dir_from_library()`，
单测覆盖"环境变量命中 / 安装目录命中 / 全部失败诊断"。

**`config/vehicles/` 是迁移期副本**：组织规范要求 launch/config 归装配根，兵种档案的
权威位置应当是 `diesel_robots`。该仓目前只有文档、没有 config 结构，整仓迁走会让前端
无法独立构建与测试，因此暂留副本，迁移条件与消费方清单见
[config/vehicles/README.md](diesel_vision_frontend/config/vehicles/README.md)。

#### 已知限制（兵种档案）

- `sentry.conf` 与 `hero.conf` 是**占位档案**（`intrinsics_status = uncalibrated`，
  相机型号是 `TODO`）：使用它们时 **PnP 被显式禁用**（不臆造内参），
  `Observation` 只能输出像素四角，`pose_valid` / `normal_valid` 恒为 false、
  `xyz_camera` 全 0。
- 只有 `standard3` / `infantry` / `heavy` 是 `calibrated`，可用 PnP。

### 检测器注册的显式入口

注册仍靠 `DIESEL_REGISTER_DETECTOR` 的静态初始化（共享库/插件路径行为不变）。
静态链接或部分链接场景下，注册 TU 可能因"无外部引用"被链接器丢弃，入口处调用一次：

```cpp
diesel_vision_frontend::ensure_detectors_registered();  // 幂等，重复调用不抛
```

新增一类检测器时，除了注册宏，还要提供 `register_<name>_detector()` 并加入
`ensure_detectors_registered()`，保证静态链接同样可用。

### 实车相机只读调试

安装海康 MVS SDK 后，构建会额外生成 `diesel_vision_frontend_camera_debug`。先关闭占用相机的 MVS 预览，确认相机处于连续采集模式。仅测试检测时运行：

```bash
source /opt/ros/humble/setup.bash
cd /home/user/work/diesel_ws
colcon build --packages-select diesel_vision_frontend --cmake-args -DCMAKE_BUILD_TYPE=Release
./install/diesel_vision_frontend/lib/diesel_vision_frontend/diesel_vision_frontend_camera_debug \
  --pose-model /path/to/pose.onnx --pattern-model /path/to/pattern.onnx --threads 8
```

要看 PnP，再传入与**当前图像分辨率一致**的标定文件，以及**当前模型四点对应的 PnP 物点尺寸**（毫米）。当前灯带端点模型用灯带间距 × 灯带长度 `135 × 56`；历史外轮廓模型用 `135 × 125`：

```bash
./install/diesel_vision_frontend/lib/diesel_vision_frontend/diesel_vision_frontend_camera_debug \
  --pose-model /path/to/pose.onnx --pattern-model /path/to/pattern.onnx \
  --calibration /path/to/camera_calibration.yaml \
  --armor-width-mm <实测宽> --armor-height-mm <实测高> --threads 8
```

以下为历史双模型工具的显示说明。窗口绿色为双模型唯一配对后的装甲板、黄色小点数字 0–3 为外轮廓角点顺序，右侧显示两模型候选数、配对数、类别、置信度、相机系 `xyz`（米）与 PnP 重投影误差。`q`/Esc 退出。未配对候选仅计数，不画框；无外轮廓实测尺寸时只做检测，不报告距离。相机分辨率与标定不符会禁用 PnP。此入口没有任何云台控制链路。

```bash
# 1. 拉取（仓齐备后改为从元仓 diesel_ws 一键拉取）
git clone git@github.com:ZQU-Foray/diesel_vision_frontend.git
cd diesel_vision_frontend

# 2. 哨兵环境依赖安装（核心包 + ROS 薄壳包）
rosdep install -y -r --from-paths diesel_vision_frontend diesel_vision_frontend_ros \
  --ignore-src --rosdistro humble
# 步兵/重装环境只安装核心包依赖，不拉取 onboard/ROS 薄壳依赖
# rosdep install -y -r --from-paths diesel_vision_frontend --ignore-src --rosdistro humble

# 3. 构建核心库 + 哨兵 ROS 薄壳（哨兵环境）
# 薄壳在独立 package diesel_vision_frontend_ros，依赖 rclcpp/rclcpp_components/
# std_msgs/geometry_msgs/diesel_ros_interfaces_onboard；先构建 onboard 包。
colcon build --symlink-install --packages-select diesel_vision_frontend diesel_vision_frontend_ros \
  --cmake-args -DCMAKE_BUILD_TYPE=Release

# 3b. 构建（步兵/重装：只构建核心 package，不使用 ROS 运行时）
colcon build --symlink-install --packages-select diesel_vision_frontend \
  --cmake-args -DCMAKE_BUILD_TYPE=Release

# 4. 运行
# （待装配根就绪后补充）
```

## 可选哨兵 ROS 薄壳参数

`vision_frontend_node` 使用以下 ROS 参数，核心库不依赖 ROS：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `vehicle` | `sentry` | 兵种档案名 |
| `model` | 必填 | 单模型 ONNX 路径 |
| `image_dir` / `video` | 空 | 图片目录或视频回放；都为空时用相机 |
| `rate_hz` | `50.0` | 定时器频率，必须为正 |
| `pnp_width_m` | `0.135` | PnP 灯带端点物点宽度（小装甲） |
| `pnp_height_m` | `0.056` | PnP 灯带端点物点高度（灯带长度） |

手眼与兵种档案由 `vehicle` 对应的 `config/vehicles/<name>.conf` 提供；`pnp_width_m/pnp_height_m`
只覆盖 PnP 物点尺寸，不改变档案里的整板外轮廓尺寸。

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

### 两条工程约束（踩过坑，务必遵守）

**E1 结构体 ABI 变更须联动重编**

`Observation` 等跨仓结构体末尾加字段会改变 `sizeof`。若 `install/` 里的旧 `.so` 在 `LD_LIBRARY_PATH` 中先于 build 树生效，测试二进制会按**旧布局**解释结构体，表现为用例**假失败**（2026-12-12 实测过一次，刷新 `install` 后即恢复）。

改动跨仓结构体的 PR，须在同一工作区**联动 `colcon build` 前后端**，不得只编一侧就跑测试。

**E2 报测试数字必须给命令与口径**

历史上出现过 `88 / 93 / 116 / 123` 用例数、`12 / 14 / 15` 目标数对不上的情况，原因是 build 目录残留历史 XML、以及是否安装 MVS SDK 影响条件目标。

一律用命令口径并注明环境：

```bash
ctest -N                                              # 目标数
cat build/<pkg>/test_results/**/*.gtest.xml | grep -c '<testcase'   # 用例数
```

> 本机装 MVS SDK 时目标数为 15，无 MVS 时为 14；gtest 用例数不受影响。

---

- `WorldSnapshot` 的 schema **必须与仿真输出完全一致**，否则离线闭环断裂

- 本仓是态势的**唯一权威来源**；其他仓不得自行拼凑世界状态

- 自瞄的目标感知细节在 `diesel_vision_backend`，本仓只提供**装甲板级**的原始感知

## 上下游

| 方向 | 对象 |
|---|---|
| **上游**（本仓依赖谁） | `diesel_interfaces` · `diesel_platform` · `diesel_localization` |
| **下游**（谁依赖本仓） | `diesel_vision_backend` · `diesel_decision` · `diesel_robots` · `diesel_ws` |

## 参考

- [算法结构](https://github.com/ZQU-Foray/foray_docs/blob/main/algorithm_structure.md)
- [仓库结构](https://github.com/ZQU-Foray/foray_docs/blob/main/repository_structure.md)
- [组织贡献指南](https://github.com/ZQU-Foray/.github/blob/main/CONTRIBUTING.md)
