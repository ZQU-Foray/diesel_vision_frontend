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
├── armor/   双模型装甲板检测、图案匹配、装甲板PnP与流水线
├── arm/     机械臂目标观测校验（尚无真实识别器）
└── common/  多业务检测器注册与配置装配
```

公共include已按arm/armor/common分区，仓内调用方已同步更新；历史灯条几何仍仅为仿真辅助，未加入真实检测链。

## 机械臂观测预研（2026-11-14）

新增机械臂观测契约 `arm/observation.hpp`：相机系目标完整旋转/平移、采样纳秒戳、有效位、重投影误差与置信度。纯校验函数拒绝非有限、反射/非正交旋转、无效深度和未打戳观测；不实现尚无数据/相机支持的识别器，不注册假检测器。PnP仍归前端，坐标转换与运动学归后端。此接口为待评审C++草案，尚非interfaces冻结消息。

> **L3** · owner 角色：视觉

视觉前端：装甲板、机械臂目标等业务的识别与 PnP 几何。装甲板检测已实现，机械臂当前仅建立观测接口。

对外输出逐帧 `Observation`（相机系位置、板法向、板号、置信度）；多源融合、跟踪与 `WorldSnapshot` 生成归 `diesel_vision_backend`。
装甲板观测同时保留检测得到的颜色、大小板类型和原图四角，供下游目标语义映射；`armor_id` 是前端类别，不是跟踪器内部的局部板号。没有有效 PnP 时，像素与外观字段仍可用于后续几何求解。
位置与法向均在相机坐标系输出；PnP 的相机系旋转先求法向，云台外参只用于独立的云台系结果，不能混用。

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
