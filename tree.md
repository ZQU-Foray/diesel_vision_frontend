# 目录结构说明

## 2026-12-24 双 package 结构

本仓采用两个 ROS 2 package，避免哨兵 ROS 依赖进入核心库：

- `diesel_vision_frontend/`：L3 核心算法（检测、PnP、配置、工具、测试）
- `diesel_vision_frontend_ros/`：哨兵可选 ROS 薄壳（`vision_frontend_node`）

步兵/重装只构建 `diesel_vision_frontend`；哨兵构建两个包。下方带日期的目录树仅保留历史记录，
当前构建入口以根 `README.md` 为准。

## 当前目录结构（容器布局）

```text
.
├── diesel_vision_frontend/
│   ├── include/diesel_vision_frontend/
│   ├── src/
│   ├── test/
│   ├── tools/
│   ├── config/
│   ├── CMakeLists.txt / package.xml
│   └── README.md / plan.md / decision.md
├── diesel_vision_frontend_ros/
│   ├── src/frontend_node.cpp
│   ├── CMakeLists.txt / package.xml
│   └── README.md
├── README.md / plan.md / decision.md / tree.md
└── AGENTS.md / .diesel-layer / .github/
```

## 2026-12-12 棋盘格命令行

参数组合由 GTest 检查，缺值时的退出码与诊断由进程测试检查。

`test/check_calibration_exit.cmake` 在构建棋盘格工具时检查实际进程的退出状态。

`test/test_calibration_cli.cpp` 通过 CTest 运行，无需相机或 MVS SDK。

`tools/calibration_cli.hpp` 独立解析棋盘格工具参数，不依赖相机 SDK。

目录清单描述当前分支。下方带日期的迁移记录仅反映当时状态，当前入口见 [快速开始](README.md#快速开始)。

`src/armor/single_detector.cpp` 负责单模型输出解析；`src/armor/armor_detector.cpp`
输出兵种 `target_type` 与未知局部板号 `-1`；原 `tools/backend_bridge.cpp` 联调桥与 `tools/auto_aim.cpp` 自动瞄准入口已迁至 `diesel_vision_backend`（L4），本仓不再依赖后端。


2026-11-21：`arm/color_marker.hpp`与`src/arm/color_marker.cpp`实现专用四色标记板像素检测与PnP；
`src/arm/marker_sim_bridge.cpp`为文件/文本适配，`test/test_color_marker.cpp`覆盖正常/漏标/重复色/非法输入。
不是YOLO通用抓取检测器；不读取仿真物体位姿，不做运动规划。

```text
.
├── include/diesel_vision_frontend/
│   ├── armor/   装甲板结果、单模型检测、图案匹配、PnP与处理接口
│   ├── arm/     机械臂完整相机位姿草案与校验接口
│   └── common/  TargetClass、Observation（含装甲板颜色/规格）、Detector与注册表
├── src/
│   ├── armor/   装甲板实现；历史灯条几何仅供仿真适配
│   ├── arm/     机械臂观测校验与色块识别（color_marker，仿真用）
│   └── common/  检测器注册与配置装配
├── test/        各模块独立无硬件测试
├── config/      检测器配置
├── tools/       可选相机调试入口
├── CMakeLists.txt / package.xml
├── README.md / plan.md / decision.md
└── AGENTS.md / .diesel-layer / .github/
```

2026-12-01：`armor/vehicle_plate_model.hpp` 与 `src/armor/vehicle_plate_model.cpp` 给出四板整车的纯几何
（内法向 / 板心 / 四个角点 / 外法向）以及"由单块 PnP 板反推车心"；`test/test_vehicle_plate_model.cpp` 覆盖正推反推一致性；
`tools/camera_debug.cpp` 据此在相机画面上叠加四块板。不是跟踪器或 EKF：不维护时序状态、不读后端目标；
竖直向上按相机 -Y 假设，未接云台外参。

2026-12-04：`common/detection_geometry.hpp` + `src/common/detection_geometry.cpp` 把 letterbox 几何
（档案 `model.input_w/h` → scale / 内容尺寸 / 居中 pad）独立成纯函数；`DualDetector` 与
`ArmorDetector` 都从这份几何取数，不再出现硬编码 640。`tools/vehicle_dry_run.cpp` 是只读的兵种
dry-run 入口（不开相机、不下发控制），对离线帧可输出 17 位有效数字的角点/位姿供逐位对照。

## 包含路径与边界

2026-11-14：include与src同时按业务划分。公共包含路径是破坏性变更；仓内源码、测试和工具已同步，外部调用方需要同步修改。命名空间保持`diesel_vision_frontend`（机械臂类型同在根命名空间，**无 `::arm` 子命名空间**），库目标名称不变。不保留根目录旧路径转发头。

PnP仍归前端；真实链路使用外轮廓四角，不转灯条端点。机械臂目前仅有位姿契约，不声称完成识别或抓取。

2026-12-08：前端检测由双模型收敛为**单模型** `armor/single_detector.hpp`（一个 ONNX 出框+四角+颜色+兵种）；注册表 `armor` 检测器与 `tools/auto_aim.cpp`（步兵/重装纯 C++ 自动瞄准入口）、`tools/backend_bridge.cpp`（前后端联调）均走单模型。`dual_detector` 仅作历史对照保留。新增步兵/重装兵种档案 `config/vehicles/{infantry,heavy}.conf`（共用 MV-CS016 相机标定）。

## 记录约束

不记录build/install/log/.git或缓存产物。
