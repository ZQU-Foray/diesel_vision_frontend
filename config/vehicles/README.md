# config/vehicles —— 迁移期副本（权威位置在装配根 diesel_robots）

本目录只是**迁移期副本**，不是兵种配置的权威来源。

组织规范要求 launch/config 归**装配根** `diesel_robots`，所以这些兵种档案的最终
归属是 `diesel_robots` 里的 config 结构。当前 `diesel_robots` 仓只有文档、还没有
config 目录，若立刻把档案整体迁走，前端仓就无法独立构建与测试（`test_detection_geometry`
与 `test_vehicle_profile` 直接读本目录的 `standard3/hero/sentry`），因此本 PR 只在
这里留一份副本并记录迁移状态，**不删配置、不改代码里的默认路径**。

迁移方式：`diesel_robots` 的 config 结构落地后，把这些 `*.conf` 整体迁过去，然后
删除本目录，并把下面的解析顺序收敛成"只认装配根/安装 share"。

## 当前被谁消费

| 消费方 | 用法 | 位置 |
|---|---|---|
| `ArmorDetector` | 装配时读 `armor.vehicle = <name>` → `load_vehicle_profile(name)`，由档案决定 letterbox 几何、内参、板尺寸 | `src/armor/armor_detector.cpp` |
| ROS 壳 | 参数 `vehicle`（默认 `infantry`）→ `load_vehicle_profile`，启动日志打印档案摘要 | `ros/frontend_node.cpp`（feat/ros-shell 分支） |
| 单元测试 | `test_detection_geometry` / `test_vehicle_profile` 直接读本目录的档案 | `test/` |
| 安装期产物 | `install(DIRECTORY config/vehicles DESTINATION share/<pkg>/config)` | `CMakeLists.txt` |

工具链`tools/camera_debug`不读本目录：它用 `--calibration <FileStorage>` 自己带内参，
与兵种档案是两条路。

## 档案目录解析顺序

`vehicle_profile_dir()` 的顺序固定为：

1. 环境变量 `DIESEL_VEHICLE_DIR`（旧名 `FORAY_VEHICLE_DIR` 兼容）——显式覆盖，
   不检查存在性；
2. 安装期 share 目录 `<prefix>/share/diesel_vision_frontend/config/vehicles`——
   由本库真实路径（`dladdr`）推出，只读/移动部署也能命中；
3. 源码树 `<package>/config/vehicles`（即本目录）——**仅开发机兜底**，命中时向
   stderr 打一次警告；
4. 全都不存在时抛 `VehicleProfileError`，消息里列出所有尝试路径。

迁移到装配根之后，顺序里的第 3 条（源码树兜底）应当去掉，让"前端仓自带一份档案"
这种临时状态自然消失。

## 文件

| 文件 | 兵种 | 说明 |
|---|---|---|
| `standard3.conf` | 标准步兵 3 号（默认 `kDefaultVehicleName`） | 1440x1080 / Hikrobot MV-CS016-10UC，内联内参与手眼外参，实机标定 |
| `infantry.conf` | 步兵 | 与 standard3 共用同一台相机与标定值，未单独重标 |
| `heavy.conf` | 重装 | **占位档案**：沿用 standard3 的相机与内参；当前模型不识别重装（`target_type` 只输出哨兵/步兵），板尺寸 0.135x0.125 本身就是小装甲板口径（重装同小板），无需改；启用前只需重训加类 + 补标定 |
| `hero.conf` | **非兵种**（16:10 测试档案） | 文件名历史遗留，**本队没有「英雄」兵种**。唯一用途：提供 1920x1200 非 4:3 参数，供 `test_detection_geometry` 验证上下居中 padding；其余字段全为占位 |
| `sentry.conf` | 哨兵 | **占位档案**：无实机相机，分辨率/内参全是占位、`intrinsics_status = uncalibrated`（模型能识别哨兵，但本档案没有真实内参，见下节 PnP 说明） |
| `template.conf` | —— | 新兵种拷贝模板，不参与运行 |

新增/修改兵种档案的字段语义见 `include/diesel_vision_frontend/common/vehicle_profile.hpp`；
换兵种只换 conf，不改代码。

## 兵种范围（本期）

模型兵种分支只有 **哨兵 / 步兵** 两个通道，`target_type` 的实际取值是 `0` 哨兵、
`1` 步兵；`2` 重装是**协议预留值**，当前模型未训练该类、不会产生（见
`include/diesel_vision_frontend/common/observation.hpp`）。因此 `heavy.conf` /
`hero.conf` 只是"按名引用时给保守默认值"的占位档案，不代表这两个兵种已被识别；
它们与 `sentry.conf` 的 `intrinsics_status = uncalibrated` 都保持原样。

## PnP 与占位档案

`ArmorDetector` 装配时只看档案声明的内参状态：`intrinsics_status = calibrated`
才带 `camera_matrix`/`distortion` 建 `Solver`；`uncalibrated` 时置
`pnp_disabled = true`，**不臆造内参**，只输出像素四角（`pose_valid` /
`normal_valid` 恒为 false）。因此 `sentry.conf`（哨兵能识别，但本档案没有真实
内参）与 `hero.conf`（16:10 测试档案，非兵种）在使用时 PnP 被显式禁用；能出
位姿的只有 `standard3` / `infantry` / `heavy` 三个 calibrated 档案。
