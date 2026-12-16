# 开发计划

## 2026-12-12 棋盘格命令行

- [x] 验证两套棋盘尺寸选项互斥，缺值不得吞掉后续选项。

- [x] 用 CTest 检查棋盘格工具的帮助、非法输入、缺值和运行失败退出码。

- [x] 注册 test_calibration_cli，覆盖棋盘尺寸、数字错误和开关解析。

- [x] 棋盘格工具区分参数错误和执行失败。

## 2026-12-11 单模型与后端 #17 联调

- 早期输出格式判断已撤回，见[更正记录](decision.md#output-contract-correction)。
- [x] 当前模型颜色未经确认时输出 `Unknown`；兵种写 `target_type`，局部板号写 `-1`。
- [x] 联调工具不再按帧序伪造局部板号，并支持无损 PNG 回放。
- [x] 与后端 #17 本地联合构建；连续 300 帧回放有 257 帧有效干跑角度（模型仍待实拍验收）。
- [ ] Jetson 上用当前前后端源码及 TensorRT 做实拍闭环验收。


## 装甲板观测字段对齐（2026-12-08）

- [x] 逐帧 `Observation` 保留检测器已得到的装甲板颜色、大小板类型、原图四角与语义编号；不在前端猜测跟踪器局部板号。
- [x] 修正 `normal_camera` 与 `xyz_camera` 的坐标系一致性，并以非单位相机外参的 PnP 用例核对旋转矩阵。
- [ ] 装配层将这些字段映射到目标跟踪输入并用录像验证颜色、兵种、大小板和角点顺序。

## 2026-12-04 检测与 PnP 消费兵种档案（Q-14）

- 新增 `common/detection_geometry`：letterbox 由 `VehicleProfile.model.input_w/input_h` 派生
  （`scale = min(w/W, h/H)`、内容尺寸、居中 pad），`legacy_letterbox(side)` 保留旧方画布与左上对齐。
  `DualDetector` 不再硬编码 640：去 letterbox 改成 `(x - pad)/scale`，pad=0 时与旧实现逐位相同。
- 权重张量决定画布、档案决定内容区：标准步兵现役权重是 640×640 方画布，档案写 640×480，
  内容是 640×480 贴 (0,0)、多出的 160 行仍是 114 填充 —— 与 Q-14 之前完全一致；换 Q-06 的
  480×640 权重后两边自动收敛，不需要改代码。不一致时构造期打一行 warning 说明。
- 新增 `ArmorDetectorOptions::from_config(config, profile)`：内参取 `intrinsics`、板尺寸取
  `armor.width_m/height_m`、letterbox 取 `model.input_*`；`uncalibrated` 时置 `pnp_disabled`，
  不建 Solver、不输出 xyz/法向、打 warning，**不用占位内参**。注册表路径用 `armor.vehicle = <name>`
  打开，不写则完全走老路径（`config/vision.conf` 只加注释，默认行为不变）。
- `tools/camera_debug`：默认 `--vehicle standard3`，`--no-vehicle` 退回老路径；档案分辨率/曝光/增益
  非 0 才下发 MVS（`tools/mvs_camera.hpp` 新增可选 `CameraSettings`），0 = 保持相机现状。
- 新增 `tools/vehicle_dry_run`（`diesel_vision_frontend_vehicle_dry_run`）：不开相机，按档案装配
  `ArmorDetector` 并打印实际消费的 `scale/pad/fx` 与 PnP 状态，可对离线帧输出 17 位有效数字的角点/位姿。
- 验证：Release 干净构建 0 warning；`colcon test` 12/12、gtest 61 条全绿（新增 10 条）；三兵种 dry-run
  standard3 `scale=0.444444 pad=0,0 fx=1797.316`、hero `0.333333 pad=0,40`、sentry `0.468750 pad=20,0`
  （hero/sentry 明确 PnP 禁用）；standard3 与改动前逐位一致（12 帧 / 19 块板 / 76 角点，最大绝对差 **0**，
  容差 1e-6，见 `Foray_project/exp/q14_consume/`）。未 commit/push。

## 2026-12-01 手眼标定工具（eye-in-hand）

- 新增 `tools/handeye_calibrate.cpp`：棋盘钉死、云台按**屏幕上逐个给出的目标角**转，
  空格记录、u 撤销、s 跳过、q 结束；12 组（10 求解 + 2 留出验证）。
- 求解：`cv::calibrateHandEye` 五种方法（TSAI/PARK/HORAUD/ANDREFF/DANIILIDIS）全跑，
  按"板上中心在各姿态下的离散度"排序，输出 `camera2gimbal_R/t` + 方法名 + 离散度 + `--csv` 采集记录。
- OpenCV 4.5 的 `calibrateHandEye` 只认 `vector<Mat>`，传 `Matx33d/Vec3d` 会被 `isMatVector()` 断言挡掉；
  已改成显式转 Mat。ANDREFF 在近单位旋转下会抛"determinant null"，按方法跳过处理。
- 姿态表**刻意不对称**（否则符号反号能得到同样残差），范围压在 yaw ±20° / pitch ±15° 内（HFOV 43.7°）。
- 符号（yaw/pitch 正负）**不自动推断**：2 自由度云台对"同时反号"是对称的，两种约定残差一样。
  提供 `--yaw-sign/--pitch-sign` 与 `--try-signs`（打四种组合的对比表），并在文档给出人眼确认法。
- 验证：`--selftest` 用已知外参合成带噪声的观测（噪声 RNG 建在循环外、板放偏一侧），
  恢复 t 误差 **1.06 mm**、R 元素误差 3e-4，PASS；四种符号组合的 |t| 都是 96.3 mm（真值），
  说明"符号靠残差分辨不了"这个结论本身也验证过了。
- 未 commit/push。

## 2026-12-01 连续采集 + 离线筛选 + 实标定

- `camera_calibrate` 增加"先多采后筛"三件套：`--collect DIR`（边识别边存 jpg + 角点 txt，
  `--collect-interval` 限频、`--collect-max` 限量）、`--views DIR`（离线读角点，不再跑检测）、
  `--select N`（按位置/尺度/朝向做**贪心最远点采样**，挑姿态差异最大的 N 个）。
  `--collect` 结束只提示下一步命令并退出，不再拿 0 个视图去标定。
- `--auto N` 保留（停稳才抓、姿态去重），无显示环境自动降级为无窗口模式。
- 实标：300 张连续采集（0.6 s 一张），`--select 40` 挑 40 张 → **RMS 0.090 px**，
  fx=1796.78 / fy=1796.83 / cx=723.98 / cy=523.50（1440×1080），输出
  `/home/user/lab/calibration/camera_1440x1080_20261201.yaml`。
  不同子集（20/40/60）fx 波动 0.1%，稳定性通过。
- 与旧 720×540 标定对照：fx 与 ×2 换算值差 **0.36%**，证实旧标定是 2×2 binning（同视野半分辨率）；
  cx/cy 差 6~12 px，所以仍以新标定为准。
- 已记录局限：300 张里**左下角 0 张**，该区域畸变属外推；需要时补拍后重跑 `--views --select`。
- 未 commit/push。

## 2026-12-01 棋盘格标定工具 + 取图封装抽公共头

- 新增 `tools/camera_calibrate.cpp`：实时模式下空格拍一张（只在检测到棋盘时有效）、u 撤销、q 结束后标定；
  `--images DIR` 可离线对一批图做同样的事；输出与 `camera_debug` 同 schema（`image_width/height`、
  `camera_matrix`、`distortion_coefficients` + `reprojection_error`），可直接被 `--calibration` 读。
- 先用 `cv::findChessboardCornersSB`（自带亚像素）整体标一次，再按单视图重投影误差剔除超限视图重标；
  视图不足 4 张直接报错，少于 `--min-views` 告警"只能当参考"。
- 把海康取图封装抽成 `tools/mvs_camera.hpp`（`diesel_vision_tools::MvsCamera`），两个调试入口共用；
  仍然只在 `tools/`，生产库不引入 MVS 依赖。
- 验证：用合成棋盘（已知 K: fx=fy=900, cx=360, cy=270, 720×540，15 个随机位姿）跑离线标定，
  收回 fx=899.663 / fy=899.680 / cx=359.387 / cy=270.257，**RMS 0.071 px**，全部参数误差 < 0.07%；
  再用 `--max-error-px 0.05` 逼出剔除路径，保留 7/15 视图重标，fx=899.228，仍 < 0.09%。
  真实棋盘未拍，不代表本机相机标定质量。未 commit/push。

## 2026-12-01 相机调试台四板叠加（车心反推）

- 新增 `armor/vehicle_plate_model`：与后端 `TargetState` 的 r / l / h 同口径的四板纯几何——
  板 k 内法向 `(cos(a+k*pi/2), sin(a+k*pi/2))`、板心 = 车心 − 半径_k·内法向 + 高度_k·竖直向上；
  同时提供"由一块 PnP 板反推车心"。本仓 L3、后端 L4，因此这里是独立实现，不反向依赖后端。
- `tools/camera_debug` 增加 `--vehicle-radius-mm`（给出才启用）/ `--plate-delta-mm` / `--plate-height-delta-mm`：
  先用本帧"唯一正解"的 PnP 板反推车心（外法向取 R*(0,0,1)，与 PnP 内部"看到正面"判据同源），
  再正推四块板并投影到图像。画面只有三样：绿框（识别到的）、灰白框（推出来的四块板）、紫十字（车心）；
  不画板号、朝向箭头和坐标，正/背面只用线宽区分（正面 2px、背面 1px）。
- 车心与朝向做指数平滑（alpha=0.35），只影响绘制，不参与解算或控制；镜像解（pnp_ambiguous）当帧不画，
  不拿上一帧中心凑数。竖直向上固定按"相机 -Y"假设，装上云台外参后须由外参算出来，面板已显式标注。
- 调试台增加离线回放：`--images DIR` 不打开相机、直接跑一个图片目录；`--save-dir DIR` 不建窗口、
  把标注帧写盘（无显示器也能跑）；`--max-frames N` 限制帧数。回放时图像尺寸必须等于标定的
  `image_width/height`，否则按原逻辑只显示 "PnP OFF: SIZE MISMATCH"，不会用错内参算 PnP。
- 实时取流实跑（2026-12-01，本机相机 MV-CS016-10UC）：15 s 采到 116 帧标注图，双模型正常，
  但视野里没有装甲板（失焦 + 暗），Pose/Pattern 候选均为 0，四板叠加按"无唯一 PnP"跳过——不是程序问题。
  **两个环境坑**：① 从 `build/` 直接跑二进制时必须 `LD_LIBRARY_PATH=/opt/MVS/lib/64`，
  否则像素转换返回 `MV_E_LOAD_LIBRARY(0x8000000c)`（CMake 只给 *安装* 的二进制设了 RPATH）；
  ② 相机是 1440×1080、标定是 720×540，工具按"尺寸必须相等"直接 PnP OFF，需另出 1080p 标定或用 2× 换算的临时标定。
- 离线回放实跑（2026-12-01，本机）：pose=`foray_ml/runs/armor_pose_refined_20261112/training/refined_40ep/weights/best.onnx`（18 行、2 类、kpt[4,3]）、
  pattern=`foray_ml/out/pattern_models_20261113/pattern_640.onnx`（6 行）、标定=`vision_learn/实验记录/海康棋盘格标定_当前批次/结果/camera_calibration.yaml`（720×540）；
  在 12 张真实 val 帧上双模型均出框（Detect 62~112 ms，CPU），四板叠加按车心画出。仍未接相机实时窗口（本机无 DISPLAY）。
- 验证：新增 10 条 GTest（四分位排布 / 板宽高 / 四块板逐个反推车心 / 未知板号 / 朝向旋转 / 奇偶板 l、h /
  正背面判定 / 投影角点顺序 / 参数与退化法向拒绝）；前端重新构建通过，CTest 10/10 测试程序全绿，
  `diesel_vision_frontend_camera_debug` 与库一起链接通过。
  几何正确性由合成断言（正推↔反推闭合到 1e-9）+ 真实帧回放共同验证；但**半径与 l/h 仍是我随手填的演示值**，
  不是实测标定：r=0.200 m 时另外三块板明显偏外，r=0.130 m 时才贴合车体，说明这一项必须实量后再填。
  未接实时相机窗口（本机无 DISPLAY），未 commit/push。

## 2026-11-21 模拟相机图像接通

- 新增arm专用四色圆标检测/PnP与图像适配入口，消费像素与相机内参/40mm圆心间距，不接受目标真值。
- 必须四色各唯一、正深度、重投影<=1px且ArmObservation数值合法；置信度1只代表合成检测有效，不是统计标定概率。
- 末端MuJoCo相机渲染图像已接后端坐标变换、绕行和反馈；只验证固定标记板、单次静止观测，不冒充真实物体模型。
- 验证：新增3条圆标GTest、前端CTest9/9测试程序通过；原有模型用例仍可能按缺夹具跳过。后端及仿真测试另见后端plan。

## 2026-11-14 include业务分区（覆盖旧路径）

验证：加载ROS Humble环境后重新构建，CTest 8/8 测试程序通过；仓内旧根路径include扫描为0，git diff --check通过。未运行真实硬件，外部历史调用方尚未迁移。

头文件与src同步按业务分区；装甲板armor/、机械臂arm/，前端检测抽象放common/。所有仓内源码、工具与测试include同步更新。库目标、命名空间和算法不变；这是公共包含路径破坏性变更，不保留旧路径转发头，外部调用方须同步改include。未改其他工作区或历史模拟器源码，未commit/push。


## 2026-11-14 源码业务分区

验证：迁移后重新配置/构建前端，CTest 8/8测试程序通过；git diff --check通过。测试夹具未提供的模型用例按原逻辑跳过，不代表实机验收。

按本人要求，将装甲板实现迁入src/armor，机械臂实现归src/arm，跨业务注册表归src/common。CMake同步源文件路径，公共头文件/命名空间/算法不变。前端观测校验由inline移为src/arm/observation.cpp，测试语义不变。未commit/push，PR仍到dev。

## 2026-11-14 机械臂分支

验证：完整CMake构建通过，CTest 8/8测试程序通过（模型夹具缺失的用例可能按原测试逻辑跳过，不代表真实模型/相机验收）。
- 从 origin/dev ac11181 建立 feat/arm-frontend，PR目标dev；未commit/push。
- 新增ArmObservation完整相机系旋转/平移契约和数值检查，namespace diesel_vision_frontend。
- 无相机/数据集，不实现假识别器；未改变既有Detector/Observation契约。
- interfaces正式消息与前后端装配适配待评审。

## 任务列表

- [ ] 接装甲板检测/跟踪，产出带置信度的目标
- [x] 历史迁移记录：当时已移除早期单模型 Detector 并独立公共检测结果类型。当前入口见 [README](README.md#快速开始)。
- [ ] 完成双模型输入/输出边界检查、真实相机验证及与 PnP 的调用链实测（纯数据调用链测试已通过）
- [x] 增加独立海康 MVS 相机只读调试入口；仅显示双模型检测和可选相机系 PnP，不接云台控制
- [ ] 现场用当前相机、实测装甲板外轮廓尺寸与同分辨率标定核对角点和距离；记录漏检/错配样本
- [ ] 用相机调试台的四板叠加观察跟踪效果（当前无发射系统，只验几何与跟手性）：
      看换板时灰白框是否连续、车心十字是否抖动、半径给大/给小 1 cm 时框是否整体外扩/内缩
- [ ] 实现多源态势融合（去重 / 坐标统一 / 时间对齐 / 置信度仲裁）
- [ ] 生成 `WorldSnapshot`（对齐 `diesel_interfaces` 的冻结 schema）
- [x] 实现双检测结果的原图像素框中心配对纯函数与歧义测试（尚未接入双模型推理）
- [x] 双 ONNX 推理入口离线实模加载和同帧推理通过
- [x] 双模型共享一次预处理并并行运行独立 Session；固定图片耗时基线与结果一致性测试已加入
- [x] 正式 `process_armor_frame` 图像入口改为双模型外轮廓四角 → PnP；旧单模型与灯条适配不在真实链路中
- [x] 将双模型外轮廓四角到 SP 灯条端点的平面几何转换从模拟器移入 Vision，并给出尺寸显式输入与独立测试；仿真尺寸不可当作实车标定
- [x] 统一 Vision 输出类别为 -1/0/1/2；2 重装仅预留，未训练识别
- [x] 纠正当前 Pose 模型的红蓝数字契约（0=红、1=蓝），同步本地训练配置、PT/ONNX 名称和部署映射；新增映射回归测试
- [ ] 现场采集同一帧包含红蓝目标的相机图，核对相机 BGR、模型数字输出和最终颜色；其他 Pose 权重使用前逐个核对契约
- [ ] 复核双模型关键点标注顺序、置信度门限和颜色冲突；加入可调 HSV 仲裁，完成模拟器画面验收
- [ ] 生成 `WorldSnapshot`（对齐 `diesel_interfaces` 的冻结 schema）
- [ ] 保证 `WorldSnapshot` 生成是纯函数、零 ROS 依赖

## 当前 Agent State

PLAN_READY

## Before Snapshot

commit hash:   （首次提交）
branch:        main
modified files: （首次初始化）
risk level:    L1

## 2026-11-14 前端收敛（I3）

- [x] `git rebase dev` 重放 7 个提交（含双模型、类别契约、相机调试入口）
- [x] 命名收敛：namespace / include 路径 / include guard / 测试环境变量统一 `diesel_vision_frontend`、`DIESEL_TEST_*`
- [x] 删除旧单模型 `detector.hpp` / `detector.cpp` / `test_detector.cpp`，`DualDetector` 走 `armor_detection.hpp`
- [x] 本地 CMake 构建通过（`-DONNXRUNTIME_DIR=.dsh-tmp/onnxruntime`），`ctest` 5 组 16 条全绿
- [x] 备份分支 `backup/sp-dual-pre-rebase-1114` 保留 rebase 前状态

## 模糊点与待确认项

- 本仓接口尚未冻结，任务清单为**方向性**的，落地顺序以 `foray_docs/algorithm_structure.md` §9 演进阶段为准
- 依赖的自研仓尚未建齐，跨仓任务需等对方 `README.md` 明确接口后再启动

## Vector Backend Status

Backend: Markdown
Status:  ready
Environment: 仓库内 Markdown 文档（无外部向量后端）
Index: 本仓 `README.md` / `tree.md` / `decision.md`
Initialization: 2026-02-19
Commit: （首次提交）

## Acceptance Criteria

- [ ] 本仓能独立 `colcon build`（无代码时跳过）
- [x] 本地工作区中 `diesel_vision_frontend` 可构建且 PnP/Detector/调用链单元测试通过
- [x] 本地工作区中 `diesel_vision_frontend` 可构建且 PnP/双模型/调用链单元测试通过
- [x] 双模型固定图分段计时与 CPU ORT 线程数对照完成；下一步需模拟器逐帧验证 Tracker 和端到端耗时
- [x] 本地 `cmake` + `ctest` 在 diesel_vision_frontend 命名下 5 组 16 条全绿（ONNX Runtime 1.20.1）
- [ ] CI 绿灯
- [ ] 每个新增模块带独立可执行测试

## 2026-11-14 I4 仓名与包名迁移

- GitHub 仓 `diesel_vision` → `diesel_vision_frontend`，本地目录与 `origin` 同步；PR #2 先合入 `dev`。
- 包名 / CMake `project()` / `include/diesel_vision_frontend/` / `namespace diesel_vision_frontend` / guard `DIESEL_VISION_FRONTEND_*` / 调试可执行 `diesel_vision_frontend_camera_debug` 全量改名。
- 本地验证：`cmake -DONNXRUNTIME_DIR=... -DBUILD_TESTING=ON` 构建通过，5 组 16 条测试全绿。
- 下一步：I5 前端多目标抽象（TargetClass / Observation / Detector / registry）。

## 2026-11-14 I5 前端多目标抽象

- 新增 `TargetClass` / `Observation` / `Detector` / `DetectorRegistry` / `DetectorConfig`，装配走 `config/vision.conf`。
- `ArmorDetector` 成为首个 `TargetClass::Armor` 实现；无标定时只输出像素四角，`normal_valid=false`。
- 验收：`test/test_detector_registry.cpp` 用假检测器证明「1 个实现 + 1 行注册 + 1 段配置」即可接入，并覆盖未注册名/重复注册/重复键/非数字参数的报错。
- 本地：前端 7 个测试程序 28 条全绿（含 registry 11 条、armor_detector 3 条其中 2 条按夹具跳过）；与后端 83 条合计 111 条。
