# diesel_vision_frontend_ros

哨兵用 ROS 2 薄壳，核心算法在兄弟包 `diesel_vision_frontend`。本包只负责：

- 相机/视频/图片输入；
- 调用核心检测与 PnP；
- 发布 `diesel_ros_interfaces_onboard/msg/VisionObservationArray`。

## 依赖

- ROS 2 Humble：`rclcpp`、`rclcpp_components`、`std_msgs`、`geometry_msgs`
- `diesel_ros_interfaces_onboard`
- `diesel_vision_frontend`
- MVS SDK（`MvCameraControl.h` / `libMvCameraControl.so`）：本包编译和链接需要；
  仅回放图片/视频时可不接相机，但当前构建仍链接 MVS 库

## 构建

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
colcon build --packages-select diesel_vision_frontend diesel_vision_frontend_ros \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
```

步兵/重装只构建核心包：

```bash
colcon build --packages-select diesel_vision_frontend
```

## 参数

见仓库根 `README.md` 的“可选哨兵 ROS 薄壳参数”。
