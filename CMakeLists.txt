cmake_minimum_required(VERSION 3.8)
project(diesel_vision_frontend)

option(DIESEL_VISION_BUILD_ROS_SHELL
    "Build optional ROS 2 thin shell (sentry); set OFF for infantry/heavy" ON)
option(DIESEL_VISION_BUILD_TENSORRT
    "Build optional TensorRT detector backend (Jetson; requires TensorRT + CUDA)" OFF)

set(CMAKE_CXX_STANDARD 17)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)

find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS
        ${ONNXRUNTIME_DIR}/include
        $ENV{ONNXRUNTIME_DIR}/include
        $ENV{HOME}/vision_learn/onnxruntime_include
)
find_library(ONNXRUNTIME_LIB onnxruntime
    HINTS
        ${ONNXRUNTIME_DIR}/lib
        $ENV{ONNXRUNTIME_DIR}/lib
        $ENV{HOME}/yolo_env/lib/python3.10/site-packages/onnxruntime/capi
)
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "ONNX Runtime not found; set ONNXRUNTIME_DIR to its installation root")
endif()

add_library(${PROJECT_NAME} SHARED
    src/armor/pnp_solver.cpp
    # 迁移期保留的旧双模型链路（DualDetector + ArmorPipeline）：已标 [[deprecated]]，
    # 仅为历史工具/对照测试编译，唯一公开入口是 SingleDetector + Solver + Observation。
    src/armor/armor_pipeline.cpp
    src/armor/pattern_match.cpp
    src/armor/dual_detector.cpp
    # 当前唯一公开入口链路
    src/armor/single_detector.cpp
    src/armor/trt_single_detector.cpp
    src/armor/sp_lightbar_geometry.cpp
    src/armor/vehicle_plate_model.cpp
    src/common/detector_registry.cpp
    src/common/detector_registration.cpp
    src/common/calibration_config.cpp
    src/common/vehicle_profile.cpp
    src/common/detection_geometry.cpp
    src/armor/armor_detector.cpp
)

# 档案目录解析（见 common/vehicle_profile.hpp 的 vehicle_profile_dir）：
#   ① 环境变量 DIESEL_VEHICLE_DIR / FORAY_VEHICLE_DIR（显式覆盖）
#   ② 安装期 share/<pkg>/config/vehicles（由本库真实路径 dladdr 推出）
#   ③ 下面这两个宏：**仅源码树兜底**，开发机命中，部署时失效（命中会打警告）。
# 也就是说源码绝对路径不再是唯一依据，只是最后的 fallback。
target_compile_definitions(${PROJECT_NAME} PRIVATE
    DIESEL_VEHICLE_DIR_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/config/vehicles"
    DIESEL_CONFIG_DIR_DEFAULT="${CMAKE_CURRENT_SOURCE_DIR}/config"
)

# ${CMAKE_DL_LIBS}：vehicle_profile 用 dladdr 由真实库路径推安装期 share 目录。
target_link_libraries(${PROJECT_NAME} PUBLIC Eigen3::Eigen ${OpenCV_LIBS} ${ONNXRUNTIME_LIB} Threads::Threads ${CMAKE_DL_LIBS})
get_filename_component(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)
set_target_properties(${PROJECT_NAME} PROPERTIES
    INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}"
)

if(DIESEL_VISION_BUILD_TENSORRT)
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h
        HINTS /usr/include/aarch64-linux-gnu /usr/include /usr/local/cuda/include)
    find_path(CUDA_INCLUDE_DIR cuda_runtime_api.h
        HINTS /usr/local/cuda/include /usr/local/cuda-12.6/targets/aarch64-linux/include
              /usr/include/aarch64-linux-gnu /usr/include)
    find_library(TENSORRT_LIBRARY nvinfer
        HINTS /usr/lib/aarch64-linux-gnu /usr/lib /usr/local/cuda/lib64)
    find_library(CUDART_LIBRARY cudart
        HINTS /usr/local/cuda/lib64 /usr/lib/aarch64-linux-gnu /usr/lib)
    if(NOT TENSORRT_INCLUDE_DIR OR NOT CUDA_INCLUDE_DIR OR NOT TENSORRT_LIBRARY OR NOT CUDART_LIBRARY)
        message(FATAL_ERROR "TensorRT/CUDA not found; set paths or disable DIESEL_VISION_BUILD_TENSORRT")
    endif()
    get_filename_component(TENSORRT_LIBRARY_DIR "${TENSORRT_LIBRARY}" DIRECTORY)
    get_filename_component(CUDART_LIBRARY_DIR "${CUDART_LIBRARY}" DIRECTORY)
    target_include_directories(${PROJECT_NAME} PRIVATE ${TENSORRT_INCLUDE_DIR} ${CUDA_INCLUDE_DIR})
    target_link_libraries(${PROJECT_NAME} PRIVATE ${TENSORRT_LIBRARY} ${CUDART_LIBRARY})
    target_compile_definitions(${PROJECT_NAME} PRIVATE DIESEL_VISION_HAVE_TENSORRT=1)
    set_property(TARGET ${PROJECT_NAME} APPEND PROPERTY INSTALL_RPATH
        "${TENSORRT_LIBRARY_DIR};${CUDART_LIBRARY_DIR}")
endif()

target_include_directories(${PROJECT_NAME} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIR}
)

install(TARGETS ${PROJECT_NAME}
    EXPORT export_${PROJECT_NAME}
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/ DESTINATION include)
# 兵种档案随包安装：换兵种只改这里，不改代码
install(DIRECTORY config/vehicles DESTINATION share/${PROJECT_NAME}/config)
ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3 OpenCV)

# ---- 可选硬件探测：必须在任何 if() 使用它们之前完成 ----
# 顺序敏感：MVS 探测如果放在使用点之后，全新 build 目录第一次 configure
# 会因为缓存变量还是空的而静默跳过相关工具（评审 P1-2：0→1 现象）。
find_path(MVS_INCLUDE_DIR MvCameraControl.h HINTS /opt/MVS/include $ENV{MVS_HOME}/include)
find_library(MVS_LIBRARY MvCameraControl HINTS /opt/MVS/lib/64 $ENV{MVS_HOME}/lib/64)

# 注：联调桥 / 自动瞄准入口等跨前后端工具已迁至 diesel_vision_backend（L4），
# 本仓（L3）不再依赖 L4 后端，保持依赖方向单向向下。



# 兵种档案解析入口：只读 config/vehicles/*.conf，不依赖相机 SDK
add_executable(diesel_vision_frontend_vehicle_profile tools/vehicle_profile_dump.cpp)
target_link_libraries(diesel_vision_frontend_vehicle_profile PRIVATE ${PROJECT_NAME})
set_target_properties(diesel_vision_frontend_vehicle_profile PROPERTIES
    INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}")
install(TARGETS diesel_vision_frontend_vehicle_profile RUNTIME DESTINATION lib/${PROJECT_NAME})

# 兵种 dry-run：按档案装配检测/PnP，打印实际消费的 scale/pad/fx；不开相机、不下发控制
add_executable(diesel_vision_frontend_vehicle_dry_run tools/vehicle_dry_run.cpp)
target_link_libraries(diesel_vision_frontend_vehicle_dry_run PRIVATE ${PROJECT_NAME})
set_target_properties(diesel_vision_frontend_vehicle_dry_run PROPERTIES
    INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}")
install(TARGETS diesel_vision_frontend_vehicle_dry_run RUNTIME DESTINATION lib/${PROJECT_NAME})

# 手眼标定要读云台实时姿态（RoboLink）；平台包不在也能构建，只是没有实时姿态
find_package(diesel_platform_core QUIET)

# MVS 的 find_path/find_library 已在文件上方（使用点之前）完成，这里不再重复探测。
if(MVS_INCLUDE_DIR AND MVS_LIBRARY)
    add_executable(diesel_vision_frontend_camera_debug tools/camera_debug.cpp)
    target_compile_definitions(diesel_vision_frontend_camera_debug PRIVATE
        FRONTEND_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config")
    # 调试工具仍用旧链路入口（deprecated，迁移 TODO）；只在本目标压告警。
    target_compile_options(diesel_vision_frontend_camera_debug PRIVATE -Wno-deprecated-declarations)
    target_include_directories(diesel_vision_frontend_camera_debug PRIVATE ${MVS_INCLUDE_DIR})
    target_link_libraries(diesel_vision_frontend_camera_debug PRIVATE ${PROJECT_NAME} ${MVS_LIBRARY})
    get_filename_component(MVS_LIBRARY_DIR "${MVS_LIBRARY}" DIRECTORY)
    set_target_properties(diesel_vision_frontend_camera_debug PROPERTIES
        INSTALL_RPATH "${MVS_LIBRARY_DIR};${ONNXRUNTIME_LIBRARY_DIR}"
        BUILD_RPATH "${MVS_LIBRARY_DIR};${ONNXRUNTIME_LIBRARY_DIR}")
    install(TARGETS diesel_vision_frontend_camera_debug RUNTIME DESTINATION lib/${PROJECT_NAME})

    add_executable(diesel_vision_frontend_camera_calibrate tools/camera_calibrate.cpp)
    target_include_directories(diesel_vision_frontend_camera_calibrate PRIVATE ${MVS_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(diesel_vision_frontend_camera_calibrate PRIVATE ${PROJECT_NAME} ${MVS_LIBRARY})
    set_target_properties(diesel_vision_frontend_camera_calibrate PROPERTIES
        INSTALL_RPATH "${MVS_LIBRARY_DIR};${ONNXRUNTIME_LIBRARY_DIR}"
        BUILD_RPATH "${MVS_LIBRARY_DIR};${ONNXRUNTIME_LIBRARY_DIR}")
    install(TARGETS diesel_vision_frontend_camera_calibrate RUNTIME DESTINATION lib/${PROJECT_NAME})

    add_executable(diesel_vision_frontend_handeye tools/handeye_calibrate.cpp)
    target_include_directories(diesel_vision_frontend_handeye PRIVATE ${MVS_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(diesel_vision_frontend_handeye PRIVATE ${PROJECT_NAME} ${MVS_LIBRARY})
    set_target_properties(diesel_vision_frontend_handeye PROPERTIES
        INSTALL_RPATH "${MVS_LIBRARY_DIR};${ONNXRUNTIME_LIBRARY_DIR}"
        BUILD_RPATH "${MVS_LIBRARY_DIR};${ONNXRUNTIME_LIBRARY_DIR}")
    install(TARGETS diesel_vision_frontend_handeye RUNTIME DESTINATION lib/${PROJECT_NAME})
    if(diesel_platform_core_FOUND)
        target_link_libraries(diesel_vision_frontend_handeye PRIVATE diesel_platform::link)
        target_compile_definitions(diesel_vision_frontend_handeye PRIVATE HAVE_ROBOLINK=1)
        # 动云台的现场验证工具：只在这里出现，缺平台包就不构建
        add_executable(diesel_vision_frontend_gimbal_verify tools/gimbal_handeye_verify.cpp)
        target_include_directories(diesel_vision_frontend_gimbal_verify PRIVATE ${MVS_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tools)
        target_link_libraries(diesel_vision_frontend_gimbal_verify PRIVATE ${PROJECT_NAME} ${MVS_LIBRARY} diesel_platform::link)
        set_target_properties(diesel_vision_frontend_gimbal_verify PROPERTIES
            INSTALL_RPATH "${MVS_LIBRARY_DIR};${ONNXRUNTIME_LIBRARY_DIR}"
            BUILD_RPATH "${MVS_LIBRARY_DIR};${ONNXRUNTIME_LIBRARY_DIR}")
        install(TARGETS diesel_vision_frontend_gimbal_verify RUNTIME DESTINATION lib/${PROJECT_NAME})
        message(STATUS "handeye: 已接入 RoboLink 实时姿态；gimbal_verify 已构建")
    else()
        message(STATUS "handeye/gimbal_verify: 未找到 diesel_platform_core，只构建 --commanded 版本")
    endif()
else()
    message(STATUS "MVS SDK 未找到：跳过 camera_debug/camera_calibrate/handeye/gimbal_verify"
                   "（设置 MVS_HOME 或安装到 /opt/MVS 后重新 configure）")
endif()

if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_calibration_cli test/test_calibration_cli.cpp)
    if(TARGET diesel_vision_frontend_camera_calibrate)
        add_test(NAME test_calibration_exit
            COMMAND ${CMAKE_COMMAND}
                -DPROGRAM=$<TARGET_FILE:diesel_vision_frontend_camera_calibrate>
                -P ${CMAKE_CURRENT_SOURCE_DIR}/test/check_calibration_exit.cmake)
    endif()
    ament_add_gtest(test_pnp test/test_pnp.cpp)
    target_link_libraries(test_pnp ${PROJECT_NAME})

    # 旧链路测试目标：被测 API 已标 [[deprecated]]，仅在**该目标**压告警，
    # 其余目标仍然会对 deprecated 用法报警。
    ament_add_gtest(test_armor_pipeline test/test_armor_pipeline.cpp)
    target_link_libraries(test_armor_pipeline ${PROJECT_NAME})
    target_compile_options(test_armor_pipeline PRIVATE -Wno-deprecated-declarations)

    ament_add_gtest(test_pattern_match test/test_pattern_match.cpp)
    target_link_libraries(test_pattern_match ${PROJECT_NAME})

    ament_add_gtest(test_dual_detector test/test_dual_detector.cpp)
    target_link_libraries(test_dual_detector ${PROJECT_NAME})
    target_compile_options(test_dual_detector PRIVATE -Wno-deprecated-declarations)

    ament_add_gtest(test_single_detector_decode test/test_single_detector_decode.cpp)
    target_link_libraries(test_single_detector_decode ${PROJECT_NAME})

    ament_add_gtest(test_sp_lightbar_geometry test/test_sp_lightbar_geometry.cpp)
    target_link_libraries(test_sp_lightbar_geometry ${PROJECT_NAME})

    ament_add_gtest(test_vehicle_plate_model test/test_vehicle_plate_model.cpp)
    target_link_libraries(test_vehicle_plate_model ${PROJECT_NAME})

    ament_add_gtest(test_detection_geometry test/test_detection_geometry.cpp)
    target_link_libraries(test_detection_geometry ${PROJECT_NAME})
    target_compile_definitions(test_detection_geometry PRIVATE
        DIESEL_TEST_VEHICLE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config/vehicles"
        DIESEL_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/fixtures")

    ament_add_gtest(test_calibration_config test/test_calibration_config.cpp)
    target_link_libraries(test_calibration_config ${PROJECT_NAME})
    target_compile_definitions(test_calibration_config PRIVATE
        DIESEL_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/fixtures")

    ament_add_gtest(test_vehicle_profile test/test_vehicle_profile.cpp)
    target_link_libraries(test_vehicle_profile ${PROJECT_NAME})
    target_compile_definitions(test_vehicle_profile PRIVATE
        DIESEL_TEST_VEHICLE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config/vehicles"
        DIESEL_TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/fixtures")

    ament_add_gtest(test_detector_registry test/test_detector_registry.cpp)
    target_link_libraries(test_detector_registry ${PROJECT_NAME})

    ament_add_gtest(test_armor_detector test/test_armor_detector.cpp)
    target_link_libraries(test_armor_detector ${PROJECT_NAME})

    # 工具纯逻辑（参数解析/dry-run 判定/分步规划/绝对限位）：只依赖标准库，
    # 不需要 MVS/RoboLink，任何构建环境都能跑。
    ament_add_gtest(test_gimbal_verify_logic test/test_gimbal_verify_logic.cpp)
    target_include_directories(test_gimbal_verify_logic PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)

endif()

# ROS 薄壳（可选）：核心库保持去 ROS；仅当 ROS 2 与 onboard 消息包可用时构建。
find_package(rclcpp QUIET)
find_package(rclcpp_components QUIET)
find_package(std_msgs QUIET)
find_package(geometry_msgs QUIET)
find_package(diesel_ros_interfaces_onboard QUIET)
if(DIESEL_VISION_BUILD_ROS_SHELL AND rclcpp_FOUND AND rclcpp_components_FOUND
   AND std_msgs_FOUND AND geometry_msgs_FOUND AND diesel_ros_interfaces_onboard_FOUND)
  find_path(MVS_INCLUDE_DIR MvCameraControl.h HINTS /opt/MVS/include $ENV{MVS_HOME}/include)
  find_library(MVS_LIBRARY MvCameraControl HINTS /opt/MVS/lib/64 $ENV{MVS_HOME}/lib/64)
  if(MVS_INCLUDE_DIR AND MVS_LIBRARY)
    add_library(vision_frontend_component SHARED ros/frontend_node.cpp)
    target_include_directories(vision_frontend_component PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tools ${MVS_INCLUDE_DIR})
    target_link_libraries(vision_frontend_component ${PROJECT_NAME} ${MVS_LIBRARY})
    ament_target_dependencies(vision_frontend_component
        rclcpp rclcpp_components std_msgs geometry_msgs diesel_ros_interfaces_onboard)
    rclcpp_components_register_node(vision_frontend_component
        PLUGIN "diesel_vision_frontend_ros::VisionFrontendNode"
        EXECUTABLE vision_frontend_node)
    install(TARGETS vision_frontend_component
        ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
    message(STATUS "vision_frontend ROS 薄壳已启用")
  else()
    message(STATUS "MVS SDK 未找到：跳过 vision_frontend ROS 薄壳")
  endif()
endif()
ament_package()