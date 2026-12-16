cmake_minimum_required(VERSION 3.8)
project(diesel_vision_frontend)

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

# ---- 可选硬件/后端探测：必须在任何 if() 使用它们之前完成 ----
# 顺序敏感：MVS 与后端探测如果放在使用点之后，全新 build 目录第一次 configure
# 会因为缓存变量还是空的而静默跳过 auto_aim（评审 P1-2：0→1 现象）。
find_path(MVS_INCLUDE_DIR MvCameraControl.h HINTS /opt/MVS/include $ENV{MVS_HOME}/include)
find_library(MVS_LIBRARY MvCameraControl HINTS /opt/MVS/lib/64 $ENV{MVS_HOME}/lib/64)

# 后端是可选依赖：workspace 里没有装后端时跳过，前端仍可单独构建。
find_package(diesel_vision_backend QUIET)

# 后端头的能力检查（评审 P1-1）：只靠 find_package 找到包还不够，
# 工具实际用到 Observation::armor_color（后端 #26 才有的字段）。用一次真实编译
# 探测判断，缺能力就跳过而不是让工具编译失败。
# 注意：check_cxx_source_compiles 见到同名变量已定义就会**跳过编译**，
# 所以结果变量不能预先 set，只能在检查完之后再归一化。
if(diesel_vision_backend_FOUND)
    # Eigen 的 include 变量在不同 CMake 版本/发行版下叫法不同，全给上；
    # 缺 include 会让探测假阴性（评审 P1-1 要求"装了 dev 后端头就不能炸"）。
    set(_diesel_backend_probe_includes
        ${EIGEN3_INCLUDE_DIR} ${EIGEN3_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
    if(TARGET diesel_vision_backend::diesel_vision_backend)
        get_target_property(_diesel_backend_target_includes
            diesel_vision_backend::diesel_vision_backend INTERFACE_INCLUDE_DIRECTORIES)
        if(_diesel_backend_target_includes)
            list(APPEND _diesel_backend_probe_includes ${_diesel_backend_target_includes})
        endif()
    endif()
    if(diesel_vision_backend_INCLUDE_DIRS)
        list(APPEND _diesel_backend_probe_includes ${diesel_vision_backend_INCLUDE_DIRS})
    endif()
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_INCLUDES ${_diesel_backend_probe_includes})
    set(CMAKE_REQUIRED_FLAGS "-std=c++17")
    check_cxx_source_compiles("
#include \"diesel_vision_backend/armor/aim_pipeline.hpp\"
#include \"diesel_vision_backend/armor/observation.hpp\"
int main() {
  diesel_vision_backend::Observation observation{};
  (void)observation.armor_color;
  return 0;
}
" _DIESEL_BACKEND_HAS_OBSERVATION_ARMOR_COLOR)
    set(DIESEL_BACKEND_OBSERVATION_ARMOR_COLOR
        ${_DIESEL_BACKEND_HAS_OBSERVATION_ARMOR_COLOR})
    unset(CMAKE_REQUIRED_INCLUDES)
    unset(CMAKE_REQUIRED_FLAGS)
else()
    set(DIESEL_BACKEND_OBSERVATION_ARMOR_COLOR FALSE)
endif()

if(diesel_vision_backend_FOUND AND DIESEL_BACKEND_OBSERVATION_ARMOR_COLOR)
    add_executable(diesel_vision_frontend_backend_bridge tools/backend_bridge.cpp)
    target_link_libraries(diesel_vision_frontend_backend_bridge PRIVATE
        ${PROJECT_NAME} diesel_vision_backend::diesel_vision_backend)
    # 该工具仍走旧链路入口（process_armor_solver，已标 deprecated）；迁移见 PR TODO，
    # 只在本目标压告警，其他目标照旧会报。
    target_compile_options(diesel_vision_frontend_backend_bridge PRIVATE -Wno-deprecated-declarations)
    set_target_properties(diesel_vision_frontend_backend_bridge PROPERTIES
        INSTALL_RPATH "${ONNXRUNTIME_LIBRARY_DIR}")
    install(TARGETS diesel_vision_frontend_backend_bridge RUNTIME DESTINATION lib/${PROJECT_NAME})
elseif(NOT diesel_vision_backend_FOUND)
    message(STATUS "backend tools: 未找到 diesel_vision_backend，跳过 backend_bridge/auto_aim")
else()
    message(STATUS "backend tools: 后端头缺少 Observation::armor_color（需要后端 #26 及以后），跳过 backend_bridge/auto_aim")
endif()

# 步兵/重装自动瞄准入口：前端检测+PnP → 后端跟踪 → 经 platform RoboLink 下发。
# 需要后端库与海康 SDK（实时相机）；回放/干跑可不接硬件。
if(diesel_vision_backend_FOUND AND DIESEL_BACKEND_OBSERVATION_ARMOR_COLOR AND MVS_INCLUDE_DIR AND MVS_LIBRARY)
    add_executable(diesel_vision_frontend_auto_aim tools/auto_aim.cpp)
    target_compile_definitions(diesel_vision_frontend_auto_aim PRIVATE
        FRONTEND_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config")
    target_include_directories(diesel_vision_frontend_auto_aim PRIVATE
        ${MVS_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(diesel_vision_frontend_auto_aim PRIVATE
        ${PROJECT_NAME} diesel_vision_backend::diesel_vision_backend ${MVS_LIBRARY})
    # 同上：auto_aim 仍调用旧链路入口（迁移 TODO）
    target_compile_options(diesel_vision_frontend_auto_aim PRIVATE -Wno-deprecated-declarations)
    get_filename_component(AUTOAIM_MVS_DIR "${MVS_LIBRARY}" DIRECTORY)
    set_target_properties(diesel_vision_frontend_auto_aim PROPERTIES
        INSTALL_RPATH "${AUTOAIM_MVS_DIR};${ONNXRUNTIME_LIBRARY_DIR}"
        BUILD_RPATH "${AUTOAIM_MVS_DIR};${ONNXRUNTIME_LIBRARY_DIR}")
    install(TARGETS diesel_vision_frontend_auto_aim RUNTIME DESTINATION lib/${PROJECT_NAME})
elseif(NOT diesel_vision_backend_FOUND OR NOT DIESEL_BACKEND_OBSERVATION_ARMOR_COLOR)
    message(STATUS "auto_aim: 需要后端（含 Observation::armor_color，后端 #26 及以后），跳过")
else()
    message(STATUS "auto_aim: 需要海康 MVS SDK（MVS_INCLUDE_DIR/MVS_LIBRARY），跳过")
endif()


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

ament_package()