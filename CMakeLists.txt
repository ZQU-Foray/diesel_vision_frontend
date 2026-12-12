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

if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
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

endif()

ament_package()