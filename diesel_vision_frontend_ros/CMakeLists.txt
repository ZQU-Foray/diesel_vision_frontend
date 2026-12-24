cmake_minimum_required(VERSION 3.8)
project(diesel_vision_frontend_ros)

set(CMAKE_CXX_STANDARD 17)

find_package(ament_cmake REQUIRED)
find_package(diesel_vision_frontend REQUIRED)
find_package(rclcpp QUIET)
find_package(rclcpp_components QUIET)
find_package(std_msgs QUIET)
find_package(geometry_msgs QUIET)
find_package(diesel_ros_interfaces_onboard QUIET)

find_path(MVS_INCLUDE_DIR MvCameraControl.h HINTS /opt/MVS/include $ENV{MVS_HOME}/include)
find_library(MVS_LIBRARY MvCameraControl HINTS /opt/MVS/lib/64 $ENV{MVS_HOME}/lib/64)
if(rclcpp_FOUND AND rclcpp_components_FOUND AND std_msgs_FOUND AND geometry_msgs_FOUND
   AND diesel_ros_interfaces_onboard_FOUND AND MVS_INCLUDE_DIR AND MVS_LIBRARY)
  add_library(vision_frontend_component SHARED src/frontend_node.cpp)
  target_include_directories(vision_frontend_component PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../diesel_vision_frontend/tools ${MVS_INCLUDE_DIR})
  target_link_libraries(vision_frontend_component
      diesel_vision_frontend::diesel_vision_frontend ${MVS_LIBRARY})
  ament_target_dependencies(vision_frontend_component
      rclcpp rclcpp_components std_msgs geometry_msgs diesel_ros_interfaces_onboard)
  rclcpp_components_register_node(vision_frontend_component
      PLUGIN "diesel_vision_frontend_ros::VisionFrontendNode"
      EXECUTABLE vision_frontend_node)
  get_filename_component(MVS_LIBRARY_DIR "${MVS_LIBRARY}" DIRECTORY)
  set_target_properties(vision_frontend_component vision_frontend_node PROPERTIES
      INSTALL_RPATH "${MVS_LIBRARY_DIR}" BUILD_RPATH "${MVS_LIBRARY_DIR}")
  install(TARGETS vision_frontend_component
      ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
else()
  message(STATUS "diesel_vision_frontend_ros skipped: need rclcpp, onboard msgs and MVS SDK")
endif()
ament_package()
