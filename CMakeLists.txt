cmake_minimum_required(VERSION 3.8)
project(my_dynamixel_controller)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(dynamixel_sdk REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(OpenCV REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io kdtree)
find_package(Eigen3 REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(my_dynamixel_controller REQUIRED)
find_package(open3d_conversions REQUIRED)
find_package(tf2_eigen REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ArucoPose.msg"
  "msg/ArucoPoseArray.msg"
  DEPENDENCIES geometry_msgs
)

add_executable(dynamixel_sarvo_motor_detection src/dynamixel_sarvo_motor_detection.cpp)
ament_target_dependencies(dynamixel_sarvo_motor_detection rclcpp std_msgs sensor_msgs dynamixel_sdk)
install(TARGETS dynamixel_sarvo_motor_detection DESTINATION lib/${PROJECT_NAME})

add_executable(dynamixel_controller src/dynamixel_controller.cpp)
ament_target_dependencies(dynamixel_controller rclcpp std_msgs sensor_msgs dynamixel_sdk)
install(TARGETS dynamixel_controller DESTINATION lib/${PROJECT_NAME})

add_executable(Aruco_marker_motor src/Aruco_marker_motor.cpp)
ament_target_dependencies(Aruco_marker_motor rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions my_dynamixel_controller)
rosidl_target_interfaces(Aruco_marker_motor  ${PROJECT_NAME} "rosidl_typesupport_cpp")
install(TARGETS Aruco_marker_motor DESTINATION lib/${PROJECT_NAME})

add_executable(hand_pose_estimate src/hand_pose_estimate.cpp)
ament_target_dependencies(hand_pose_estimate rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions my_dynamixel_controller open3d_conversions)
rosidl_target_interfaces(hand_pose_estimate  ${PROJECT_NAME} "rosidl_typesupport_cpp")
install(TARGETS hand_pose_estimate DESTINATION lib/${PROJECT_NAME})

add_executable(hand_pose_estimate_trial src/hand_pose_estimate_trial.cpp)
ament_target_dependencies(hand_pose_estimate_trial rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions my_dynamixel_controller open3d_conversions)
rosidl_target_interfaces(hand_pose_estimate_trial  ${PROJECT_NAME} "rosidl_typesupport_cpp")
install(TARGETS hand_pose_estimate_trial DESTINATION lib/${PROJECT_NAME})

add_executable(CAD_data_confimation src/CAD_data_confimation.cpp)
ament_target_dependencies(CAD_data_confimation rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions)
install(TARGETS CAD_data_confimation DESTINATION lib/${PROJECT_NAME})

add_executable(hand_object_overlap src/hand_object_overlap.cpp)
ament_target_dependencies(hand_object_overlap rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions)
install(TARGETS hand_object_overlap DESTINATION lib/${PROJECT_NAME})

add_executable(hand_posision_adjustment src/hand_posision_adjustment.cpp)
ament_target_dependencies(hand_posision_adjustment rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions tf2_eigen)
install(TARGETS hand_posision_adjustment DESTINATION lib/${PROJECT_NAME})

add_executable(hand_pose_estimate_instruct src/hand_pose_estimate_instruct.cpp)
ament_target_dependencies(hand_pose_estimate_instruct rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions tf2_eigen)
rosidl_target_interfaces(hand_pose_estimate_instruct  ${PROJECT_NAME} "rosidl_typesupport_cpp")
install(TARGETS hand_pose_estimate_instruct DESTINATION lib/${PROJECT_NAME})

add_executable(hand_pose_estimate_instruct_trial src/hand_pose_estimate_instruct_trial.cpp)
ament_target_dependencies(hand_pose_estimate_instruct_trial rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions tf2_eigen)
rosidl_target_interfaces(hand_pose_estimate_instruct_trial  ${PROJECT_NAME} "rosidl_typesupport_cpp")
install(TARGETS hand_pose_estimate_instruct_trial DESTINATION lib/${PROJECT_NAME})

add_executable(hand_pose_estimate_instruct_trial_2 src/hand_pose_estimate_instruct_trial_2.cpp)
ament_target_dependencies(hand_pose_estimate_instruct_trial_2 rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions tf2_eigen)
rosidl_target_interfaces(hand_pose_estimate_instruct_trial_2  ${PROJECT_NAME} "rosidl_typesupport_cpp")
install(TARGETS hand_pose_estimate_instruct_trial_2 DESTINATION lib/${PROJECT_NAME})

add_executable(hand_pose_estimate_2 src/hand_pose_estimate_2.cpp)
ament_target_dependencies(hand_pose_estimate_2 rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions tf2_eigen)
rosidl_target_interfaces(hand_pose_estimate_2  ${PROJECT_NAME} "rosidl_typesupport_cpp")
install(TARGETS hand_pose_estimate_2 DESTINATION lib/${PROJECT_NAME})

add_executable(hand_theory src/hand_theory.cpp)
ament_target_dependencies(hand_theory rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions tf2_eigen)
rosidl_target_interfaces(hand_theory  ${PROJECT_NAME} "rosidl_typesupport_cpp")
install(TARGETS hand_theory DESTINATION lib/${PROJECT_NAME})

add_executable(theory_object src/theory_object.cpp)
ament_target_dependencies(theory_object rclcpp std_msgs sensor_msgs geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions)
install(TARGETS theory_object DESTINATION lib/${PROJECT_NAME})

add_executable(overlap_theory src/overlap_theory.cpp)
ament_target_dependencies(overlap_theory rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions)
install(TARGETS overlap_theory DESTINATION lib/${PROJECT_NAME})

add_executable(hand_all_test src/hand_all_test.cpp)
ament_target_dependencies(hand_all_test rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions tf2_eigen)
rosidl_target_interfaces(hand_all_test  ${PROJECT_NAME} "rosidl_typesupport_cpp")
install(TARGETS hand_all_test DESTINATION lib/${PROJECT_NAME})

add_executable(overlap_test src/overlap_test.cpp)
ament_target_dependencies(overlap_test rclcpp std_msgs sensor_msgs dynamixel_sdk geometry_msgs OpenCV cv_bridge image_transport Eigen3 PCL pcl_conversions open3d_conversions)
install(TARGETS overlap_test DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
