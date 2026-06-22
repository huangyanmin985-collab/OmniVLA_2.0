cmake_minimum_required(VERSION 3.0.2)
project(hipnuc_imu_can)

add_compile_options(-std=c++14)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  sensor_msgs
  geometry_msgs
  hipnuc_lib_package
)

catkin_package(
  CATKIN_DEPENDS roscpp std_msgs sensor_msgs geometry_msgs hipnuc_lib_package
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)

add_executable(imu_node_can src/imu_node_can.cpp)
target_link_libraries(imu_node_can
  hipnuc_lib
  ${catkin_LIBRARIES}
)
add_dependencies(imu_node_can ${catkin_EXPORTED_TARGETS})

add_executable(sub_spec src/sub_spec.cpp)
target_link_libraries(sub_spec
  ${catkin_LIBRARIES}
)

install(TARGETS imu_node_can sub_spec
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)

install(DIRECTORY config/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/config
)
