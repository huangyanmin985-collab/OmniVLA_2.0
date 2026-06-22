cmake_minimum_required(VERSION 3.0.2)
project(hipnuc_lib_package)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES hipnuc_lib
  CATKIN_DEPENDS roscpp std_msgs
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
)

add_library(hipnuc_lib SHARED
  src/hipnuc_dec.c
  src/nmea_dec.c
  src/canopen_parser.c
  src/hipnuc_can_common.c
  src/hipnuc_j1939_parser.c
)

target_include_directories(hipnuc_lib PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(hipnuc_lib
  ${catkin_LIBRARIES}
)

install(TARGETS hipnuc_lib
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY include/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
)
