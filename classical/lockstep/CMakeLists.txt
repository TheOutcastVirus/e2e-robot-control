cmake_minimum_required(VERSION 3.14)
project(lockstep)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(DEPS class_loader nav_msgs rclcpp rclcpp_components sensor_msgs tr_messages vision_msgs)
find_package(ament_cmake REQUIRED)
foreach(dep ${DEPS})
  find_package(${dep} REQUIRED)
endforeach()

add_executable(lockstep src/lockstep.cpp)
target_compile_options(lockstep PRIVATE -Wall -Wextra)
ament_target_dependencies(lockstep ${DEPS})
# Its clock (see lockstep.cpp) has to be the one the ROS libraries find.
set_target_properties(lockstep PROPERTIES ENABLE_EXPORTS ON)
install(TARGETS lockstep DESTINATION lib/lockstep)
ament_package()
