cmake_minimum_required(VERSION 3.16)
project(auv_sim_bringup)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

include_directories()

install(DIRECTORY launch/ DESTINATION share/${PROJECT_NAME}/launch FILES_MATCHING PATTERN "*.py")

install(FILES ../../auv_bringup/config/ekf_taluy.yaml ../../auv_bringup/config/ekf_taluy_mini.yaml
  DESTINATION share/${PROJECT_NAME}/config)

ament_package()
