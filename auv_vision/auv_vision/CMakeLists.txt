cmake_minimum_required(VERSION 3.16)
project(auv_vision)

find_package(ament_cmake REQUIRED)

install(PROGRAMS
  scripts/camera_detection_node.py
  scripts/dynamic_roll_compensation.py
  scripts/yolo_result_bridge.py
  scripts/depth_anything_trt_node.py
  scripts/depth_anything_zmq_client.py
  scripts/dino_segmentation_node.py
  scripts/dino_reference_gui.py
  DESTINATION lib/${PROJECT_NAME}
)
# helper modules imported by camera_detection_node.py from its own directory
install(DIRECTORY scripts/handlers scripts/utils scripts/dino
  DESTINATION lib/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_dino test/test_dino.py TIMEOUT 120)
endif()

ament_package()
