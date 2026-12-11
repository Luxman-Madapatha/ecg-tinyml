cmake_minimum_required(VERSION 3.16)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../components"
                         "${CMAKE_CURRENT_LIST_DIR}/../../analog_fw/components"
                         "${CMAKE_CURRENT_LIST_DIR}/../../node_fw/components")
# TinyML classifier (Part 1 model): idf.py -DWITH_TFLM=1 reconfigure build   (see the guide)
option(WITH_TFLM "Build the TensorFlow Lite Micro beat classifier" OFF)
if(WITH_TFLM)
    list(APPEND EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/optional/tflm_classifier")
endif()
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(stream_hub)
