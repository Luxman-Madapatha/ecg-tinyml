cmake_minimum_required(VERSION 3.16)
# ecg_stream (this project), ecg_dsp (Mode C record reader) and ecg_common (ESP-NOW link setup, Mode B)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../components"
                         "${CMAKE_CURRENT_LIST_DIR}/../../analog_fw/components"
                         "${CMAKE_CURRENT_LIST_DIR}/../../node_fw/components")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(stream_node)
