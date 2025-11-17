cmake_minimum_required(VERSION 3.22)
project(onnx_cpp)

set(CMAKE_CXX_STANDARD 20)

# ================ ONNX ========================
set(ONNXRUNTIME_ROOTDIR "$ENV{HOME}/.local")
include_directories(
        "${ONNXRUNTIME_ROOTDIR}/include"
        "${ONNXRUNTIME_ROOTDIR}/include/onnxruntime"
        "${ONNXRUNTIME_ROOTDIR}/include/onnxruntime/core/session"
)
link_directories("${ONNXRUNTIME_ROOTDIR}/lib")
# ============================================

# ========================= OPENCV =================
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})
# ============================================

# ============ CLIPPER ================
find_path(CLIPPER_INCLUDE_DIR
    NAMES clipper.hpp
    PATH_SUFFIXES polyclipping
)

find_library(CLIPPER_LIBRARY
    NAMES polyclipping
)

if(NOT CLIPPER_INCLUDE_DIR)
    message(FATAL_ERROR "Clipper (polyclipping) header not found")
endif()

if(NOT CLIPPER_LIBRARY)
    message(FATAL_ERROR "Clipper (polyclipping) library not found")
endif()

include_directories(${CLIPPER_INCLUDE_DIR})
# ========================================

add_subdirectory(src)

add_executable(onnx_cpp main.cpp)

target_link_directories(onnx_cpp PRIVATE
        "${ONNXRUNTIME_ROOTDIR}/lib"
)

target_link_libraries(
        onnx_cpp
        PRIVATE
        onnxruntime
        ${OpenCV_LIBS}
        src
        ${CLIPPER_LIBRARY}   
)
