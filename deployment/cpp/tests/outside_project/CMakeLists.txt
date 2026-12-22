# A project of somebody who uses the installed library: it knows nothing of
# this repository, of TensorRT or of CUDA, and asks for the library by name.
cmake_minimum_required(VERSION 3.24)
project(outside_project LANGUAGES CXX)

find_package(radar_detector 0.1 REQUIRED)

add_executable(outside_program main.cpp)
target_link_libraries(outside_program PRIVATE radar_detector::radar_detector)
