# A project that builds the library as a part of itself, with
# add_subdirectory, and has not chosen a build type. The library must leave
# that choice alone, and the project's program must get the headers and the
# library under the name an installed copy has.
cmake_minimum_required(VERSION 3.24)
project(including_project LANGUAGES CXX)

add_subdirectory("${RD_SOURCE}" radar_detector)

message(STATUS "build type of the including project: '${CMAKE_BUILD_TYPE}'")

add_executable(including_program main.cpp)
target_link_libraries(including_program PRIVATE radar_detector::radar_detector)
