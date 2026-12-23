# A project that builds the library as a part of itself, with
# add_subdirectory, and has not chosen a build type. The library must leave
# that choice alone.
cmake_minimum_required(VERSION 3.24)
project(including_project LANGUAGES CXX)

add_subdirectory("${RD_SOURCE}" radar_detector)

message(STATUS "build type of the including project: '${CMAKE_BUILD_TYPE}'")
