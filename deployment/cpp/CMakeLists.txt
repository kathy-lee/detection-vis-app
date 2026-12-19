cmake_minimum_required(VERSION 3.24)
project(radar_detector VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(RD_BUILD_TESTS "Build the tests of radar_detector" ON)

include(cmake/FindSdk.cmake)

# Helper libraries, kept as source so that the build never downloads anything.
set(RD_THIRD_PARTY "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
foreach(required
    nlohmann/nlohmann/json.hpp
    json-schema-validator/src/nlohmann/json-schema.hpp
    picosha2/picosha2.h)
  if(NOT EXISTS "${RD_THIRD_PARTY}/${required}")
    message(FATAL_ERROR "radar_detector: third_party/${required} is missing.")
  endif()
endforeach()

file(GLOB RD_SCHEMA_VALIDATOR_SOURCES CONFIGURE_DEPENDS
  "${RD_THIRD_PARTY}/json-schema-validator/src/*.cpp")
add_library(rd_json_schema_validator OBJECT ${RD_SCHEMA_VALIDATOR_SOURCES})
target_include_directories(rd_json_schema_validator SYSTEM PUBLIC
  "${RD_THIRD_PARTY}/nlohmann"
  "${RD_THIRD_PARTY}/json-schema-validator/src")
target_compile_options(rd_json_schema_validator PRIVATE -w)

add_library(radar_detector
  src/logging.cpp)
target_include_directories(radar_detector
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(radar_detector PRIVATE -Wall -Wextra -Wpedantic)

if(RD_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
