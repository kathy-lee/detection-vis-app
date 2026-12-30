cmake_minimum_required(VERSION 3.24)
project(radar_detector VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# A project that includes this one keeps its own choice of build type.
if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The tools and tests are built when this folder is built on its own. A
# project that includes this one gets only the library, unless it switches
# them on, so their names cannot meet names of its own.
option(RD_BUILD_TESTS "Build the tests of radar_detector" ${PROJECT_IS_TOP_LEVEL})
option(RD_BUILD_TOOLS "Build the tools of radar_detector" ${PROJECT_IS_TOP_LEVEL})
option(RD_INSTALL "Add the install rules of radar_detector" ${PROJECT_IS_TOP_LEVEL})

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

# The schema of bundle.json is built into the library, so that an installed
# library needs no file beside it. In the repository the schema sits one folder
# up, shared with the Python library; a delivered copy of this folder has it
# alongside.
set(RD_BUNDLE_SCHEMA "" CACHE FILEPATH "The bundle_schema.json to build into the library")
set(_rd_schema "${RD_BUNDLE_SCHEMA}")
if(NOT _rd_schema)
  foreach(candidate
      "${CMAKE_CURRENT_SOURCE_DIR}/bundle_schema.json"
      "${CMAKE_CURRENT_SOURCE_DIR}/../bundle_schema.json")
    if(EXISTS "${candidate}")
      set(_rd_schema "${candidate}")
      break()
    endif()
  endforeach()
endif()
if(NOT _rd_schema OR NOT EXISTS "${_rd_schema}")
  message(FATAL_ERROR
    "radar_detector: bundle_schema.json was not found in this folder or the one above. "
    "Pass -DRD_BUNDLE_SCHEMA=<file>.")
endif()
file(READ "${_rd_schema}" RD_BUNDLE_SCHEMA_TEXT)
set(_rd_schema_source "${CMAKE_CURRENT_BINARY_DIR}/generated/bundle_schema.cpp")
configure_file(src/bundle_schema.cpp.in "${_rd_schema_source}" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_rd_schema}")

add_library(radar_detector
  src/backends/engine_cache.cpp
  src/backends/tensorrt_backend.cpp
  src/bundle.cpp
  src/checks.cpp
  src/detector.cpp
  src/logging.cpp
  src/networks/registry.cpp
  src/networks/t_fftradnet/common.cpp
  src/networks/t_fftradnet/radial.cpp
  src/networks/t_rodnet/cruw.cpp
  src/pipeline.cpp
  src/precision_artifacts.cpp
  src/sha256.cpp
  src/temporal/aligner.cpp
  src/temporal/contract.cpp
  src/temporal/gaps.cpp
  src/temporal/window_store.cpp
  "${_rd_schema_source}"
  $<TARGET_OBJECTS:rd_json_schema_validator>)
# The name an installed copy has, so that a project links the same name
# whether it includes this folder or finds the installed library.
add_library(radar_detector::radar_detector ALIAS radar_detector)
target_compile_features(radar_detector PUBLIC cxx_std_20)
target_include_directories(radar_detector
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_include_directories(radar_detector SYSTEM PRIVATE
  "${RD_THIRD_PARTY}/nlohmann"
  "${RD_THIRD_PARTY}/json-schema-validator/src"
  "${RD_THIRD_PARTY}/picosha2")
target_link_libraries(radar_detector PRIVATE sdk::tensorrt sdk::nvonnxparser sdk::cudart)
# While building an engine, TensorRT loads further libraries of its own folder
# by name (libnvinfer_builder_resource_*). The library from the tar archive
# has no search path of its own, and the search path a linker writes by default
# (DT_RUNPATH) only serves the program's direct dependencies. The older form
# (DT_RPATH) also serves libraries loaded later, so everything that links this
# library is linked with it; without it, TensorRT's folder would have to be in
# LD_LIBRARY_PATH.
target_link_options(radar_detector PUBLIC "LINKER:--disable-new-dtags")
# Enable strict compiler warnings to catch potential bugs and non-standard C++ usage.
target_compile_options(radar_detector PRIVATE -Wall -Wextra -Wpedantic)
# The post-processing repeats the Python library's arithmetic term for term.
# A multiplication and an addition must not be merged into one instruction
# with a single rounding, or the last digit could differ on a processor that
# has such an instruction.
target_compile_options(radar_detector PRIVATE -ffp-contract=off)

# Installed: the library, its public headers, what find_package(radar_detector)
# needs, and the licences of the helper libraries built into it. The tools and
# tests are not installed.
if(RD_INSTALL)
  include(CMakePackageConfigHelpers)
  set(_rd_package_dir lib/cmake/radar_detector)

  install(TARGETS radar_detector EXPORT radar_detectorTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)
  install(DIRECTORY include/ DESTINATION include)
  install(EXPORT radar_detectorTargets
    NAMESPACE radar_detector::
    DESTINATION ${_rd_package_dir})

  configure_package_config_file(
    cmake/radar_detectorConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/radar_detectorConfig.cmake"
    INSTALL_DESTINATION ${_rd_package_dir})
  # Before 1.0 a change of the middle number may change the interface.
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/radar_detectorConfigVersion.cmake"
    COMPATIBILITY SameMinorVersion)
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/radar_detectorConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/radar_detectorConfigVersion.cmake"
    cmake/FindSdk.cmake
    DESTINATION ${_rd_package_dir})

  install(FILES "${RD_THIRD_PARTY}/nlohmann/LICENSE.MIT"
    DESTINATION share/doc/radar_detector/licenses RENAME nlohmann_json.txt)
  install(FILES "${RD_THIRD_PARTY}/json-schema-validator/LICENSE"
    DESTINATION share/doc/radar_detector/licenses RENAME json-schema-validator.txt)
  install(FILES "${RD_THIRD_PARTY}/picosha2/LICENSE"
    DESTINATION share/doc/radar_detector/licenses RENAME picosha2.txt)
endif()

if(RD_BUILD_TOOLS)
  add_subdirectory(tools)
endif()

if(RD_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
