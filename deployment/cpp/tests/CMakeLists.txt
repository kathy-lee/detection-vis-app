if(NOT EXISTS "${RD_THIRD_PARTY}/doctest/doctest/doctest.h")
  message(FATAL_ERROR "radar_detector: third_party/doctest/doctest/doctest.h is missing.")
endif()

add_executable(cpp_tests
  main.cpp
  test_aligner.cpp
  test_benchmark_options.cpp
  test_build_engine.cpp
  test_bundle.cpp
  test_checks.cpp
  test_cruw_module.cpp
  test_cruw_reference.cpp
  test_detector.cpp
  test_detector_gpu.cpp
  test_engine_cache.cpp
  test_errors.cpp
  test_frame_reader.cpp
  test_gaps.cpp
  test_npy.cpp
  test_pipeline_windows.cpp
  test_radial_module.cpp
  test_radial_reference.cpp
  test_replay.cpp
  test_run_files.cpp
  test_sha256.cpp
  test_temporal_contract.cpp
  test_tensorrt_backend.cpp
  test_window_store.cpp)
if(NOT TARGET rd_tools)
  message(FATAL_ERROR "radar_detector: the tests also test the tools; switch RD_BUILD_TOOLS on.")
endif()
target_link_libraries(cpp_tests PRIVATE rd_tools radar_detector sdk::tensorrt sdk::cudart)
target_include_directories(cpp_tests PRIVATE
  "${PROJECT_SOURCE_DIR}/src"
  "${PROJECT_SOURCE_DIR}/tools")
target_include_directories(cpp_tests SYSTEM PRIVATE
  "${RD_THIRD_PARTY}/doctest"
  "${RD_THIRD_PARTY}/nlohmann"
  "${RD_THIRD_PARTY}/picosha2")
# The small models of the Python tests. A release packs them into this folder;
# in the repository they sit with the Python tests. Where neither exists, the
# tests that need them say so.
set(_rd_test_models "${CMAKE_CURRENT_SOURCE_DIR}/data/models")
if(NOT EXISTS "${_rd_test_models}/tiny_fp32.onnx")
  set(_rd_test_models "${PROJECT_SOURCE_DIR}/../python/tests/data")
endif()
target_compile_definitions(cpp_tests PRIVATE
  RD_PROJECT_VERSION="${PROJECT_VERSION}"
  RD_PYTHON_TEST_DATA="${_rd_test_models}"
  RD_REPLAY_PROGRAM="$<TARGET_FILE:cpp_replay>"
  RD_TEST_CASES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data/cases")
# One test runs the replay program, so it must be built before the tests run.
add_dependencies(cpp_tests cpp_replay)
target_compile_options(cpp_tests PRIVATE -Wall -Wextra -Wpedantic)

# One CTest case per label; each runs the doctest suite of the same name.
add_test(NAME unit COMMAND cpp_tests --test-suite=unit)
set_tests_properties(unit PROPERTIES LABELS unit)

add_test(NAME gpu COMMAND cpp_tests --test-suite=gpu)
set_tests_properties(gpu PROPERTIES LABELS gpu)

# Needs the reference files the Python tools write beside a bundle; no GPU.
add_test(NAME data COMMAND cpp_tests --test-suite=data)
set_tests_properties(data PROPERTIES LABELS data)

# The installed library must be complete: a project that knows only its name
# finds, builds against and runs it.
add_test(NAME "outside project builds"
  COMMAND ${CMAKE_COMMAND}
    "-DRD_BUILD_DIR=${PROJECT_BINARY_DIR}"
    "-DRD_OUTSIDE_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/outside_project"
    "-DRD_WORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/outside_project"
    "-DRD_GENERATOR=${CMAKE_GENERATOR}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/outside_project/check.cmake")
set_tests_properties("outside project builds" PROPERTIES LABELS unit)

# Release is this project's default build type only when it is built on its
# own. --fresh, because an earlier run's choice would stay in the cache.
add_test(NAME "an including project keeps its build type"
  COMMAND ${CMAKE_COMMAND} --fresh
    -S "${CMAKE_CURRENT_SOURCE_DIR}/including_project"
    -B "${CMAKE_CURRENT_BINARY_DIR}/including_project"
    -G "${CMAKE_GENERATOR}"
    "-DRD_SOURCE=${PROJECT_SOURCE_DIR}"
    "-DTENSORRT_ROOT=${RD_TENSORRT_DIR}"
    "-DCUDA_ROOT=${RD_CUDA_DIR}")
set_tests_properties("an including project keeps its build type" PROPERTIES
  LABELS unit
  PASS_REGULAR_EXPRESSION "build type of the including project: ''")

# The configure step must name what is wrong with the SDK folder. Each case
# configures this project again in a scratch folder and expects a refusal.
set(_rd_reconfigure
  ${CMAKE_COMMAND} -S "${PROJECT_SOURCE_DIR}" -G "${CMAKE_GENERATOR}"
  -DRD_BUILD_TESTS=OFF)

add_test(NAME "configure names a missing SDK folder"
  COMMAND ${_rd_reconfigure}
    -B "${CMAKE_CURRENT_BINARY_DIR}/configure_missing_sdk"
    "-DTENSORRT_ROOT=${CMAKE_CURRENT_BINARY_DIR}/no_such_folder")
set_tests_properties("configure names a missing SDK folder" PROPERTIES
  LABELS unit
  PASS_REGULAR_EXPRESSION
    "no_such_folder'[ \n]+does[ \n]+not[ \n]+exist\\.[ \n]+Set[ \n]+DETECTION_SDK_ROOTDIR")

add_test(NAME "configure refuses another TensorRT major version"
  COMMAND ${_rd_reconfigure}
    -B "${CMAKE_CURRENT_BINARY_DIR}/configure_wrong_tensorrt"
    "-DTENSORRT_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/data/tensorrt_10")
set_tests_properties("configure refuses another TensorRT major version" PROPERTIES
  LABELS unit
  PASS_REGULAR_EXPRESSION "radar_detector needs TensorRT 11, found 10")
