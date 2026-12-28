# Configures, builds and runs the including project:
#
#   cmake -DRD_SOURCE=<source folder of the library>
#         -DRD_INCLUDING_SOURCE=<this folder>
#         -DRD_WORK_DIR=<scratch folder>
#         -DRD_GENERATOR=<CMake generator>
#         -DRD_TENSORRT_DIR=<folder of TensorRT>
#         -DRD_CUDA_DIR=<folder of the CUDA runtime>
#         -P check.cmake

foreach(needed RD_SOURCE RD_INCLUDING_SOURCE RD_WORK_DIR RD_GENERATOR RD_TENSORRT_DIR RD_CUDA_DIR)
  if(NOT DEFINED ${needed})
    message(FATAL_ERROR "check.cmake: -D${needed}=... is missing")
  endif()
endforeach()

function(run what)
  execute_process(COMMAND ${ARGN}
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "${what} failed:\n${output}")
  endif()
  set(RUN_OUTPUT "${output}" PARENT_SCOPE)
endfunction()

# --fresh, because a build type an earlier run chose would stay in the cache.
run("configuring the including project" "${CMAKE_COMMAND}" --fresh
  -S "${RD_INCLUDING_SOURCE}" -B "${RD_WORK_DIR}" -G "${RD_GENERATOR}"
  "-DRD_SOURCE=${RD_SOURCE}"
  "-DTENSORRT_ROOT=${RD_TENSORRT_DIR}"
  "-DCUDA_ROOT=${RD_CUDA_DIR}")

# Release is the library's default build type only when it is built on its
# own. The including project chose none and must still have none.
if(NOT RUN_OUTPUT MATCHES "build type of the including project: ''")
  message(FATAL_ERROR "the library changed the build type of the including project:\n${RUN_OUTPUT}")
endif()

run("building the including project" "${CMAKE_COMMAND}" --build "${RD_WORK_DIR}")
run("running the including program" "${RD_WORK_DIR}/including_program")
message(STATUS "${RUN_OUTPUT}")
