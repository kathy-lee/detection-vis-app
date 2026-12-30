# Installs the built library into a scratch folder and builds and runs the
# outside project against it:
#
#   cmake -DRD_BUILD_DIR=<build folder of the library>
#         -DRD_OUTSIDE_SOURCE=<this folder>
#         -DRD_WORK_DIR=<scratch folder>
#         -DRD_GENERATOR=<CMake generator>
#         -P check.cmake

foreach(needed RD_BUILD_DIR RD_OUTSIDE_SOURCE RD_WORK_DIR RD_GENERATOR)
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

set(prefix "${RD_WORK_DIR}/prefix")
file(REMOVE_RECURSE "${RD_WORK_DIR}")
run("installing the library" "${CMAKE_COMMAND}" --install "${RD_BUILD_DIR}" --prefix "${prefix}")

# Somebody who uses the library needs no header of TensorRT or CUDA, so the
# installed headers may not name any.
file(GLOB_RECURSE headers "${prefix}/include/*")
if(NOT headers)
  message(FATAL_ERROR "no header was installed into ${prefix}/include")
endif()
foreach(header IN LISTS headers)
  file(READ "${header}" text)
  string(TOLOWER "${text}" text)
  if(text MATCHES "nvinfer|cuda")
    message(FATAL_ERROR "${header} mentions TensorRT or CUDA")
  endif()
endforeach()

# The tools and the tests stay in the build folder.
file(GLOB_RECURSE installed RELATIVE "${prefix}" "${prefix}/*")
foreach(file IN LISTS installed)
  if(file MATCHES "(^|/)cpp_[^/]*$|doctest")
    message(FATAL_ERROR "${file} was installed, but belongs to the tools or the tests")
  endif()
endforeach()

run("configuring the outside project" "${CMAKE_COMMAND}"
  -S "${RD_OUTSIDE_SOURCE}" -B "${RD_WORK_DIR}/build" -G "${RD_GENERATOR}"
  "-DCMAKE_PREFIX_PATH=${prefix}")
run("building the outside project" "${CMAKE_COMMAND}" --build "${RD_WORK_DIR}/build")
run("running the outside program" "${RD_WORK_DIR}/build/outside_program")
message(STATUS "${RUN_OUTPUT}")
