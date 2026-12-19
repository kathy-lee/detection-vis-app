# The tools use the library's internal headers as well as its public ones.
function(rd_add_tool name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE radar_detector)
  target_include_directories(${name} PRIVATE
    "${PROJECT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}")
  target_include_directories(${name} SYSTEM PRIVATE "${RD_THIRD_PARTY}/nlohmann")
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
endfunction()

rd_add_tool(rd_build_engine build_engine.cpp)
