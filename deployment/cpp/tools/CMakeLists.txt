find_package(Threads REQUIRED)

# What the tools share, and what the tests check: reading the frames a tool
# plays and writing the files of a run.
add_library(rd_tools STATIC frame_reader.cpp replay_loop.cpp run_files.cpp)
target_link_libraries(rd_tools PUBLIC radar_detector Threads::Threads)
target_include_directories(rd_tools PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(rd_tools SYSTEM PUBLIC "${RD_THIRD_PARTY}/nlohmann")
target_compile_options(rd_tools PRIVATE -Wall -Wextra -Wpedantic)

# The tools use the library's internal headers as well as its public ones.
function(rd_add_tool name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE rd_tools radar_detector)
  target_include_directories(${name} PRIVATE
    "${PROJECT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}")
  target_include_directories(${name} SYSTEM PRIVATE "${RD_THIRD_PARTY}/nlohmann")
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
endfunction()

rd_add_tool(cpp_build_engine build_engine.cpp)
rd_add_tool(cpp_benchmark benchmark.cpp)
rd_add_tool(cpp_replay replay.cpp)
rd_add_tool(cpp_example example.cpp)
