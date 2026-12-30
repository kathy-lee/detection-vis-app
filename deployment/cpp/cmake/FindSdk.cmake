# Finds TensorRT and the CUDA runtime as unpacked archives and defines the
# imported targets sdk::tensorrt, sdk::nvonnxparser and sdk::cudart.
#
# The folders are <DETECTION_SDK_ROOTDIR>/tensorrt and <DETECTION_SDK_ROOTDIR>/cuda,
# where DETECTION_SDK_ROOTDIR is an environment variable. Each can be given
# directly with -DTENSORRT_ROOT=<folder> and -DCUDA_ROOT=<folder>.

set(TENSORRT_ROOT "" CACHE PATH "Folder of the unpacked TensorRT archive")
set(CUDA_ROOT "" CACHE PATH "Folder of the unpacked CUDA runtime archives")

set(RD_TENSORRT_MAJOR_NEEDED 11)

function(_rd_sdk_folder out given subfolder what)
  if(given)
    set(folder "${given}")
  elseif(NOT "$ENV{DETECTION_SDK_ROOTDIR}" STREQUAL "")
    set(folder "$ENV{DETECTION_SDK_ROOTDIR}/${subfolder}")
  else()
    message(FATAL_ERROR
      "radar_detector: ${what} was not looked for, because the environment variable "
      "DETECTION_SDK_ROOTDIR is not set. Set it to the folder that holds 'tensorrt' "
      "and 'cuda', or pass -DTENSORRT_ROOT=<folder> and -DCUDA_ROOT=<folder>.")
  endif()
  if(NOT IS_DIRECTORY "${folder}")
    message(FATAL_ERROR
      "radar_detector: ${what} was not found: the folder '${folder}' does not exist. "
      "Set DETECTION_SDK_ROOTDIR to the folder that holds 'tensorrt' and 'cuda', "
      "or pass -DTENSORRT_ROOT=<folder> and -DCUDA_ROOT=<folder>.")
  endif()
  set(${out} "${folder}" PARENT_SCOPE)
endfunction()

function(_rd_sdk_file folder relative what)
  if(NOT EXISTS "${folder}/${relative}")
    message(FATAL_ERROR
      "radar_detector: ${what} is incomplete: '${folder}/${relative}' is missing.")
  endif()
endfunction()

_rd_sdk_folder(RD_TENSORRT_DIR "${TENSORRT_ROOT}" tensorrt "TensorRT")

# The version comes before the libraries, so that a wrong TensorRT is named as
# such and not as a missing file.
_rd_sdk_file("${RD_TENSORRT_DIR}" include/NvInferVersion.h "TensorRT")
file(STRINGS "${RD_TENSORRT_DIR}/include/NvInferVersion.h" _rd_major_lines
  REGEX "^#define[ \t]+(NV_TENSORRT_MAJOR|TRT_MAJOR_ENTERPRISE)[ \t]+[0-9]+")
if(NOT _rd_major_lines)
  message(FATAL_ERROR
    "radar_detector: the TensorRT version could not be read from "
    "'${RD_TENSORRT_DIR}/include/NvInferVersion.h'.")
endif()
list(GET _rd_major_lines 0 _rd_major_line)
string(REGEX REPLACE "^#define[ \t]+[A-Z_]+[ \t]+([0-9]+).*" "\\1"
  RD_TENSORRT_MAJOR "${_rd_major_line}")
if(NOT RD_TENSORRT_MAJOR EQUAL RD_TENSORRT_MAJOR_NEEDED)
  message(FATAL_ERROR
    "radar_detector needs TensorRT ${RD_TENSORRT_MAJOR_NEEDED}, "
    "found ${RD_TENSORRT_MAJOR} in ${RD_TENSORRT_DIR}")
endif()

_rd_sdk_file("${RD_TENSORRT_DIR}" include/NvInfer.h "TensorRT")
_rd_sdk_file("${RD_TENSORRT_DIR}" include/NvOnnxParser.h "TensorRT")
_rd_sdk_file("${RD_TENSORRT_DIR}" lib/libnvinfer.so "TensorRT")
_rd_sdk_file("${RD_TENSORRT_DIR}" lib/libnvonnxparser.so "TensorRT")

_rd_sdk_folder(RD_CUDA_DIR "${CUDA_ROOT}" cuda "The CUDA runtime")
_rd_sdk_file("${RD_CUDA_DIR}" include/cuda_runtime.h "The CUDA runtime")
_rd_sdk_file("${RD_CUDA_DIR}" include/crt/host_config.h "The CUDA runtime")
_rd_sdk_file("${RD_CUDA_DIR}" lib/libcudart.so "The CUDA runtime")

if(NOT TARGET sdk::tensorrt)
  add_library(sdk::tensorrt SHARED IMPORTED)
  set_target_properties(sdk::tensorrt PROPERTIES
    IMPORTED_LOCATION "${RD_TENSORRT_DIR}/lib/libnvinfer.so"
    INTERFACE_INCLUDE_DIRECTORIES "${RD_TENSORRT_DIR}/include")

  add_library(sdk::nvonnxparser SHARED IMPORTED)
  set_target_properties(sdk::nvonnxparser PROPERTIES
    IMPORTED_LOCATION "${RD_TENSORRT_DIR}/lib/libnvonnxparser.so"
    INTERFACE_INCLUDE_DIRECTORIES "${RD_TENSORRT_DIR}/include")

  add_library(sdk::cudart SHARED IMPORTED)
  set_target_properties(sdk::cudart PROPERTIES
    IMPORTED_LOCATION "${RD_CUDA_DIR}/lib/libcudart.so"
    INTERFACE_INCLUDE_DIRECTORIES "${RD_CUDA_DIR}/include")
endif()

message(STATUS "radar_detector: TensorRT ${RD_TENSORRT_MAJOR} in ${RD_TENSORRT_DIR}")
message(STATUS "radar_detector: CUDA runtime in ${RD_CUDA_DIR}")
