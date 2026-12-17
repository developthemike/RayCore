cmake_minimum_required(VERSION 3.24)

# Build for the GPU in this machine unless told otherwise, e.g.
#   cmake -B build -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(RayCore LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_executable(raycore
  src/main.cpp
  src/renderer.cu
  src/scenes.cpp
  src/image_io.cpp
  src/preview.cpp
)

target_link_libraries(raycore PRIVATE CUDA::cudart)
if(WIN32)
  target_link_libraries(raycore PRIVATE user32 gdi32)
endif()
target_compile_options(raycore PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)

if(MSVC)
  # CUB/CCCL (CUDA 13+) requires MSVC's standard-conforming preprocessor.
  target_compile_options(raycore PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor /W3>
  )
  target_compile_definitions(raycore PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  target_compile_options(raycore PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall>)
endif()
