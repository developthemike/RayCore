cmake_minimum_required(VERSION 3.24)

project(RayCore LANGUAGES CXX)

# GPU backends: CUDA (NVIDIA GPUs) and OpenCL (GPUs of any vendor). AUTO builds each one whose
# compiler or SDK is found, ON requires it, OFF leaves it out. At least one is needed.
set(RAYCORE_CUDA AUTO CACHE STRING "Build the CUDA backend: AUTO, ON or OFF")
set(RAYCORE_OPENCL AUTO CACHE STRING "Build the OpenCL backend: AUTO, ON or OFF")
set_property(CACHE RAYCORE_CUDA PROPERTY STRINGS AUTO ON OFF)
set_property(CACHE RAYCORE_OPENCL PROPERTY STRINGS AUTO ON OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(HAVE_CUDA OFF)
if(NOT RAYCORE_CUDA STREQUAL "OFF")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    # Build for the GPU in this machine unless told otherwise, e.g.
    #   cmake -B build -DCMAKE_CUDA_ARCHITECTURES="86;89;120"
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    find_package(CUDAToolkit REQUIRED)
    set(HAVE_CUDA ON)
  elseif(RAYCORE_CUDA STREQUAL "ON")
    message(FATAL_ERROR "RAYCORE_CUDA is ON, but no CUDA compiler was found")
  endif()
endif()

set(HAVE_OPENCL OFF)
if(NOT RAYCORE_OPENCL STREQUAL "OFF")
  if(RAYCORE_OPENCL STREQUAL "ON")
    find_package(OpenCL REQUIRED)
  else()
    find_package(OpenCL)
  endif()
  if(OpenCL_FOUND)
    set(HAVE_OPENCL ON)
  endif()
endif()

if(NOT HAVE_CUDA AND NOT HAVE_OPENCL)
  message(FATAL_ERROR "Found neither CUDA nor OpenCL. Install the CUDA toolkit, or the OpenCL "
                      "headers and ICD loader (Ubuntu: opencl-headers and ocl-icd-opencl-dev).")
endif()
message(STATUS "RayCore backends: CUDA ${HAVE_CUDA}, OpenCL ${HAVE_OPENCL}")

add_executable(raycore
  src/main.cpp
  src/backends.cpp
  src/gpu_data.cpp
  src/scenes.cpp
  src/light_rig.cpp
  src/fbx.cpp
  src/model.cpp
  src/image_io.cpp
  src/preview.cpp
)

if(HAVE_CUDA)
  target_sources(raycore PRIVATE src/renderer.cu)
  target_compile_definitions(raycore PRIVATE RAYCORE_HAVE_CUDA=1)
  target_link_libraries(raycore PRIVATE CUDA::cudart)
  target_compile_options(raycore PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
endif()

if(HAVE_OPENCL)
  # The OpenCL driver compiles the kernels when the program starts; the build embeds their source.
  set(cl_source ${CMAKE_CURRENT_SOURCE_DIR}/src/renderer_opencl.cl)
  set(cl_embedded ${CMAKE_CURRENT_BINARY_DIR}/renderer_opencl_source.cpp)
  add_custom_command(
    OUTPUT ${cl_embedded}
    COMMAND ${CMAKE_COMMAND} -DINPUT=${cl_source} -DOUTPUT=${cl_embedded}
            -DSYMBOL=kRendererOpenCLSource -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake
    DEPENDS ${cl_source} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake
    COMMENT "Embedding the OpenCL kernels"
    VERBATIM)
  target_sources(raycore PRIVATE src/renderer_opencl.cpp ${cl_embedded})
  target_compile_definitions(raycore PRIVATE RAYCORE_HAVE_OPENCL=1)
  target_link_libraries(raycore PRIVATE OpenCL::OpenCL)
endif()

# Preview window: Win32 on Windows (preview.cpp), Xlib elsewhere when X11 is found (Ubuntu:
# libx11-dev). Without either the program renders to a file only.
set(PREVIEW_WINDOW none)
if(WIN32)
  target_link_libraries(raycore PRIVATE user32 gdi32)
  set(PREVIEW_WINDOW Win32)
else()
  find_package(X11)
  if(X11_FOUND)
    target_sources(raycore PRIVATE src/preview_x11.cpp)
    target_compile_definitions(raycore PRIVATE RAYCORE_HAVE_X11=1)
    target_link_libraries(raycore PRIVATE X11::X11)
    set(PREVIEW_WINDOW X11)
  endif()
endif()
message(STATUS "RayCore preview window: ${PREVIEW_WINDOW}")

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
