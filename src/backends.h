#pragma once
// Entry points of the GPU backends, used by createRenderer and listDevices (backends.cpp). The
// build defines RAYCORE_HAVE_CUDA and RAYCORE_HAVE_OPENCL for the backends it includes.

#include "renderer.h"

#if RAYCORE_HAVE_CUDA
// Whether the CUDA runtime finds a GPU; if not, *why gets the runtime's reason (for example a
// driver too old for this CUDA version).
bool cudaDeviceAvailable(std::string* why = nullptr);
void listCudaDevices();
std::unique_ptr<Renderer> createCudaRenderer(const Scene& scene, const RenderSettings& settings);
#endif

#if RAYCORE_HAVE_OPENCL
void listOpenCLDevices();
// device: number in the list listOpenCLDevices prints; -1 picks the most capable GPU.
std::unique_ptr<Renderer> createOpenCLRenderer(const Scene& scene, const RenderSettings& settings,
                                               int device);
#endif
