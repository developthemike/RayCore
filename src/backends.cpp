// Backend selection: CUDA when there is a CUDA GPU, otherwise OpenCL.

#include "backends.h"

#include <stdexcept>

#if !RAYCORE_HAVE_CUDA && !RAYCORE_HAVE_OPENCL
#error "build with at least one backend (RAYCORE_HAVE_CUDA or RAYCORE_HAVE_OPENCL)"
#endif

std::unique_ptr<Renderer> createRenderer(const Scene& scene, const RenderSettings& settings,
                                         const DeviceChoice& choice) {
    Backend backend = choice.backend;
    if (backend == Backend::Auto) {
        backend = Backend::OpenCL;
#if RAYCORE_HAVE_CUDA
        // --device numbers OpenCL devices, so it asks for OpenCL.
        if (choice.device < 0 && cudaDeviceAvailable()) backend = Backend::Cuda;
#endif
    }
    if (backend == Backend::Cuda) {
#if RAYCORE_HAVE_CUDA
        if (choice.device >= 0)
            throw std::runtime_error("--device picks an OpenCL device; for CUDA, set CUDA_VISIBLE_DEVICES");
        std::string why;
        if (!cudaDeviceAvailable(&why)) throw std::runtime_error("no CUDA device available: " + why);
        return createCudaRenderer(scene, settings);
#else
        throw std::runtime_error("this build has no CUDA backend");
#endif
    }
#if RAYCORE_HAVE_OPENCL
    return createOpenCLRenderer(scene, settings, choice.device);
#else
    if (choice.backend == Backend::Auto && choice.device < 0) {  // CUDA was tried and is unavailable
        std::string why;
        cudaDeviceAvailable(&why);
        throw std::runtime_error("no CUDA device available: " + why);
    }
    throw std::runtime_error("this build has no OpenCL backend");
#endif
}

void listDevices() {
#if RAYCORE_HAVE_CUDA
    listCudaDevices();
#endif
#if RAYCORE_HAVE_OPENCL
    listOpenCLDevices();
#endif
}

const char* backendsInBuild() {
#if RAYCORE_HAVE_CUDA && RAYCORE_HAVE_OPENCL
    return "CUDA, OpenCL";
#elif RAYCORE_HAVE_CUDA
    return "CUDA";
#else
    return "OpenCL";
#endif
}
