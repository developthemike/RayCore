#pragma once
// What the GPU backends upload: the block of constants and the scene tables. The CUDA backend
// (renderer.cu) and the OpenCL backend (renderer_opencl.cpp) both build them here. The OpenCL
// kernels (renderer_opencl.cl) declare the same structs; the OpenCL backend checks their sizes.

#include "renderer.h"
#include "scene.h"

#include <cstdint>
#include <vector>

namespace sppm {

struct GpuCamera {
    vec3 pos, forward;
    vec3 right, up;            // scaled so the image plane spans [-1,1]^2 at distance 1
    vec3 rightUnit, upUnit;
    float lensRadius, focusDist;
};

struct Constants {
    GpuCamera cam;
    int numPrims, numLights;
    int width, height;
    int maxCameraDepth, maxPhotonDepth;
    float pixelAngle;          // radians per pixel
    float initialRadiusPx;
    vec3 spectralNorm;         // makes the wavelength->RGB weights average to 1 per channel
    uint32_t seed;
    unsigned long long alpha[6];  // Kronecker sequence generators
    int sceneWords;            // size of the scene tables in 16-byte words
    int matOffset, mediaOffset, lightOffset;  // byte offsets of the tables (primitives at 0)
};

// A scene checked and packed for the GPU: the constants (all but the camera) and the scene tables
// (primitives, materials, media and lights, each 16-byte aligned) in one buffer.
struct GpuScene {
    Constants constants;
    std::vector<unsigned char> tables;
};

// Throws std::runtime_error if the scene does not fit the GPU tables or refers to missing entries.
GpuScene prepareGpuScene(const Scene& scene, const RenderSettings& settings);

// Sets the camera, and the pixel footprint, for an image of width x height pixels.
void setGpuCamera(Constants& k, const CameraDesc& camera, int width, int height);

}  // namespace sppm
