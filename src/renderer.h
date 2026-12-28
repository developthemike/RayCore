#pragma once
// GPU renderer based on Stochastic Progressive Photon Mapping (Hachisuka & Jensen 2009).
//
// Each pass:
//   1. camera pass  - trace one camera path per pixel through glass/mirrors to the first
//                     diffuse surface, add direct lighting there and record a "visible point";
//                     the surface of a body that scatters light inside gets one too
//   2. grid build   - hash the visible points into a uniform grid
//   3. photon pass  - trace photons from the lights through the scene, splatting their
//                     power into nearby visible points (this is what produces the caustics)
//   4. update       - per-pixel progressive radius reduction and flux accumulation
// Repeating passes converges to the correct image, including sharp caustics.
//
// Two backends implement it: CUDA (renderer.cu) for NVIDIA GPUs, and OpenCL
// (renderer_opencl.cpp and renderer_opencl.cl) for GPUs of any vendor.

#include "scene.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct RenderSettings {
    int width = 1024;
    int height = 1024;
    int photonsPerPass = 2000000;
    float initialRadiusPx = 2.0f;  // initial gather radius, in pixel footprints
    float alpha = 2.0f / 3.0f;     // SPPM radius reduction parameter
    int maxCameraDepth = 32;       // specular bounces before a camera path is abandoned
    int maxPhotonDepth = 16;
    int maxWalkSteps = 4096;       // steps inside a scattering medium before a photon is dropped
    uint32_t seed = 1;
};

class Renderer {
public:
    virtual ~Renderer() = default;

    virtual std::string deviceName() const = 0;  // the GPU and the backend, for the log

    virtual void setCamera(const CameraDesc& camera) = 0;  // restarts accumulation
    // Replaces the scene's primitives, materials and lights with those of 'scene', which must be
    // the scene the renderer was made with, changed only in where its lights are (placeLights in
    // scene.h). The meshes stay as they were. Restarts accumulation.
    virtual void updateLights(const Scene& scene) = 0;
    virtual void reset() = 0;
    // Queues one pass on the GPU and returns without waiting for it, unless several passes are
    // already queued (then it waits for the oldest to finish).
    virtual void renderPass() = 0;
    virtual void synchronize() = 0;  // waits until every queued pass has finished

    virtual int passes() const = 0;  // passes queued since the last reset
    virtual double photonsTraced() const = 0;
    virtual int width() const = 0;
    virtual int height() const = 0;

    // Tone-mapped 8-bit image, 4 bytes per pixel (RGBA, or BGRA for Win32 blits).
    virtual void readImage(std::vector<uint8_t>& pixels, float exposure, bool bgra = false) = 0;
    // Linear radiance, 3 floats per pixel.
    virtual void readRadiance(std::vector<float>& rgb) = 0;

    // Window preview, without stalling the GPU: requestPreview queues the image, tone mapped and
    // scaled to w x h, behind the passes queued so far (ignored while one is pending);
    // finishedPreview returns its BGRA pixels once they have arrived, else nullptr. The pixels
    // stay valid until the next requestPreview.
    virtual void requestPreview(int w, int h, float exposure) = 0;
    virtual bool previewPending() const = 0;
    virtual const uint8_t* finishedPreview(int& w, int& h) = 0;
};

enum class Backend { Auto, Cuda, OpenCL };

struct DeviceChoice {
    Backend backend = Backend::Auto;  // Auto: CUDA if there is a CUDA GPU, else OpenCL
    int device = -1;  // OpenCL device number from listDevices() (implies OpenCL); -1: the best GPU
};

// Throws std::runtime_error if the backend is not in this build or finds no usable GPU.
std::unique_ptr<Renderer> createRenderer(const Scene& scene, const RenderSettings& settings,
                                         const DeviceChoice& choice);
void listDevices();              // prints the GPUs each backend in this build can use
const char* backendsInBuild();  // e.g. "CUDA, OpenCL"
