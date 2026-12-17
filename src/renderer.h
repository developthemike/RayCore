#pragma once
// GPU renderer based on Stochastic Progressive Photon Mapping (Hachisuka & Jensen 2009).
//
// Each pass:
//   1. camera pass  - trace one camera path per pixel through glass/mirrors to the first
//                     diffuse surface, add direct lighting there and record a "visible point"
//   2. grid build   - hash the visible points into a uniform grid
//   3. photon pass  - trace photons from the lights through the scene, splatting their
//                     power into nearby visible points (this is what produces the caustics)
//   4. update       - per-pixel progressive radius reduction and flux accumulation
// Repeating passes converges to the correct image, including sharp caustics.

#include "scene.h"

#include <cstdint>
#include <vector>

struct RenderSettings {
    int width = 1024;
    int height = 1024;
    int photonsPerPass = 2000000;
    float initialRadiusPx = 2.0f;  // initial gather radius, in pixel footprints
    float alpha = 2.0f / 3.0f;     // SPPM radius reduction parameter
    int maxCameraDepth = 32;       // specular bounces before a camera path is abandoned
    int maxPhotonDepth = 16;
    uint32_t seed = 1;
};

class Renderer {
public:
    Renderer(const Scene& scene, const RenderSettings& settings);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void setCamera(const CameraDesc& camera);  // restarts accumulation
    void reset();
    // Queues one pass on the GPU and returns without waiting for it, unless several passes are
    // already queued (then it waits for the oldest to finish).
    void renderPass();
    void synchronize();  // waits until every queued pass has finished

    int passes() const;  // passes queued since the last reset
    double photonsTraced() const;
    int width() const;
    int height() const;

    // Tone-mapped 8-bit image, 4 bytes per pixel (RGBA, or BGRA for Win32 blits).
    void readImage(std::vector<uint8_t>& pixels, float exposure, bool bgra = false);
    // Linear radiance, 3 floats per pixel.
    void readRadiance(std::vector<float>& rgb);

    // Window preview, without stalling the GPU: requestPreview queues the image, tone mapped and
    // scaled to w x h, behind the passes queued so far (ignored while one is pending);
    // finishedPreview returns its BGRA pixels once they have arrived, else nullptr. The pixels
    // stay valid until the next requestPreview.
    void requestPreview(int w, int h, float exposure);
    bool previewPending() const;
    const uint8_t* finishedPreview(int& w, int& h);

private:
    struct Impl;
    Impl* m_;
};
