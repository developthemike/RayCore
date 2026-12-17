// Scene tables and constants for the GPU backends.

#include "gpu_data.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace sppm {
namespace {

// Generators of the d-dimensional Kronecker sequence based on the generalised golden ratio
// phi_d, the positive root of x^(d+1) = x + 1 (Roberts 2018), in 0.64 fixed point.
void kroneckerGenerators(int dims, unsigned long long* out) {
    double phi = 2.0;
    for (int i = 0; i < 128; ++i) phi = std::pow(1.0 + phi, 1.0 / (dims + 1));
    double a = 1.0;
    for (int k = 0; k < dims; ++k) {
        a /= phi;
        out[k] = (unsigned long long)((a - std::floor(a)) * 18446744073709551616.0);
    }
}

}  // namespace

GpuScene prepareGpuScene(const Scene& scene, const RenderSettings& settings) {
    if (settings.width <= 0 || settings.height <= 0) throw std::runtime_error("invalid image size");
    if (scene.prims.size() > (size_t)kMaxPrims || scene.materials.size() > (size_t)kMaxMaterials ||
        scene.media.size() > (size_t)kMaxMedia)
        throw std::runtime_error("scene exceeds the fixed GPU table sizes");
    if (scene.prims.empty() || scene.media.empty())
        throw std::runtime_error("scene needs at least one primitive and one medium (air)");
    for (size_t i = 0; i < scene.prims.size(); ++i) {
        const Primitive& P = scene.prims[i];
        if (P.type == PRIM_BOUND) {
            if (P.skip < 0 || i + P.skip >= scene.prims.size())
                throw std::runtime_error("bounding group extends past the last primitive");
        } else if (P.material < 0 || P.material >= (int)scene.materials.size()) {
            throw std::runtime_error("primitive refers to a missing material");
        }
    }
    for (const Material& M : scene.materials)
        if (M.mediumFront < 0 || M.mediumFront >= (int)scene.media.size() || M.mediumBack < 0 ||
            M.mediumBack >= (int)scene.media.size())
            throw std::runtime_error("material refers to a missing medium");

    // Lights: every emissive primitive, chosen with probability proportional to emitted power.
    std::vector<Light> lights;
    double totalPower = 0.0;
    for (size_t i = 0; i < scene.prims.size(); ++i) {
        const Primitive& P = scene.prims[i];
        if (P.type == PRIM_BOUND) continue;
        const Material& M = scene.materials[P.material];
        if (M.type != MAT_EMISSIVE) continue;
        const bool cylinder = P.type == PRIM_QUADRIC && P.a == 0.0f && P.b == 0.0f && P.c > 0.0f;
        if (P.type != PRIM_QUAD && P.type != PRIM_SPHERE && !cylinder)
            throw std::runtime_error("light sources must be quads, spheres or cylinders");
        Light L{};
        L.prim = (int)i;
        L.area = P.area;
        L.Le = M.emission;
        L.cosMax = M.cosMax;
        L.cosInner = M.cosInner;
        L.sin2Max = 1.0f - M.cosMax * M.cosMax;
        L.pmf = luminance(L.Le) * L.area * kPi * L.sin2Max;
        totalPower += L.pmf;
        lights.push_back(L);
    }
    if (lights.empty() || totalPower <= 0.0) throw std::runtime_error("the scene has no lights");
    if (lights.size() > (size_t)kMaxLights) throw std::runtime_error("too many lights");
    float cdf = 0.0f;
    for (Light& L : lights) {
        L.pmf = (float)(L.pmf / totalPower);
        cdf += L.pmf;
        L.cdf = cdf;
    }
    lights.back().cdf = 1.0f;

    GpuScene g;
    Constants& k = g.constants;
    k = Constants{};

    // Scene tables, packed into one buffer of 16-byte words: the kernels copy it into on-chip
    // memory (CUDA shared memory, OpenCL local memory) word by word.
    std::vector<unsigned char>& tables = g.tables;
    auto append = [&](const void* data, size_t bytes) {
        const size_t offset = (tables.size() + 15) & ~size_t(15);
        tables.resize(offset + bytes);
        std::memcpy(tables.data() + offset, data, bytes);
        return (int)offset;
    };
    append(scene.prims.data(), sizeof(Primitive) * scene.prims.size());
    k.matOffset = append(scene.materials.data(), sizeof(Material) * scene.materials.size());
    k.mediaOffset = append(scene.media.data(), sizeof(Medium) * scene.media.size());
    k.lightOffset = append(lights.data(), sizeof(Light) * lights.size());
    tables.resize((tables.size() + 15) & ~size_t(15));
    k.sceneWords = (int)(tables.size() / 16);

    k.numPrims = (int)scene.prims.size();
    k.numLights = (int)lights.size();
    k.width = settings.width;
    k.height = settings.height;
    k.maxCameraDepth = settings.maxCameraDepth;
    k.maxPhotonDepth = settings.maxPhotonDepth;
    k.initialRadiusPx = settings.initialRadiusPx;
    k.seed = settings.seed;

    // Normalise the wavelength -> RGB weights so each channel averages to exactly 1.
    vec3 sum(0.0f);
    const int steps = 3500;
    const float dl = (kLambdaMax - kLambdaMin) / steps;
    for (int i = 0; i < steps; ++i) sum += wavelengthToRGB(kLambdaMin + (i + 0.5f) * dl) * dl;
    const float range = kLambdaMax - kLambdaMin;
    k.spectralNorm = vec3(range / sum.x, range / sum.y, range / sum.z);

    kroneckerGenerators(6, k.alpha);
    return g;
}

void setGpuCamera(Constants& k, const CameraDesc& c, int width, int height) {
    const vec3 fwd = normalize(c.target - c.eye);
    const vec3 right = normalize(cross(fwd, c.up));
    const vec3 up = cross(right, fwd);
    const float th = std::tan(0.5f * c.vfovDeg * kPi / 180.0f);
    const float aspect = (float)width / (float)height;
    GpuCamera& g = k.cam;
    g.pos = c.eye;
    g.forward = fwd;
    g.right = right * (th * aspect);
    g.up = up * th;
    g.rightUnit = right;
    g.upUnit = up;
    g.lensRadius = c.lensRadius;
    g.focusDist = c.focusDist > 0.0f ? c.focusDist : length(c.target - c.eye);
    k.pixelAngle = 2.0f * th / (float)height;
}

}  // namespace sppm
