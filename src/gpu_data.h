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
    int numTris, numBvhNodes;  // triangle meshes (0 = none)
    int maxWalkSteps;
};

// Triangle meshes live in global GPU memory (they are too large for on-chip memory): a bounding
// volume hierarchy and the triangles in the order its leaves list them. Each struct is a whole
// number of 16-byte words, which the kernels load as float4s.
constexpr int kBvhMaxDepth = 60;  // the kernels' traversal stacks hold 64 entries

struct GpuBvhNode {
    vec3 lo;
    int first;  // leaf: first triangle; interior: first child (the second follows it)
    vec3 hi;
    int count;  // leaf: number of triangles; interior: 0
};

struct GpuTriangle {  // the corners as v0 + e1 * u + e2 * v, for the intersection test
    vec3 v0;
    int material;
    vec3 e1;
    float pad1;
    vec3 e2;
    float pad2;
};

struct GpuTriNormals {  // unit vertex normals, interpolated for shading
    vec3 n0;
    float pad0;
    vec3 n1;
    float pad1;
    vec3 n2;
    float pad2;
};

static_assert(sizeof(GpuBvhNode) == 32 && sizeof(GpuTriangle) == 48 && sizeof(GpuTriNormals) == 48,
              "the kernels read the mesh structs as 16-byte words");

// A scene checked and packed for the GPU: the constants (all but the camera), the scene tables
// (primitives, materials, media and lights, each 16-byte aligned) in one buffer, and the meshes.
struct GpuScene {
    Constants constants;
    bool translucent = false;  // has scattering media or thin sheets, which the kernels need extra code for
    std::vector<unsigned char> tables;
    std::vector<GpuBvhNode> bvh;
    std::vector<GpuTriangle> triangles;
    std::vector<GpuTriNormals> normals;
};

// Throws std::runtime_error if the scene does not fit the GPU tables or refers to missing entries.
GpuScene prepareGpuScene(const Scene& scene, const RenderSettings& settings);

// Just the scene tables (the part prepareGpuScene does first), and their sizes and offsets in
// k. For moving lights: a scene that differs only in where its lights are packs to tables of
// the same size and layout.
std::vector<unsigned char> packSceneTables(const Scene& scene, Constants& k);

// Sets the camera, and the pixel footprint, for an image of width x height pixels.
void setGpuCamera(Constants& k, const CameraDesc& camera, int width, int height);

}  // namespace sppm
