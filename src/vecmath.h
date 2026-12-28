#pragma once
// Small vector, sampling, random-number and colour utilities shared by host and CUDA device code.
// (The OpenCL kernels in renderer_opencl.cl have their own copies.)

#include <math.h>
#include <stdint.h>

#if defined(__CUDACC__)
#define HD __host__ __device__ __forceinline__
#else  // host-only translation unit; a build without CUDA has no CUDA headers
#define HD inline
#endif

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInvPi = 0.31830988618379067154f;
constexpr float kInf = 1e30f;

// ---------------------------------------------------------------------------------------------
// vec3
// ---------------------------------------------------------------------------------------------
struct vec3 {
    float x, y, z;
    vec3() = default;  // trivial, so vec3 can live in __constant__ memory
    HD explicit vec3(float s) : x(s), y(s), z(s) {}
    HD vec3(float a, float b, float c) : x(a), y(b), z(c) {}
};

HD vec3 operator+(vec3 a, vec3 b) { return vec3(a.x + b.x, a.y + b.y, a.z + b.z); }
HD vec3 operator-(vec3 a, vec3 b) { return vec3(a.x - b.x, a.y - b.y, a.z - b.z); }
HD vec3 operator*(vec3 a, vec3 b) { return vec3(a.x * b.x, a.y * b.y, a.z * b.z); }
HD vec3 operator*(vec3 a, float s) { return vec3(a.x * s, a.y * s, a.z * s); }
HD vec3 operator*(float s, vec3 a) { return vec3(a.x * s, a.y * s, a.z * s); }
HD vec3 operator/(vec3 a, float s) { return a * (1.0f / s); }
HD vec3 operator-(vec3 a) { return vec3(-a.x, -a.y, -a.z); }
HD vec3& operator+=(vec3& a, vec3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
HD vec3& operator*=(vec3& a, vec3 b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; return a; }
HD vec3& operator*=(vec3& a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }

HD float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD vec3 cross(vec3 a, vec3 b) {
    return vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
HD float length(vec3 a) { return sqrtf(dot(a, a)); }
HD vec3 normalize(vec3 a) { return a * (1.0f / sqrtf(dot(a, a))); }
HD float maxComp(vec3 a) { return fmaxf(a.x, fmaxf(a.y, a.z)); }
HD float sumComp(vec3 a) { return a.x + a.y + a.z; }
HD vec3 vmax(vec3 a, vec3 b) { return vec3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
HD vec3 vmin(vec3 a, vec3 b) { return vec3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
HD float luminance(vec3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
HD vec3 expNeg(vec3 a) { return vec3(expf(-a.x), expf(-a.y), expf(-a.z)); }

// ---------------------------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------------------------

// Orthonormal basis around a unit vector (Duff et al. 2017).
HD void makeBasis(vec3 n, vec3& t, vec3& b) {
    float s = copysignf(1.0f, n.z);
    float a = -1.0f / (s + n.z);
    float c = n.x * n.y * a;
    t = vec3(1.0f + s * n.x * n.x * a, s * c, -s * n.x);
    b = vec3(c, s + n.y * n.y * a, -n.y);
}

// Cosine-weighted direction around n, restricted to the cone sin^2(theta) <= sin2Max.
// sin2Max = 1 gives the whole hemisphere. pdf = cos(theta) / (pi * sin2Max).
HD vec3 sampleCosine(vec3 n, float u1, float u2, float sin2Max) {
    float s2 = u1 * sin2Max;
    float r = sqrtf(s2);
    float phi = 2.0f * kPi * u2;
    vec3 t, b;
    makeBasis(n, t, b);
    return t * (r * cosf(phi)) + b * (r * sinf(phi)) + n * sqrtf(fmaxf(0.0f, 1.0f - s2));
}

// Concentric square-to-disk mapping (Shirley & Chiu), unit disk.
HD void sampleDisk(float u1, float u2, float& x, float& y) {
    float a = 2.0f * u1 - 1.0f, b = 2.0f * u2 - 1.0f;
    if (a == 0.0f && b == 0.0f) { x = y = 0.0f; return; }
    float r, phi;
    if (fabsf(a) > fabsf(b)) { r = a; phi = (kPi / 4.0f) * (b / a); }
    else { r = b; phi = (kPi / 2.0f) - (kPi / 4.0f) * (a / b); }
    x = r * cosf(phi);
    y = r * sinf(phi);
}

// ---------------------------------------------------------------------------------------------
// Random numbers
// ---------------------------------------------------------------------------------------------
HD uint32_t pcgHash(uint32_t v) {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// PCG-RXS-M-XS 32-bit generator.
struct Rng {
    uint32_t state;
    HD explicit Rng(uint32_t seed) : state(seed) {}
    HD float next() {
        state = state * 747796405u + 2891336453u;
        uint32_t w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        w = (w >> 22u) ^ w;
        return (float)(w >> 8) * (1.0f / 16777216.0f);
    }
};

// Kronecker (additive recurrence, "R_d") low-discrepancy sequence evaluated in 0.64 fixed point:
// sample n of a dimension is frac(n * alpha + shift). Integer wrap-around does the "frac".
HD float kronecker(unsigned long long n, unsigned long long alpha, unsigned long long shift) {
    return (float)((n * alpha + shift) >> 40) * (1.0f / 16777216.0f);
}

// ---------------------------------------------------------------------------------------------
// Spectral helpers (used for dispersion)
// ---------------------------------------------------------------------------------------------
constexpr float kLambdaMin = 380.0f;  // nm
constexpr float kLambdaMax = 730.0f;  // nm

// Analytic fit of the CIE 1931 colour matching functions (Wyman, Sloan & Shirley, JCGT 2013).
HD vec3 cieXYZ(float w) {
    float t1 = (w - 442.0f) * (w < 442.0f ? 0.0624f : 0.0374f);
    float t2 = (w - 599.8f) * (w < 599.8f ? 0.0264f : 0.0323f);
    float t3 = (w - 501.1f) * (w < 501.1f ? 0.0490f : 0.0382f);
    float x = 0.362f * expf(-0.5f * t1 * t1) + 1.056f * expf(-0.5f * t2 * t2) -
              0.065f * expf(-0.5f * t3 * t3);
    t1 = (w - 568.8f) * (w < 568.8f ? 0.0213f : 0.0247f);
    t2 = (w - 530.9f) * (w < 530.9f ? 0.0613f : 0.0322f);
    float y = 0.821f * expf(-0.5f * t1 * t1) + 0.286f * expf(-0.5f * t2 * t2);
    t1 = (w - 437.0f) * (w < 437.0f ? 0.0845f : 0.0278f);
    t2 = (w - 459.0f) * (w < 459.0f ? 0.0385f : 0.0725f);
    float z = 1.217f * expf(-0.5f * t1 * t1) + 0.681f * expf(-0.5f * t2 * t2);
    return vec3(x, y, z);
}

// Linear sRGB response to a single wavelength, with out-of-gamut negatives clipped.
HD vec3 wavelengthToRGB(float w) {
    vec3 c = cieXYZ(w);
    vec3 rgb(3.2404542f * c.x - 1.5371385f * c.y - 0.4985314f * c.z,
             -0.9692660f * c.x + 1.8760108f * c.y + 0.0415560f * c.z,
             0.0556434f * c.x - 0.2040259f * c.y + 1.0572252f * c.z);
    return vmax(rgb, vec3(0.0f));
}
