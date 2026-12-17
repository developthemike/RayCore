// SPPM renderer: CUDA kernels and the host-side driver.

#include "renderer.h"

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                                       \
    do {                                                                                       \
        cudaError_t err_ = (call);                                                             \
        if (err_ != cudaSuccess)                                                               \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err_) + \
                                     " (" __FILE__ ":" + std::to_string(__LINE__) + ")");      \
    } while (0)

namespace sppm {

constexpr float kRayEps = 2e-4f;  // offset of new ray origins along the surface normal
constexpr float kTMin = 1e-6f;

// ---------------------------------------------------------------------------------------------
// Device-side scene data
// ---------------------------------------------------------------------------------------------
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
};

__constant__ Primitive c_prims[kMaxPrims];
__constant__ Material c_mats[kMaxMaterials];
__constant__ Medium c_media[kMaxMedia];
__constant__ Light c_lights[kMaxLights];
__constant__ Constants c_k;

// One (grid cell, visible point) pair of the photon lookup hash grid.
struct __align__(16) GridEntry {
    float x, y, z, r2;       // visible point position and squared gather radius
    unsigned long long key;  // packed cell coordinates (to reject hash collisions)
    int vp;                  // pixel index
    int pad;
};

struct Buffers {
    float4* ld;           // sum over passes of directly computed radiance (rgb)
    float4* tau;          // SPPM accumulated flux (rgb) and photon count N (w)
    float* radius;        // SPPM per-pixel gather radius
    float4* vpPos;        // this pass's visible point: position, radius^2 (w < 0: none)
    float4* vpNrm;        // visible point normal, on the camera side
    float4* vpW;          // camera path throughput times BRDF
    float4* phi;          // photon flux gathered this pass (rgb) and photon count M (w)
    int* bucketCount;     // hash grid: entries per bucket (hashSize + 1 ints)
    int* bucketStart;     // hash grid: exclusive prefix sum of bucketCount
    GridEntry* entries;   // hash grid entries, grouped by bucket
    float* maxRadius;     // largest gather radius (grid cell size)
    unsigned int hashMask;
};

// ---------------------------------------------------------------------------------------------
// Ray / surface intersection
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float hitSphere(const Primitive& P, vec3 o, vec3 d, float tMax) {
    // Numerically robust form (Haines et al., Ray Tracing Gems, ch. 7). |d| = 1.
    const vec3 f = o - P.p;
    const float b = dot(f, d);
    const vec3 perp = f - d * b;
    const float r2 = P.a * P.a;
    const float disc = r2 - dot(perp, perp);
    if (disc < 0.0f) return kInf;
    const float c = dot(f, f) - r2;
    const float q = -b - copysignf(sqrtf(disc), b);
    float t0 = c / q, t1 = q;
    if (t0 > t1) { const float tmp = t0; t0 = t1; t1 = tmp; }
    if (t0 > kTMin && t0 < tMax) return t0;
    if (t1 > kTMin && t1 < tMax) return t1;
    return kInf;
}

__device__ __forceinline__ float hitQuad(const Primitive& P, vec3 o, vec3 d, float tMax) {
    const float denom = dot(P.n, d);
    if (fabsf(denom) < 1e-12f) return kInf;
    const float t = dot(P.n, P.p - o) / denom;
    if (!(t > kTMin && t < tMax)) return kInf;
    const vec3 h = o + d * t - P.p;
    const float a = dot(P.w, cross(h, P.v));
    if (a < 0.0f || a > 1.0f) return kInf;
    const float b = dot(P.w, cross(P.u, h));
    if (b < 0.0f || b > 1.0f) return kInf;
    return t;
}

__device__ __forceinline__ float hitDisk(const Primitive& P, vec3 o, vec3 d, float tMax) {
    const float denom = dot(P.u, d);
    if (fabsf(denom) < 1e-12f) return kInf;
    const float t = dot(P.u, P.p - o) / denom;
    if (!(t > kTMin && t < tMax)) return kInf;
    const vec3 h = o + d * t - P.p;
    const float r2 = dot(h, h);
    if (r2 < P.a * P.a || r2 > P.b * P.b) return kInf;
    return t;
}

// Surface of revolution x^2 + z^2 = a y^2 + b y + c in the local frame (P.u, P.v, P.w) centred
// at P.p, clipped to y0 <= y <= y1. Covers cylinders, cones, spheroids and hyperboloids.
__device__ __forceinline__ float hitQuadric(const Primitive& P, vec3 o, vec3 d, float tMax) {
    // Solve from the point of the ray nearest the centre: keeps the coefficients small and
    // accurate for distant rays and thin shapes (the filament is 0.009 units thick).
    const float ts = dot(P.p - o, d);
    const vec3 f = o + d * ts - P.p;
    const float ox = dot(f, P.u), oy = dot(f, P.v), oz = dot(f, P.w);
    const float dx = dot(d, P.u), dy = dot(d, P.v), dz = dot(d, P.w);
    // A t^2 + 2 hb t + C = 0
    const float A = dx * dx + dz * dz - P.a * dy * dy;
    const float hb = ox * dx + oz * dz - (P.a * oy + 0.5f * P.b) * dy;
    const float C = ox * ox + oz * oz - ((P.a * oy + P.b) * oy + P.c);
    float t0, t1;
    if (fabsf(A) < 1e-9f) {  // ray parallel to a line on the surface: at most one root
        if (fabsf(hb) < 1e-12f) return kInf;
        t0 = t1 = -0.5f * C / hb;
    } else {
        const float disc = hb * hb - A * C;
        if (disc < 0.0f) return kInf;
        const float q = -(hb + copysignf(sqrtf(disc), hb));
        t0 = q / A;
        t1 = (q != 0.0f) ? C / q : t0;
        if (t0 > t1) { const float tmp = t0; t0 = t1; t1 = tmp; }
    }
    float y = oy + t0 * dy, t = ts + t0;
    if (t > kTMin && t < tMax && y >= P.y0 && y <= P.y1) return t;
    y = oy + t1 * dy;
    t = ts + t1;
    if (t > kTMin && t < tMax && y >= P.y0 && y <= P.y1) return t;
    return kInf;
}

// Does the ray come within tMax of the bounding sphere?
__device__ __forceinline__ bool hitBound(const Primitive& P, vec3 o, vec3 d, float tMax) {
    const vec3 f = o - P.p;
    const float r2 = P.a * P.a;
    const float c = dot(f, f) - r2;
    if (c <= 0.0f) return true;   // starts inside
    const float b = dot(f, d);
    if (b >= 0.0f) return false;  // outside and moving away
    const vec3 perp = f - d * b;
    const float disc = r2 - dot(perp, perp);
    if (disc < 0.0f) return false;
    return c < tMax * (sqrtf(disc) - b);  // entry distance c / (sqrt(disc) - b) < tMax
}

__device__ __forceinline__ float intersectPrim(const Primitive& P, vec3 o, vec3 d, float tMax) {
    switch (P.type) {
        case PRIM_SPHERE: return hitSphere(P, o, d, tMax);
        case PRIM_QUAD: return hitQuad(P, o, d, tMax);
        case PRIM_DISK: return hitDisk(P, o, d, tMax);
        default: return hitQuadric(P, o, d, tMax);
    }
}

__device__ __forceinline__ vec3 surfaceNormal(const Primitive& P, vec3 hp) {
    vec3 n;
    switch (P.type) {
        case PRIM_SPHERE: n = normalize(hp - P.p); break;
        case PRIM_QUAD: n = P.n; break;
        case PRIM_DISK: n = P.u; break;
        default: {  // gradient of x^2 + z^2 - (a y^2 + b y + c)
            const vec3 f = hp - P.p;
            const float y = dot(f, P.v);
            n = normalize(f - P.v * (y + P.a * y + 0.5f * P.b));
        }
    }
    return P.flip ? -n : n;
}

// The scene is a few dozen analytic surfaces, so a flat loop is enough. A bounding sphere
// (PRIM_BOUND) lets a warp skip the group of primitives behind it when no ray of the warp comes
// near it. Skipping only when the whole warp agrees keeps every thread on the same primitive,
// so the constant-memory reads stay broadcasts.
__device__ __forceinline__ bool traceClosest(vec3 o, vec3 d, float& tHit, int& prim) {
    float tBest = kInf;
    int best = -1;
    for (int i = 0; i < c_k.numPrims; ++i) {
        const Primitive& P = c_prims[i];
        if (P.type == PRIM_BOUND) {
            const bool miss = !hitBound(P, o, d, tBest);
            if (__all_sync(__activemask(), miss)) i += P.skip;
            continue;
        }
        const float t = intersectPrim(P, o, d, tBest);
        if (t < tBest) { tBest = t; best = i; }
    }
    tHit = tBest;
    prim = best;
    return best >= 0;
}

__device__ __forceinline__ bool occluded(vec3 o, vec3 d, float tMax) {
    for (int i = 0; i < c_k.numPrims; ++i) {
        const Primitive& P = c_prims[i];
        if (P.type == PRIM_BOUND) {
            const bool miss = !hitBound(P, o, d, tMax);
            if (__all_sync(__activemask(), miss)) i += P.skip;
            continue;
        }
        if (intersectPrim(P, o, d, tMax) < tMax) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------
// Materials and lights
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ vec3 albedoAt(const Material& M, vec3 p) {
    if (M.checker) {
        const int cx = (int)floorf(p.x / M.checkerSize);
        const int cz = (int)floorf(p.z / M.checkerSize);
        if ((cx + cz) & 1) return M.albedo2;
    }
    return M.albedo;
}

// Beer-Lambert absorption along a segment that ended on this surface, travelling through the
// medium on the side it arrived from.
__device__ __forceinline__ void absorb(const Material& M, bool front, float t, vec3& beta) {
    const vec3 s = c_media[front ? M.mediumFront : M.mediumBack].sigmaA;
    if (s.x > 0.0f || s.y > 0.0f || s.z > 0.0f) beta *= expNeg(s * t);
}

__device__ __forceinline__ float iorAt(const Medium& m, float lambda) {
    if (lambda > 0.0f && m.cauchyB > 0.0f) {
        const float l = lambda * 1e-3f;
        return m.cauchyA + m.cauchyB / (l * l);
    }
    return m.ior;
}

// Smooth dielectric interface: Fresnel-weighted choice between reflection and refraction.
// kRadiance = true for camera paths (radiance is scaled by (n_i/n_t)^2 when refracted),
// false for photons (flux is not).
template <bool kRadiance>
__device__ __forceinline__ void scatterDielectric(const Material& M, bool front, vec3 p, vec3 nf,
                                                  vec3& o, vec3& d, vec3& beta, float& lambda,
                                                  Rng& rng) {
    const Medium& mi = c_media[front ? M.mediumFront : M.mediumBack];
    const Medium& mt = c_media[front ? M.mediumBack : M.mediumFront];
    if (lambda == 0.0f && (mi.cauchyB > 0.0f || mt.cauchyB > 0.0f)) {
        // First dispersive interface: commit the path to one wavelength. The RGB weight has an
        // expected value of (1,1,1), so white light stays white on average while the refraction
        // angle now depends on the wavelength -> rainbow fringes on the caustics.
        lambda = kLambdaMin + rng.next() * (kLambdaMax - kLambdaMin);
        beta *= wavelengthToRGB(lambda) * c_k.spectralNorm;
    }
    const float etaI = iorAt(mi, lambda), etaT = iorAt(mt, lambda);
    const float eta = etaI / etaT;
    const float cosI = -dot(d, nf);
    const float sin2T = eta * eta * fmaxf(0.0f, 1.0f - cosI * cosI);
    float F = 1.0f, cosT = 0.0f;  // total internal reflection unless proven otherwise
    if (sin2T < 1.0f) {
        cosT = sqrtf(1.0f - sin2T);
        const float rs = (etaI * cosI - etaT * cosT) / (etaI * cosI + etaT * cosT);
        const float rp = (etaT * cosI - etaI * cosT) / (etaT * cosI + etaI * cosT);
        F = 0.5f * (rs * rs + rp * rp);
    }
    if (rng.next() < F) {
        d = normalize(d + nf * (2.0f * cosI));
        o = p + nf * kRayEps;
    } else {
        d = normalize(d * eta + nf * (eta * cosI - cosT));
        o = p - nf * kRayEps;
        if (kRadiance) beta *= eta * eta;
    }
}

// GGX (Trowbridge-Reitz) microfacet distribution with roughness a, for cos(theta_m) = c, and
// the Smith masking term for a direction with cos(theta) = c.
__device__ __forceinline__ float ggxD(float a, float c) {
    const float a2 = a * a;
    const float k = c * c * (a2 - 1.0f) + 1.0f;
    return a2 / (kPi * k * k);
}
__device__ __forceinline__ float ggxG1(float a, float c) {
    return 2.0f / (1.0f + sqrtf(1.0f + a * a * (1.0f - c * c) / (c * c)));
}

// Metal: reflection about a microfacet normal drawn from the GGX distribution (the surface
// normal itself for a perfect mirror). Returns false if the path ends (reflected under the
// surface). The weight f cos / pdf = tint G1(i) G1(o) (i.m) / ((i.n)(m.n)) is the same for camera
// paths and photons, since the BRDF is symmetric. 'pdf' receives the solid-angle density of
// the new direction (0 for a perfect mirror).
__device__ __forceinline__ bool reflectMetal(const Material& M, vec3 p, vec3 nf, vec3& o, vec3& d,
                                             vec3& beta, float& pdf, Rng& rng) {
    const vec3 wi = -d;
    vec3 m = nf;
    const float a = M.roughness;
    if (a > 0.0f) {
        const float u1 = rng.next(), u2 = rng.next();
        const float tan2 = a * a * u1 / fmaxf(1.0f - u1, 1e-7f);
        const float cosT = rsqrtf(1.0f + tan2);
        const float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
        const float phi = 2.0f * kPi * u2;
        vec3 t, b;
        makeBasis(nf, t, b);
        m = t * (sinT * cosf(phi)) + b * (sinT * sinf(phi)) + nf * cosT;
    }
    const float im = dot(wi, m);
    const vec3 wo = m * (2.0f * im) - wi;
    const float in = dot(wi, nf), on = dot(wo, nf);
    if (im <= 0.0f || in <= 0.0f || on <= 0.0f) return false;
    float w = 1.0f;
    pdf = 0.0f;
    if (a > 0.0f) {
        const float mn = dot(m, nf);
        w = ggxG1(a, in) * ggxG1(a, on) * im / (in * mn);
        pdf = ggxD(a, mn) * mn / (4.0f * im);
    }
    d = normalize(wo);
    o = p + nf * kRayEps;
    beta *= M.albedo * w;
    return true;
}

// Spotlight intensity profile: 1 inside the inner cone, smoothstep down to 0 at the cone edge.
__device__ __forceinline__ float spotFalloff(float cosTheta, float cosMax, float cosInner) {
    if (cosTheta <= cosMax) return 0.0f;
    if (cosTheta >= cosInner) return 1.0f;
    const float t = (cosTheta - cosMax) / (cosInner - cosMax);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ int selectLight(float u) {
    int i = 0;
    while (i < c_k.numLights - 1 && u >= c_lights[i].cdf) ++i;
    return i;
}

// Uniformly distributed point (pdf 1/area) and its emitting normal on a light's surface: a
// quad, a sphere or a cylinder (quadric with a = b = 0).
__device__ __forceinline__ void sampleLightSurface(const Primitive& Q, float u1, float u2, vec3& pos,
                                                   vec3& n) {
    if (Q.type == PRIM_QUAD) {
        pos = Q.p + Q.u * u1 + Q.v * u2;
        n = Q.n;
        return;
    }
    const float phi = 2.0f * kPi * u2;
    const float c = cosf(phi), s = sinf(phi);
    if (Q.type == PRIM_SPHERE) {
        const float z = 1.0f - 2.0f * u1;
        const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
        n = vec3(r * c, r * s, z);
        pos = Q.p + n * Q.a;
    } else {
        n = Q.u * c + Q.w * s;
        pos = Q.p + n * sqrtf(Q.c) + Q.v * (Q.y0 + u1 * (Q.y1 - Q.y0));
    }
    if (Q.flip) n = -n;
}

// Is the segment between surface point p (normal nf, facing the light) and light point lp
// (normal ln, facing p) blocked? Both ends are moved off their surfaces along their normals.
// (Shortening a ray that starts off the surface is not enough: at grazing angles such a ray
// reaches the light's own surface early and the light shadows itself.)
__device__ __forceinline__ bool shadowed(vec3 p, vec3 nf, vec3 lp, vec3 ln) {
    const vec3 o = p + nf * kRayEps;
    const vec3 s = lp + ln * kRayEps - o;
    const float len = length(s);
    return occluded(o, s * (1.0f / len), len);
}

// Next-event estimation: one shadow ray to a point on a light. Light that reaches p only
// through glass is blocked here; it arrives via photons instead (that is the caustic).
__device__ vec3 directLight(vec3 p, vec3 nf, float uSel, float u1, float u2) {
    const Light& L = c_lights[selectLight(uSel)];
    vec3 lp, ln;
    sampleLightSurface(c_prims[L.prim], u1, u2, lp, ln);
    vec3 wi = lp - p;
    const float dist2 = dot(wi, wi);
    if (dist2 < 1e-10f) return vec3(0.0f);
    const float dist = sqrtf(dist2);
    wi = wi * (1.0f / dist);
    const float cosS = dot(wi, nf);
    const float cosL = -dot(wi, ln);
    if (cosS <= 0.0f || cosL <= L.cosMax) return vec3(0.0f);
    if (shadowed(p, nf, lp, ln)) return vec3(0.0f);
    const float falloff = spotFalloff(cosL, L.cosMax, L.cosInner);
    return L.Le * (falloff * cosS * cosL * L.area / (dist2 * L.pmf));
}

// Solid-angle density with which light sampling picks a point on emitter 'prim' seen at
// distance 'dist' under cosine 'cosL' (for multiple importance sampling).
__device__ __forceinline__ float lightPdf(int prim, float dist, float cosL) {
    for (int i = 0; i < c_k.numLights; ++i)
        if (c_lights[i].prim == prim) return c_lights[i].pmf * dist * dist / (c_lights[i].area * cosL);
    return 0.0f;
}

// Next-event estimation on rough metal, combined with the BRDF-sampled bounce by the power
// heuristic. Without it small bright lights would show up in glossy reflections only when a
// randomly reflected ray happens to hit them, i.e. as fireflies.
__device__ vec3 glossyDirect(const Material& M, vec3 p, vec3 nf, vec3 wo, Rng& rng) {
    const Light& L = c_lights[selectLight(rng.next())];
    vec3 lp, ln;
    sampleLightSurface(c_prims[L.prim], rng.next(), rng.next(), lp, ln);
    vec3 wi = lp - p;
    const float dist2 = dot(wi, wi);
    if (dist2 < 1e-10f) return vec3(0.0f);
    const float dist = sqrtf(dist2);
    wi = wi * (1.0f / dist);
    const float cosI = dot(wi, nf), cosO = dot(wo, nf), cosL = -dot(wi, ln);
    if (cosI <= 0.0f || cosO <= 0.0f || cosL <= L.cosMax) return vec3(0.0f);
    const vec3 h = normalize(wi + wo);
    const float hn = dot(h, nf);
    if (hn <= 0.0f) return vec3(0.0f);
    const float a = M.roughness;
    const float D = ggxD(a, hn);
    const float f = D * ggxG1(a, cosI) * ggxG1(a, cosO) / (4.0f * cosI * cosO);
    if (!(f > 0.0f)) return vec3(0.0f);
    if (shadowed(p, nf, lp, ln)) return vec3(0.0f);
    const float pdfLight = L.pmf * dist2 / (L.area * cosL);
    const float pdfBrdf = D * hn / (4.0f * dot(wi, h));
    const float mis = pdfLight * pdfLight / (pdfLight * pdfLight + pdfBrdf * pdfBrdf);
    const float falloff = spotFalloff(cosL, L.cosMax, L.cosInner);
    return M.albedo * L.Le * (falloff * f * cosI * mis / pdfLight);
}

// ---------------------------------------------------------------------------------------------
// Hash grid
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long cellKey(int x, int y, int z) {
    const unsigned long long m = (1ull << 21) - 1ull;
    return ((unsigned long long)(unsigned)(x + (1 << 20)) & m) |
           (((unsigned long long)(unsigned)(y + (1 << 20)) & m) << 21) |
           (((unsigned long long)(unsigned)(z + (1 << 20)) & m) << 42);
}

__device__ __forceinline__ uint32_t cellHash(unsigned long long k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ull;
    k ^= k >> 33;
    return (uint32_t)k;
}

__device__ __forceinline__ void atomicAddFloat4(float4* a, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    atomicAdd(a, v);  // native 128-bit vector atomic on Hopper / Blackwell
#else
    atomicAdd(&a->x, v.x);
    atomicAdd(&a->y, v.y);
    atomicAdd(&a->z, v.z);
    atomicAdd(&a->w, v.w);
#endif
}

// Add a photon's flux to every visible point whose gather sphere contains it.
__device__ void depositPhoton(const Buffers& B, vec3 p, vec3 wi, vec3 power, float invCell) {
    const int cx = (int)floorf(p.x * invCell);
    const int cy = (int)floorf(p.y * invCell);
    const int cz = (int)floorf(p.z * invCell);
    const unsigned long long key = cellKey(cx, cy, cz);
    const uint32_t h = cellHash(key) & B.hashMask;
    const int begin = B.bucketStart[h], end = B.bucketStart[h + 1];
    for (int j = begin; j < end; ++j) {
        const GridEntry e = B.entries[j];
        if (e.key != key) continue;
        const float dx = e.x - p.x, dy = e.y - p.y, dz = e.z - p.z;
        if (dx * dx + dy * dy + dz * dz > e.r2) continue;
        const float4 n = B.vpNrm[e.vp];
        if (n.x * wi.x + n.y * wi.y + n.z * wi.z <= 0.0f) continue;  // arrived from behind
        atomicAddFloat4(&B.phi[e.vp], make_float4(power.x, power.y, power.z, 1.0f));
    }
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void cameraRay(float px, float py, float lu, float lv, vec3& o, vec3& d) {
    const GpuCamera& C = c_k.cam;
    const float sx = 2.0f * px / (float)c_k.width - 1.0f;
    const float sy = 1.0f - 2.0f * py / (float)c_k.height;
    d = normalize(C.forward + C.right * sx + C.up * sy);
    o = C.pos;
    if (C.lensRadius > 0.0f) {  // thin lens depth of field
        float dx, dy;
        sampleDisk(lu, lv, dx, dy);
        const vec3 focus = C.pos + d * (C.focusDist / dot(d, C.forward));
        o = C.pos + (C.rightUnit * dx + C.upUnit * dy) * C.lensRadius;
        d = normalize(focus - o);
    }
}

// 1) Camera pass: follow specular bounces to the first diffuse surface, add direct light there
//    and store the visible point that photons will be gathered at.
__global__ void kCamera(Buffers B, int pass) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= c_k.width || y >= c_k.height) return;
    const int pix = y * c_k.width + x;

    // Per-pixel randomly shifted low-discrepancy sequence over passes (anti-aliasing, lens and
    // light sampling become well stratified as passes accumulate).
    const uint32_t pixSeed = pcgHash((uint32_t)pix * 0x9E3779B9u ^ c_k.seed);
    auto ld = [&](int dim) {
        const unsigned long long shift =
            (unsigned long long)pcgHash(pixSeed + 0x68E31DA4u * (uint32_t)(dim + 1)) << 32;
        return kronecker((unsigned long long)pass, c_k.alpha[dim], shift);
    };
    Rng rng(pcgHash(pixSeed ^ pcgHash((uint32_t)pass * 0x85EBCA6Bu + 0x2545F491u)));

    vec3 o, d;
    cameraRay((float)x + ld(0), (float)y + ld(1), ld(2), ld(3), o, d);

    vec3 beta(1.0f), L(0.0f);
    float lambda = 0.0f, pathLen = 0.0f;
    float misPdf = 0.0f;  // direction pdf of the last bounce if it was off rough metal, else 0
    float4 vp = make_float4(0.0f, 0.0f, 0.0f, -1.0f);

    for (int depth = 0; depth < c_k.maxCameraDepth; ++depth) {
        float t;
        int prim;
        if (!traceClosest(o, d, t, prim)) break;
        const Primitive& P = c_prims[prim];
        const Material& M = c_mats[P.material];
        const vec3 p = o + d * t;
        const vec3 n = surfaceNormal(P, p);
        const bool front = dot(d, n) < 0.0f;
        const vec3 nf = front ? n : -n;
        pathLen += t;
        absorb(M, front, t, beta);

        if (M.type == MAT_EMISSIVE) {
            if (front) {
                const float cosL = -dot(d, n);
                float w = 1.0f;
                if (misPdf > 0.0f) {  // also reachable by glossyDirect at the previous vertex
                    const float pl = lightPdf(prim, t, cosL);
                    w = misPdf * misPdf / (misPdf * misPdf + pl * pl);
                }
                L += beta * M.emission * (spotFalloff(cosL, M.cosMax, M.cosInner) * w);
            }
            break;
        }
        if (M.type == MAT_DIFFUSE) {
            const vec3 f = albedoAt(M, p) * kInvPi;
            L += beta * f * directLight(p, nf, rng.next(), ld(4), ld(5));
            float r = B.radius[pix];
            if (r <= 0.0f) {  // first visible point of this pixel: radius ~ pixel footprint
                r = fmaxf(c_k.initialRadiusPx * c_k.pixelAngle * pathLen, 1e-5f);
                B.radius[pix] = r;
            }
            vp = make_float4(p.x, p.y, p.z, r * r);
            B.vpNrm[pix] = make_float4(nf.x, nf.y, nf.z, 0.0f);
            const vec3 w = beta * f;
            B.vpW[pix] = make_float4(w.x, w.y, w.z, 0.0f);
            break;
        }
        if (M.type == MAT_MIRROR) {
            if (M.roughness > 0.0f) L += beta * glossyDirect(M, p, nf, -d, rng);
            if (!reflectMetal(M, p, nf, o, d, beta, misPdf, rng)) break;
        } else {
            misPdf = 0.0f;
            scatterDielectric<true>(M, front, p, nf, o, d, beta, lambda, rng);
        }
    }

    B.vpPos[pix] = vp;
    const float4 acc = B.ld[pix];
    B.ld[pix] = make_float4(acc.x + L.x, acc.y + L.y, acc.z + L.z, 0.0f);
}

__device__ __forceinline__ void cellRange(float4 vp, float inv, int lo[3], int hi[3]) {
    const float r = sqrtf(vp.w);
    lo[0] = (int)floorf((vp.x - r) * inv); hi[0] = (int)floorf((vp.x + r) * inv);
    lo[1] = (int)floorf((vp.y - r) * inv); hi[1] = (int)floorf((vp.y + r) * inv);
    lo[2] = (int)floorf((vp.z - r) * inv); hi[2] = (int)floorf((vp.z + r) * inv);
}

// 2a) Count grid entries per hash bucket. Cell size = max radius, so each visible point
//     overlaps at most 3x3x3 cells.
__global__ void kGridCount(Buffers B, int numPixels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numPixels) return;
    const float4 vp = B.vpPos[i];
    if (vp.w < 0.0f) return;
    int lo[3], hi[3];
    cellRange(vp, 1.0f / *B.maxRadius, lo, hi);
    for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
            for (int x = lo[0]; x <= hi[0]; ++x)
                atomicAdd(&B.bucketCount[cellHash(cellKey(x, y, z)) & B.hashMask], 1);
}

// 2b) Scatter entries into their bucket ranges (after an exclusive scan of the counts).
__global__ void kGridFill(Buffers B, int numPixels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numPixels) return;
    const float4 vp = B.vpPos[i];
    if (vp.w < 0.0f) return;
    int lo[3], hi[3];
    cellRange(vp, 1.0f / *B.maxRadius, lo, hi);
    for (int z = lo[2]; z <= hi[2]; ++z)
        for (int y = lo[1]; y <= hi[1]; ++y)
            for (int x = lo[0]; x <= hi[0]; ++x) {
                const unsigned long long key = cellKey(x, y, z);
                const uint32_t h = cellHash(key) & B.hashMask;
                const int slot = B.bucketStart[h] + atomicSub(&B.bucketCount[h], 1) - 1;
                GridEntry e;
                e.x = vp.x; e.y = vp.y; e.z = vp.z; e.r2 = vp.w;
                e.key = key;
                e.vp = i;
                e.pad = 0;
                B.entries[slot] = e;
            }
}

// 3) Photon pass: emit photons from the lights and splat them at every diffuse bounce after the
//    first. Photons that went through glass before landing are what form the caustics.
__global__ void kPhotons(Buffers B, int pass, int numPhotons) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numPhotons) return;
    const float maxR = *B.maxRadius;
    if (!(maxR > 0.0f)) return;
    const float invCell = 1.0f / maxR;

    Rng rng(pcgHash((uint32_t)tid * 0x9E3779B9u ^ pcgHash((uint32_t)pass + c_k.seed * 0x85EBCA6Bu)));

    // Emission (light choice, position, direction) uses randomised quasi-Monte Carlo: this
    // pass's photons form a Kronecker lattice with a fresh random shift every pass. That
    // stratifies emission (smoother caustics than plain random numbers) without the striped
    // aliasing one global sequence produces inside strongly magnifying caustics.
    float u[5];
    const uint32_t passHash = pcgHash((uint32_t)pass * 0x9E3779B9u + c_k.seed);
    for (int k = 0; k < 5; ++k) {
        const unsigned long long shift =
            (unsigned long long)pcgHash(passHash + 0x632BE5ABu * (uint32_t)(k + 1)) << 32;
        u[k] = kronecker((unsigned long long)tid, c_k.alpha[k], shift);
    }

    const Light& L = c_lights[selectLight(u[4])];
    vec3 lp, ln;
    sampleLightSurface(c_prims[L.prim], u[0], u[1], lp, ln);
    vec3 o = lp + ln * kRayEps;
    vec3 d = sampleCosine(ln, u[2], u[3], L.sin2Max);
    vec3 beta = L.Le * (spotFalloff(dot(d, ln), L.cosMax, L.cosInner) * L.area * kPi * L.sin2Max / L.pmf);
    float lambda = 0.0f;

    for (int depth = 0; depth < c_k.maxPhotonDepth; ++depth) {
        float t;
        int prim;
        if (!traceClosest(o, d, t, prim)) break;
        const Primitive& P = c_prims[prim];
        const Material& M = c_mats[P.material];
        const vec3 p = o + d * t;
        const vec3 n = surfaceNormal(P, p);
        const bool front = dot(d, n) < 0.0f;
        const vec3 nf = front ? n : -n;
        absorb(M, front, t, beta);

        if (M.type == MAT_EMISSIVE) break;
        if (M.type == MAT_DIFFUSE) {
            // Direct light (depth 0) is already handled by next-event estimation.
            if (depth > 0) depositPhoton(B, p, -d, beta, invCell);
            // Russian roulette keeps photon power roughly constant.
            const vec3 bNew = beta * albedoAt(M, p);
            const float lOld = luminance(beta);
            const float q = lOld > 0.0f ? fmaxf(0.0f, 1.0f - luminance(bNew) / lOld) : 1.0f;
            if (rng.next() < q) break;
            beta = bNew * (1.0f / (1.0f - q));
            d = sampleCosine(nf, rng.next(), rng.next(), 1.0f);
            o = p + nf * kRayEps;
        } else if (M.type == MAT_MIRROR) {
            float pdf;
            if (!reflectMetal(M, p, nf, o, d, beta, pdf, rng)) break;
        } else {
            scatterDielectric<false>(M, front, p, nf, o, d, beta, lambda, rng);
        }
    }
}

// 4) Progressive radius reduction and flux accumulation (Hachisuka & Jensen 2009).
__global__ void kUpdate(Buffers B, int numPixels, float alpha) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numPixels) return;
    const float4 ph = B.phi[i];
    if (ph.w <= 0.0f) return;
    float4 tau = B.tau[i];
    const float r = B.radius[i];
    const float N = tau.w, M = ph.w;
    const float nNew = N + alpha * M;
    const float rNew = r * sqrtf(nNew / (N + M));
    const float s = (rNew * rNew) / (r * r);
    const float4 w = B.vpW[i];
    tau.x = (tau.x + w.x * ph.x) * s;
    tau.y = (tau.y + w.y * ph.y) * s;
    tau.z = (tau.z + w.z * ph.z) * s;
    tau.w = nNew;
    B.tau[i] = tau;
    B.radius[i] = rNew;
    B.phi[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// ACES filmic curve (Narkowicz fit) followed by the sRGB transfer function.
__device__ __forceinline__ float toDisplay(float x) {
    x = fmaxf(x, 0.0f);
    float y = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
    y = fminf(y, 1.0f);
    return y <= 0.0031308f ? 12.92f * y : 1.055f * powf(y, 1.0f / 2.4f) - 0.055f;
}

__global__ void kResolve(Buffers B, int numPixels, float invPasses, float invPhotons,
                         float exposure, int bgra, uchar4* out, float* hdr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numPixels) return;
    const float4 ld = B.ld[i];
    const float4 tau = B.tau[i];
    const float r = B.radius[i];
    vec3 L = vec3(ld.x, ld.y, ld.z) * invPasses;
    if (r > 0.0f) L += vec3(tau.x, tau.y, tau.z) * (invPhotons / (kPi * r * r));
    if (hdr) {
        hdr[3 * i + 0] = L.x;
        hdr[3 * i + 1] = L.y;
        hdr[3 * i + 2] = L.z;
    }
    if (out) {
        const unsigned char cr = (unsigned char)(255.0f * toDisplay(L.x * exposure) + 0.5f);
        const unsigned char cg = (unsigned char)(255.0f * toDisplay(L.y * exposure) + 0.5f);
        const unsigned char cb = (unsigned char)(255.0f * toDisplay(L.z * exposure) + 0.5f);
        out[i] = bgra ? make_uchar4(cb, cg, cr, 255) : make_uchar4(cr, cg, cb, 255);
    }
}

// ---------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------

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

template <typename T>
void deviceAlloc(T*& ptr, size_t count) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), sizeof(T) * std::max<size_t>(count, 1)));
}

}  // namespace sppm

using namespace sppm;

// ---------------------------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------------------------
struct Renderer::Impl {
    RenderSettings rs;
    int W = 0, H = 0, numPixels = 0;
    unsigned hashSize = 0;
    Buffers B{};
    size_t entryCapacity = 0;
    void* temp = nullptr;
    size_t tempBytes = 0;
    uchar4* image = nullptr;
    float* hdr = nullptr;
    int pass = 0;
    Constants k{};
};

Renderer::Renderer(const Scene& scene, const RenderSettings& settings) : m_(new Impl) {
    Impl& I = *m_;
    I.rs = settings;
    I.W = settings.width;
    I.H = settings.height;
    I.numPixels = I.W * I.H;
    if (I.W <= 0 || I.H <= 0) throw std::runtime_error("invalid image size");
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

    CUDA_CHECK(cudaMemcpyToSymbol(c_prims, scene.prims.data(), sizeof(Primitive) * scene.prims.size()));
    CUDA_CHECK(cudaMemcpyToSymbol(c_mats, scene.materials.data(), sizeof(Material) * scene.materials.size()));
    CUDA_CHECK(cudaMemcpyToSymbol(c_media, scene.media.data(), sizeof(Medium) * scene.media.size()));
    CUDA_CHECK(cudaMemcpyToSymbol(c_lights, lights.data(), sizeof(Light) * lights.size()));

    Constants& k = I.k;
    k.numPrims = (int)scene.prims.size();
    k.numLights = (int)lights.size();
    k.width = I.W;
    k.height = I.H;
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

    // Buffers.
    const size_t np = (size_t)I.numPixels;
    deviceAlloc(I.B.ld, np);
    deviceAlloc(I.B.tau, np);
    deviceAlloc(I.B.radius, np);
    deviceAlloc(I.B.vpPos, np);
    deviceAlloc(I.B.vpNrm, np);
    deviceAlloc(I.B.vpW, np);
    deviceAlloc(I.B.phi, np);
    deviceAlloc(I.B.maxRadius, 1);
    I.hashSize = 1;
    while (I.hashSize < (unsigned)I.numPixels) I.hashSize <<= 1;
    I.B.hashMask = I.hashSize - 1;
    deviceAlloc(I.B.bucketCount, I.hashSize + 1);
    deviceAlloc(I.B.bucketStart, I.hashSize + 1);
    I.entryCapacity = np * 8;
    deviceAlloc(I.B.entries, I.entryCapacity);
    deviceAlloc(I.image, np);

    size_t scanBytes = 0, reduceBytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, I.B.bucketCount, I.B.bucketStart,
                                             (int)I.hashSize + 1));
    CUDA_CHECK(cub::DeviceReduce::Max(nullptr, reduceBytes, I.B.radius, I.B.maxRadius, I.numPixels));
    I.tempBytes = std::max(scanBytes, reduceBytes);
    CUDA_CHECK(cudaMalloc(&I.temp, I.tempBytes));

    setCamera(scene.camera);  // uploads the constants and resets the accumulation
}

Renderer::~Renderer() {
    Impl& I = *m_;
    cudaFree(I.B.ld);
    cudaFree(I.B.tau);
    cudaFree(I.B.radius);
    cudaFree(I.B.vpPos);
    cudaFree(I.B.vpNrm);
    cudaFree(I.B.vpW);
    cudaFree(I.B.phi);
    cudaFree(I.B.maxRadius);
    cudaFree(I.B.bucketCount);
    cudaFree(I.B.bucketStart);
    cudaFree(I.B.entries);
    cudaFree(I.image);
    cudaFree(I.hdr);
    cudaFree(I.temp);
    delete m_;
}

void Renderer::setCamera(const CameraDesc& c) {
    Impl& I = *m_;
    const vec3 fwd = normalize(c.target - c.eye);
    const vec3 right = normalize(cross(fwd, c.up));
    const vec3 up = cross(right, fwd);
    const float th = std::tan(0.5f * c.vfovDeg * kPi / 180.0f);
    const float aspect = (float)I.W / (float)I.H;
    GpuCamera& g = I.k.cam;
    g.pos = c.eye;
    g.forward = fwd;
    g.right = right * (th * aspect);
    g.up = up * th;
    g.rightUnit = right;
    g.upUnit = up;
    g.lensRadius = c.lensRadius;
    g.focusDist = c.focusDist > 0.0f ? c.focusDist : length(c.target - c.eye);
    I.k.pixelAngle = 2.0f * th / (float)I.H;
    CUDA_CHECK(cudaMemcpyToSymbol(c_k, &I.k, sizeof(Constants)));
    reset();
}

void Renderer::reset() {
    Impl& I = *m_;
    const size_t np = (size_t)I.numPixels;
    CUDA_CHECK(cudaMemset(I.B.ld, 0, sizeof(float4) * np));
    CUDA_CHECK(cudaMemset(I.B.tau, 0, sizeof(float4) * np));
    CUDA_CHECK(cudaMemset(I.B.radius, 0, sizeof(float) * np));
    CUDA_CHECK(cudaMemset(I.B.phi, 0, sizeof(float4) * np));
    I.pass = 0;
}

void Renderer::renderPass() {
    Impl& I = *m_;
    const int P = I.rs.photonsPerPass;
    const dim3 tile(16, 8);
    const dim3 tiles((I.W + tile.x - 1) / tile.x, (I.H + tile.y - 1) / tile.y);
    const int pixBlocks = (I.numPixels + 255) / 256;

    kCamera<<<tiles, tile>>>(I.B, I.pass);

    // Grid cell size = largest per-pixel radius.
    size_t bytes = I.tempBytes;
    CUDA_CHECK(cub::DeviceReduce::Max(I.temp, bytes, I.B.radius, I.B.maxRadius, I.numPixels));
    CUDA_CHECK(cudaMemsetAsync(I.B.bucketCount, 0, sizeof(int) * (I.hashSize + 1)));
    kGridCount<<<pixBlocks, 256>>>(I.B, I.numPixels);
    bytes = I.tempBytes;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(I.temp, bytes, I.B.bucketCount, I.B.bucketStart,
                                             (int)I.hashSize + 1));
    int total = 0;
    CUDA_CHECK(cudaMemcpy(&total, I.B.bucketStart + I.hashSize, sizeof(int), cudaMemcpyDeviceToHost));
    if ((size_t)total > I.entryCapacity) {
        CUDA_CHECK(cudaFree(I.B.entries));
        I.entryCapacity = (size_t)total + (size_t)total / 4 + 1024;
        deviceAlloc(I.B.entries, I.entryCapacity);
    }
    kGridFill<<<pixBlocks, 256>>>(I.B, I.numPixels);

    kPhotons<<<(P + 127) / 128, 128>>>(I.B, I.pass, P);
    kUpdate<<<pixBlocks, 256>>>(I.B, I.numPixels, I.rs.alpha);
    CUDA_CHECK(cudaGetLastError());
    ++I.pass;
}

int Renderer::passes() const { return m_->pass; }
double Renderer::photonsTraced() const { return (double)m_->pass * (double)m_->rs.photonsPerPass; }
int Renderer::width() const { return m_->W; }
int Renderer::height() const { return m_->H; }

void Renderer::readImage(std::vector<uint8_t>& pixels, float exposure, bool bgra) {
    Impl& I = *m_;
    const float invPasses = I.pass > 0 ? 1.0f / (float)I.pass : 0.0f;
    const double photons = photonsTraced();
    const float invPhotons = photons > 0.0 ? (float)(1.0 / photons) : 0.0f;
    kResolve<<<(I.numPixels + 255) / 256, 256>>>(I.B, I.numPixels, invPasses, invPhotons, exposure,
                                                   bgra ? 1 : 0, I.image, nullptr);
    CUDA_CHECK(cudaGetLastError());
    pixels.resize((size_t)I.numPixels * 4);
    CUDA_CHECK(cudaMemcpy(pixels.data(), I.image, pixels.size(), cudaMemcpyDeviceToHost));
}

void Renderer::readRadiance(std::vector<float>& rgb) {
    Impl& I = *m_;
    if (!I.hdr) deviceAlloc(I.hdr, (size_t)I.numPixels * 3);
    const float invPasses = I.pass > 0 ? 1.0f / (float)I.pass : 0.0f;
    const double photons = photonsTraced();
    const float invPhotons = photons > 0.0 ? (float)(1.0 / photons) : 0.0f;
    kResolve<<<(I.numPixels + 255) / 256, 256>>>(I.B, I.numPixels, invPasses, invPhotons, 1.0f, 0,
                                                   nullptr, I.hdr);
    CUDA_CHECK(cudaGetLastError());
    rgb.resize((size_t)I.numPixels * 3);
    CUDA_CHECK(cudaMemcpy(rgb.data(), I.hdr, sizeof(float) * rgb.size(), cudaMemcpyDeviceToHost));
}
