// SPPM renderer: CUDA kernels and the host-side driver (the CUDA backend). The OpenCL backend's
// kernels (renderer_opencl.cl) follow these step for step: a change here belongs there too.

#include "backends.h"
#include "gpu_data.h"

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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
// Device-side scene data (Constants and the scene tables are built in gpu_data.cpp)
// ---------------------------------------------------------------------------------------------
__constant__ Constants c_k;

// The scene tables (primitives, materials, media, lights) live in global memory, and every
// block that traces rays copies them into shared memory first (loadScene). While testing
// intersections all threads of a warp read the same primitive, and after a hit each reads its
// own primitive, material and media: shared memory serves both patterns at full speed, while
// constant memory serialises the second (one address at a time).
extern __shared__ float4 s_scene[];

__device__ __forceinline__ const Primitive& primAt(int i) {
    return reinterpret_cast<const Primitive*>(s_scene)[i];
}
__device__ __forceinline__ const Material& matAt(int i) {
    return reinterpret_cast<const Material*>(reinterpret_cast<const char*>(s_scene) + c_k.matOffset)[i];
}
__device__ __forceinline__ const Medium& mediumAt(int i) {
    return reinterpret_cast<const Medium*>(reinterpret_cast<const char*>(s_scene) + c_k.mediaOffset)[i];
}
__device__ __forceinline__ const Light& lightAt(int i) {
    return reinterpret_cast<const Light*>(reinterpret_cast<const char*>(s_scene) + c_k.lightOffset)[i];
}

// Called by every thread of the block before it touches the scene.
__device__ __forceinline__ void loadScene(const float4* scene) {
    const int tid = threadIdx.x + blockDim.x * threadIdx.y;
    for (int i = tid; i < c_k.sceneWords; i += blockDim.x * blockDim.y) s_scene[i] = scene[i];
    __syncthreads();
}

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
    // Hash grid entries, grouped by bucket (at most 8 per pixel). An entry is one (cell, visible
    // point) pair: the point's position and squared radius, and its pixel index times 8 plus the
    // cell's place in the point's 2x2x2 block of cells.
    float4* entryPos;
    int* entryVp;
    float* maxRadius;     // largest gather radius (half the grid cell size)
    int* photonNext;      // next photon to trace in this pass
    const float4* scene;  // scene tables, copied to shared memory by loadScene
    unsigned int hashMask;
};

// Triangle meshes (gpu_data.h): the hierarchy's nodes (2 words each), the triangles (3 words
// each) and their vertex normals (3 words each), in global memory.
struct MeshData {
    const float4* nodes;
    const float4* tris;
    const float4* normals;
};
__constant__ MeshData c_mesh;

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

// Distance at which the ray enters box [lo, hi] (0 if it starts inside), or kInf if it misses the
// box or enters it beyond tMax. inv = 1 / d, kept finite.
__device__ __forceinline__ float boxEntry(float4 lo, float4 hi, vec3 o, vec3 inv, float tMax) {
    const float x0 = (lo.x - o.x) * inv.x, x1 = (hi.x - o.x) * inv.x;
    const float y0 = (lo.y - o.y) * inv.y, y1 = (hi.y - o.y) * inv.y;
    const float z0 = (lo.z - o.z) * inv.z, z1 = (hi.z - o.z) * inv.z;
    const float tNear = fmaxf(fmaxf(fminf(x0, x1), fminf(y0, y1)), fmaxf(fminf(z0, z1), 0.0f));
    const float tFar = fminf(fminf(fmaxf(x0, x1), fmaxf(y0, y1)), fminf(fmaxf(z0, z1), tMax));
    return tNear <= tFar ? tNear : kInf;
}

__device__ __forceinline__ float safeInverse(float x) {
    return 1.0f / (fabsf(x) > 1e-20f ? x : copysignf(1e-20f, x));
}

// Moller-Trumbore ray / triangle test.
__device__ __forceinline__ float hitTriangle(int tri, vec3 o, vec3 d, float tMax) {
    const float4 a = __ldg(&c_mesh.tris[3 * tri]);
    const float4 b = __ldg(&c_mesh.tris[3 * tri + 1]);
    const float4 c = __ldg(&c_mesh.tris[3 * tri + 2]);
    const vec3 e1(b.x, b.y, b.z), e2(c.x, c.y, c.z);
    const vec3 pv = cross(d, e2);
    const float det = dot(e1, pv);
    if (fabsf(det) < 1e-30f) return kInf;
    const float inv = 1.0f / det;
    const vec3 s = o - vec3(a.x, a.y, a.z);
    const float u = dot(s, pv) * inv;
    if (u < 0.0f || u > 1.0f) return kInf;
    const vec3 q = cross(s, e1);
    const float v = dot(d, q) * inv;
    if (v < 0.0f || u + v > 1.0f) return kInf;
    const float t = dot(e2, q) * inv;
    return t > kTMin && t < tMax ? t : kInf;
}

// Walks the mesh hierarchy, nearer child first, for the closest triangle hit before tMax (or, with
// kAnyHit, the first one found). Returns the triangle (-1: none) and shortens tMax to its distance.
template <bool kAnyHit>
__device__ int traceMesh(vec3 o, vec3 d, float& tMax) {
    const vec3 inv(safeInverse(d.x), safeInverse(d.y), safeInverse(d.z));
    const float4* nodes = c_mesh.nodes;
    if (boxEntry(__ldg(&nodes[0]), __ldg(&nodes[1]), o, inv, tMax) == kInf) return -1;
    int stack[kBvhMaxDepth + 4];
    int sp = 0, node = 0, hit = -1;
    for (;;) {
        const int first = __float_as_int(__ldg(&nodes[2 * node]).w);
        const int count = __float_as_int(__ldg(&nodes[2 * node + 1]).w);
        if (count > 0) {
            for (int i = first; i < first + count; ++i) {
                const float t = hitTriangle(i, o, d, tMax);
                if (t < tMax) {
                    tMax = t;
                    hit = i;
                    if (kAnyHit) return hit;
                }
            }
        } else {
            const float t0 = boxEntry(__ldg(&nodes[2 * first]), __ldg(&nodes[2 * first + 1]), o, inv, tMax);
            const float t1 = boxEntry(__ldg(&nodes[2 * first + 2]), __ldg(&nodes[2 * first + 3]), o, inv, tMax);
            if (t0 < kInf || t1 < kInf) {
                if (t0 < kInf && t1 < kInf) stack[sp++] = t0 <= t1 ? first + 1 : first;
                node = (t0 <= t1) ? first : first + 1;
                continue;
            }
        }
        if (sp == 0) break;
        node = stack[--sp];
    }
    return hit;
}

// The analytic surfaces are a few dozen, so a flat loop is enough. A bounding sphere
// (PRIM_BOUND) lets a warp skip the group of primitives behind it when no ray of the warp comes
// near it. Skipping only when the whole warp agrees keeps every thread on the same primitive,
// so the shared-memory reads stay broadcasts. Meshes come after them, through their hierarchy.
// A hit on triangle t is reported as prim = -2 - t (see surfaceAt).
__device__ __forceinline__ bool traceClosest(vec3 o, vec3 d, float& tHit, int& prim) {
    float tBest = kInf;
    int best = -1;
    for (int i = 0; i < c_k.numPrims; ++i) {
        const Primitive& P = primAt(i);
        if (P.type == PRIM_BOUND) {
            const bool miss = !hitBound(P, o, d, tBest);
            if (__all_sync(__activemask(), miss)) i += P.skip;
            continue;
        }
        const float t = intersectPrim(P, o, d, tBest);
        if (t < tBest) { tBest = t; best = i; }
    }
    if (c_k.numTris > 0) {
        const int tri = traceMesh<false>(o, d, tBest);
        if (tri >= 0) best = -2 - tri;
    }
    tHit = tBest;
    prim = best;
    return best != -1;
}

__device__ __forceinline__ bool occluded(vec3 o, vec3 d, float tMax) {
    for (int i = 0; i < c_k.numPrims; ++i) {
        const Primitive& P = primAt(i);
        if (P.type == PRIM_BOUND) {
            const bool miss = !hitBound(P, o, d, tMax);
            if (__all_sync(__activemask(), miss)) i += P.skip;
            continue;
        }
        if (intersectPrim(P, o, d, tMax) < tMax) return true;
    }
    return c_k.numTris > 0 && traceMesh<true>(o, d, tMax) >= 0;
}

// Whether a ray inside the scattering medium m reaches a surface within the distance 'reach'. Light
// takes many short steps in there (see Walk), and only the medium's own surfaces can be in the way,
// so a step tests just those and most steps get by without traceClosest. The threads of a warp may
// be in different media, so each skips the bounding groups on its own.
__device__ __forceinline__ bool surfaceWithin(const Medium& m, vec3 o, vec3 d, float reach) {
    for (int i = m.firstPrim; i < m.endPrim; ++i) {
        const Primitive& P = primAt(i);
        if (P.type == PRIM_BOUND) {
            if (!hitBound(P, o, d, reach)) i += P.skip;
            continue;
        }
        if (intersectPrim(P, o, d, reach) < reach) return true;
    }
    return m.inMesh && traceMesh<true>(o, d, reach) >= 0;
}

// The surface traceClosest found at p: its material, its geometric normal n (which defines its
// front side) and the normal to shade with, ns: the interpolated vertex normals on a triangle,
// turned to n's side; n itself on analytic surfaces.
__device__ __forceinline__ int surfaceAt(int prim, vec3 p, vec3& n, vec3& ns) {
    if (prim >= 0) {
        const Primitive& P = primAt(prim);
        n = ns = surfaceNormal(P, p);
        return P.material;
    }
    const int tri = -2 - prim;
    const float4 a = __ldg(&c_mesh.tris[3 * tri]);
    const float4 b = __ldg(&c_mesh.tris[3 * tri + 1]);
    const float4 c = __ldg(&c_mesh.tris[3 * tri + 2]);
    const vec3 e1(b.x, b.y, b.z), e2(c.x, c.y, c.z);
    const vec3 g = cross(e1, e2);
    const float g2 = dot(g, g);
    n = g * rsqrtf(g2);
    // Barycentric coordinates of p: p = v0 + u e1 + v e2.
    const vec3 s = p - vec3(a.x, a.y, a.z);
    const float u = dot(cross(s, e2), g) / g2, v = dot(cross(e1, s), g) / g2;
    const float4 n0 = __ldg(&c_mesh.normals[3 * tri]);
    const float4 n1 = __ldg(&c_mesh.normals[3 * tri + 1]);
    const float4 n2 = __ldg(&c_mesh.normals[3 * tri + 2]);
    const float w = 1.0f - u - v;
    const vec3 m(w * n0.x + u * n1.x + v * n2.x, w * n0.y + u * n1.y + v * n2.y, w * n0.z + u * n1.z + v * n2.z);
    const float m2 = dot(m, m);
    ns = m2 > 0.0f ? m * rsqrtf(m2) : n;
    if (dot(ns, n) <= 0.0f) ns = n;
    return __float_as_int(a.w);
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

// The medium on the front or back side of a surface. A segment that ends on the surface has
// travelled through the medium on the side it arrived from.
__device__ __forceinline__ int mediumOn(const Material& M, bool front) {
    return front ? M.mediumFront : M.mediumBack;
}

// Kernels are compiled with and without the code for scattering media and thin sheets
// (kTranslucent): it would slow down the scenes that have neither.
template <bool kTranslucent>
__device__ __forceinline__ bool scatters(const Medium& m) {
    return kTranslucent && (m.sigmaS.x > 0.0f || m.sigmaS.y > 0.0f || m.sigmaS.z > 0.0f);
}

// The share of light a diffuse surface passes to its other side (0 unless it is a thin sheet).
template <bool kTranslucent>
__device__ __forceinline__ vec3 transmissionOf(const Material& M) {
    return kTranslucent ? M.transmission : vec3(0.0f);
}

__device__ __forceinline__ vec3 extinction(const Medium& m) { return m.sigmaA + m.sigmaS; }

// Beer-Lambert: the light that gets through distance t of a medium neither absorbed nor scattered.
__device__ __forceinline__ void attenuate(const Medium& m, float t, vec3& beta) {
    const vec3 s = extinction(m);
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
// false for photons (flux is not). nf is the geometric normal on the side the ray came from, which
// the new ray starts off; sf the shading normal on that side, which the directions follow. Returns
// the share of light that is refracted; 'medium' receives the medium the path goes on in.
template <bool kRadiance>
__device__ __forceinline__ float scatterDielectric(const Material& M, bool front, vec3 p, vec3 nf,
                                                   vec3 sf, vec3& o, vec3& d, vec3& beta,
                                                   float& lambda, int& medium, Rng& rng) {
    const Medium& mi = mediumAt(mediumOn(M, front));
    const Medium& mt = mediumAt(mediumOn(M, !front));
    if (lambda == 0.0f && (mi.cauchyB > 0.0f || mt.cauchyB > 0.0f)) {
        // First dispersive interface: commit the path to one wavelength. The RGB weight has an
        // expected value of (1,1,1), so white light stays white on average while the refraction
        // angle now depends on the wavelength -> rainbow fringes on the caustics.
        lambda = kLambdaMin + rng.next() * (kLambdaMax - kLambdaMin);
        beta *= wavelengthToRGB(lambda) * c_k.spectralNorm;
    }
    const float etaI = iorAt(mi, lambda), etaT = iorAt(mt, lambda);
    const float eta = etaI / etaT;
    const vec3 s = dot(d, sf) < 0.0f ? sf : nf;  // a shading normal facing away from d is no use
    const float cosI = -dot(d, s);
    const float sin2T = eta * eta * fmaxf(0.0f, 1.0f - cosI * cosI);
    float F = 1.0f, cosT = 0.0f;  // total internal reflection unless proven otherwise
    if (sin2T < 1.0f) {
        cosT = sqrtf(1.0f - sin2T);
        const float rs = (etaI * cosI - etaT * cosT) / (etaI * cosI + etaT * cosT);
        const float rp = (etaT * cosI - etaI * cosT) / (etaT * cosI + etaI * cosT);
        F = 0.5f * (rs * rs + rp * rp);
    }
    if (rng.next() < F) {
        d = normalize(d + s * (2.0f * cosI));
        o = p + nf * kRayEps;
        medium = mediumOn(M, front);
    } else {
        d = normalize(d * eta + s * (eta * cosI - cosT));
        o = p - nf * kRayEps;
        medium = mediumOn(M, !front);
        if (kRadiance) beta *= eta * eta;
    }
    return 1.0f - F;
}

// Media that scatter light (wax, marble, milk, skin): subsurface scattering. A photon that enters
// one goes on a random walk: it flies until it collides, is absorbed there or sent off in a random
// direction, and so on until it reaches the surface and gets out. photonBounce does one step at a
// time. How the camera sees that light is explained at depositPhoton.
struct Walk {
    int medium;  // the medium the photon is in
    int steps;   // of its walk there: 0 until its first collision
};

// Distance to the photon's next collision. Each colour has its own mean free path. The distance is
// drawn for one of them, picked in proportion to the photon's power in it, and passThrough and
// collide weigh all three by how likely the outcome was over that choice. This keeps the photon's
// total power the same all along its walk: only its colour shifts, so no photon gets so bright
// that it shows up as a speck.
__device__ __forceinline__ float collisionDistance(const Medium& m, vec3 beta, Rng& rng) {
    const vec3 s = extinction(m);
    const float u = rng.next() * sumComp(beta);
    const float c = u < beta.x ? s.x : u < beta.x + beta.y ? s.y : s.z;
    return c > 0.0f ? -logf(1.0f - rng.next()) / c : kInf;
}

// The photon got as far as t, where it met a surface, without a collision.
__device__ __forceinline__ void passThrough(const Medium& m, float t, vec3& beta) {
    const vec3 b = beta * expNeg(extinction(m) * t);
    beta = b * (sumComp(beta) / fmaxf(sumComp(b), 1e-30f));
}

// The photon collides at distance t. Returns false if it is absorbed; otherwise it goes on in a
// uniformly distributed direction. (Its power can be next to nothing already: a photon that a walk
// has turned blue may then draw a red wavelength in dispersive glass. Dividing by that would give NaN.)
__device__ __forceinline__ bool collide(const Medium& m, float t, vec3& o, vec3& d, vec3& beta, Rng& rng) {
    const vec3 b = beta * expNeg(extinction(m) * t);
    const vec3 bNew = b * m.sigmaS;
    const float scattered = sumComp(bNew);
    if (scattered < 1e-30f || rng.next() * dot(b, extinction(m)) >= scattered) return false;
    beta = bNew * (sumComp(beta) / scattered);
    o += d * t;
    const float z = 1.0f - 2.0f * rng.next();
    const float phi = 2.0f * kPi * rng.next();
    const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    d = vec3(r * cosf(phi), r * sinf(phi), z);
    return true;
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
// the new direction (0 for a perfect mirror). The microfacets are distributed around the shading
// normal sf; the new ray starts off the geometric normal nf and must leave on its side.
__device__ __forceinline__ bool reflectMetal(const Material& M, vec3 p, vec3 nf, vec3 sf, vec3& o,
                                             vec3& d, vec3& beta, float& pdf, Rng& rng) {
    const vec3 wi = -d;
    vec3 m = sf;
    const float a = M.roughness;
    if (a > 0.0f) {
        const float u1 = rng.next(), u2 = rng.next();
        const float tan2 = a * a * u1 / fmaxf(1.0f - u1, 1e-7f);
        const float cosT = rsqrtf(1.0f + tan2);
        const float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
        const float phi = 2.0f * kPi * u2;
        vec3 t, b;
        makeBasis(sf, t, b);
        m = t * (sinT * cosf(phi)) + b * (sinT * sinf(phi)) + sf * cosT;
    }
    const float im = dot(wi, m);
    const vec3 wo = m * (2.0f * im) - wi;
    const float in = dot(wi, sf), on = dot(wo, sf);
    if (im <= 0.0f || in <= 0.0f || on <= 0.0f || dot(wo, nf) <= 0.0f) return false;
    float w = 1.0f;
    pdf = 0.0f;
    if (a > 0.0f) {
        const float mn = dot(m, sf);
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
    while (i < c_k.numLights - 1 && u >= lightAt(i).cdf) ++i;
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
// through glass is blocked here; it arrives via photons instead (that is the caustic). The light
// must be above the geometric surface (normal nf); the shading normal sf gives the cosine. 'medium'
// is the medium on that side, which the shadow ray travels through.
__device__ vec3 directLight(int medium, vec3 p, vec3 nf, vec3 sf, float uSel, float u1, float u2) {
    const Light& L = lightAt(selectLight(uSel));
    vec3 lp, ln;
    sampleLightSurface(primAt(L.prim), u1, u2, lp, ln);
    vec3 wi = lp - p;
    const float dist2 = dot(wi, wi);
    if (dist2 < 1e-10f) return vec3(0.0f);
    const float dist = sqrtf(dist2);
    wi = wi * (1.0f / dist);
    const float cosS = dot(wi, sf);
    const float cosL = -dot(wi, ln);
    if (cosS <= 0.0f || dot(wi, nf) <= 0.0f || cosL <= L.cosMax) return vec3(0.0f);
    if (shadowed(p, nf, lp, ln)) return vec3(0.0f);
    const float falloff = spotFalloff(cosL, L.cosMax, L.cosInner);
    vec3 light = L.Le * (falloff * cosS * cosL * L.area / (dist2 * L.pmf));
    attenuate(mediumAt(medium), dist, light);
    return light;
}

// Solid-angle density with which light sampling picks a point on emitter 'prim' seen at
// distance 'dist' under cosine 'cosL' (for multiple importance sampling).
__device__ __forceinline__ float lightPdf(int prim, float dist, float cosL) {
    for (int i = 0; i < c_k.numLights; ++i)
        if (lightAt(i).prim == prim) return lightAt(i).pmf * dist * dist / (lightAt(i).area * cosL);
    return 0.0f;
}

// Next-event estimation on rough metal, combined with the BRDF-sampled bounce by the power
// heuristic. Without it small bright lights would show up in glossy reflections only when a
// randomly reflected ray happens to hit them, i.e. as fireflies.
__device__ vec3 glossyDirect(const Material& M, int medium, vec3 p, vec3 nf, vec3 sf, vec3 wo, Rng& rng) {
    const Light& L = lightAt(selectLight(rng.next()));
    vec3 lp, ln;
    sampleLightSurface(primAt(L.prim), rng.next(), rng.next(), lp, ln);
    vec3 wi = lp - p;
    const float dist2 = dot(wi, wi);
    if (dist2 < 1e-10f) return vec3(0.0f);
    const float dist = sqrtf(dist2);
    wi = wi * (1.0f / dist);
    const float cosI = dot(wi, sf), cosO = dot(wo, sf), cosL = -dot(wi, ln);
    if (cosI <= 0.0f || cosO <= 0.0f || dot(wi, nf) <= 0.0f || cosL <= L.cosMax) return vec3(0.0f);
    const vec3 h = normalize(wi + wo);
    const float hn = dot(h, sf);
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
    vec3 light = M.albedo * L.Le * (falloff * f * cosI * mis / pdfLight);
    attenuate(mediumAt(medium), dist, light);
    return light;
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

// Hash bucket of a grid cell. Only the 4x4x4 block of cells around it is hashed; the 64 cells of
// a block get 64 consecutive buckets. Neighbouring pixels see neighbouring cells, so the entries
// one warp writes while building the grid land close together in memory instead of all over it.
__device__ __forceinline__ uint32_t cellBucket(const Buffers& B, int x, int y, int z) {
    const uint32_t local = (uint32_t)((x & 3) | ((y & 3) << 2) | ((z & 3) << 4));
    return ((cellHash(cellKey(x >> 2, y >> 2, z >> 2)) << 6) | local) & B.hashMask;
}

// The grid's cells are as wide as the largest gather sphere, so a visible point overlaps at most
// 2 cells along each axis: at most 8 entries per point, and the entry buffers can be sized once.
__device__ __forceinline__ float gridInvCell(const Buffers& B) { return 0.5f / *B.maxRadius; }

// First cell overlapped by the visible point's gather sphere, and whether it reaches into the
// next cell along each axis (bit 0: x, 1: y, 2: z).
__device__ __forceinline__ int cellSpan(float4 vp, float inv, int lo[3]) {
    const float r = sqrtf(vp.w);
    const float c[3] = {vp.x, vp.y, vp.z};
    int span = 0;
#pragma unroll
    for (int a = 0; a < 3; ++a) {
        lo[a] = (int)floorf((c[a] - r) * inv);
        if ((int)floorf((c[a] + r) * inv) > lo[a]) span |= 1 << a;
    }
    return span;
}

// Cell k (0..7) of the 2x2x2 block starting at lo, if the gather sphere reaches it.
__device__ __forceinline__ bool spanCell(int span, int k) { return (k & ~span) == 0; }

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

// What a visible point gathers, in vpNrm's w. On a diffuse surface it is the light arriving there.
// On the surface of a scattering medium it is the light leaving: photons deposit the power they
// carry out when their walk brings them to the surface. Light that has been scattered a few times
// has forgotten where it came from, so it leaves evenly in all directions, but for the Fresnel
// transmittance (exitScale in gpu_data.cpp), and the camera sees the same light from everywhere.
constexpr float kGatherArriving = 0.0f;
constexpr float kGatherLeaving = 1.0f;

// Add a photon's flux to every visible point whose gather sphere contains it. The bucket also
// holds points of other cells that hash to it; the distance test rejects nearly all of them, and
// the cell tag makes sure a point that has two of its cells in this bucket counts only once.
// wi points to the side of the surface that the visible point must be on.
__device__ void depositPhoton(const Buffers& B, vec3 p, vec3 wi, vec3 power, float gather, float invCell) {
    const int cx = (int)floorf(p.x * invCell);
    const int cy = (int)floorf(p.y * invCell);
    const int cz = (int)floorf(p.z * invCell);
    const uint32_t h = cellBucket(B, cx, cy, cz);
    const int begin = B.bucketStart[h], end = B.bucketStart[h + 1];
    for (int j = begin; j < end; ++j) {
        const float4 e = __ldg(&B.entryPos[j]);
        const float dx = e.x - p.x, dy = e.y - p.y, dz = e.z - p.z;
        if (dx * dx + dy * dy + dz * dz > e.w) continue;
        const int tagged = __ldg(&B.entryVp[j]);
        int lo[3];
        cellSpan(e, invCell, lo);  // the point's first cell, computed exactly as kGridFill did
        const int ox = cx - lo[0], oy = cy - lo[1], oz = cz - lo[2];
        if ((unsigned)(ox | oy | oz) > 1u || (tagged & 7) != (ox | (oy << 1) | (oz << 2))) continue;
        const int vp = tagged >> 3;
        const float4 n = B.vpNrm[vp];
        if (n.w != gather) continue;
        if (n.x * wi.x + n.y * wi.y + n.z * wi.z <= 0.0f) continue;  // arrived from behind
        atomicAddFloat4(&B.phi[vp], make_float4(power.x, power.y, power.z, 1.0f));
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
//    and store the visible point that photons will be gathered at. The surface of a scattering
//    medium has a visible point too, for the light that comes out of it.
template <bool kTranslucent>
__global__ void kCamera(Buffers B, int pass) {
    loadScene(B.scene);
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
    bool found = false;   // the visible point: its position, normal, weight, distance and kGather*
    vec3 vp(0.0f), vpN(0.0f), vpBeta(0.0f);
    float vpDist = 0.0f, vpGather = kGatherArriving;
    bool entered = false;  // the path has just entered a scattering medium, at vp

    for (int depth = 0; depth < c_k.maxCameraDepth; ++depth) {
        float t;
        int prim;
        if (!traceClosest(o, d, t, prim)) break;
        const vec3 p = o + d * t;
        vec3 n, ns;
        const Material& M = matAt(surfaceAt(prim, p, n, ns));
        const bool front = dot(d, n) < 0.0f;
        vec3 nf = front ? n : -n;
        vec3 sf = front ? ns : -ns;
        int medium = mediumOn(M, front);
        if (entered) {
            // The path has crossed a scattering medium. The light that comes back along it was
            // either scattered inside, and then it is gathered where the path went in, or it came
            // straight through from here. Follow one of the two, chosen by how much gets through.
            const vec3 through = expNeg(extinction(mediumAt(medium)) * t);
            const float q = fmaxf(1.0f - sumComp(through) * (1.0f / 3.0f), 0.25f);
            if (rng.next() < q) {
                vpBeta *= 1.0f / q;
                found = true;
                break;
            }
            beta *= 1.0f / (1.0f - q);
            entered = false;
        }
        pathLen += t;
        attenuate(mediumAt(medium), t, beta);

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
            vec3 f = albedoAt(M, p) * kInvPi;
            const vec3 ft = transmissionOf<kTranslucent>(M) * kInvPi;
            const float share = luminance(ft);
            if (share > 0.0f) {
                // A thin sheet shows the light that falls on this side and on the other. Take one
                // side, by how much of its light reaches the camera, and treat it as an ordinary
                // diffuse surface.
                const float q = share / (share + luminance(f));
                if (rng.next() < q) {
                    f = ft * (1.0f / q);
                    nf = -nf;
                    sf = -sf;
                    medium = mediumOn(M, !front);
                } else {
                    f *= 1.0f / (1.0f - q);
                }
            }
            L += beta * f * directLight(medium, p, nf, sf, rng.next(), ld(4), ld(5));
            vp = p;
            vpN = nf;
            vpBeta = beta * f;
            vpDist = pathLen;
            vpGather = kGatherArriving;
            found = true;
            break;
        }
        if (M.type == MAT_MIRROR) {
            if (M.roughness > 0.0f) L += beta * glossyDirect(M, medium, p, nf, sf, -d, rng);
            if (!reflectMetal(M, p, nf, sf, o, d, beta, misPdf, rng)) break;
        } else {
            misPdf = 0.0f;
            const vec3 betaIn = beta;
            int next;
            scatterDielectric<true>(M, front, p, nf, sf, o, d, beta, lambda, next, rng);
            if (next != medium && scatters<kTranslucent>(mediumAt(next))) {
                vp = p;
                vpN = nf;
                vpBeta = betaIn * (front ? M.exitFront : M.exitBack);
                vpDist = pathLen;
                vpGather = kGatherLeaving;
                entered = true;
            }
        }
    }

    float4 pos = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
    if (found) {
        float r = B.radius[pix];
        if (r <= 0.0f) {  // first visible point of this pixel: radius ~ pixel footprint
            r = fmaxf(c_k.initialRadiusPx * c_k.pixelAngle * vpDist, 1e-5f);
            B.radius[pix] = r;
        }
        pos = make_float4(vp.x, vp.y, vp.z, r * r);
        B.vpNrm[pix] = make_float4(vpN.x, vpN.y, vpN.z, vpGather);
        B.vpW[pix] = make_float4(vpBeta.x, vpBeta.y, vpBeta.z, 0.0f);
    }
    B.vpPos[pix] = pos;
    const float4 acc = B.ld[pix];
    B.ld[pix] = make_float4(acc.x + L.x, acc.y + L.y, acc.z + L.z, 0.0f);
}

// The grid is built by a counting sort: count the entries of every bucket, prefix-sum the counts
// into bucket ranges, then scatter the entries into their ranges. One warp handles 32 neighbouring
// pixels, whose visible points mostly fall into the same few cells, so the lanes that share a
// bucket are grouped: one atomic per group instead of one per entry, and the group's entries go
// to adjacent slots.

// Visible point of pixel i and the cells it overlaps (span = 0 and no cells for "none").
__device__ __forceinline__ int gridSpan(const Buffers& B, int i, int numPixels, float4& vp, int lo[3]) {
    lo[0] = lo[1] = lo[2] = 0;
    vp = i < numPixels ? B.vpPos[i] : make_float4(0.0f, 0.0f, 0.0f, -1.0f);
    return vp.w < 0.0f ? -1 : cellSpan(vp, gridInvCell(B), lo);
}

__device__ __forceinline__ uint32_t spanBucket(const Buffers& B, const int lo[3], int k) {
    return cellBucket(B, lo[0] + (k & 1), lo[1] + ((k >> 1) & 1), lo[2] + (k >> 2));
}

// 2a) Count grid entries per hash bucket.
__global__ void kGridCount(Buffers B, int numPixels) {
    float4 vp;
    int lo[3];
    const int span = gridSpan(B, blockIdx.x * blockDim.x + threadIdx.x, numPixels, vp, lo);
    const unsigned lane = threadIdx.x & 31u;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const bool has = span >= 0 && spanCell(span, k);
        const unsigned active = __ballot_sync(0xffffffffu, has);
        if (has) {
            const uint32_t h = spanBucket(B, lo, k);
            const unsigned group = __match_any_sync(active, h);
            if (lane == (unsigned)(__ffs(group) - 1)) atomicAdd(&B.bucketCount[h], __popc(group));
        }
    }
}

// 2b) Scatter entries into their bucket ranges (after an exclusive scan of the counts). All slots
//     are claimed before any is used, so the atomics are in flight together.
__global__ void kGridFill(Buffers B, int numPixels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 vp;
    int lo[3];
    const int span = gridSpan(B, i, numPixels, vp, lo);
    const unsigned lane = threadIdx.x & 31u;
    uint32_t h[8];
    unsigned group[8];
    int top[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const bool has = span >= 0 && spanCell(span, k);
        const unsigned active = __ballot_sync(0xffffffffu, has);
        group[k] = 0u;
        top[k] = 0;
        if (has) {
            h[k] = spanBucket(B, lo, k);
            group[k] = __match_any_sync(active, h[k]);
            if (lane == (unsigned)(__ffs(group[k]) - 1)) top[k] = atomicSub(&B.bucketCount[h[k]], __popc(group[k]));
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
        if (group[k]) {
            // The group's slots are top-1, top-2, ... of its bucket range, one per lane in order.
            const int t = __shfl_sync(group[k], top[k], __ffs(group[k]) - 1);
            const int slot = B.bucketStart[h[k]] + t - 1 - __popc(group[k] & ((1u << lane) - 1u));
            B.entryPos[slot] = vp;
            B.entryVp[slot] = (i << 3) | k;
        }
}

// 3) Photon pass: emit photons from the lights and splat them at every diffuse bounce after the
//    first, and wherever they come out of a scattering medium. Photons that went through glass
//    before landing are what form the caustics.

// Start photon number 'index' of this pass: its random stream, and its origin, direction and
// power on a light. Emission (light choice, position, direction) uses randomised quasi-Monte
// Carlo: this pass's photons form a Kronecker lattice with a fresh random shift every pass. That
// stratifies emission (smoother caustics than plain random numbers) without the striped aliasing
// one global sequence produces inside strongly magnifying caustics.
__device__ __forceinline__ void emitPhoton(int index, uint32_t passSeed, uint32_t passHash, vec3& o,
                                           vec3& d, vec3& beta, Walk& walk, Rng& rng) {
    rng = Rng(pcgHash((uint32_t)index * 0x9E3779B9u ^ passSeed));
    float u[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const unsigned long long shift =
            (unsigned long long)pcgHash(passHash + 0x632BE5ABu * (uint32_t)(k + 1)) << 32;
        u[k] = kronecker((unsigned long long)index, c_k.alpha[k], shift);
    }
    const Light& L = lightAt(selectLight(u[4]));
    vec3 lp, ln;
    sampleLightSurface(primAt(L.prim), u[0], u[1], lp, ln);
    o = lp + ln * kRayEps;
    d = sampleCosine(ln, u[2], u[3], L.sin2Max);
    beta = L.Le * (spotFalloff(dot(d, ln), L.cosMax, L.cosInner) * L.area * kPi * L.sin2Max / L.pmf);
    walk.medium = matAt(primAt(L.prim).material).mediumFront;
    walk.steps = 0;
}

// One segment of a photon path: trace to the next surface, deposit there if it is diffuse and
// not the first hit, and scatter. In a scattering medium most segments end in a collision instead.
// 'depth' counts surfaces, but for those that keep the photon on a walk, which has its own limit.
// Returns false when the path ends.
template <bool kTranslucent>
__device__ __forceinline__ bool photonBounce(const Buffers& B, int& depth, float invCell, vec3& o, vec3& d,
                                             vec3& beta, float& lambda, Walk& walk, Rng& rng) {
    const Medium& in = mediumAt(walk.medium);
    const bool walking = scatters<kTranslucent>(in);
    if (walking) {
        const float reach = collisionDistance(in, beta, rng);
        if (!surfaceWithin(in, o, d, reach))
            return collide(in, reach, o, d, beta, rng) && ++walk.steps < c_k.maxWalkSteps;
    }
    float t;
    int prim;
    if (!traceClosest(o, d, t, prim)) return false;
    const vec3 p = o + d * t;
    vec3 n, ns;
    const Material& M = matAt(surfaceAt(prim, p, n, ns));
    const bool front = dot(d, n) < 0.0f;
    const vec3 nf = front ? n : -n;
    const vec3 sf = front ? ns : -ns;
    walk.medium = mediumOn(M, front);
    if (walking) passThrough(in, t, beta);
    else attenuate(mediumAt(walk.medium), t, beta);

    if (M.type == MAT_EMISSIVE) return false;
    if (M.type == MAT_DIFFUSE) {
        // Direct light (straight from the lamp) is already handled by next-event estimation.
        if (depth > 0 || walk.steps > 0) depositPhoton(B, p, -d, beta, kGatherArriving, invCell);
        // Russian roulette keeps photon power roughly constant.
        const vec3 bNew = beta * albedoAt(M, p);
        const float lOld = luminance(beta);
        const float q = lOld > 0.0f ? fmaxf(0.0f, 1.0f - luminance(bNew) / lOld) : 1.0f;
        const float u = rng.next();
        vec3 side = nf;
        if (u < q) {
            // Not reflected: absorbed, or passed on by a thin sheet.
            const vec3 bThrough = beta * transmissionOf<kTranslucent>(M);
            const float share = lOld > 1e-30f ? luminance(bThrough) / lOld : 0.0f;
            if (u >= share) return false;
            beta = bThrough * (1.0f / share);
            side = -nf;
            walk.medium = mediumOn(M, !front);
        } else {
            beta = bNew * (1.0f / (1.0f - q));
        }
        walk.steps = 0;  // camera paths that come here straight through the medium see this surface
        d = sampleCosine(side, rng.next(), rng.next(), 1.0f);
        o = p + side * kRayEps;
    } else if (M.type == MAT_MIRROR) {
        float pdf;
        if (!reflectMetal(M, p, nf, sf, o, d, beta, pdf, rng)) return false;
    } else {
        const int from = walk.medium;
        const float share = scatterDielectric<false>(M, front, p, nf, sf, o, d, beta, lambda, walk.medium, rng);
        if (walk.steps > 0) {
            // The walk has reached the surface. Whether this photon gets out or is turned back,
            // deposit the share that gets out on average: less noise than all or nothing. Light
            // that crossed the medium without a collision (steps == 0) is left to the camera
            // paths that go straight through too.
            if (share > 0.0f) depositPhoton(B, p, -nf, beta * share, kGatherLeaving, invCell);
            if (walk.medium == from) return ++walk.steps < c_k.maxWalkSteps;
            walk.steps = 0;
        }
    }
    return ++depth < c_k.maxPhotonDepth;
}

// Persistent kernel: just enough threads to fill the GPU, each tracing photon after photon. Photon
// paths vary a lot in length (most end after a few bounces, a few run to the depth limit), and a
// warp that traced a fixed set of 32 photons would keep running until its longest path ended,
// with most of its lanes idle. Here a lane whose photon has ended takes the next one right away.
template <bool kTranslucent>
__global__ void __launch_bounds__(128) kPhotons(Buffers B, int pass, int numPhotons) {
    const float maxR = *B.maxRadius;
    if (!(maxR > 0.0f)) return;  // same for every thread
    loadScene(B.scene);
    const float invCell = gridInvCell(B);
    const uint32_t passSeed = pcgHash((uint32_t)pass + c_k.seed * 0x85EBCA6Bu);
    const uint32_t passHash = pcgHash((uint32_t)pass * 0x9E3779B9u + c_k.seed);
    const unsigned lane = threadIdx.x & 31u;

    int photon = -1;  // photon this lane is tracing; -1: needs a new one, -2: none left
    int depth = 0;
    vec3 o, d, beta;
    float lambda = 0.0f;
    Walk walk{0, 0};
    Rng rng(0u);

    for (;;) {
        // Lanes without a photon take the next ones, with one atomic for the whole warp.
        const unsigned need = __ballot_sync(0xffffffffu, photon == -1);
        if (need) {
            const int leader = __ffs(need) - 1;
            int base = 0;
            if ((int)lane == leader) base = atomicAdd(B.photonNext, __popc(need));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (photon == -1) {
                const int index = base + __popc(need & ((1u << lane) - 1u));
                if (index < numPhotons) {
                    emitPhoton(index, passSeed, passHash, o, d, beta, walk, rng);
                    photon = index;
                    depth = 0;
                    lambda = 0.0f;
                } else {
                    photon = -2;
                }
            }
        }
        if (!__any_sync(0xffffffffu, photon >= 0)) break;
        if (photon >= 0 && !photonBounce<kTranslucent>(B, depth, invCell, o, d, beta, lambda, walk, rng))
            photon = -1;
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

// Pixel i's radiance estimate: direct light averaged over the passes plus the gathered photons.
__device__ __forceinline__ vec3 pixelRadiance(const Buffers& B, int i, float invPasses, float invPhotons) {
    const float4 ld = B.ld[i];
    const float4 tau = B.tau[i];
    const float r = B.radius[i];
    vec3 L = vec3(ld.x, ld.y, ld.z) * invPasses;
    if (r > 0.0f) L += vec3(tau.x, tau.y, tau.z) * (invPhotons / (kPi * r * r));
    return L;
}

__device__ __forceinline__ uchar4 displayPixel(vec3 L, float exposure, bool bgra) {
    const unsigned char cr = (unsigned char)(255.0f * toDisplay(L.x * exposure) + 0.5f);
    const unsigned char cg = (unsigned char)(255.0f * toDisplay(L.y * exposure) + 0.5f);
    const unsigned char cb = (unsigned char)(255.0f * toDisplay(L.z * exposure) + 0.5f);
    return bgra ? make_uchar4(cb, cg, cr, 255) : make_uchar4(cr, cg, cb, 255);
}

__global__ void kResolve(Buffers B, int numPixels, float invPasses, float invPhotons,
                         float exposure, int bgra, uchar4* out, float* hdr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numPixels) return;
    const vec3 L = pixelRadiance(B, i, invPasses, invPhotons);
    if (hdr) {
        hdr[3 * i + 0] = L.x;
        hdr[3 * i + 1] = L.y;
        hdr[3 * i + 2] = L.z;
    }
    if (out) out[i] = displayPixel(L, exposure, bgra != 0);
}

// Preview for the window: the image scaled to w x h on the GPU, so only the pixels that are
// shown cross the PCIe bus and the CPU just copies them to the screen. Each output pixel averages
// the image pixels it covers, weighted by the covered area, in linear radiance. BGRA.
__global__ void kPreview(Buffers B, int W, int H, int w, int h, float invPasses, float invPhotons,
                         float exposure, uchar4* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float sx = (float)W / (float)w, sy = (float)H / (float)h;
    const float x0 = x * sx, x1 = fminf(x0 + sx, (float)W);
    const float y0 = y * sy, y1 = fminf(y0 + sy, (float)H);
    vec3 sum(0.0f);
    float wsum = 0.0f;
    for (int py = (int)y0; py < H && (float)py < y1; ++py) {
        const float wy = fminf((float)py + 1.0f, y1) - fmaxf((float)py, y0);
        for (int px = (int)x0; px < W && (float)px < x1; ++px) {
            const float wgt = wy * (fminf((float)px + 1.0f, x1) - fmaxf((float)px, x0));
            sum += pixelRadiance(B, py * W + px, invPasses, invPhotons) * wgt;
            wsum += wgt;
        }
    }
    out[y * w + x] = displayPixel(wsum > 0.0f ? sum * (1.0f / wsum) : sum, exposure, true);
}

// ---------------------------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------------------------
template <typename T>
void deviceAlloc(T*& ptr, size_t count) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), sizeof(T) * std::max<size_t>(count, 1)));
}

}  // namespace sppm

using namespace sppm;

// ---------------------------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------------------------
namespace {

class CudaRenderer final : public Renderer {
public:
    CudaRenderer(const Scene& scene, const RenderSettings& settings);
    ~CudaRenderer() override;
    CudaRenderer(const CudaRenderer&) = delete;
    CudaRenderer& operator=(const CudaRenderer&) = delete;

    std::string deviceName() const override;
    void setCamera(const CameraDesc& camera) override;
    void updateLights(const Scene& scene) override;
    void reset() override;
    void renderPass() override;
    void synchronize() override;
    int passes() const override;
    double photonsTraced() const override;
    int width() const override;
    int height() const override;
    void readImage(std::vector<uint8_t>& pixels, float exposure, bool bgra) override;
    void readRadiance(std::vector<float>& rgb) override;
    void requestPreview(int w, int h, float exposure) override;
    bool previewPending() const override;
    const uint8_t* finishedPreview(int& w, int& h) override;

private:
    struct Impl;
    Impl* m_;
};

}  // namespace

// Passes are queued without waiting for the GPU. Pass n waits only until pass n - kMaxInFlight
// has finished: enough queued work that the GPU never waits for the CPU (for example while the
// preview window draws), little enough that a camera move shows up quickly.
constexpr int kMaxInFlight = 4;

struct CudaRenderer::Impl {
    RenderSettings rs;
    int W = 0, H = 0, numPixels = 0;
    unsigned hashSize = 0;
    Buffers B{};
    void* temp = nullptr;
    size_t tempBytes = 0;
    uchar4* image = nullptr;
    float* hdr = nullptr;
    int pass = 0;
    Constants k{};
    int photonBlocks = 0;  // grid size of the persistent photon kernel
    // The kernels that trace rays, with or without the code for translucent scenes.
    void (*camera)(Buffers, int) = nullptr;
    void (*photons)(Buffers, int, int) = nullptr;
    void* sceneTables = nullptr;  // see loadScene
    size_t sceneBytes = 0;        // = shared memory per block for kernels that trace rays
    void* meshNodes = nullptr;    // see MeshData
    void* meshTris = nullptr;
    void* meshNormals = nullptr;
    cudaEvent_t passDone[kMaxInFlight] = {};
    long long submitted = 0;  // passes queued since construction (not reset with the image)
    // Window preview: scaled on the GPU, copied asynchronously into pinned host memory.
    uchar4* previewDev = nullptr;
    uint8_t* previewHost = nullptr;
    size_t previewBytes = 0;
    cudaEvent_t previewDone = nullptr;
    bool previewPending = false;
    int previewW = 0, previewH = 0;
};

CudaRenderer::CudaRenderer(const Scene& scene, const RenderSettings& settings) : m_(new Impl) {
    Impl& I = *m_;
    I.rs = settings;
    I.W = settings.width;
    I.H = settings.height;
    I.numPixels = I.W * I.H;

    // Check the scene and pack its tables (gpu_data.cpp, shared with the OpenCL backend).
    const GpuScene gs = prepareGpuScene(scene, settings);
    I.k = gs.constants;
    I.camera = gs.translucent ? kCamera<true> : kCamera<false>;
    I.photons = gs.translucent ? kPhotons<true> : kPhotons<false>;
    I.sceneBytes = gs.tables.size();
    CUDA_CHECK(cudaMalloc(&I.sceneTables, I.sceneBytes));
    CUDA_CHECK(cudaMemcpy(I.sceneTables, gs.tables.data(), I.sceneBytes, cudaMemcpyHostToDevice));
    I.B.scene = static_cast<const float4*>(I.sceneTables);
    MeshData mesh{};
    if (!gs.triangles.empty()) {
        auto upload = [](void*& dst, const void* src, size_t bytes) {
            CUDA_CHECK(cudaMalloc(&dst, bytes));
            CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
            return static_cast<const float4*>(dst);
        };
        mesh.nodes = upload(I.meshNodes, gs.bvh.data(), sizeof(GpuBvhNode) * gs.bvh.size());
        mesh.tris = upload(I.meshTris, gs.triangles.data(), sizeof(GpuTriangle) * gs.triangles.size());
        mesh.normals = upload(I.meshNormals, gs.normals.data(), sizeof(GpuTriNormals) * gs.normals.size());
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_mesh, &mesh, sizeof(MeshData)));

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
    while (I.hashSize < (unsigned)I.numPixels || I.hashSize < 64u) I.hashSize <<= 1;
    I.B.hashMask = I.hashSize - 1;
    deviceAlloc(I.B.bucketCount, I.hashSize + 1);
    deviceAlloc(I.B.bucketStart, I.hashSize + 1);
    deviceAlloc(I.B.entryPos, np * 8);  // a visible point overlaps at most 2x2x2 grid cells
    deviceAlloc(I.B.entryVp, np * 8);
    deviceAlloc(I.B.photonNext, 1);
    deviceAlloc(I.image, np);

    size_t scanBytes = 0, reduceBytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scanBytes, I.B.bucketCount, I.B.bucketStart,
                                             (int)I.hashSize + 1));
    CUDA_CHECK(cub::DeviceReduce::Max(nullptr, reduceBytes, I.B.radius, I.B.maxRadius, I.numPixels));
    I.tempBytes = std::max(scanBytes, reduceBytes);
    CUDA_CHECK(cudaMalloc(&I.temp, I.tempBytes));

    // The persistent photon kernel gets exactly as many blocks as the GPU runs at once.
    int device = 0, sms = 0, perSM = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM, I.photons, 128, I.sceneBytes));
    I.photonBlocks = std::max(1, std::min(sms * std::max(perSM, 1), (settings.photonsPerPass + 127) / 128));

    for (cudaEvent_t& e : I.passDone)  // waiting on these sleeps instead of spinning a CPU core
        CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync));
    CUDA_CHECK(cudaEventCreateWithFlags(&I.previewDone, cudaEventDisableTiming));

    setCamera(scene.camera);  // uploads the constants and resets the accumulation
}

CudaRenderer::~CudaRenderer() {
    Impl& I = *m_;
    cudaDeviceSynchronize();
    for (cudaEvent_t e : I.passDone) cudaEventDestroy(e);
    cudaEventDestroy(I.previewDone);
    cudaFree(I.previewDev);
    cudaFreeHost(I.previewHost);
    cudaFree(I.B.photonNext);
    cudaFree(I.sceneTables);
    cudaFree(I.meshNodes);
    cudaFree(I.meshTris);
    cudaFree(I.meshNormals);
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
    cudaFree(I.B.entryPos);
    cudaFree(I.B.entryVp);
    cudaFree(I.image);
    cudaFree(I.hdr);
    cudaFree(I.temp);
    delete m_;
}

void CudaRenderer::setCamera(const CameraDesc& c) {
    Impl& I = *m_;
    setGpuCamera(I.k, c, I.W, I.H);
    CUDA_CHECK(cudaMemcpyToSymbol(c_k, &I.k, sizeof(Constants)));
    reset();
}

void CudaRenderer::updateLights(const Scene& scene) {
    Impl& I = *m_;
    Constants k = I.k;
    const std::vector<unsigned char> tables = packSceneTables(scene, k);
    if (tables.size() != I.sceneBytes || k.numLights != I.k.numLights)
        throw std::runtime_error("updateLights: the scene's tables changed shape");
    // Synchronous and on the default stream, so it runs after the passes already queued.
    CUDA_CHECK(cudaMemcpy(I.sceneTables, tables.data(), I.sceneBytes, cudaMemcpyHostToDevice));
    reset();
}

void CudaRenderer::reset() {
    Impl& I = *m_;
    const size_t np = (size_t)I.numPixels;
    CUDA_CHECK(cudaMemset(I.B.ld, 0, sizeof(float4) * np));
    CUDA_CHECK(cudaMemset(I.B.tau, 0, sizeof(float4) * np));
    CUDA_CHECK(cudaMemset(I.B.radius, 0, sizeof(float) * np));
    CUDA_CHECK(cudaMemset(I.B.phi, 0, sizeof(float4) * np));
    I.pass = 0;
}

void CudaRenderer::renderPass() {
    Impl& I = *m_;
    const int pixBlocks = (I.numPixels + 255) / 256;

    // Wait for the pass queued kMaxInFlight passes ago (usually long finished).
    cudaEvent_t done = I.passDone[I.submitted % kMaxInFlight];
    if (I.submitted >= kMaxInFlight) CUDA_CHECK(cudaEventSynchronize(done));

    const dim3 tile(16, 8);
    const dim3 tiles((I.W + tile.x - 1) / tile.x, (I.H + tile.y - 1) / tile.y);
    I.camera<<<tiles, tile, I.sceneBytes>>>(I.B, I.pass);

    // Grid cell size = largest gather diameter.
    size_t bytes = I.tempBytes;
    CUDA_CHECK(cub::DeviceReduce::Max(I.temp, bytes, I.B.radius, I.B.maxRadius, I.numPixels));
    CUDA_CHECK(cudaMemsetAsync(I.B.bucketCount, 0, sizeof(int) * (I.hashSize + 1)));
    kGridCount<<<pixBlocks, 256>>>(I.B, I.numPixels);
    bytes = I.tempBytes;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(I.temp, bytes, I.B.bucketCount, I.B.bucketStart,
                                             (int)I.hashSize + 1));
    kGridFill<<<pixBlocks, 256>>>(I.B, I.numPixels);

    CUDA_CHECK(cudaMemsetAsync(I.B.photonNext, 0, sizeof(int)));
    I.photons<<<I.photonBlocks, 128, I.sceneBytes>>>(I.B, I.pass, I.rs.photonsPerPass);
    kUpdate<<<pixBlocks, 256>>>(I.B, I.numPixels, I.rs.alpha);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(done));
    // Under Windows' WDDM driver model, queued work can wait in the driver until something
    // flushes it; a query hands it to the GPU right away.
    cudaEventQuery(done);
    ++I.pass;
    ++I.submitted;
}

void CudaRenderer::synchronize() { CUDA_CHECK(cudaDeviceSynchronize()); }

void CudaRenderer::requestPreview(int w, int h, float exposure) {
    Impl& I = *m_;
    if (I.previewPending || w <= 0 || h <= 0) return;
    const size_t bytes = (size_t)w * (size_t)h * 4;
    if (bytes > I.previewBytes) {  // first preview, or the window grew
        CUDA_CHECK(cudaFree(I.previewDev));
        CUDA_CHECK(cudaFreeHost(I.previewHost));
        I.previewDev = nullptr;
        I.previewHost = nullptr;
        I.previewBytes = 0;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&I.previewDev), bytes));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&I.previewHost), bytes, cudaHostAllocDefault));
        I.previewBytes = bytes;
    }
    const float invPasses = I.pass > 0 ? 1.0f / (float)I.pass : 0.0f;
    const double photons = photonsTraced();
    const float invPhotons = photons > 0.0 ? (float)(1.0 / photons) : 0.0f;
    const dim3 tile(16, 8);
    const dim3 tiles((w + tile.x - 1) / tile.x, (h + tile.y - 1) / tile.y);
    kPreview<<<tiles, tile>>>(I.B, I.W, I.H, w, h, invPasses, invPhotons, exposure, I.previewDev);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(I.previewHost, I.previewDev, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(I.previewDone));
    cudaEventQuery(I.previewDone);  // submit now (see renderPass)
    I.previewPending = true;
    I.previewW = w;
    I.previewH = h;
}

bool CudaRenderer::previewPending() const { return m_->previewPending; }

const uint8_t* CudaRenderer::finishedPreview(int& w, int& h) {
    Impl& I = *m_;
    if (!I.previewPending) return nullptr;
    const cudaError_t status = cudaEventQuery(I.previewDone);
    if (status == cudaErrorNotReady) return nullptr;
    CUDA_CHECK(status);
    I.previewPending = false;
    w = I.previewW;
    h = I.previewH;
    return I.previewHost;
}

int CudaRenderer::passes() const { return m_->pass; }
double CudaRenderer::photonsTraced() const { return (double)m_->pass * (double)m_->rs.photonsPerPass; }
int CudaRenderer::width() const { return m_->W; }
int CudaRenderer::height() const { return m_->H; }

void CudaRenderer::readImage(std::vector<uint8_t>& pixels, float exposure, bool bgra) {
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

void CudaRenderer::readRadiance(std::vector<float>& rgb) {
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

std::string CudaRenderer::deviceName() const {
    int device = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    return std::string(prop.name) + " (CUDA, compute " + std::to_string(prop.major) + "." +
           std::to_string(prop.minor) + ")";
}

// ---------------------------------------------------------------------------------------------
// Backend entry points (backends.h)
// ---------------------------------------------------------------------------------------------
bool cudaDeviceAvailable(std::string* why) {
    int count = 0;
    const cudaError_t e = cudaGetDeviceCount(&count);
    if (e == cudaSuccess && count > 0) return true;
    if (why) *why = e == cudaSuccess ? "the CUDA runtime found no GPU" : cudaGetErrorString(e);
    return false;
}

void listCudaDevices() {
    std::string why;
    if (!cudaDeviceAvailable(&why)) {
        std::printf("CUDA: no devices (%s)\n", why.c_str());
        return;
    }
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    std::printf("CUDA devices (the renderer uses the first; CUDA_VISIBLE_DEVICES picks another):\n");
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess)
            std::printf("  %s (compute %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor,
                        prop.multiProcessorCount);
    }
}

std::unique_ptr<Renderer> createCudaRenderer(const Scene& scene, const RenderSettings& settings) {
    return std::make_unique<CudaRenderer>(scene, settings);
}
