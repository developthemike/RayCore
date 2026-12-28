// SPPM renderer: OpenCL kernels (the OpenCL backend; renderer_opencl.cpp runs them).
//
// They follow the CUDA kernels in renderer.cu step for step, and a change to one belongs in the
// other. The comments there explain the method; the ones here cover what OpenCL does differently.
//
// The code is OpenCL C 1.2, so any OpenCL GPU can run it. The host enables faster paths where the
// device has the features for them:
//   RC_SUBGROUPS      sub-group collectives (cl_khr_subgroups, cl_intel_subgroups or OpenCL C 3.0's
//                     __opencl_c_subgroups): the lanes of a sub-group that need new photons take
//                     them with one atomic, as a CUDA warp does
//   RC_VOTE           sub_group_non_uniform_all (cl_khr_subgroup_non_uniform_vote): a sub-group
//                     skips a bounding group only when none of its rays comes near it, which
//                     keeps its lanes on the same primitive; without it each ray skips on its own
//   RC_FLOAT_ATOMICS  atomic float add (cl_ext_float_atomics) instead of a compare-and-swap loop
// It also passes the host's sizes of the structs they share (RC_SIZEOF_<struct>), and RC_TRANSLUCENT
// if the scene has scattering media or thin sheets (CUDA: the template argument kTranslucent). The
// code for them would slow the other scenes down by about a fifth, so those leave it out.
//
// Integer arithmetic is 32-bit only. Where the CUDA kernels use 64-bit integers (the sample
// sequences and the cell hash), the code here computes the same bits from 32-bit halves: many GPUs
// have no 64-bit integer ALU, and the emulation is slow, and on Intel's compiler sometimes wrong (a
// carry out of a 64-bit add has turned up as garbage in the high bits).

#ifndef RC_SUBGROUPS
#define RC_SUBGROUPS 0
#endif
#ifndef RC_VOTE
#define RC_VOTE 0
#endif
#ifndef RC_FLOAT_ATOMICS
#define RC_FLOAT_ATOMICS 0
#endif
#ifndef RC_TRANSLUCENT
#define RC_TRANSLUCENT 0
#endif
#if RC_SUBGROUPS && defined(cl_khr_subgroups)
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#define kPi 3.14159265358979323846f
#define kInvPi 0.31830988618379067154f
#define kInf 1e30f
#define kRayEps 2e-4f  // offset of new ray origins along the surface normal
#define kTMin 1e-6f
#define kLambdaMin 380.0f  // nm
#define kLambdaMax 730.0f

// ---------------------------------------------------------------------------------------------
// Data shared with the host (scene.h, gpu_data.h)
// ---------------------------------------------------------------------------------------------
typedef struct { float x, y, z; } Vec3;  // the host's vec3: 12 bytes, where a float3 takes 16
#define V3(a) ((float3)((a).x, (a).y, (a).z))

// PrimType and MatType (scene.h)
#define PRIM_SPHERE 0
#define PRIM_QUAD 1
#define PRIM_DISK 2
#define PRIM_QUADRIC 3
#define PRIM_BOUND 4
#define MAT_DIFFUSE 0
#define MAT_MIRROR 1
#define MAT_DIELECTRIC 2
#define MAT_EMISSIVE 3

typedef struct {
    int type, material, flip, skip;
    Vec3 p, u, v, w, n;
    float a, b, c, y0, y1, area;
} Primitive;

typedef struct {
    int type, checker, mediumFront, mediumBack;
    Vec3 albedo, albedo2, emission;
    float checkerSize, cosMax, cosInner, roughness;
    Vec3 transmission;
    float exitFront, exitBack;
} Material;

typedef struct {
    float ior, cauchyA, cauchyB;
    Vec3 sigmaA, sigmaS;
    int firstPrim, endPrim, inMesh;
} Medium;

typedef struct {
    int prim;
    float area, pmf, cdf;
    Vec3 Le;
    float cosMax, cosInner, sin2Max;
} Light;

typedef struct {
    Vec3 pos, forward, right, up, rightUnit, upUnit;
    float lensRadius, focusDist;
} GpuCamera;

typedef struct {
    GpuCamera cam;
    int numPrims, numLights;
    int width, height;
    int maxCameraDepth, maxPhotonDepth;
    float pixelAngle;
    float initialRadiusPx;
    Vec3 spectralNorm;
    uint seed;
    uint2 alpha[6];  // the host's 64-bit generators, as (low, high) words
    int sceneWords;
    int matOffset, mediaOffset, lightOffset;
    int numTris, numBvhNodes;
    int maxWalkSteps;
} Constants;

// Triangle meshes (gpu_data.h): GpuBvhNode is two float4s (lo, first | hi, count), GpuTriangle
// three (v0, material | e1 | e2) and GpuTriNormals three (n0 | n1 | n2).
#define kBvhMaxDepth 60

// A struct that differs from the host's fails the build here (negative array size), rather than
// misreading the scene.
#define RC_CHECK_SIZE(T) typedef char rc_size_check_##T[sizeof(T) == RC_SIZEOF_##T ? 1 : -1]
RC_CHECK_SIZE(Primitive);
RC_CHECK_SIZE(Material);
RC_CHECK_SIZE(Medium);
RC_CHECK_SIZE(Light);
RC_CHECK_SIZE(Constants);

// ---------------------------------------------------------------------------------------------
// Vector math, sampling, random numbers, colour (vecmath.h)
// ---------------------------------------------------------------------------------------------
static inline float3 unitv(float3 a) { return a * rsqrt(dot(a, a)); }
static inline float len3(float3 a) { return sqrt(dot(a, a)); }
static inline float luminance(float3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
static inline float sumComp(float3 a) { return a.x + a.y + a.z; }

static inline void makeBasis(float3 n, float3* t, float3* b) {
    const float s = copysign(1.0f, n.z);
    const float a = -1.0f / (s + n.z);
    const float c = n.x * n.y * a;
    *t = (float3)(1.0f + s * n.x * n.x * a, s * c, -s * n.x);
    *b = (float3)(c, s + n.y * n.y * a, -n.y);
}

static inline float3 sampleCosine(float3 n, float u1, float u2, float sin2Max) {
    const float s2 = u1 * sin2Max;
    const float r = sqrt(s2);
    const float phi = 2.0f * kPi * u2;
    float3 t, b;
    makeBasis(n, &t, &b);
    return t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(fmax(0.0f, 1.0f - s2));
}

static inline void sampleDisk(float u1, float u2, float* x, float* y) {
    const float a = 2.0f * u1 - 1.0f, b = 2.0f * u2 - 1.0f;
    if (a == 0.0f && b == 0.0f) {
        *x = *y = 0.0f;
        return;
    }
    float r, phi;
    if (fabs(a) > fabs(b)) {
        r = a;
        phi = (kPi / 4.0f) * (b / a);
    } else {
        r = b;
        phi = (kPi / 2.0f) - (kPi / 4.0f) * (a / b);
    }
    *x = r * cos(phi);
    *y = r * sin(phi);
}

static inline uint pcgHash(uint v) {
    const uint state = v * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

typedef struct { uint state; } Rng;  // PCG-RXS-M-XS 32-bit generator

static inline float rngNext(Rng* r) {
    r->state = r->state * 747796405u + 2891336453u;
    uint w = ((r->state >> ((r->state >> 28u) + 4u)) ^ r->state) * 277803737u;
    w = (w >> 22u) ^ w;
    return (float)(w >> 8) * (1.0f / 16777216.0f);
}

// Element n of a Kronecker (additive recurrence) sequence: the top 24 bits of
// n * alpha + (shiftHi << 32) mod 2^64, as a float in [0, 1). That sum's high word is all it needs.
static inline float kronecker(uint n, uint2 alpha, uint shiftHi) {
    const uint hi = mul_hi(n, alpha.x) + n * alpha.y + shiftHi;
    return (float)(hi >> 8) * (1.0f / 16777216.0f);
}

static inline float3 cieXYZ(float w) {
    float t1 = (w - 442.0f) * (w < 442.0f ? 0.0624f : 0.0374f);
    float t2 = (w - 599.8f) * (w < 599.8f ? 0.0264f : 0.0323f);
    const float t3 = (w - 501.1f) * (w < 501.1f ? 0.0490f : 0.0382f);
    const float x = 0.362f * exp(-0.5f * t1 * t1) + 1.056f * exp(-0.5f * t2 * t2) -
                    0.065f * exp(-0.5f * t3 * t3);
    t1 = (w - 568.8f) * (w < 568.8f ? 0.0213f : 0.0247f);
    t2 = (w - 530.9f) * (w < 530.9f ? 0.0613f : 0.0322f);
    const float y = 0.821f * exp(-0.5f * t1 * t1) + 0.286f * exp(-0.5f * t2 * t2);
    t1 = (w - 437.0f) * (w < 437.0f ? 0.0845f : 0.0278f);
    t2 = (w - 459.0f) * (w < 459.0f ? 0.0385f : 0.0725f);
    const float z = 1.217f * exp(-0.5f * t1 * t1) + 0.681f * exp(-0.5f * t2 * t2);
    return (float3)(x, y, z);
}

static inline float3 wavelengthToRGB(float w) {
    const float3 c = cieXYZ(w);
    const float3 rgb = (float3)(3.2404542f * c.x - 1.5371385f * c.y - 0.4985314f * c.z,
                                -0.9692660f * c.x + 1.8760108f * c.y + 0.0415560f * c.z,
                                0.0556434f * c.x - 0.2040259f * c.y + 1.0572252f * c.z);
    return fmax(rgb, (float3)(0.0f));
}

// ---------------------------------------------------------------------------------------------
// The scene in local memory (CUDA: shared memory)
// ---------------------------------------------------------------------------------------------
typedef struct {
    __local const Primitive* prims;
    __local const Material* mats;
    __local const Medium* media;
    __local const Light* lights;
    __constant Constants* k;
    __global const float4* nodes;    // triangle meshes, in global memory
    __global const float4* tris;
    __global const float4* normals;
} Scene;

// Every work-item of the work-group calls this before it touches the scene.
static inline Scene loadScene(__global const float4* tables, __local float4* s, __constant Constants* k,
                              __global const float4* nodes, __global const float4* tris,
                              __global const float4* normals) {
    const int tid = (int)(get_local_id(0) + get_local_size(0) * get_local_id(1));
    const int n = (int)(get_local_size(0) * get_local_size(1));
    for (int i = tid; i < k->sceneWords; i += n) s[i] = tables[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    Scene S;
    S.prims = (__local const Primitive*)s;
    S.mats = (__local const Material*)((__local const uchar*)s + k->matOffset);
    S.media = (__local const Medium*)((__local const uchar*)s + k->mediaOffset);
    S.lights = (__local const Light*)((__local const uchar*)s + k->lightOffset);
    S.k = k;
    S.nodes = nodes;
    S.tris = tris;
    S.normals = normals;
    return S;
}

// ---------------------------------------------------------------------------------------------
// Ray / surface intersection
// ---------------------------------------------------------------------------------------------
static inline float hitSphere(__local const Primitive* P, float3 o, float3 d, float tMax) {
    const float3 f = o - V3(P->p);
    const float b = dot(f, d);
    const float3 perp = f - d * b;
    const float r2 = P->a * P->a;
    const float disc = r2 - dot(perp, perp);
    if (disc < 0.0f) return kInf;
    const float c = dot(f, f) - r2;
    const float q = -b - copysign(sqrt(disc), b);
    float t0 = c / q, t1 = q;
    if (t0 > t1) {
        const float tmp = t0;
        t0 = t1;
        t1 = tmp;
    }
    if (t0 > kTMin && t0 < tMax) return t0;
    if (t1 > kTMin && t1 < tMax) return t1;
    return kInf;
}

static inline float hitQuad(__local const Primitive* P, float3 o, float3 d, float tMax) {
    const float3 n = V3(P->n), corner = V3(P->p);
    const float denom = dot(n, d);
    if (fabs(denom) < 1e-12f) return kInf;
    const float t = dot(n, corner - o) / denom;
    if (!(t > kTMin && t < tMax)) return kInf;
    const float3 h = o + d * t - corner;
    const float3 w = V3(P->w);
    const float a = dot(w, cross(h, V3(P->v)));
    if (a < 0.0f || a > 1.0f) return kInf;
    const float b = dot(w, cross(V3(P->u), h));
    if (b < 0.0f || b > 1.0f) return kInf;
    return t;
}

static inline float hitDisk(__local const Primitive* P, float3 o, float3 d, float tMax) {
    const float3 n = V3(P->u), centre = V3(P->p);
    const float denom = dot(n, d);
    if (fabs(denom) < 1e-12f) return kInf;
    const float t = dot(n, centre - o) / denom;
    if (!(t > kTMin && t < tMax)) return kInf;
    const float3 h = o + d * t - centre;
    const float r2 = dot(h, h);
    if (r2 < P->a * P->a || r2 > P->b * P->b) return kInf;
    return t;
}

// Surface of revolution x^2 + z^2 = a y^2 + b y + c in the local frame (u, v, w) centred at p,
// clipped to y0 <= y <= y1.
static inline float hitQuadric(__local const Primitive* P, float3 o, float3 d, float tMax) {
    const float3 centre = V3(P->p), ax = V3(P->u), ay = V3(P->v), az = V3(P->w);
    const float ts = dot(centre - o, d);
    const float3 f = o + d * ts - centre;
    const float ox = dot(f, ax), oy = dot(f, ay), oz = dot(f, az);
    const float dx = dot(d, ax), dy = dot(d, ay), dz = dot(d, az);
    const float A = dx * dx + dz * dz - P->a * dy * dy;
    const float hb = ox * dx + oz * dz - (P->a * oy + 0.5f * P->b) * dy;
    const float C = ox * ox + oz * oz - ((P->a * oy + P->b) * oy + P->c);
    float t0, t1;
    if (fabs(A) < 1e-9f) {
        if (fabs(hb) < 1e-12f) return kInf;
        t0 = t1 = -0.5f * C / hb;
    } else {
        const float disc = hb * hb - A * C;
        if (disc < 0.0f) return kInf;
        const float q = -(hb + copysign(sqrt(disc), hb));
        t0 = q / A;
        t1 = (q != 0.0f) ? C / q : t0;
        if (t0 > t1) {
            const float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
    }
    float y = oy + t0 * dy, t = ts + t0;
    if (t > kTMin && t < tMax && y >= P->y0 && y <= P->y1) return t;
    y = oy + t1 * dy;
    t = ts + t1;
    if (t > kTMin && t < tMax && y >= P->y0 && y <= P->y1) return t;
    return kInf;
}

static inline bool hitBound(__local const Primitive* P, float3 o, float3 d, float tMax) {
    const float3 f = o - V3(P->p);
    const float r2 = P->a * P->a;
    const float c = dot(f, f) - r2;
    if (c <= 0.0f) return true;
    const float b = dot(f, d);
    if (b >= 0.0f) return false;
    const float3 perp = f - d * b;
    const float disc = r2 - dot(perp, perp);
    if (disc < 0.0f) return false;
    return c < tMax * (sqrt(disc) - b);
}

static inline float intersectPrim(__local const Primitive* P, float3 o, float3 d, float tMax) {
    switch (P->type) {
        case PRIM_SPHERE: return hitSphere(P, o, d, tMax);
        case PRIM_QUAD: return hitQuad(P, o, d, tMax);
        case PRIM_DISK: return hitDisk(P, o, d, tMax);
        default: return hitQuadric(P, o, d, tMax);
    }
}

static inline float3 surfaceNormal(__local const Primitive* P, float3 hp) {
    float3 n;
    switch (P->type) {
        case PRIM_SPHERE: n = unitv(hp - V3(P->p)); break;
        case PRIM_QUAD: n = V3(P->n); break;
        case PRIM_DISK: n = V3(P->u); break;
        default: {
            const float3 f = hp - V3(P->p), ay = V3(P->v);
            const float y = dot(f, ay);
            n = unitv(f - ay * (y + P->a * y + 0.5f * P->b));
        }
    }
    return P->flip ? -n : n;
}

// Skip a bounding group only when no ray of the sub-group comes near it (CUDA: the whole warp
// agrees). Without sub-group votes each ray decides alone, which gives the same hits.
#if RC_VOTE
#define SKIP_GROUP(miss) sub_group_non_uniform_all(miss)
#else
#define SKIP_GROUP(miss) (miss)
#endif

static inline float boxEntry(float4 lo, float4 hi, float3 o, float3 inv, float tMax) {
    const float3 t0 = (lo.xyz - o) * inv, t1 = (hi.xyz - o) * inv;
    const float3 a = fmin(t0, t1), b = fmax(t0, t1);
    const float tNear = fmax(fmax(a.x, a.y), fmax(a.z, 0.0f));
    const float tFar = fmin(fmin(b.x, b.y), fmin(b.z, tMax));
    return tNear <= tFar ? tNear : kInf;
}

static inline float safeInverse(float x) { return 1.0f / (fabs(x) > 1e-20f ? x : copysign(1e-20f, x)); }

static inline float hitTriangle(const Scene* S, int tri, float3 o, float3 d, float tMax) {
    const float4 a = S->tris[3 * tri], b = S->tris[3 * tri + 1], c = S->tris[3 * tri + 2];
    const float3 e1 = b.xyz, e2 = c.xyz;
    const float3 pv = cross(d, e2);
    const float det = dot(e1, pv);
    if (fabs(det) < 1e-30f) return kInf;
    const float inv = 1.0f / det;
    const float3 s = o - a.xyz;
    const float u = dot(s, pv) * inv;
    if (u < 0.0f || u > 1.0f) return kInf;
    const float3 q = cross(s, e1);
    const float v = dot(d, q) * inv;
    if (v < 0.0f || u + v > 1.0f) return kInf;
    const float t = dot(e2, q) * inv;
    return t > kTMin && t < tMax ? t : kInf;
}

// CUDA: traceMesh<kAnyHit>.
static int traceMesh(const Scene* S, float3 o, float3 d, float* tMax, bool anyHit) {
    const float3 inv = (float3)(safeInverse(d.x), safeInverse(d.y), safeInverse(d.z));
    __global const float4* nodes = S->nodes;
    if (boxEntry(nodes[0], nodes[1], o, inv, *tMax) == kInf) return -1;
    int stack[kBvhMaxDepth + 4];
    int sp = 0, node = 0, hit = -1;
    for (;;) {
        const int first = as_int(nodes[2 * node].w);
        const int count = as_int(nodes[2 * node + 1].w);
        if (count > 0) {
            for (int i = first; i < first + count; ++i) {
                const float t = hitTriangle(S, i, o, d, *tMax);
                if (t < *tMax) {
                    *tMax = t;
                    hit = i;
                    if (anyHit) return hit;
                }
            }
        } else {
            const float t0 = boxEntry(nodes[2 * first], nodes[2 * first + 1], o, inv, *tMax);
            const float t1 = boxEntry(nodes[2 * first + 2], nodes[2 * first + 3], o, inv, *tMax);
            if (t0 < kInf || t1 < kInf) {
                if (t0 < kInf && t1 < kInf) stack[sp++] = t0 <= t1 ? first + 1 : first;
                node = t0 <= t1 ? first : first + 1;
                continue;
            }
        }
        if (sp == 0) break;
        node = stack[--sp];
    }
    return hit;
}

// A hit on triangle t is reported as prim = -2 - t (see surfaceAt).
static inline bool traceClosest(const Scene* S, float3 o, float3 d, float* tHit, int* prim) {
    float tBest = kInf;
    int best = -1;
    const int n = S->k->numPrims;
    for (int i = 0; i < n; ++i) {
        __local const Primitive* P = S->prims + i;
        if (P->type == PRIM_BOUND) {
            const bool miss = !hitBound(P, o, d, tBest);
            if (SKIP_GROUP(miss)) i += P->skip;
            continue;
        }
        const float t = intersectPrim(P, o, d, tBest);
        if (t < tBest) {
            tBest = t;
            best = i;
        }
    }
    if (S->k->numTris > 0) {
        const int tri = traceMesh(S, o, d, &tBest, false);
        if (tri >= 0) best = -2 - tri;
    }
    *tHit = tBest;
    *prim = best;
    return best != -1;
}

static inline bool occluded(const Scene* S, float3 o, float3 d, float tMax) {
    const int n = S->k->numPrims;
    for (int i = 0; i < n; ++i) {
        __local const Primitive* P = S->prims + i;
        if (P->type == PRIM_BOUND) {
            const bool miss = !hitBound(P, o, d, tMax);
            if (SKIP_GROUP(miss)) i += P->skip;
            continue;
        }
        if (intersectPrim(P, o, d, tMax) < tMax) return true;
    }
    return S->k->numTris > 0 && traceMesh(S, o, d, &tMax, true) >= 0;
}

static inline bool surfaceWithin(const Scene* S, __local const Medium* m, float3 o, float3 d, float reach) {
    for (int i = m->firstPrim; i < m->endPrim; ++i) {
        __local const Primitive* P = S->prims + i;
        if (P->type == PRIM_BOUND) {
            if (!hitBound(P, o, d, reach)) i += P->skip;
            continue;
        }
        if (intersectPrim(P, o, d, reach) < reach) return true;
    }
    return m->inMesh && traceMesh(S, o, d, &reach, true) >= 0;
}

// Material, geometric normal *n and shading normal *ns at p on the surface traceClosest found.
static inline int surfaceAt(const Scene* S, int prim, float3 p, float3* n, float3* ns) {
    if (prim >= 0) {
        __local const Primitive* P = S->prims + prim;
        *n = *ns = surfaceNormal(P, p);
        return P->material;
    }
    const int tri = -2 - prim;
    const float4 a = S->tris[3 * tri], b = S->tris[3 * tri + 1], c = S->tris[3 * tri + 2];
    const float3 e1 = b.xyz, e2 = c.xyz;
    const float3 g = cross(e1, e2);
    const float g2 = dot(g, g);
    *n = g * rsqrt(g2);
    const float3 s = p - a.xyz;
    const float u = dot(cross(s, e2), g) / g2, v = dot(cross(e1, s), g) / g2;
    const float3 m = S->normals[3 * tri].xyz * (1.0f - u - v) + S->normals[3 * tri + 1].xyz * u +
                     S->normals[3 * tri + 2].xyz * v;
    const float m2 = dot(m, m);
    *ns = m2 > 0.0f ? m * rsqrt(m2) : *n;
    if (dot(*ns, *n) <= 0.0f) *ns = *n;
    return as_int(a.w);
}

// ---------------------------------------------------------------------------------------------
// Materials and lights
// ---------------------------------------------------------------------------------------------
static inline float3 albedoAt(__local const Material* M, float3 p) {
    if (M->checker) {
        const int cx = (int)floor(p.x / M->checkerSize);
        const int cz = (int)floor(p.z / M->checkerSize);
        if ((cx + cz) & 1) return V3(M->albedo2);
    }
    return V3(M->albedo);
}

static inline int mediumOn(__local const Material* M, bool front) {
    return front ? M->mediumFront : M->mediumBack;
}

static inline bool scatters(__local const Medium* m) {
    return RC_TRANSLUCENT && (m->sigmaS.x > 0.0f || m->sigmaS.y > 0.0f || m->sigmaS.z > 0.0f);
}

// The share of light a diffuse surface passes to its other side (0 unless it is a thin sheet).
static inline float3 transmissionOf(__local const Material* M) {
    return RC_TRANSLUCENT ? V3(M->transmission) : (float3)(0.0f);
}

static inline float3 extinction(__local const Medium* m) { return V3(m->sigmaA) + V3(m->sigmaS); }

static inline void attenuate(__local const Medium* m, float t, float3* beta) {
    const float3 s = extinction(m);
    if (s.x > 0.0f || s.y > 0.0f || s.z > 0.0f) *beta *= exp(-(s * t));
}

static inline float iorAt(__local const Medium* m, float lambda) {
    if (lambda > 0.0f && m->cauchyB > 0.0f) {
        const float l = lambda * 1e-3f;
        return m->cauchyA + m->cauchyB / (l * l);
    }
    return m->ior;
}

// Smooth dielectric interface. radiance = true for camera paths (CUDA: the template argument).
// nf: geometric normal on the side the ray came from; sf: shading normal on that side. Returns the
// share of light that is refracted; *medium receives the medium the path goes on in.
static inline float scatterDielectric(const Scene* S, __local const Material* M, bool front, float3 p,
                                      float3 nf, float3 sf, float3* o, float3* d, float3* beta,
                                      float* lambda, int* medium, Rng* rng, bool radiance) {
    __local const Medium* mi = S->media + mediumOn(M, front);
    __local const Medium* mt = S->media + mediumOn(M, !front);
    if (*lambda == 0.0f && (mi->cauchyB > 0.0f || mt->cauchyB > 0.0f)) {
        *lambda = kLambdaMin + rngNext(rng) * (kLambdaMax - kLambdaMin);
        *beta *= wavelengthToRGB(*lambda) * V3(S->k->spectralNorm);
    }
    const float etaI = iorAt(mi, *lambda), etaT = iorAt(mt, *lambda);
    const float eta = etaI / etaT;
    const float3 s = dot(*d, sf) < 0.0f ? sf : nf;  // a shading normal facing away from d is no use
    const float cosI = -dot(*d, s);
    const float sin2T = eta * eta * fmax(0.0f, 1.0f - cosI * cosI);
    float F = 1.0f, cosT = 0.0f;  // total internal reflection unless proven otherwise
    if (sin2T < 1.0f) {
        cosT = sqrt(1.0f - sin2T);
        const float rs = (etaI * cosI - etaT * cosT) / (etaI * cosI + etaT * cosT);
        const float rp = (etaT * cosI - etaI * cosT) / (etaT * cosI + etaI * cosT);
        F = 0.5f * (rs * rs + rp * rp);
    }
    if (rngNext(rng) < F) {
        *d = unitv(*d + s * (2.0f * cosI));
        *o = p + nf * kRayEps;
        *medium = mediumOn(M, front);
    } else {
        *d = unitv(*d * eta + s * (eta * cosI - cosT));
        *o = p - nf * kRayEps;
        *medium = mediumOn(M, !front);
        if (radiance) *beta *= eta * eta;
    }
    return 1.0f - F;
}

// Scattering media: the random walk of a photon.
typedef struct {
    int medium;  // the medium the photon is in
    int steps;   // of its walk there: 0 until its first collision
} Walk;

static inline float collisionDistance(__local const Medium* m, float3 beta, Rng* rng) {
    const float3 s = extinction(m);
    const float u = rngNext(rng) * sumComp(beta);
    const float c = u < beta.x ? s.x : u < beta.x + beta.y ? s.y : s.z;
    return c > 0.0f ? -log(1.0f - rngNext(rng)) / c : kInf;
}

static inline void passThrough(__local const Medium* m, float t, float3* beta) {
    const float3 b = *beta * exp(-(extinction(m) * t));
    *beta = b * (sumComp(*beta) / fmax(sumComp(b), 1e-30f));
}

static inline bool collide(__local const Medium* m, float t, float3* o, float3* d, float3* beta, Rng* rng) {
    const float3 b = *beta * exp(-(extinction(m) * t));
    const float3 bNew = b * V3(m->sigmaS);
    const float scattered = sumComp(bNew);
    if (scattered < 1e-30f || rngNext(rng) * dot(b, extinction(m)) >= scattered) return false;
    *beta = bNew * (sumComp(*beta) / scattered);
    *o += *d * t;
    const float z = 1.0f - 2.0f * rngNext(rng);
    const float phi = 2.0f * kPi * rngNext(rng);
    const float r = sqrt(fmax(0.0f, 1.0f - z * z));
    *d = (float3)(r * cos(phi), r * sin(phi), z);
    return true;
}

static inline float ggxD(float a, float c) {
    const float a2 = a * a;
    const float k = c * c * (a2 - 1.0f) + 1.0f;
    return a2 / (kPi * k * k);
}

static inline float ggxG1(float a, float c) {
    return 2.0f / (1.0f + sqrt(1.0f + a * a * (1.0f - c * c) / (c * c)));
}

static inline bool reflectMetal(__local const Material* M, float3 p, float3 nf, float3 sf, float3* o,
                                float3* d, float3* beta, float* pdf, Rng* rng) {
    const float3 wi = -*d;
    float3 m = sf;
    const float a = M->roughness;
    if (a > 0.0f) {
        const float u1 = rngNext(rng);
        const float u2 = rngNext(rng);
        const float tan2 = a * a * u1 / fmax(1.0f - u1, 1e-7f);
        const float cosT = rsqrt(1.0f + tan2);
        const float sinT = sqrt(fmax(0.0f, 1.0f - cosT * cosT));
        const float phi = 2.0f * kPi * u2;
        float3 t, b;
        makeBasis(sf, &t, &b);
        m = t * (sinT * cos(phi)) + b * (sinT * sin(phi)) + sf * cosT;
    }
    const float im = dot(wi, m);
    const float3 wo = m * (2.0f * im) - wi;
    const float in = dot(wi, sf), on = dot(wo, sf);
    if (im <= 0.0f || in <= 0.0f || on <= 0.0f || dot(wo, nf) <= 0.0f) return false;
    float w = 1.0f;
    *pdf = 0.0f;
    if (a > 0.0f) {
        const float mn = dot(m, sf);
        w = ggxG1(a, in) * ggxG1(a, on) * im / (in * mn);
        *pdf = ggxD(a, mn) * mn / (4.0f * im);
    }
    *d = unitv(wo);
    *o = p + nf * kRayEps;
    *beta *= V3(M->albedo) * w;
    return true;
}

static inline float spotFalloff(float cosTheta, float cosMax, float cosInner) {
    if (cosTheta <= cosMax) return 0.0f;
    if (cosTheta >= cosInner) return 1.0f;
    const float t = (cosTheta - cosMax) / (cosInner - cosMax);
    return t * t * (3.0f - 2.0f * t);
}

static inline int selectLight(const Scene* S, float u) {
    int i = 0;
    while (i < S->k->numLights - 1 && u >= S->lights[i].cdf) ++i;
    return i;
}

static inline void sampleLightSurface(__local const Primitive* Q, float u1, float u2, float3* pos,
                                      float3* n) {
    if (Q->type == PRIM_QUAD) {
        *pos = V3(Q->p) + V3(Q->u) * u1 + V3(Q->v) * u2;
        *n = V3(Q->n);
        return;
    }
    const float phi = 2.0f * kPi * u2;
    const float cp = cos(phi), sp = sin(phi);
    if (Q->type == PRIM_SPHERE) {
        const float z = 1.0f - 2.0f * u1;
        const float r = sqrt(fmax(0.0f, 1.0f - z * z));
        *n = (float3)(r * cp, r * sp, z);
        *pos = V3(Q->p) + *n * Q->a;
    } else {
        *n = V3(Q->u) * cp + V3(Q->w) * sp;
        *pos = V3(Q->p) + *n * sqrt(Q->c) + V3(Q->v) * (Q->y0 + u1 * (Q->y1 - Q->y0));
    }
    if (Q->flip) *n = -*n;
}

static inline bool shadowed(const Scene* S, float3 p, float3 nf, float3 lp, float3 ln) {
    const float3 o = p + nf * kRayEps;
    const float3 s = lp + ln * kRayEps - o;
    const float l = len3(s);
    return occluded(S, o, s * (1.0f / l), l);
}

static float3 directLight(const Scene* S, int medium, float3 p, float3 nf, float3 sf, float uSel, float u1,
                          float u2) {
    __local const Light* L = S->lights + selectLight(S, uSel);
    float3 lp, ln;
    sampleLightSurface(S->prims + L->prim, u1, u2, &lp, &ln);
    float3 wi = lp - p;
    const float dist2 = dot(wi, wi);
    if (dist2 < 1e-10f) return (float3)(0.0f);
    const float dist = sqrt(dist2);
    wi = wi * (1.0f / dist);
    const float cosS = dot(wi, sf);
    const float cosL = -dot(wi, ln);
    if (cosS <= 0.0f || dot(wi, nf) <= 0.0f || cosL <= L->cosMax) return (float3)(0.0f);
    if (shadowed(S, p, nf, lp, ln)) return (float3)(0.0f);
    const float falloff = spotFalloff(cosL, L->cosMax, L->cosInner);
    float3 light = V3(L->Le) * (falloff * cosS * cosL * L->area / (dist2 * L->pmf));
    attenuate(S->media + medium, dist, &light);
    return light;
}

static inline float lightPdf(const Scene* S, int prim, float dist, float cosL) {
    for (int i = 0; i < S->k->numLights; ++i) {
        __local const Light* L = S->lights + i;
        if (L->prim == prim) return L->pmf * dist * dist / (L->area * cosL);
    }
    return 0.0f;
}

static float3 glossyDirect(const Scene* S, __local const Material* M, int medium, float3 p, float3 nf,
                           float3 sf, float3 wo, Rng* rng) {
    __local const Light* L = S->lights + selectLight(S, rngNext(rng));
    const float u1 = rngNext(rng);
    const float u2 = rngNext(rng);
    float3 lp, ln;
    sampleLightSurface(S->prims + L->prim, u1, u2, &lp, &ln);
    float3 wi = lp - p;
    const float dist2 = dot(wi, wi);
    if (dist2 < 1e-10f) return (float3)(0.0f);
    const float dist = sqrt(dist2);
    wi = wi * (1.0f / dist);
    const float cosI = dot(wi, sf), cosO = dot(wo, sf), cosL = -dot(wi, ln);
    if (cosI <= 0.0f || cosO <= 0.0f || dot(wi, nf) <= 0.0f || cosL <= L->cosMax) return (float3)(0.0f);
    const float3 h = unitv(wi + wo);
    const float hn = dot(h, sf);
    if (hn <= 0.0f) return (float3)(0.0f);
    const float a = M->roughness;
    const float D = ggxD(a, hn);
    const float f = D * ggxG1(a, cosI) * ggxG1(a, cosO) / (4.0f * cosI * cosO);
    if (!(f > 0.0f)) return (float3)(0.0f);
    if (shadowed(S, p, nf, lp, ln)) return (float3)(0.0f);
    const float pdfLight = L->pmf * dist2 / (L->area * cosL);
    const float pdfBrdf = D * hn / (4.0f * dot(wi, h));
    const float mis = pdfLight * pdfLight / (pdfLight * pdfLight + pdfBrdf * pdfBrdf);
    const float falloff = spotFalloff(cosL, L->cosMax, L->cosInner);
    float3 light = V3(M->albedo) * V3(L->Le) * (falloff * f * cosI * mis / pdfLight);
    attenuate(S->media + medium, dist, &light);
    return light;
}

// ---------------------------------------------------------------------------------------------
// Hash grid
// ---------------------------------------------------------------------------------------------
// a * b mod 2^64, the 64-bit values held as (low, high) words.
static inline uint2 mul64(uint2 a, uint2 b) {
    return (uint2)(a.x * b.x, mul_hi(a.x, b.x) + a.x * b.y + a.y * b.x);
}

// The CUDA kernels' cellHash(cellKey(x, y, z)): the 64-bit key x | y << 21 | z << 42 (21 bits
// each, offset by 2^20) through MurmurHash3's 64-bit finalizer, low word.
static inline uint cellHash(int x, int y, int z) {
    const uint X = (uint)(x + (1 << 20)) & 0x1FFFFFu;
    const uint Y = (uint)(y + (1 << 20)) & 0x1FFFFFu;
    const uint Z = (uint)(z + (1 << 20)) & 0x1FFFFFu;
    uint2 k = (uint2)(X | (Y << 21), (Y >> 11) | (Z << 10));
    k.x ^= k.y >> 1;  // k ^= k >> 33
    k = mul64(k, (uint2)(0xed558ccdu, 0xff51afd7u));
    k.x ^= k.y >> 1;
    k = mul64(k, (uint2)(0x1a85ec53u, 0xc4ceb9feu));
    k.x ^= k.y >> 1;
    return k.x;
}

static inline uint cellBucket(uint hashMask, int x, int y, int z) {
    const uint inBlock = (uint)((x & 3) | ((y & 3) << 2) | ((z & 3) << 4));
    return ((cellHash(x >> 2, y >> 2, z >> 2) << 6) | inBlock) & hashMask;
}

static inline float gridInvCell(__global const float* maxRadius) { return 0.5f / *maxRadius; }

// First cell (lx, ly, lz) overlapped by the visible point's gather sphere, and whether it reaches
// into the next cell along each axis (bit 0: x, 1: y, 2: z).
static inline int cellSpan(float4 vp, float inv, int* lx, int* ly, int* lz) {
    const float r = sqrt(vp.w);
    int span = 0;
    *lx = (int)floor((vp.x - r) * inv);
    if ((int)floor((vp.x + r) * inv) > *lx) span |= 1;
    *ly = (int)floor((vp.y - r) * inv);
    if ((int)floor((vp.y + r) * inv) > *ly) span |= 2;
    *lz = (int)floor((vp.z - r) * inv);
    if ((int)floor((vp.z + r) * inv) > *lz) span |= 4;
    return span;
}

static inline bool spanCell(int span, int k) { return (k & ~span) == 0; }

static inline uint spanBucket(uint hashMask, int lx, int ly, int lz, int k) {
    return cellBucket(hashMask, lx + (k & 1), ly + ((k >> 1) & 1), lz + (k >> 2));
}

#if RC_FLOAT_ATOMICS
static inline void atomicAddF(volatile __global float* p, float v) {
    atomic_fetch_add_explicit((volatile __global atomic_float*)p, v, memory_order_relaxed,
                              memory_scope_device);
}
#else
static inline void atomicAddF(volatile __global float* p, float v) {
    uint seen = as_uint(*p);
    for (;;) {
        const uint was = atomic_cmpxchg((volatile __global uint*)p, seen, as_uint(as_float(seen) + v));
        if (was == seen) return;
        seen = was;
    }
}
#endif

static inline void atomicAddFloat4(__global float4* a, float4 v) {
    volatile __global float* f = (volatile __global float*)a;
    atomicAddF(f + 0, v.x);
    atomicAddF(f + 1, v.y);
    atomicAddF(f + 2, v.z);
    atomicAddF(f + 3, v.w);
}

typedef struct {
    __global const int* bucketStart;
    __global const float4* entryPos;
    __global const int* entryVp;
    __global const float4* vpNrm;
    __global float4* phi;
    uint hashMask;
    float invCell;
} Grid;

// What a visible point gathers, in vpNrm's w: the light arriving at a diffuse surface, or the light
// leaving a scattering medium.
#define GATHER_ARRIVING 0.0f
#define GATHER_LEAVING 1.0f

static inline void depositPhoton(const Grid* G, float3 p, float3 wi, float3 power, float gather) {
    const int cx = (int)floor(p.x * G->invCell);
    const int cy = (int)floor(p.y * G->invCell);
    const int cz = (int)floor(p.z * G->invCell);
    const uint h = cellBucket(G->hashMask, cx, cy, cz);
    const int begin = G->bucketStart[h], end = G->bucketStart[h + 1];
    for (int j = begin; j < end; ++j) {
        const float4 e = G->entryPos[j];
        const float dx = e.x - p.x, dy = e.y - p.y, dz = e.z - p.z;
        if (dx * dx + dy * dy + dz * dz > e.w) continue;
        const int tagged = G->entryVp[j];
        int lx, ly, lz;
        cellSpan(e, G->invCell, &lx, &ly, &lz);  // the point's first cell, exactly as kGridFill found it
        const int ox = cx - lx, oy = cy - ly, oz = cz - lz;
        if ((uint)(ox | oy | oz) > 1u || (tagged & 7) != (ox | (oy << 1) | (oz << 2))) continue;
        const int vp = tagged >> 3;
        const float4 n = G->vpNrm[vp];
        if (n.w != gather) continue;
        if (n.x * wi.x + n.y * wi.y + n.z * wi.z <= 0.0f) continue;  // arrived from behind
        atomicAddFloat4(G->phi + vp, (float4)(power, 1.0f));
    }
}

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------
static inline void cameraRay(__constant Constants* k, float px, float py, float lu, float lv,
                             float3* o, float3* d) {
    const float sx = 2.0f * px / (float)k->width - 1.0f;
    const float sy = 1.0f - 2.0f * py / (float)k->height;
    const float3 pos = V3(k->cam.pos), fwd = V3(k->cam.forward);
    *d = unitv(fwd + V3(k->cam.right) * sx + V3(k->cam.up) * sy);
    *o = pos;
    if (k->cam.lensRadius > 0.0f) {  // thin lens depth of field
        float dx, dy;
        sampleDisk(lu, lv, &dx, &dy);
        const float3 focus = pos + *d * (k->cam.focusDist / dot(*d, fwd));
        *o = pos + (V3(k->cam.rightUnit) * dx + V3(k->cam.upUnit) * dy) * k->cam.lensRadius;
        *d = unitv(focus - *o);
    }
}

// Dimension 'dim' of the pixel's randomly shifted low-discrepancy sequence over passes.
static inline float pixelSample(__constant Constants* k, int pass, uint pixSeed, int dim) {
    return kronecker((uint)pass, k->alpha[dim], pcgHash(pixSeed + 0x68E31DA4u * (uint)(dim + 1)));
}

// 1) Camera pass.
__kernel __attribute__((reqd_work_group_size(16, 8, 1)))
void kCamera(__global const float4* tables, __local float4* sceneLocal, __constant Constants* k,
             __global const float4* bvhNodes, __global const float4* tris,
             __global const float4* triNormals, __global float4* ldSum, __global float* radius,
             __global float4* vpPos, __global float4* vpNrm, __global float4* vpW, int pass) {
    const Scene scene = loadScene(tables, sceneLocal, k, bvhNodes, tris, triNormals);
    const Scene* S = &scene;
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= k->width || y >= k->height) return;
    const int pix = y * k->width + x;

    const uint pixSeed = pcgHash((uint)pix * 0x9E3779B9u ^ k->seed);
    Rng rng;
    rng.state = pcgHash(pixSeed ^ pcgHash((uint)pass * 0x85EBCA6Bu + 0x2545F491u));

    float3 o, d;
    cameraRay(k, (float)x + pixelSample(k, pass, pixSeed, 0), (float)y + pixelSample(k, pass, pixSeed, 1),
              pixelSample(k, pass, pixSeed, 2), pixelSample(k, pass, pixSeed, 3), &o, &d);

    float3 beta = (float3)(1.0f), L = (float3)(0.0f);
    float lambda = 0.0f, pathLen = 0.0f;
    float misPdf = 0.0f;  // direction pdf of the last bounce if it was off rough metal, else 0
    bool found = false;   // the visible point: its position, normal, weight, distance and GATHER_*
    float3 vp = (float3)(0.0f), vpN = (float3)(0.0f), vpBeta = (float3)(0.0f);
    float vpDist = 0.0f, vpGather = GATHER_ARRIVING;
    bool entered = false;  // the path has just entered a scattering medium, at vp

    for (int depth = 0; depth < k->maxCameraDepth; ++depth) {
        float t;
        int prim;
        if (!traceClosest(S, o, d, &t, &prim)) break;
        const float3 p = o + d * t;
        float3 n, ns;
        __local const Material* M = S->mats + surfaceAt(S, prim, p, &n, &ns);
        const bool front = dot(d, n) < 0.0f;
        float3 nf = front ? n : -n;
        float3 sf = front ? ns : -ns;
        int medium = mediumOn(M, front);
        if (entered) {
            const float3 through = exp(-(extinction(S->media + medium) * t));
            const float q = fmax(1.0f - sumComp(through) * (1.0f / 3.0f), 0.25f);
            if (rngNext(&rng) < q) {
                vpBeta *= 1.0f / q;
                found = true;
                break;
            }
            beta *= 1.0f / (1.0f - q);
            entered = false;
        }
        pathLen += t;
        attenuate(S->media + medium, t, &beta);

        if (M->type == MAT_EMISSIVE) {
            if (front) {
                const float cosL = -dot(d, n);
                float w = 1.0f;
                if (misPdf > 0.0f) {  // also reachable by glossyDirect at the previous vertex
                    const float pl = lightPdf(S, prim, t, cosL);
                    w = misPdf * misPdf / (misPdf * misPdf + pl * pl);
                }
                L += beta * V3(M->emission) * (spotFalloff(cosL, M->cosMax, M->cosInner) * w);
            }
            break;
        }
        if (M->type == MAT_DIFFUSE) {
            float3 f = albedoAt(M, p) * kInvPi;
            const float3 ft = transmissionOf(M) * kInvPi;
            const float share = luminance(ft);
            if (share > 0.0f) {
                const float q = share / (share + luminance(f));
                if (rngNext(&rng) < q) {
                    f = ft * (1.0f / q);
                    nf = -nf;
                    sf = -sf;
                    medium = mediumOn(M, !front);
                } else {
                    f *= 1.0f / (1.0f - q);
                }
            }
            const float uSel = rngNext(&rng);
            L += beta * f * directLight(S, medium, p, nf, sf, uSel, pixelSample(k, pass, pixSeed, 4),
                                        pixelSample(k, pass, pixSeed, 5));
            vp = p;
            vpN = nf;
            vpBeta = beta * f;
            vpDist = pathLen;
            vpGather = GATHER_ARRIVING;
            found = true;
            break;
        }
        if (M->type == MAT_MIRROR) {
            if (M->roughness > 0.0f) L += beta * glossyDirect(S, M, medium, p, nf, sf, -d, &rng);
            if (!reflectMetal(M, p, nf, sf, &o, &d, &beta, &misPdf, &rng)) break;
        } else {
            misPdf = 0.0f;
            const float3 betaIn = beta;
            int next;
            scatterDielectric(S, M, front, p, nf, sf, &o, &d, &beta, &lambda, &next, &rng, true);
            if (next != medium && scatters(S->media + next)) {
                vp = p;
                vpN = nf;
                vpBeta = betaIn * (front ? M->exitFront : M->exitBack);
                vpDist = pathLen;
                vpGather = GATHER_LEAVING;
                entered = true;
            }
        }
    }

    float4 pos = (float4)(0.0f, 0.0f, 0.0f, -1.0f);
    if (found) {
        float r = radius[pix];
        if (r <= 0.0f) {  // first visible point of this pixel: radius ~ pixel footprint
            r = fmax(k->initialRadiusPx * k->pixelAngle * vpDist, 1e-5f);
            radius[pix] = r;
        }
        pos = (float4)(vp, r * r);
        vpNrm[pix] = (float4)(vpN, vpGather);
        vpW[pix] = (float4)(vpBeta, 0.0f);
    }
    vpPos[pix] = pos;
    const float4 acc = ldSum[pix];
    ldSum[pix] = (float4)(acc.x + L.x, acc.y + L.y, acc.z + L.z, 0.0f);
}

// The work-group size of the reduction and scan kernels.
#define RC_WG 256

// Largest gather radius, for the grid cell size (CUDA: CUB's DeviceReduce::Max). Radii are never
// negative, so their bit patterns sort like the floats and an integer atomic_max finds the largest.
__kernel __attribute__((reqd_work_group_size(RC_WG, 1, 1)))
void kMaxRadius(__global const float* radius, int n, volatile __global int* maxBits) {
    __local float s[RC_WG];
    const int l = (int)get_local_id(0);
    float m = 0.0f;
    for (int i = (int)get_global_id(0); i < n; i += (int)get_global_size(0)) m = fmax(m, radius[i]);
    s[l] = m;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int w = RC_WG / 2; w > 0; w >>= 1) {
        if (l < w) s[l] = fmax(s[l], s[l + w]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0) atomic_max(maxBits, as_int(s[0]));
}

// 2a) Count grid entries per hash bucket. (The CUDA kernel combines the atomics of warp lanes that
//     add to the same bucket; here each entry has its own.)
__kernel void kGridCount(__global const float4* vpPos, int numPixels, __global const float* maxRadius,
                         volatile __global int* bucketCount, uint hashMask) {
    const int i = (int)get_global_id(0);
    if (i >= numPixels) return;
    const float4 vp = vpPos[i];
    if (vp.w < 0.0f) return;
    int lx, ly, lz;
    const int span = cellSpan(vp, gridInvCell(maxRadius), &lx, &ly, &lz);
    for (int c = 0; c < 8; ++c)
        if (spanCell(span, c)) atomic_inc(bucketCount + spanBucket(hashMask, lx, ly, lz, c));
}

// Exclusive prefix sum of the bucket counts into bucket ranges (CUDA: CUB's DeviceScan), in three
// steps: the sum of each tile of RC_SCAN_TILE counts, an exclusive scan of those sums, then a scan
// of each tile that starts from its sum.
#define RC_SCAN_ITEMS 8  // counts per work-item
#define RC_SCAN_TILE (RC_WG * RC_SCAN_ITEMS)

// Exclusive prefix sum of one value per work-item over the work-group; *total gets the sum.
static inline int groupExclusiveScan(int v, __local int* s, int* total) {
    const int l = (int)get_local_id(0);
    s[l] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 1; off < RC_WG; off <<= 1) {
        const int add = l >= off ? s[l - off] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        s[l] += add;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    *total = s[RC_WG - 1];
    const int inclusive = s[l];
    barrier(CLK_LOCAL_MEM_FENCE);  // s may be reused right away
    return inclusive - v;
}

__kernel __attribute__((reqd_work_group_size(RC_WG, 1, 1)))
void kScanTileSums(__global const int* counts, int n, __global int* tileSums) {
    __local int s[RC_WG];
    const int base = (int)get_group_id(0) * RC_SCAN_TILE + (int)get_local_id(0);
    int sum = 0;
    for (int j = 0; j < RC_SCAN_ITEMS; ++j) {
        const int i = base + j * RC_WG;
        if (i < n) sum += counts[i];
    }
    int total;
    groupExclusiveScan(sum, s, &total);
    if (get_local_id(0) == 0) tileSums[get_group_id(0)] = total;
}

// One work-group: each work-item scans a run of consecutive tile sums.
__kernel __attribute__((reqd_work_group_size(RC_WG, 1, 1)))
void kScanTileOffsets(__global int* tileSums, int numTiles) {
    __local int s[RC_WG];
    const int per = (numTiles + RC_WG - 1) / RC_WG;
    const int begin = min((int)get_local_id(0) * per, numTiles);
    const int end = min(begin + per, numTiles);
    int sum = 0;
    for (int i = begin; i < end; ++i) sum += tileSums[i];
    int total;
    int run = groupExclusiveScan(sum, s, &total);
    for (int i = begin; i < end; ++i) {
        const int v = tileSums[i];
        tileSums[i] = run;
        run += v;
    }
}

__kernel __attribute__((reqd_work_group_size(RC_WG, 1, 1)))
void kScanTiles(__global const int* counts, int n, __global const int* tileOffsets,
                __global int* starts) {
    __local int tile[RC_SCAN_TILE];
    __local int s[RC_WG];
    const int l = (int)get_local_id(0);
    const int base = (int)get_group_id(0) * RC_SCAN_TILE;
    for (int j = 0; j < RC_SCAN_ITEMS; ++j) {  // coalesced loads
        const int i = base + j * RC_WG + l;
        tile[j * RC_WG + l] = i < n ? counts[i] : 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __local int* mine = tile + l * RC_SCAN_ITEMS;  // this work-item's consecutive counts
    int sum = 0;
    for (int j = 0; j < RC_SCAN_ITEMS; ++j) sum += mine[j];
    int total;
    int run = tileOffsets[get_group_id(0)] + groupExclusiveScan(sum, s, &total);
    for (int j = 0; j < RC_SCAN_ITEMS; ++j) {
        const int v = mine[j];
        mine[j] = run;
        run += v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = 0; j < RC_SCAN_ITEMS; ++j) {  // coalesced stores
        const int i = base + j * RC_WG + l;
        if (i < n) starts[i] = tile[j * RC_WG + l];
    }
}

// 2b) Scatter entries into their bucket ranges: a bucket's count, counted down, gives each of its
//     entries a slot.
__kernel void kGridFill(__global const float4* vpPos, int numPixels, __global const float* maxRadius,
                        volatile __global int* bucketCount, __global const int* bucketStart,
                        __global float4* entryPos, __global int* entryVp, uint hashMask) {
    const int i = (int)get_global_id(0);
    if (i >= numPixels) return;
    const float4 vp = vpPos[i];
    if (vp.w < 0.0f) return;
    int lx, ly, lz;
    const int span = cellSpan(vp, gridInvCell(maxRadius), &lx, &ly, &lz);
    for (int c = 0; c < 8; ++c)
        if (spanCell(span, c)) {
            const uint h = spanBucket(hashMask, lx, ly, lz, c);
            const int slot = bucketStart[h] + atomic_dec(bucketCount + h) - 1;
            entryPos[slot] = vp;
            entryVp[slot] = (i << 3) | c;
        }
}

// 3) Photon pass.
static inline float photonSample(__constant Constants* k, int index, uint passHash, int dim) {
    return kronecker((uint)index, k->alpha[dim], pcgHash(passHash + 0x632BE5ABu * (uint)(dim + 1)));
}

static inline void emitPhoton(const Scene* S, int index, uint passSeed, uint passHash, float3* o,
                              float3* d, float3* beta, Walk* walk, Rng* rng) {
    rng->state = pcgHash((uint)index * 0x9E3779B9u ^ passSeed);
    __constant Constants* k = S->k;
    const float u0 = photonSample(k, index, passHash, 0);
    const float u1 = photonSample(k, index, passHash, 1);
    const float u2 = photonSample(k, index, passHash, 2);
    const float u3 = photonSample(k, index, passHash, 3);
    const float u4 = photonSample(k, index, passHash, 4);
    __local const Light* L = S->lights + selectLight(S, u4);
    float3 lp, ln;
    sampleLightSurface(S->prims + L->prim, u0, u1, &lp, &ln);
    *o = lp + ln * kRayEps;
    *d = sampleCosine(ln, u2, u3, L->sin2Max);
    *beta = V3(L->Le) * (spotFalloff(dot(*d, ln), L->cosMax, L->cosInner) * L->area * kPi *
                         L->sin2Max / L->pmf);
    walk->medium = S->mats[S->prims[L->prim].material].mediumFront;
    walk->steps = 0;
}

static inline bool photonBounce(const Scene* S, const Grid* G, int* depth, float3* o, float3* d,
                                float3* beta, float* lambda, Walk* walk, Rng* rng) {
    __local const Medium* in = S->media + walk->medium;
    const bool walking = scatters(in);
    if (walking) {
        const float reach = collisionDistance(in, *beta, rng);
        if (!surfaceWithin(S, in, *o, *d, reach))
            return collide(in, reach, o, d, beta, rng) && ++walk->steps < S->k->maxWalkSteps;
    }
    float t;
    int prim;
    if (!traceClosest(S, *o, *d, &t, &prim)) return false;
    const float3 p = *o + *d * t;
    float3 n, ns;
    __local const Material* M = S->mats + surfaceAt(S, prim, p, &n, &ns);
    const bool front = dot(*d, n) < 0.0f;
    const float3 nf = front ? n : -n;
    const float3 sf = front ? ns : -ns;
    walk->medium = mediumOn(M, front);
    if (walking) passThrough(in, t, beta);
    else attenuate(S->media + walk->medium, t, beta);

    if (M->type == MAT_EMISSIVE) return false;
    if (M->type == MAT_DIFFUSE) {
        // Direct light (straight from the lamp) is already handled by next-event estimation.
        if (*depth > 0 || walk->steps > 0) depositPhoton(G, p, -*d, *beta, GATHER_ARRIVING);
        // Russian roulette keeps photon power roughly constant.
        const float3 bNew = *beta * albedoAt(M, p);
        const float lOld = luminance(*beta);
        const float q = lOld > 0.0f ? fmax(0.0f, 1.0f - luminance(bNew) / lOld) : 1.0f;
        const float u = rngNext(rng);
        float3 side = nf;
        if (u < q) {
            // Not reflected: absorbed, or passed on by a thin sheet.
            const float3 bThrough = *beta * transmissionOf(M);
            const float share = lOld > 1e-30f ? luminance(bThrough) / lOld : 0.0f;
            if (u >= share) return false;
            *beta = bThrough * (1.0f / share);
            side = -nf;
            walk->medium = mediumOn(M, !front);
        } else {
            *beta = bNew * (1.0f / (1.0f - q));
        }
        walk->steps = 0;
        const float u1 = rngNext(rng);
        const float u2 = rngNext(rng);
        *d = sampleCosine(side, u1, u2, 1.0f);
        *o = p + side * kRayEps;
    } else if (M->type == MAT_MIRROR) {
        float pdf;
        if (!reflectMetal(M, p, nf, sf, o, d, beta, &pdf, rng)) return false;
    } else {
        const int from = walk->medium;
        const float share = scatterDielectric(S, M, front, p, nf, sf, o, d, beta, lambda, &walk->medium, rng, false);
        if (walk->steps > 0) {  // the end of a walk, or the surface turns the photon back
            if (share > 0.0f) depositPhoton(G, p, -nf, *beta * share, GATHER_LEAVING);
            if (walk->medium == from) return ++walk->steps < S->k->maxWalkSteps;
            walk->steps = 0;
        }
    }
    return ++*depth < S->k->maxPhotonDepth;
}

// Persistent kernel: as many work-items as the GPU runs at once, each tracing photon after photon,
// taking the next one as soon as its photon ends.
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void kPhotons(__global const float4* tables, __local float4* sceneLocal, __constant Constants* k,
              __global const float4* bvhNodes, __global const float4* tris,
              __global const float4* triNormals, __global const float* maxRadius,
              __global const int* bucketStart, __global const float4* entryPos,
              __global const int* entryVp, __global const float4* vpNrm, __global float4* phi,
              uint hashMask, volatile __global int* photonNext, int pass, int numPhotons) {
    const float maxR = *maxRadius;
    if (!(maxR > 0.0f)) return;  // same for every work-item
    const Scene scene = loadScene(tables, sceneLocal, k, bvhNodes, tris, triNormals);
    Grid grid;
    grid.bucketStart = bucketStart;
    grid.entryPos = entryPos;
    grid.entryVp = entryVp;
    grid.vpNrm = vpNrm;
    grid.phi = phi;
    grid.hashMask = hashMask;
    grid.invCell = gridInvCell(maxRadius);
    const uint passSeed = pcgHash((uint)pass + k->seed * 0x85EBCA6Bu);
    const uint passHash = pcgHash((uint)pass * 0x9E3779B9u + k->seed);

    int photon = -1;  // photon this work-item is tracing; -1: needs a new one, -2: none left
    int depth = 0;
    float3 o = (float3)(0.0f), d = (float3)(0.0f), beta = (float3)(0.0f);
    float lambda = 0.0f;
    Walk walk;
    walk.medium = 0;
    walk.steps = 0;
    Rng rng;
    rng.state = 0u;

    for (;;) {
#if RC_SUBGROUPS
        // Lanes without a photon take the next ones, with one atomic for the whole sub-group.
        const int needs = photon == -1 ? 1 : 0;
        const int count = sub_group_reduce_add(needs);
        if (count > 0) {
            int base = 0;
            if (get_sub_group_local_id() == 0) base = atomic_add(photonNext, count);
            base = sub_group_broadcast(base, 0);
            const int rank = sub_group_scan_exclusive_add(needs);
            if (photon == -1) {
                const int index = base + rank;
                if (index < numPhotons) {
                    emitPhoton(&scene, index, passSeed, passHash, &o, &d, &beta, &walk, &rng);
                    photon = index;
                    depth = 0;
                    lambda = 0.0f;
                } else {
                    photon = -2;
                }
            }
        }
        if (!sub_group_any(photon >= 0)) break;
#else
        if (photon == -1) {
            const int index = atomic_inc(photonNext);
            if (index < numPhotons) {
                emitPhoton(&scene, index, passSeed, passHash, &o, &d, &beta, &walk, &rng);
                photon = index;
                depth = 0;
                lambda = 0.0f;
            } else {
                photon = -2;
            }
        }
        if (photon < 0) break;
#endif
        if (photon >= 0 && !photonBounce(&scene, &grid, &depth, &o, &d, &beta, &lambda, &walk, &rng))
            photon = -1;
    }
}

// 4) Progressive radius reduction and flux accumulation (Hachisuka & Jensen 2009).
__kernel void kUpdate(__global float4* phi, __global float4* tau, __global float* radius,
                      __global const float4* vpW, int numPixels, float alpha) {
    const int i = (int)get_global_id(0);
    if (i >= numPixels) return;
    const float4 ph = phi[i];
    if (ph.w <= 0.0f) return;
    float4 t = tau[i];
    const float r = radius[i];
    const float N = t.w, M = ph.w;
    const float nNew = N + alpha * M;
    const float rNew = r * sqrt(nNew / (N + M));
    const float s = (rNew * rNew) / (r * r);
    const float4 w = vpW[i];
    t.x = (t.x + w.x * ph.x) * s;
    t.y = (t.y + w.y * ph.y) * s;
    t.z = (t.z + w.z * ph.z) * s;
    t.w = nNew;
    tau[i] = t;
    radius[i] = rNew;
    phi[i] = (float4)(0.0f);
}

// ACES filmic curve (Narkowicz fit) followed by the sRGB transfer function.
static inline float toDisplay(float x) {
    x = fmax(x, 0.0f);
    float y = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
    y = fmin(y, 1.0f);
    return y <= 0.0031308f ? 12.92f * y : 1.055f * pow(y, 1.0f / 2.4f) - 0.055f;
}

static inline float3 pixelRadiance(__global const float4* ldSum, __global const float4* tau,
                                   __global const float* radius, int i, float invPasses,
                                   float invPhotons) {
    const float4 l = ldSum[i];
    const float4 t = tau[i];
    const float r = radius[i];
    float3 L = l.xyz * invPasses;
    if (r > 0.0f) L += t.xyz * (invPhotons / (kPi * r * r));
    return L;
}

static inline uchar4 displayPixel(float3 L, float exposure, int bgra) {
    const uchar cr = (uchar)(255.0f * toDisplay(L.x * exposure) + 0.5f);
    const uchar cg = (uchar)(255.0f * toDisplay(L.y * exposure) + 0.5f);
    const uchar cb = (uchar)(255.0f * toDisplay(L.z * exposure) + 0.5f);
    return bgra ? (uchar4)(cb, cg, cr, (uchar)255) : (uchar4)(cr, cg, cb, (uchar)255);
}

// The image, tone mapped (CUDA: kResolve with an 8-bit output).
__kernel void kTonemap(__global const float4* ldSum, __global const float4* tau,
                       __global const float* radius, int numPixels, float invPasses,
                       float invPhotons, float exposure, int bgra, __global uchar4* out) {
    const int i = (int)get_global_id(0);
    if (i >= numPixels) return;
    out[i] = displayPixel(pixelRadiance(ldSum, tau, radius, i, invPasses, invPhotons), exposure, bgra);
}

// Linear radiance, 3 floats per pixel (CUDA: kResolve with an HDR output).
__kernel void kRadiance(__global const float4* ldSum, __global const float4* tau,
                        __global const float* radius, int numPixels, float invPasses,
                        float invPhotons, __global float* hdr) {
    const int i = (int)get_global_id(0);
    if (i >= numPixels) return;
    const float3 L = pixelRadiance(ldSum, tau, radius, i, invPasses, invPhotons);
    hdr[3 * i + 0] = L.x;
    hdr[3 * i + 1] = L.y;
    hdr[3 * i + 2] = L.z;
}

// Preview for the window: the W x H image scaled to w x h, averaging the image pixels each output
// pixel covers, weighted by the covered area, in linear radiance. BGRA.
__kernel __attribute__((reqd_work_group_size(16, 8, 1)))
void kPreview(__global const float4* ldSum, __global const float4* tau, __global const float* radius,
              int W, int H, int w, int h, float invPasses, float invPhotons, float exposure,
              __global uchar4* out) {
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);
    if (x >= w || y >= h) return;
    const float sx = (float)W / (float)w, sy = (float)H / (float)h;
    const float x0 = (float)x * sx, x1 = fmin(x0 + sx, (float)W);
    const float y0 = (float)y * sy, y1 = fmin(y0 + sy, (float)H);
    float3 sum = (float3)(0.0f);
    float wsum = 0.0f;
    for (int py = (int)y0; py < H && (float)py < y1; ++py) {
        const float wy = fmin((float)py + 1.0f, y1) - fmax((float)py, y0);
        for (int px = (int)x0; px < W && (float)px < x1; ++px) {
            const float wgt = wy * (fmin((float)px + 1.0f, x1) - fmax((float)px, x0));
            sum += pixelRadiance(ldSum, tau, radius, py * W + px, invPasses, invPhotons) * wgt;
            wsum += wgt;
        }
    }
    out[y * w + x] = displayPixel(wsum > 0.0f ? sum * (1.0f / wsum) : sum, exposure, 1);
}
