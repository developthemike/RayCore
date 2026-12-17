#pragma once
// Scene description shared by the host (scene construction) and the GPU (rendering).
//
// Geometry is a short list of analytic surfaces. Every surface has a geometric normal that
// defines its "front" side. A dielectric surface names the medium on each side (for example
// "air in front, glass behind"). That makes nested media such as glass/water/air interfaces
// exact, with no medium stack.

#include "vecmath.h"

#include <string>
#include <vector>

enum PrimType : int {
    PRIM_SPHERE = 0,
    PRIM_QUAD = 1,
    PRIM_DISK = 2,
    PRIM_QUADRIC = 3,  // surface of revolution r(y)^2 = a y^2 + b y + c, any orientation
    PRIM_BOUND = 4,    // bounding sphere: rays that miss it skip the next 'skip' primitives
};
enum MatType : int { MAT_DIFFUSE = 0, MAT_MIRROR = 1, MAT_DIELECTRIC = 2, MAT_EMISSIVE = 3 };

constexpr int kMaxPrims = 128;
constexpr int kMaxMaterials = 32;
constexpr int kMaxMedia = 8;
constexpr int kMaxLights = 16;

struct Primitive {
    int type;
    int material;
    int flip;   // spheres/quadrics: the normal points inward instead of outward
    int skip;   // PRIM_BOUND: number of following primitives inside the bound
    vec3 p;     // sphere/bound centre | quad corner | disk centre | quadric frame origin
    vec3 u;     // quad edge | disk normal | quadric local x axis
    vec3 v;     // quad edge | quadric axis (local y)
    vec3 w;     // quad: cross(u, v) / |cross(u, v)|^2 (barycentrics) | quadric local z axis
    vec3 n;     // quad unit normal = normalize(cross(u, v))
    float a;    // quadric y^2 coefficient | sphere/bound radius | disk inner radius
    float b;    // quadric y coefficient | disk outer radius
    float c;    // quadric constant
    float y0;   // quadric clip range along the axis: y0 <= y <= y1
    float y1;
    float area; // emitters: surface area
};

struct Material {
    int type;
    int checker;      // diffuse: alternate albedo / albedo2 on an XZ checkerboard
    int mediumFront;  // medium on the side the normal points to
    int mediumBack;   // medium on the other side
    vec3 albedo;      // diffuse reflectance | mirror tint
    vec3 albedo2;     // second checker colour
    vec3 emission;    // emitted radiance (emitters)
    float checkerSize;
    float cosMax;     // emitters: cosine of the emission cone half-angle (0 = hemisphere)
    float cosInner;   // emitters: full intensity inside this cone, smooth falloff to cosMax
    float roughness;  // mirrors: GGX alpha (0 = perfect mirror)
};

struct Medium {
    float ior;      // refractive index at 587.6 nm
    float cauchyA;  // dispersion: n(lambda) = A + B / lambda^2, lambda in micrometres
    float cauchyB;  // 0 = no dispersion
    vec3 sigmaA;    // absorption coefficient per scene unit (Beer-Lambert)
};

struct Light {
    int prim;  // emitting quad, sphere or cylinder
    float area;
    float pmf;  // probability of picking this light (proportional to power)
    float cdf;
    vec3 Le;
    float cosMax;
    float cosInner;
    float sin2Max;
};

struct CameraDesc {
    vec3 eye;
    vec3 target;
    vec3 up;
    float vfovDeg;
    float lensRadius;  // 0 = pinhole
    float focusDist;   // 0 = distance from eye to target
};

struct Scene {
    std::string name;
    std::vector<Primitive> prims;
    std::vector<Material> materials;
    std::vector<Medium> media;
    CameraDesc camera{};
    int width = 1024;
    int height = 1024;
    float exposure = 1.0f;

    // Media: abbe = Abbe number V_d (smaller = more dispersion, 0 = none).
    int addMedium(float ior, float abbe, vec3 sigmaA);

    int addDiffuse(vec3 albedo);
    int addChecker(vec3 a, vec3 b, float size);
    // Metal: roughness 0 is a perfect mirror; small values (0.02 - 0.2) blur reflections like
    // polished or plated metal (GGX microfacet distribution).
    int addMirror(vec3 tint, float roughness = 0.0f);
    int addDielectric(int mediumFront, int mediumBack);
    // Lambertian emitter; with a cone angle < 90 it becomes a spotlight whose edge fades
    // smoothly over the last 'softnessDeg' degrees. Quads, spheres and cylinders can emit.
    int addEmitter(vec3 radiance, float coneHalfAngleDeg = 90.0f, float softnessDeg = 0.0f);
    // Copy of a material for surfaces that border other media than the default (medium 0,
    // normally air), e.g. an opaque surface touching coloured glass. Light arriving at the
    // surface is absorbed by the medium it travelled through, so this matters for opaque
    // surfaces too.
    int withMedia(int material, int mediumFront, int mediumBack);

    void addSphere(vec3 centre, float radius, int material);
    void addQuad(vec3 corner, vec3 u, vec3 v, int material);  // front = cross(u, v)
    void addDisk(vec3 centre, vec3 normal, float rInner, float rOuter, int material);

    // Surface of revolution around 'axis' through 'origin': r(y)^2 = a y^2 + b y + c for
    // y0 <= y <= y1, y measured along the axis. 'ref' fixes the rotation about the axis (it
    // becomes the local z direction). The normal points away from the axis unless 'inward'.
    void addQuadric(vec3 origin, vec3 axis, vec3 ref, float a, float b, float c, float y0,
                    float y1, int material, bool inward);
    // Truncated cone with radius r0 at y0 and r1 at y1 along the axis.
    void addFrustum(vec3 origin, vec3 axis, vec3 ref, float y0, float r0, float y1, float r1,
                    int material, bool inward);
    // Spheroid section r^2 = R^2 - k (y - yc)^2, i.e. equatorial radius R at yc and polar
    // semi-axis R / sqrt(k). Gives eggs, barrels and rounded screw threads.
    void addSpheroid(vec3 origin, vec3 axis, vec3 ref, float yc, float R, float k, float y0,
                     float y1, int material, bool inward);
    void addCylinder(vec3 from, vec3 to, float radius, int material);
    // Open truncated cone standing on 'base' along +y.
    void addCone(vec3 base, float rBottom, float rTop, float height, int material, bool inward);

    // Bounding groups: primitives added between beginGroup() and endGroup() are skipped by
    // rays that miss their automatically computed bounding sphere. Groups can be nested.
    int beginGroup();
    void endGroup(int group);

    // A tapered drinking glass, filled with water up to 'fill' above its base (fill <= bottom
    // gives an empty glass). Uses three interface materials: glass/air, glass/water, water/air.
    void addGlassOfWater(vec3 base, float rBottom, float rTop, float height, float wall,
                         float bottom, float fill, int glassAir, int glassWater, int waterAir);
};

Scene buildScene(const std::string& name);
const char* sceneList();  // human-readable list of scene names
