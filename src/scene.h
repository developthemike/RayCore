#pragma once
// Scene description shared by the host (scene construction) and the GPU (rendering).
//
// Geometry is a short list of analytic surfaces, plus optional triangle meshes (imported
// models, see model.h). Every surface has a geometric normal that defines its "front" side. A
// dielectric surface names the medium on each side (for example "air in front, glass behind").
// That makes nested media such as glass/water/air interfaces exact, with no medium stack.
//
// A medium can also scatter light. A body of such a medium behind a dielectric surface (wax,
// marble, jade, milk, skin) shows subsurface scattering: light enters it, wanders about inside and
// comes out somewhere else.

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
constexpr int kMaxMaterials = 64;
constexpr int kMaxMedia = 32;
constexpr int kMaxLights = 16;
constexpr int kMaxTriangles = 1 << 24;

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

// A triangle of a mesh. Its front side is the side its vertex normals point to (the order of
// its corners does not matter), so a closed glass mesh with outward normals has the glass
// behind its surface. The vertex normals are interpolated for shading.
struct Triangle {
    vec3 p[3];
    vec3 n[3];
    int material;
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
    vec3 transmission;  // diffuse: the share of the light a thin sheet passes to its other side
    // Dielectrics: scale of the light that comes out of a scattering medium into the medium in
    // front of the surface, and into the one behind it. packSceneTables works them out.
    float exitFront;
    float exitBack;
};

struct Medium {
    float ior;      // refractive index at 587.6 nm
    float cauchyA;  // dispersion: n(lambda) = A + B / lambda^2, lambda in micrometres
    float cauchyB;  // 0 = no dispersion
    vec3 sigmaA;    // absorption coefficient per scene unit (Beer-Lambert)
    vec3 sigmaS;    // scattering coefficient per scene unit (0 = clear)
    // Scattering media: which surfaces border this one. Filled in for the kernels.
    int firstPrim;  // a range of primitives that includes them all
    int endPrim;
    int inMesh;     // 1 if triangles border it too
};

inline bool scatters(const Medium& m) { return maxComp(m.sigmaS) > 0.0f; }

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

// The scene's main light, which the preview window and --light can move: one or more of its
// emitting primitives, moved together, and a pivot point they are seen from. The light's
// direction is an azimuth and an elevation as seen from the pivot. See placeLights.
struct LightRig {
    enum Mode : int {
        None = 0,
        // The lights turn about the pivot and keep facing it. Where that would take them out of
        // the box lo..hi (the room), they come closer and shrink in proportion, and spotlight
        // cones widen to cover the same area, so the light on the pivot looks the same.
        Orbit = 1,
        // A ceiling lamp: the lights slide, without turning, to where the direction from the
        // pivot meets their height, with their centre kept within lo..hi in x and z.
        Ceiling = 2,
    };
    int mode = None;
    std::vector<int> prims;  // the first one's centre gives the light's direction
    vec3 pivot = vec3(0.0f);
    vec3 lo = vec3(0.0f), hi = vec3(0.0f);
    float minElevationDeg = 5.0f;
};

struct Scene {
    std::string name;
    std::vector<Primitive> prims;
    std::vector<Triangle> triangles;  // meshes; they cannot emit light
    std::vector<Material> materials;
    std::vector<Medium> media;
    CameraDesc camera{};
    LightRig lightRig;
    int width = 1024;
    int height = 1024;
    float exposure = 1.0f;

    // Media: abbe = Abbe number V_d (smaller = more dispersion, 0 = none).
    //
    // sigmaS > 0 makes the medium scatter light. Light then travels 1 / (sigmaA + sigmaS) between
    // collisions on average: the shorter that is compared with the body, the more solid it looks,
    // and the smaller sigmaA is compared with sigmaS, the paler. Scattering is the same in all
    // directions, so for a real material sigmaS is its reduced scattering coefficient, the one
    // that measurements usually give. Keep that distance above 0.002 units: rays start 0.0002 units
    // off the surfaces, which begins to show below that. Medium 0 and the medium around the camera
    // cannot scatter, and opaque things inside a scattering body need withMedia.
    int addMedium(float ior, float abbe, vec3 sigmaA, vec3 sigmaS = vec3(0.0f));

    // Matte surface. With a transmission it is a thin sheet, such as paper, cloth or a leaf: that
    // share of the light goes through and leaves the other side in all directions.
    int addDiffuse(vec3 albedo, vec3 transmission = vec3(0.0f));
    int addChecker(vec3 a, vec3 b, float size);
    // Metal: roughness 0 is a perfect mirror; small values (0.02 - 0.2) blur reflections like
    // polished or plated metal (GGX microfacet distribution).
    int addMirror(vec3 tint, float roughness = 0.0f);
    // Smooth interface between two media: glass, water, or the surface of a scattering body.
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

// Light directions are given in degrees. Azimuth: 0 = from the front (+z, where the cameras
// start), 90 = from the right (+x), 180 = from behind, -90 = from the left. Elevation: above
// the horizon, 90 = straight above the pivot.
//
// The direction of the scene's main light, from the pivot. False if it has no light rig.
bool lightDirection(const Scene& scene, float& azimuthDeg, float& elevationDeg);
// Moves the main light of 'base' to the given direction, writing its primitives and materials
// into 'scene', a copy of 'base' (only those entries change, so the copy is made once). The
// direction is first limited to what the rig allows (elevation range, ceiling bounds);
// azimuthDeg and elevationDeg return where the light ended up.
void placeLights(const Scene& base, Scene& scene, float& azimuthDeg, float& elevationDeg);
