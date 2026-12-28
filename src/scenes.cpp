// Scene construction helpers and the built-in scenes.

#include "scene.h"

#include <cmath>
#include <stdexcept>

// ---------------------------------------------------------------------------------------------
// Scene building blocks
// ---------------------------------------------------------------------------------------------

int Scene::addMedium(float ior, float abbe, vec3 sigmaA, vec3 sigmaS) {
    Medium m{};
    m.ior = ior;
    m.sigmaA = sigmaA;
    m.sigmaS = sigmaS;
    m.cauchyA = ior;
    m.cauchyB = 0.0f;
    if (abbe > 0.0f) {
        // Fit Cauchy's equation to n_d and the Abbe number V = (n_d - 1) / (n_F - n_C).
        const double lF = 0.4861, lC = 0.6563, lD = 0.5876;  // Fraunhofer F, C, d lines (um)
        const double B = (ior - 1.0) / (abbe * (1.0 / (lF * lF) - 1.0 / (lC * lC)));
        m.cauchyB = (float)B;
        m.cauchyA = (float)(ior - B / (lD * lD));
    }
    media.push_back(m);
    return (int)media.size() - 1;
}

static Material blankMaterial(int type) {
    Material m{};
    m.type = type;
    m.albedo = m.albedo2 = m.emission = m.transmission = vec3(0.0f);
    m.checkerSize = 1.0f;
    return m;
}

int Scene::addDiffuse(vec3 albedo, vec3 transmission) {
    if (maxComp(transmission) > 0.0f && maxComp(albedo + transmission) > 1.0f)
        throw std::runtime_error("addDiffuse: a sheet cannot give off more light than it receives");
    Material m = blankMaterial(MAT_DIFFUSE);
    m.albedo = m.albedo2 = albedo;
    m.transmission = transmission;
    materials.push_back(m);
    return (int)materials.size() - 1;
}

int Scene::addChecker(vec3 a, vec3 b, float size) {
    Material m = blankMaterial(MAT_DIFFUSE);
    m.checker = 1;
    m.albedo = a;
    m.albedo2 = b;
    m.checkerSize = size;
    materials.push_back(m);
    return (int)materials.size() - 1;
}

int Scene::addMirror(vec3 tint, float roughness) {
    Material m = blankMaterial(MAT_MIRROR);
    m.albedo = tint;
    m.roughness = roughness;
    materials.push_back(m);
    return (int)materials.size() - 1;
}

int Scene::addDielectric(int mediumFront, int mediumBack) {
    Material m = blankMaterial(MAT_DIELECTRIC);
    m.mediumFront = mediumFront;
    m.mediumBack = mediumBack;
    materials.push_back(m);
    return (int)materials.size() - 1;
}

int Scene::addEmitter(vec3 radiance, float coneHalfAngleDeg, float softnessDeg) {
    Material m = blankMaterial(MAT_EMISSIVE);
    m.emission = radiance;
    if (coneHalfAngleDeg >= 90.0f) {
        m.cosMax = 0.0f;
        m.cosInner = 0.0f;
    } else {
        const float inner = std::fmax(coneHalfAngleDeg - softnessDeg, 0.0f);
        m.cosMax = std::cos(coneHalfAngleDeg * kPi / 180.0f);
        m.cosInner = std::cos(inner * kPi / 180.0f);
    }
    materials.push_back(m);
    return (int)materials.size() - 1;
}

int Scene::withMedia(int material, int mediumFront, int mediumBack) {
    if (material < 0 || material >= (int)materials.size())
        throw std::runtime_error("withMedia: no such material");
    Material m = materials[material];
    m.mediumFront = mediumFront;
    m.mediumBack = mediumBack;
    materials.push_back(m);
    return (int)materials.size() - 1;
}

static Primitive blankPrim(int type, int material) {
    Primitive p{};
    p.type = type;
    p.material = material;
    p.p = p.u = p.v = p.w = p.n = vec3(0.0f);
    return p;
}

void Scene::addSphere(vec3 centre, float radius, int material) {
    Primitive p = blankPrim(PRIM_SPHERE, material);
    p.p = centre;
    p.a = radius;
    p.area = 4.0f * kPi * radius * radius;
    prims.push_back(p);
}

void Scene::addQuad(vec3 corner, vec3 u, vec3 v, int material) {
    Primitive p = blankPrim(PRIM_QUAD, material);
    const vec3 c = cross(u, v);
    p.p = corner;
    p.u = u;
    p.v = v;
    p.n = normalize(c);
    p.w = c / dot(c, c);
    p.area = length(c);
    prims.push_back(p);
}

void Scene::addDisk(vec3 centre, vec3 normal, float rInner, float rOuter, int material) {
    Primitive p = blankPrim(PRIM_DISK, material);
    p.p = centre;
    p.u = normalize(normal);
    p.a = rInner;
    p.b = rOuter;
    p.area = kPi * (rOuter * rOuter - rInner * rInner);
    prims.push_back(p);
}

// Right-handed orthonormal frame with y along 'axis' and z as close to 'ref' as possible.
static void axisFrame(vec3 axis, vec3 ref, vec3& x, vec3& y, vec3& z) {
    y = normalize(axis);
    vec3 r = ref - y * dot(ref, y);
    if (dot(r, r) < 1e-10f) {  // ref parallel to the axis: any perpendicular will do
        vec3 t, b;
        makeBasis(y, t, b);
        r = t;
    }
    z = normalize(r);
    x = cross(y, z);
}

// r(y)^2 = a y^2 + b y + c on [y0, y1]. The primitive's frame origin is moved to the middle of
// the range (coefficients recomputed in double precision), which keeps the numbers the GPU
// works with small and well conditioned.
static void pushQuadric(Scene& s, vec3 origin, vec3 axis, vec3 ref, double a, double b, double c,
                        double y0, double y1, int material, bool inward) {
    if (!(y1 > y0)) throw std::runtime_error("quadric with an empty height range");
    Primitive p = blankPrim(PRIM_QUADRIC, material);
    axisFrame(axis, ref, p.u, p.v, p.w);
    const double ym = 0.5 * (y0 + y1);
    p.p = origin + p.v * (float)ym;
    p.a = (float)a;
    p.b = (float)(2.0 * a * ym + b);
    p.c = (float)((a * ym + b) * ym + c);
    p.y0 = (float)(y0 - ym);
    p.y1 = (float)(y1 - ym);
    p.flip = inward ? 1 : 0;
    if (a == 0.0 && b == 0.0 && c > 0.0) p.area = (float)(2.0 * kPi * std::sqrt(c) * (y1 - y0));
    s.prims.push_back(p);
}

void Scene::addQuadric(vec3 origin, vec3 axis, vec3 ref, float a, float b, float c, float y0,
                       float y1, int material, bool inward) {
    pushQuadric(*this, origin, axis, ref, a, b, c, y0, y1, material, inward);
}

void Scene::addFrustum(vec3 origin, vec3 axis, vec3 ref, float y0, float r0, float y1, float r1,
                       int material, bool inward) {
    // r(y) = m + k y  ->  r^2 = k^2 y^2 + 2 k m y + m^2
    const double k = ((double)r1 - r0) / ((double)y1 - y0);
    const double m = r0 - k * y0;
    pushQuadric(*this, origin, axis, ref, k * k, 2.0 * k * m, m * m, y0, y1, material, inward);
}

void Scene::addSpheroid(vec3 origin, vec3 axis, vec3 ref, float yc, float R, float k, float y0,
                        float y1, int material, bool inward) {
    // r^2 = R^2 - k (y - yc)^2 = -k y^2 + 2 k yc y + R^2 - k yc^2
    const double kk = k, c = yc;
    pushQuadric(*this, origin, axis, ref, -kk, 2.0 * kk * c, (double)R * R - kk * c * c, y0, y1,
                material, inward);
}

void Scene::addCylinder(vec3 from, vec3 to, float radius, int material) {
    const float len = length(to - from);
    if (!(len > 0.0f)) throw std::runtime_error("cylinder of zero length");
    pushQuadric(*this, from, to - from, vec3(0.0f, 0.0f, 1.0f), 0.0, 0.0, (double)radius * radius,
                0.0, len, material, false);
}

void Scene::addCone(vec3 base, float rBottom, float rTop, float height, int material, bool inward) {
    addFrustum(base, vec3(0.0f, 1.0f, 0.0f), vec3(0.0f, 0.0f, 1.0f), 0.0f, rBottom, height, rTop,
               material, inward);
}

// ---------------------------------------------------------------------------------------------
// Bounding groups
// ---------------------------------------------------------------------------------------------

int Scene::beginGroup() {
    prims.push_back(blankPrim(PRIM_BOUND, 0));
    return (int)prims.size() - 1;
}

// A sphere containing the primitive.
static void primBounds(const Primitive& P, vec3& centre, float& radius) {
    switch (P.type) {
        case PRIM_SPHERE:
            centre = P.p;
            radius = P.a;
            break;
        case PRIM_QUAD:
            centre = P.p + (P.u + P.v) * 0.5f;
            radius = 0.5f * std::fmax(length(P.u + P.v), length(P.u - P.v));
            break;
        case PRIM_DISK:
            centre = P.p;
            radius = P.b;
            break;
        default: {  // quadric: largest radius at an end of the range or at the bulge
            auto r2 = [&](float y) { return (P.a * y + P.b) * y + P.c; };
            float m = std::fmax(r2(P.y0), r2(P.y1));
            if (P.a < 0.0f) {
                const float yv = -P.b / (2.0f * P.a);
                if (yv > P.y0 && yv < P.y1) m = std::fmax(m, r2(yv));
            }
            const float half = 0.5f * (P.y1 - P.y0);
            centre = P.p + P.v * (0.5f * (P.y0 + P.y1));
            radius = std::sqrt(half * half + std::fmax(m, 0.0f));
        }
    }
}

void Scene::endGroup(int group) {
    if (group < 0 || group >= (int)prims.size() || prims[group].type != PRIM_BOUND)
        throw std::runtime_error("endGroup: not a group");
    vec3 lo(kInf), hi(-kInf);
    for (size_t i = group + 1; i < prims.size(); ++i) {
        if (prims[i].type == PRIM_BOUND) continue;  // its contents are visited anyway
        vec3 c;
        float r;
        primBounds(prims[i], c, r);
        lo = vmin(lo, c - vec3(r));
        hi = vmax(hi, c + vec3(r));
    }
    Primitive& B = prims[group];
    B.skip = (int)prims.size() - group - 1;
    if (B.skip == 0) return;  // empty group: radius 0, nothing to skip
    B.p = (lo + hi) * 0.5f;
    float R = 0.0f;
    for (size_t i = group + 1; i < prims.size(); ++i) {
        if (prims[i].type == PRIM_BOUND) continue;
        vec3 c;
        float r;
        primBounds(prims[i], c, r);
        R = std::fmax(R, length(c - B.p) + r);
    }
    B.a = R * 1.001f + 1e-4f;  // margin against rounding
}

void Scene::addGlassOfWater(vec3 base, float rBottom, float rTop, float height, float wall,
                            float bottom, float fill, int glassAir, int glassWater, int waterAir) {
    const float k = (rTop - rBottom) / height;  // taper (radius change per unit height)
    auto outer = [&](float y) { return rBottom + k * y; };
    auto inner = [&](float y) { return rBottom - wall + k * y; };
    const vec3 up(0.0f, 1.0f, 0.0f);
    const int group = beginGroup();

    // Outside of the glass: air in front, glass behind.
    addCone(base, outer(0.0f), outer(height), height, glassAir, false);           // outer wall
    addDisk(base, vec3(0.0f, -1.0f, 0.0f), 0.0f, outer(0.0f), glassAir);           // outer bottom
    addDisk(base + up * height, up, inner(height), outer(height), glassAir);       // rim

    if (fill <= bottom) {  // empty glass
        addCone(base + up * bottom, inner(bottom), inner(height), height - bottom, glassAir, true);
        addDisk(base + up * bottom, up, 0.0f, inner(bottom), glassAir);
    } else {
        // Inside of the glass. Inner walls have inward-facing normals, so "front" is the cavity.
        addCone(base + up * fill, inner(fill), inner(height), height - fill, glassAir, true);      // dry wall
        addCone(base + up * bottom, inner(bottom), inner(fill), fill - bottom, glassWater, true);  // wet wall
        addDisk(base + up * bottom, up, 0.0f, inner(bottom), glassWater);                         // inner bottom
        addDisk(base + up * fill, up, 0.0f, inner(fill), waterAir);                               // water surface
    }
    endGroup(group);
}

// ---------------------------------------------------------------------------------------------
// C7 Christmas light bulb
// ---------------------------------------------------------------------------------------------

struct BulbMaterials {
    int glass;         // coloured glass envelope (dielectric, air / coloured glass)
    int glassEdge;     // cut edge of the envelope where it disappears into the base
    int clearGlass;    // stem and bead (dielectric, air / clear glass)
    int metal;         // nickel-plated screw shell
    int solder;        // contact at the bottom
    int insulator;     // black glass between shell and contact (dielectric, air / black glass)
    int insulatorTop;  // opaque plug closing the black glass inside the shell
    int cavity;        // floor of the bulb's cavity, seen through the neck
    int wire;          // lead-in wires
    int filament;      // emitter
};

// A C7 bulb (E12 candelabra screw base) standing on 'base' along 'axis', with its filament
// facing 'front'. Proportions are measured from a product photo: the glass is 0.5 units wide
// (22 mm in reality) and the whole bulb 1.15 tall. Every part is a sphere, disk, cylinder or
// quadric of revolution.
static void addChristmasBulb(Scene& s, vec3 base, vec3 axis, vec3 front, const BulbMaterials& m) {
    vec3 X, Y, Z;
    axisFrame(axis, front, X, Y, Z);
    auto at = [&](vec3 l) { return base + X * l.x + Y * l.y + Z * l.z; };
    auto disk = [&](float y, float r0, float r1, int mat, bool up) {
        s.addDisk(at(vec3(0.0f, y, 0.0f)), up ? Y : -Y, r0, r1, mat);
    };
    auto frustum = [&](float y0, float r0, float y1, float r1, int mat) {
        s.addFrustum(base, Y, Z, y0, r0, y1, r1, mat, false);
    };
    // r^2 = R^2 - k (y - yc)^2: k > 0 bulges (ellipsoid), k < 0 pinches (hyperboloid).
    auto spheroid = [&](float yc, float R, float k, float y0, float y1, int mat, bool inward) {
        s.addSpheroid(base, Y, Z, yc, R, k, y0, y1, mat, inward);
    };
    // r^2 = sl (yApex - y): a paraboloid whose tip is at yApex.
    auto paraboloid = [&](float yApex, float sl, float y0, float y1, int mat, bool inward) {
        s.addQuadric(base, Y, Z, 0.0f, -sl, sl * yApex, y0, y1, mat, inward);
    };
    // k for a spheroid with radius R at yc that passes through radius r at height y.
    auto kThrough = [](float yc, float R, float y, float r) {
        return (R * R - r * r) / ((y - yc) * (y - yc));
    };
    auto radius = [](float yc, float R, float k, float y) {
        return std::sqrt(R * R - k * (y - yc) * (y - yc));
    };
    const float eps = 1e-5f;  // overlap between neighbouring pieces, so no ray slips between

    const int bulb = s.beginGroup();

    // --- Screw base -----------------------------------------------------------------------
    const int screw = s.beginGroup();
    // Solder contact: a flattened dome at the very bottom.
    const float yTip = 0.03f, rTip = 0.046f;
    spheroid(yTip, rTip, kThrough(yTip, rTip, 0.0f, 0.0f), -0.001f, yTip, m.solder, false);
    // Black glass insulator. The shell's rolled bottom edge sits on it, and an opaque plug
    // closes the glass at the top.
    const float yIns = 0.062f, rIns = 0.068f, rInsBottom = 0.05f, rShellEdge = 0.1f;
    disk(yTip, 0.0f, rInsBottom, m.insulator, false);
    spheroid(yIns, rIns, kThrough(yIns, rIns, yTip, rInsBottom), yTip - eps, yIns, m.insulator, false);
    disk(yIns, 0.0f, rIns, m.insulatorTop, true);
    disk(yIns, rIns, rShellEdge, m.metal, false);
    // Shell: rolled lower edge, three and a half turns of rounded thread (drawn as stacked
    // rings, crests and roots), a smooth collar and a rolled lip that grips the glass.
    const float rRoot = 0.114f, rCrest = 0.129f, pitch = 0.058f, yThreads = 0.087f;
    const int turns = 3;
    spheroid(yThreads, rRoot, kThrough(yThreads, rRoot, yIns, rShellEdge), yIns, yThreads + eps,
             m.metal, false);
    const float q = 0.25f * pitch, rMid = 0.5f * (rRoot + rCrest);
    const float kCrest = (rCrest * rCrest - rMid * rMid) / (q * q);
    const float kRoot = (rMid * rMid - rRoot * rRoot) / (q * q);
    for (int i = 0; i <= turns; ++i) {
        const float yr = yThreads + pitch * i, yc = yr + 0.5f * pitch;
        spheroid(yr, rRoot, -kRoot, std::fmax(yr - q - eps, yThreads), yr + q + eps, m.metal, false);
        spheroid(yc, rCrest, kCrest, yc - q - eps, i < turns ? yc + q + eps : yc, m.metal, false);
    }
    const float yCollar = yThreads + (turns + 0.5f) * pitch, yCollarTop = 0.33f;
    const float yLip = 0.343f, rLip = 0.142f, yNeck = 0.353f;
    const float kLip = kThrough(yLip, rLip, yCollarTop, rCrest);
    const float rNeck = radius(yLip, rLip, kLip, yNeck);
    frustum(yCollar - eps, rCrest, yCollarTop + eps, rCrest, m.metal);
    spheroid(yLip, rLip, kLip, yCollarTop, yNeck, m.metal, false);

    // Glass envelope, outside and inside surfaces 0.012 apart. Below its widest point it is a
    // spheroid; above, a spheroid that turns into a paraboloid (same slope where they meet),
    // which gives the pointed candle-flame tip. It is cut off where it enters the base.
    const float R = 0.25f, wall = 0.012f, yEq = 0.656f, tip = 0.496f, join = 0.19f;
    const float kLow = kThrough(yEq, R, yNeck, rNeck);
    const float Ri = R - wall, bLowIn = R / std::sqrt(kLow) - wall;
    const float kLowIn = (Ri * Ri) / (bLowIn * bLowIn);
    const float rNeckIn = radius(yEq, Ri, kLowIn, yNeck);
    disk(yNeck, 0.0f, rNeckIn, m.cavity, true);
    disk(yNeck, rNeckIn - eps, rNeck + eps, m.glassEdge, true);
    s.endGroup(screw);

    spheroid(yEq, R, kLow, yNeck, yEq + eps, m.glass, false);
    spheroid(yEq, Ri, kLowIn, yNeck, yEq + eps, m.glass, true);
    for (int inner = 0; inner < 2; ++inner) {
        const float r = inner ? Ri : R, h = inner ? tip - wall : tip;
        const float sl = r * r / (h - 0.5f * join);  // paraboloid slope, from matching at 'join'
        spheroid(yEq, r, sl / (2.0f * join), yEq - eps, yEq + join + eps, m.glass, inner != 0);
        paraboloid(yEq + h, sl, yEq + join - eps, yEq + h + 0.001f, m.glass, inner != 0);
    }

    // --- Inside -------------------------------------------------------------------------------
    const int inside = s.beginGroup();
    // Stem: a clear glass press rising from the cavity floor, a narrow tube, and a flat glass
    // button on top.
    const float yPress = 0.413f, rPress = 0.074f, yTube = 0.489f, rTube = 0.035f;
    const float yTubeTop = 0.6f, rTubeTop = 0.03f, yButton = 0.6235f, rButton = 0.045f;
    spheroid(yPress, rPress, kThrough(yPress, rPress, yTube, rTube), yNeck, yTube + eps,
             m.clearGlass, false);
    frustum(yTube, rTube, yTubeTop, rTubeTop, m.clearGlass);
    disk(yTubeTop, 0.0f, rTubeTop, m.clearGlass, true);
    const float kButton = (rButton * rButton) / (0.023f * 0.023f);
    spheroid(yButton, rButton, kButton, yButton - 0.024f, yButton + 0.024f, m.clearGlass, false);

    // Filament: an "N" with a back-stroke, strung between the tips of the lead-in wires. The
    // strokes are staggered in depth where they cross.
    const vec3 fil[5] = {vec3(-0.098f, 0.692f, 0.0f), vec3(-0.051f, 0.882f, -0.010f),
                         vec3(0.071f, 0.714f, 0.014f), vec3(0.0875f, 0.865f, -0.012f),
                         vec3(0.0006f, 0.682f, 0.0f)};
    const float rWire = 0.003f, rFilament = 0.0035f;
    for (int i = 0; i < 4; ++i) s.addCylinder(at(fil[i]), at(fil[i + 1]), rFilament, m.filament);
    for (int i = 0; i < 5; ++i) s.addSphere(at(fil[i]), rFilament, m.filament);  // round joints
    // Lead-in wires: the left one runs outside the stem down into the press, the right one
    // drops into the button and then down the outside of the tube into the press.
    const vec3 left[3] = {fil[0], vec3(-0.045f, 0.46f, 0.0f), vec3(-0.03f, yNeck, 0.0f)};
    const vec3 right[4] = {fil[4], vec3(0.02f, 0.625f, 0.0f), vec3(0.052f, 0.45f, 0.0f),
                           vec3(0.03f, yNeck, 0.0f)};
    for (int i = 0; i < 2; ++i) s.addCylinder(at(left[i]), at(left[i + 1]), rWire, m.wire);
    for (int i = 0; i < 3; ++i) s.addCylinder(at(right[i]), at(right[i + 1]), rWire, m.wire);
    s.addSphere(at(left[1]), rWire, m.wire);
    s.addSphere(at(right[1]), rWire, m.wire);
    s.addSphere(at(right[2]), rWire, m.wire);
    s.endGroup(inside);

    s.endGroup(bulb);
}

// ---------------------------------------------------------------------------------------------
// Built-in scenes
// ---------------------------------------------------------------------------------------------

// Classic Cornell box with a dense flint glass ball and a glass of water, lit by a small
// ceiling lamp. The box is closed (the front wall sits behind the camera) so no photons are
// wasted escaping the scene.
static Scene cornellScene() {
    Scene s;
    s.name = "cornell";
    s.width = 1024;
    s.height = 1024;

    const int air = s.addMedium(1.0f, 0.0f, vec3(0.0f));
    const int glass = s.addMedium(1.52f, 58.0f, vec3(0.10f, 0.025f, 0.06f));  // soda-lime, faint green
    const int water = s.addMedium(1.333f, 55.0f, vec3(0.25f, 0.05f, 0.03f));  // faint cyan
    const int flint = s.addMedium(1.65f, 30.0f, vec3(0.0f));                   // dense flint, dispersive

    const int white = s.addDiffuse(vec3(0.73f, 0.71f, 0.68f));
    const int red = s.addDiffuse(vec3(0.63f, 0.065f, 0.05f));
    const int green = s.addDiffuse(vec3(0.14f, 0.45f, 0.091f));
    const int floorMat = s.addChecker(vec3(0.78f, 0.76f, 0.72f), vec3(0.58f, 0.56f, 0.53f), 0.25f);
    const int lamp = s.addEmitter(vec3(1.0f, 0.87f, 0.68f) * 80.0f);
    const int glassAir = s.addDielectric(air, glass);
    const int glassWater = s.addDielectric(water, glass);
    const int waterAir = s.addDielectric(air, water);
    const int flintAir = s.addDielectric(air, flint);

    // Box [-1,1] x [0,2] x [-1,zf]; all normals point inward.
    const float zf = 3.2f, depth = zf + 1.0f;
    s.addQuad(vec3(-1, 0, -1), vec3(0, 0, depth), vec3(2, 0, 0), floorMat);  // floor
    s.addQuad(vec3(-1, 2, -1), vec3(2, 0, 0), vec3(0, 0, depth), white);     // ceiling
    s.addQuad(vec3(-1, 0, -1), vec3(2, 0, 0), vec3(0, 2, 0), white);        // back wall
    s.addQuad(vec3(-1, 0, zf), vec3(0, 2, 0), vec3(2, 0, 0), white);         // front wall
    s.addQuad(vec3(-1, 0, -1), vec3(0, 2, 0), vec3(0, 0, depth), red);       // left wall
    s.addQuad(vec3(1, 0, -1), vec3(0, 0, depth), vec3(0, 2, 0), green);      // right wall

    // Small ceiling lamp (emits downward), set toward the back so that shadows and caustics
    // fall forward, toward the camera.
    const float ls = 0.3f;
    const vec3 lc(0.0f, 1.995f, -0.6f);
    s.lightRig.mode = LightRig::Ceiling;  // it slides across the ceiling, seen from the floor
    s.lightRig.prims = {(int)s.prims.size()};
    s.lightRig.pivot = vec3(0.0f, 0.0f, 0.1f);
    s.lightRig.lo = vec3(-1.0f + 0.5f * ls + 0.02f, 0.0f, -1.0f + 0.5f * ls + 0.02f);
    s.lightRig.hi = vec3(1.0f - 0.5f * ls - 0.02f, 2.0f, zf - 0.5f * ls - 0.02f);
    s.addQuad(lc - vec3(0.5f * ls, 0.0f, 0.5f * ls), vec3(ls, 0, 0), vec3(0, 0, ls), lamp);

    s.addSphere(vec3(-0.45f, 0.301f, 0.05f), 0.3f, flintAir);
    s.addGlassOfWater(vec3(0.42f, 0.001f, 0.3f), 0.22f, 0.26f, 0.75f, 0.018f, 0.06f, 0.5f,
                      glassAir, glassWater, waterAir);

    s.camera = {vec3(0.0f, 1.2f, 3.1f), vec3(0.0f, 0.62f, 0.0f), vec3(0, 1, 0), 40.0f, 0.0f, 0.0f};
    s.exposure = 1.0f;
    return s;
}

// A glass of water and a crystal ball on a pale table, lit by a small, distant, sun-like
// spotlight from behind so that the shadows and caustics stretch toward the camera. A dim
// ceiling panel provides soft fill light.
static Scene tableScene() {
    Scene s;
    s.name = "table";
    s.width = 1280;
    s.height = 720;

    const int air = s.addMedium(1.0f, 0.0f, vec3(0.0f));
    const int glass = s.addMedium(1.52f, 58.0f, vec3(0.10f, 0.025f, 0.06f));
    const int water = s.addMedium(1.333f, 55.0f, vec3(0.25f, 0.05f, 0.03f));
    const int crystal = s.addMedium(1.6f, 25.0f, vec3(0.0f));

    const int table = s.addDiffuse(vec3(0.84f, 0.80f, 0.74f));
    const int walls = s.addDiffuse(vec3(0.50f, 0.55f, 0.62f));
    const int sun = s.addEmitter(vec3(1.0f, 0.9f, 0.76f) * 14000.0f, 20.0f, 8.0f);
    const int fill = s.addEmitter(vec3(0.75f, 0.85f, 1.0f) * 0.35f);
    const int glassAir = s.addDielectric(air, glass);
    const int glassWater = s.addDielectric(water, glass);
    const int waterAir = s.addDielectric(air, water);
    const int crystalAir = s.addDielectric(air, crystal);

    // Room [-6,6] x [0,5] x [-6,6], normals inward.
    const float R = 6.0f, H = 5.0f;
    s.addQuad(vec3(-R, 0, -R), vec3(0, 0, 2 * R), vec3(2 * R, 0, 0), table);  // floor / table top
    s.addQuad(vec3(-R, H, -R), vec3(2 * R, 0, 0), vec3(0, 0, 2 * R), walls);  // ceiling
    s.addQuad(vec3(-R, 0, -R), vec3(2 * R, 0, 0), vec3(0, H, 0), walls);      // back
    s.addQuad(vec3(-R, 0, R), vec3(0, H, 0), vec3(2 * R, 0, 0), walls);       // front
    s.addQuad(vec3(-R, 0, -R), vec3(0, H, 0), vec3(0, 0, 2 * R), walls);      // left
    s.addQuad(vec3(R, 0, -R), vec3(0, 0, 2 * R), vec3(0, H, 0), walls);       // right

    // Fill light: large dim panel just below the ceiling, facing down.
    const float fs = 4.0f;
    s.addQuad(vec3(-0.5f * fs, H - 0.01f, -0.5f * fs), vec3(fs, 0, 0), vec3(0, 0, fs), fill);

    // "Sun": a tiny square spotlight 6 units away (about 1 degree across), 35 degrees above
    // the table, behind and to the left of the objects.
    const vec3 aim(0.0f, 0.3f, 0.0f);
    const float elev = 35.0f * kPi / 180.0f;
    const vec3 toLight = normalize(vec3(-0.45f, 0.0f, -0.89f)) * std::cos(elev) + vec3(0, std::sin(elev), 0);
    const vec3 lightPos = aim + toLight * 6.0f;
    const vec3 n = -toLight;
    vec3 t, b;
    makeBasis(n, t, b);  // right-handed: cross(t, b) = n
    const float ls = 0.12f;
    s.lightRig.mode = LightRig::Orbit;
    s.lightRig.prims = {(int)s.prims.size()};
    s.lightRig.pivot = aim;
    s.lightRig.lo = vec3(-R + 0.1f, 0.1f, -R + 0.1f);
    s.lightRig.hi = vec3(R - 0.1f, H - 0.1f, R - 0.1f);
    s.addQuad(lightPos - t * (0.5f * ls) - b * (0.5f * ls), t * ls, b * ls, sun);

    s.addGlassOfWater(vec3(0.0f, 0.001f, 0.0f), 0.25f, 0.29f, 0.85f, 0.02f, 0.08f, 0.6f,
                      glassAir, glassWater, waterAir);
    s.addSphere(vec3(-0.85f, 0.301f, 0.35f), 0.3f, crystalAir);

    s.camera = {vec3(0.35f, 1.55f, 3.4f), vec3(0.05f, 0.25f, 0.55f), vec3(0, 1, 0), 36.0f, 0.0f, 0.0f};
    s.exposure = 1.0f;
    return s;
}

// A red C7 Christmas light, switched on, standing on a white table. A softbox to the front
// left and a strip light behind it on the right put highlights on the glass; light through the
// red glass (from the softbox and from the filament itself) tints the table around it.
static Scene bulbScene() {
    Scene s;
    s.name = "bulb";
    s.width = 1024;
    s.height = 1024;

    const int air = s.addMedium(1.0f, 0.0f, vec3(0.0f));
    const int redGlass = s.addMedium(1.5f, 0.0f, vec3(10.0f, 200.0f, 230.0f));
    const int clearGlass = s.addMedium(1.5f, 0.0f, vec3(0.0f));
    const int blackGlass = s.addMedium(1.5f, 0.0f, vec3(2000.0f));

    const int table = s.addDiffuse(vec3(0.80f, 0.79f, 0.77f));
    const int walls = s.addDiffuse(vec3(0.75f, 0.75f, 0.75f));
    const int key = s.addEmitter(vec3(1.0f, 0.95f, 0.88f) * 11700.0f, 25.0f, 10.0f);
    const int softbox = s.addEmitter(vec3(1.0f, 0.97f, 0.93f) * 8.0f);
    const int strip = s.addEmitter(vec3(0.95f, 0.97f, 1.0f) * 15.0f);
    const int ceiling = s.addEmitter(vec3(1.0f) * 0.3f);

    BulbMaterials m;
    m.glass = s.addDielectric(air, redGlass);
    m.glassEdge = s.withMedia(s.addDiffuse(vec3(0.3f)), redGlass, air);
    m.clearGlass = s.addDielectric(air, clearGlass);
    m.metal = s.addMirror(vec3(0.72f, 0.71f, 0.69f), 0.06f);
    m.solder = s.addMirror(vec3(0.66f, 0.66f, 0.65f), 0.2f);
    m.insulator = s.addDielectric(air, blackGlass);
    m.insulatorTop = s.withMedia(s.addDiffuse(vec3(0.0f)), air, blackGlass);
    m.cavity = s.addDiffuse(vec3(0.3f));
    m.wire = s.addDiffuse(vec3(0.2f));
    m.filament = s.addEmitter(vec3(1.0f, 0.6f, 0.25f) * 50.0f);

    // Room [-4,4] x [0,4] x [-4,4], normals inward.
    const float R = 4.0f, H = 4.0f;
    s.addQuad(vec3(-R, 0, -R), vec3(0, 0, 2 * R), vec3(2 * R, 0, 0), table);  // floor / table top
    s.addQuad(vec3(-R, H, -R), vec3(2 * R, 0, 0), vec3(0, 0, 2 * R), walls);  // ceiling
    s.addQuad(vec3(-R, 0, -R), vec3(2 * R, 0, 0), vec3(0, H, 0), walls);      // back
    s.addQuad(vec3(-R, 0, R), vec3(0, H, 0), vec3(2 * R, 0, 0), walls);       // front
    s.addQuad(vec3(-R, 0, -R), vec3(0, H, 0), vec3(0, 0, 2 * R), walls);      // left
    s.addQuad(vec3(R, 0, -R), vec3(0, 0, 2 * R), vec3(0, H, 0), walls);       // right

    // Lights, each a quad facing 'aim'.
    const vec3 aim(0.0f, 0.6f, 0.0f);
    auto panel = [&](vec3 centre, float w, float h, int mat) {
        const vec3 n = normalize(aim - centre);
        const vec3 right = normalize(cross(n, vec3(0, 1, 0)));
        const vec3 up = cross(right, n);
        // cross(u, v) must point along n: cross(up, right) = n for this basis.
        s.addQuad(centre - right * (0.5f * w) - up * (0.5f * h), up * h, right * w, mat);
    };
    auto dir = [](float azimuthDeg, float elevationDeg) {  // azimuth 0 = toward the camera (+z)
        const float az = azimuthDeg * kPi / 180.0f, el = elevationDeg * kPi / 180.0f;
        return vec3(std::sin(az) * std::cos(el), std::sin(el), std::cos(az) * std::cos(el));
    };
    s.lightRig.mode = LightRig::Orbit;  // the key light and the softbox move together
    s.lightRig.prims = {(int)s.prims.size(), (int)s.prims.size() + 1};
    s.lightRig.pivot = aim;
    s.lightRig.lo = vec3(-R + 0.1f, 0.1f, -R + 0.1f);
    s.lightRig.hi = vec3(R - 0.1f, H - 0.1f, R - 0.1f);
    panel(aim + dir(-40.0f, 45.0f) * 3.5f, 0.08f, 0.08f, key);
    panel(aim + dir(-50.0f, 40.0f) * 3.2f, 0.8f, 0.8f, softbox);
    panel(aim + dir(130.0f, 10.0f) * 2.4f, 0.25f, 1.2f, strip);
    s.addQuad(vec3(-1.5f, H - 0.01f, -1.5f), vec3(3, 0, 0), vec3(0, 0, 3), ceiling);

    const vec3 eye(0.45f, 1.25f, 2.5f), target(0.15f, 0.56f, 0.0f);
    addChristmasBulb(s, vec3(0.0f, 0.001f, 0.0f), vec3(0, 1, 0), vec3(eye.x, 0.0f, eye.z), m);

    s.camera = {eye, target, vec3(0, 1, 0), 30.0f, 0.012f, 0.0f};
    s.exposure = 1.0f;
    return s;
}

// Things light shines through, with a low sun behind them: a candle, a glass of milk, a jade ring
// and a ball of alabaster scatter it inside and glow, while the plaster ball next to them, about as
// white as the alabaster, stays dark on this side. The paper screen passes light on from its far
// side, and with it the shadow of the plant behind it. One unit is 10 cm.
static Scene translucentScene() {
    Scene s;
    s.name = "translucent";
    s.width = 1280;
    s.height = 800;

    const int air = s.addMedium(1.0f, 0.0f, vec3(0.0f));
    // Without dispersion: the milk mixes the colours again, so here it would only add coloured noise.
    const int glass = s.addMedium(1.52f, 0.0f, vec3(0.10f, 0.025f, 0.06f));
    // Skimmed milk as measured by Jensen et al. 2001, "A Practical Model for Subsurface Light Transport".
    const int milk = s.addMedium(1.35f, 0.0f, vec3(0.14f, 0.25f, 1.42f), vec3(70.0f, 122.0f, 190.0f));
    const int wax = s.addMedium(1.45f, 0.0f, vec3(0.08f, 0.35f, 1.3f), vec3(30.0f, 32.0f, 34.0f));
    const int alabaster = s.addMedium(1.5f, 0.0f, vec3(0.06f, 0.14f, 0.32f), vec3(36.0f, 38.0f, 40.0f));
    const int jade = s.addMedium(1.6f, 0.0f, vec3(9.0f, 2.0f, 5.5f), vec3(45.0f, 50.0f, 47.0f));

    const int table = s.addDiffuse(vec3(0.42f, 0.36f, 0.31f));
    const int walls = s.addDiffuse(vec3(0.45f, 0.48f, 0.54f));
    const int plaster = s.addDiffuse(vec3(0.84f, 0.80f, 0.72f));
    const int wood = s.addDiffuse(vec3(0.10f, 0.06f, 0.04f));
    const int paper = s.addDiffuse(vec3(0.50f, 0.47f, 0.40f), vec3(0.42f, 0.38f, 0.29f));
    const int leaf = s.addDiffuse(vec3(0.08f, 0.14f, 0.04f), vec3(0.10f, 0.20f, 0.03f));
    const int sun = s.addEmitter(vec3(1.0f, 0.88f, 0.72f) * 22000.0f, 22.0f, 4.0f);
    const int fill = s.addEmitter(vec3(0.70f, 0.82f, 1.0f) * 0.7f);
    const int waxAir = s.addDielectric(air, wax);
    const int alabasterAir = s.addDielectric(air, alabaster);
    const int jadeAir = s.addDielectric(air, jade);

    // Room [-6,6] x [0,5] x [-6,6], normals inward.
    const float R = 6.0f, H = 5.0f;
    s.addQuad(vec3(-R, 0, -R), vec3(0, 0, 2 * R), vec3(2 * R, 0, 0), table);  // floor / table top
    s.addQuad(vec3(-R, H, -R), vec3(2 * R, 0, 0), vec3(0, 0, 2 * R), walls);  // ceiling
    s.addQuad(vec3(-R, 0, -R), vec3(2 * R, 0, 0), vec3(0, H, 0), walls);      // back
    s.addQuad(vec3(-R, 0, R), vec3(0, H, 0), vec3(2 * R, 0, 0), walls);       // front
    s.addQuad(vec3(-R, 0, -R), vec3(0, H, 0), vec3(0, 0, 2 * R), walls);      // left
    s.addQuad(vec3(R, 0, -R), vec3(0, 0, 2 * R), vec3(0, H, 0), walls);       // right

    // Fill light: a dim panel just below the ceiling, facing down.
    s.addQuad(vec3(-2.0f, H - 0.01f, -2.0f), vec3(4, 0, 0), vec3(0, 0, 4), fill);

    // "Sun": a tiny square spotlight 6 units away, behind the objects and a little to their right.
    const vec3 up(0, 1, 0), aim(0.0f, 0.4f, 0.0f);
    const float elev = 32.0f * kPi / 180.0f;
    const vec3 back = normalize(vec3(0.36f, 0.0f, -0.93f));
    const vec3 toLight = back * std::cos(elev) + up * std::sin(elev);
    vec3 t, b;
    makeBasis(-toLight, t, b);  // right-handed: cross(t, b) = -toLight
    const float ls = 0.12f;
    s.lightRig.mode = LightRig::Orbit;
    s.lightRig.prims = {(int)s.prims.size()};
    s.lightRig.pivot = aim;
    s.lightRig.lo = vec3(-R + 0.1f, 0.1f, -R + 0.1f);
    s.lightRig.hi = vec3(R - 0.1f, H - 0.1f, R - 0.1f);
    s.addQuad(aim + toLight * 6.0f - t * (0.5f * ls) - b * (0.5f * ls), t * ls, b * ls, sun);

    const float y0 = 0.001f;  // things stand just above the table
    const float ballR = 0.25f;
    s.addSphere(vec3(-0.72f, y0 + ballR, 0.72f), ballR, plaster);
    s.addSphere(vec3(0.22f, y0 + ballR, 0.86f), ballR, alabasterAir);

    // Jade ring, standing upright: two flat faces, joined by a bulging rim and a bulging hole.
    const vec3 ring(1.34f, y0 + 0.29f, 0.66f), ringAxis = normalize(vec3(-0.35f, 0.0f, 1.0f));
    const float rimR = 0.29f, holeR = 0.095f;  // at the middle of its thickness
    const float faceR1 = 0.262f, faceR0 = 0.118f, half = 0.055f;
    const int ringGroup = s.beginGroup();
    s.addSpheroid(ring, ringAxis, up, 0.0f, rimR, (rimR * rimR - faceR1 * faceR1) / (half * half), -half, half,
                  jadeAir, false);
    s.addSpheroid(ring, ringAxis, up, 0.0f, holeR, (holeR * holeR - faceR0 * faceR0) / (half * half), -half, half,
                  jadeAir, true);
    s.addDisk(ring + ringAxis * half, ringAxis, faceR0, faceR1, jadeAir);
    s.addDisk(ring - ringAxis * half, -ringAxis, faceR0, faceR1, jadeAir);
    s.endGroup(ringGroup);

    const int milkGroup = s.beginGroup();
    s.addGlassOfWater(vec3(1.10f, y0, -0.10f), 0.24f, 0.29f, 0.80f, 0.02f, 0.07f, 0.58f, s.addDielectric(air, glass),
                      s.addDielectric(milk, glass), s.addDielectric(air, milk));
    s.endGroup(milkGroup);

    const vec3 candle(0.10f, y0, -0.15f), candleTop = candle + up * 0.85f;
    const float candleR = 0.25f;
    const int candleGroup = s.beginGroup();
    s.addCylinder(candle, candleTop, candleR, waxAir);
    s.addDisk(candle, -up, 0.0f, candleR, waxAir);
    s.addDisk(candleTop, up, 0.0f, candleR, waxAir);
    s.addCylinder(candleTop, candleTop + up * 0.12f, 0.012f, wood);  // wick
    s.endGroup(candleGroup);

    // Paper screen in a wooden frame.
    const vec3 screen(-1.82f, y0, -0.30f), across = normalize(vec3(1.0f, 0.0f, 0.18f)) * 1.15f;
    const int screenGroup = s.beginGroup();
    s.addQuad(screen + up * 0.05f, across, up * 1.15f, paper);
    s.addCylinder(screen, screen + up * 1.25f, 0.02f, wood);
    s.addCylinder(screen + across, screen + across + up * 1.25f, 0.02f, wood);
    s.addCylinder(screen + up * 0.05f, screen + across + up * 0.05f, 0.015f, wood);
    s.addCylinder(screen + up * 1.2f, screen + across + up * 1.2f, 0.015f, wood);
    s.endGroup(screenGroup);

    // The plant behind it: a stem and seven leaves, turned so that the sun casts them as ellipses.
    const vec3 stem = screen + across * 0.5f + back * 0.35f;
    const vec3 right = normalize(cross(back, up)), rise = cross(right, toLight);
    const int plantGroup = s.beginGroup();
    s.addCylinder(stem, stem + up * 1.02f, 0.012f, wood);
    for (int i = 0; i < 7; ++i) {
        const float leafR = 0.11f, a = (i % 2 ? 35.0f : 145.0f) * kPi / 180.0f;
        const vec3 along = right * std::cos(a) + rise * std::sin(a);
        s.addDisk(stem + up * (0.30f + 0.12f * i) + along * leafR, normalize(toLight + cross(toLight, along) * 1.7f),
                  0.0f, leafR, leaf);
    }
    s.endGroup(plantGroup);

    s.camera = {vec3(0.25f, 1.45f, 4.1f), vec3(-0.05f, 0.42f, 0.0f), vec3(0, 1, 0), 34.0f, 0.0f, 0.0f};
    s.exposure = 1.0f;
    return s;
}

const char* sceneList() { return "cornell, table, bulb, translucent"; }

Scene buildScene(const std::string& name) {
    if (name == "cornell") return cornellScene();
    if (name == "table") return tableScene();
    if (name == "bulb") return bulbScene();
    if (name == "translucent") return translucentScene();
    throw std::runtime_error("unknown scene '" + name + "' (available: " + sceneList() + ")");
}
