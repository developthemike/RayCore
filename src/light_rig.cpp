// Moving a scene's main light: LightRig, lightDirection and placeLights in scene.h.

#include "scene.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

constexpr float kDeg = kPi / 180.0f;

vec3 direction(float azimuth, float elevation) {  // radians
    return vec3(std::sin(azimuth) * std::cos(elevation), std::sin(elevation),
                std::cos(azimuth) * std::cos(elevation));
}

vec3 centreOf(const Primitive& p) { return p.type == PRIM_QUAD ? p.p + 0.5f * (p.u + p.v) : p.p; }

// The rotation that takes the frame of one direction to the frame of another. A direction's
// frame is the direction itself, the horizontal vector to its side, and the vector perpendicular
// to both; it is defined straight up too, where the azimuth still fixes the side vector.
struct Rotation {
    vec3 from[3], to[3];

    Rotation(float az0, float el0, float az1, float el1) {
        frame(az0, el0, from);
        frame(az1, el1, to);
    }
    static void frame(float az, float el, vec3* f) {
        f[0] = direction(az, el);
        f[1] = vec3(std::cos(az), 0.0f, -std::sin(az));
        f[2] = cross(f[0], f[1]);
    }
    vec3 operator()(vec3 x) const {
        return to[0] * dot(from[0], x) + to[1] * dot(from[1], x) + to[2] * dot(from[2], x);
    }
};

// Distance from p, inside the box lo..hi, along the unit direction d to the box's surface.
float exitDistance(vec3 p, vec3 d, vec3 lo, vec3 hi) {
    const float pp[3] = {p.x, p.y, p.z}, dd[3] = {d.x, d.y, d.z};
    const float l[3] = {lo.x, lo.y, lo.z}, h[3] = {hi.x, hi.y, hi.z};
    float t = 1e30f;
    for (int i = 0; i < 3; ++i) {
        if (dd[i] > 1e-9f) t = std::min(t, (h[i] - pp[i]) / dd[i]);
        else if (dd[i] < -1e-9f) t = std::min(t, (l[i] - pp[i]) / dd[i]);
    }
    return std::max(t, 0.0f);
}

// Turns a primitive by R about 'pivot', and scales it about the pivot by s.
void transform(Primitive& p, const Rotation& R, vec3 pivot, float s) {
    p.p = pivot + R(p.p - pivot) * s;
    switch (p.type) {
        case PRIM_QUAD: {
            p.u = R(p.u) * s;
            p.v = R(p.v) * s;
            const vec3 c = cross(p.u, p.v);
            p.n = normalize(c);
            p.w = c / dot(c, c);
            p.area = length(c);
            return;
        }
        case PRIM_SPHERE:
        case PRIM_BOUND:
            p.a *= s;
            break;
        case PRIM_DISK:
            p.u = R(p.u);
            p.a *= s;
            p.b *= s;
            break;
        case PRIM_QUADRIC:  // r^2 = a y^2 + b y + c in its own frame; r and y both scale by s
            p.u = R(p.u);
            p.v = R(p.v);
            p.w = R(p.w);
            p.b *= s;
            p.c *= s * s;
            p.y0 *= s;
            p.y1 *= s;
            break;
        default:
            break;
    }
    p.area *= s * s;
}

// The cosine of a cone half-angle, widened so that the cone covers the same area at s times the
// distance.
float widenCone(float cosHalf, float s) {
    if (cosHalf <= 0.0f || cosHalf >= 1.0f || s >= 1.0f) return cosHalf;
    const float t = std::tan(std::acos(cosHalf)) / s;
    return std::max(1.0f / std::sqrt(1.0f + t * t), std::cos(89.0f * kDeg));
}

}  // namespace

bool lightDirection(const Scene& scene, float& azimuthDeg, float& elevationDeg) {
    const LightRig& rig = scene.lightRig;
    if (rig.mode == LightRig::None || rig.prims.empty()) return false;
    const vec3 d = centreOf(scene.prims.at(rig.prims[0])) - rig.pivot;
    const float horizontal = std::sqrt(d.x * d.x + d.z * d.z);
    if (horizontal > 1e-6f * length(d)) azimuthDeg = std::atan2(d.x, d.z) / kDeg;  // else: keep it
    elevationDeg = std::atan2(d.y, horizontal) / kDeg;
    return true;
}

void placeLights(const Scene& base, Scene& scene, float& azimuthDeg, float& elevationDeg) {
    const LightRig& rig = base.lightRig;
    float az0 = 0.0f, el0 = 0.0f;
    if (!lightDirection(base, az0, el0)) throw std::runtime_error("the scene has no light that can be moved");
    if (!std::isfinite(azimuthDeg) || !std::isfinite(elevationDeg))
        throw std::runtime_error("invalid light direction");
    for (int i : rig.prims)
        if (i < 0 || i >= (int)base.prims.size() || i >= (int)scene.prims.size())
            throw std::runtime_error("the light rig refers to a missing primitive");
    if (!(rig.pivot.x > rig.lo.x && rig.pivot.x < rig.hi.x && rig.pivot.z > rig.lo.z && rig.pivot.z < rig.hi.z &&
          (rig.mode == LightRig::Ceiling || (rig.pivot.y > rig.lo.y && rig.pivot.y < rig.hi.y))))
        throw std::runtime_error("the light rig's pivot is outside its bounds");

    azimuthDeg = std::remainder(azimuthDeg, 360.0f);
    elevationDeg = std::clamp(elevationDeg, std::max(rig.minElevationDeg, 0.5f), 90.0f);
    for (int i : rig.prims) {
        scene.prims[i] = base.prims[i];
        const int m = base.prims[i].material;
        scene.materials[m] = base.materials[m];
    }

    if (rig.mode == LightRig::Ceiling) {
        const vec3 c0 = centreOf(base.prims[rig.prims[0]]);
        const vec3 d = direction(azimuthDeg * kDeg, elevationDeg * kDeg);
        vec3 c = rig.pivot + d * ((c0.y - rig.pivot.y) / d.y);
        c.x = std::clamp(c.x, rig.lo.x, rig.hi.x);
        c.y = c0.y;
        c.z = std::clamp(c.z, rig.lo.z, rig.hi.z);
        for (int i : rig.prims) scene.prims[i].p = scene.prims[i].p + (c - c0);
        lightDirection(scene, azimuthDeg, elevationDeg);  // where the bounds let it go
        return;
    }

    // Orbit: turn, then come closer (and shrink) if the room is in the way.
    const Rotation R(az0 * kDeg, el0 * kDeg, azimuthDeg * kDeg, elevationDeg * kDeg);
    float s = 1.0f;
    for (int i : rig.prims) {
        const vec3 c = R(centreOf(base.prims[i]) - rig.pivot);
        const float d = length(c);
        if (d > 0.0f) s = std::min(s, exitDistance(rig.pivot, c / d, rig.lo, rig.hi) / d);
    }
    s = std::max(s, 1e-3f);
    for (int i : rig.prims) {
        transform(scene.prims[i], R, rig.pivot, s);
        const int m = base.prims[i].material;
        if (base.materials[m].type == MAT_EMISSIVE) {  // from the base values: lights may share one
            scene.materials[m].cosMax = widenCone(base.materials[m].cosMax, s);
            scene.materials[m].cosInner = widenCone(base.materials[m].cosInner, s);
        }
    }
}
