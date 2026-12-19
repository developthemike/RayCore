// Imported models in a studio scene (see model.h).

#include "model.h"

#include "fbx.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {

std::string lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool hasAny(const std::string& name, std::initializer_list<const char*> words) {
    for (const char* w : words)
        if (name.find(w) != std::string::npos) return true;
    return false;
}

vec3 clamp01(vec3 c, float lo, float hi) {
    return vec3(std::clamp(c.x, lo, hi), std::clamp(c.y, lo, hi), std::clamp(c.z, lo, hi));
}

// Rows of the rotation that turns the given axis ("x", "-z", ...) into +y, keeping the
// coordinate system right-handed.
void upRotation(const std::string& up, vec3 rows[3]) {
    rows[0] = vec3(1, 0, 0);
    rows[1] = vec3(0, 1, 0);
    rows[2] = vec3(0, 0, 1);
    if (up.empty() || up == "y" || up == "+y") return;
    if (up == "-y") { rows[1] = vec3(0, -1, 0); rows[2] = vec3(0, 0, -1); }
    else if (up == "z" || up == "+z") { rows[1] = vec3(0, 0, 1); rows[2] = vec3(0, -1, 0); }
    else if (up == "-z") { rows[1] = vec3(0, 0, -1); rows[2] = vec3(0, 1, 0); }
    else if (up == "x" || up == "+x") { rows[0] = vec3(0, -1, 0); rows[1] = vec3(1, 0, 0); }
    else if (up == "-x") { rows[0] = vec3(0, 1, 0); rows[1] = vec3(-1, 0, 0); }
    else throw std::runtime_error("--model-up must be x, y, z, -x, -y or -z");
}

vec3 apply(const vec3 rows[3], vec3 v) { return vec3(dot(rows[0], v), dot(rows[1], v), dot(rows[2], v)); }

std::string fileStem(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    const size_t dot = name.find_last_of('.');
    if (dot != std::string::npos && dot > 0) name = name.substr(0, dot);
    return name.empty() ? std::string("model") : name;
}

}  // namespace

Scene buildModelScene(const ModelOptions& opt) {
    FbxScene fbx = loadFbx(opt.path);
    const size_t numTris = fbx.triangles();

    // Orientation: the requested up axis becomes +y, then the turn about it.
    vec3 up[3];
    upRotation(lower(opt.up), up);
    const float turn = opt.turnDeg * kPi / 180.0f, ct = std::cos(turn), st = std::sin(turn);
    const vec3 turned[3] = {vec3(ct, 0, st), vec3(0, 1, 0), vec3(-st, 0, ct)};
    vec3 rows[3];  // turned * up
    for (int i = 0; i < 3; ++i)
        rows[i] = vec3(dot(turned[i], vec3(up[0].x, up[1].x, up[2].x)), dot(turned[i], vec3(up[0].y, up[1].y, up[2].y)),
                       dot(turned[i], vec3(up[0].z, up[1].z, up[2].z)));
    for (vec3& p : fbx.positions) p = apply(rows, p);
    for (vec3& n : fbx.normals) n = apply(rows, n);

    // Size and placement: centred on the floor at the origin.
    vec3 lo(kInf), hi(-kInf);
    for (const vec3& p : fbx.positions) {
        lo = vmin(lo, p);
        hi = vmax(hi, p);
    }
    float size = maxComp(hi - lo);
    float scale = 1.0f;
    if (!(size > 0.0f)) throw std::runtime_error("the model has no extent");
    if (size < 0.05f || size > 100.0f) {
        scale = 2.0f / size;
        std::printf("Model is %.3g m across; scaled to 2 m\n", size);
    }
    const vec3 shift(-0.5f * (lo.x + hi.x), -lo.y, -0.5f * (lo.z + hi.z));
    for (vec3& p : fbx.positions) p = (p + shift) * scale;
    const vec3 ext = (hi - lo) * scale;  // model now spans [-ext.x/2, ext.x/2] x [0, ext.y] x ...
    size = maxComp(ext);
    std::printf("Model: %zu triangles, %zu materials, %.2f x %.2f x %.2f m (w x h x d)\n", numTris,
                fbx.materials.size(), ext.x, ext.y, ext.z);

    Scene s;
    s.name = fileStem(opt.path);
    const bool tall = ext.y > 1.3f * std::max(ext.x, ext.z);
    s.width = tall ? 1024 : 1280;
    s.height = tall ? 1280 : 800;
    const int air = s.addMedium(1.0f, 0.0f, vec3(0.0f));

    // Area and enclosed volume of each material's surfaces: a closed glass part of thickness t
    // has volume / area of about t / 2, which sets how strongly its colour absorbs.
    std::vector<double> area(fbx.materials.size(), 0.0), volume(fbx.materials.size(), 0.0);
    for (size_t t = 0; t < numTris; ++t) {
        const int m = fbx.material[t];
        if (m < 0) continue;
        const vec3 a = fbx.positions[3 * t], b = fbx.positions[3 * t + 1], c = fbx.positions[3 * t + 2];
        vec3 g = cross(b - a, c - a);
        const float facing = dot(g, fbx.normals[3 * t] + fbx.normals[3 * t + 1] + fbx.normals[3 * t + 2]);
        area[m] += 0.5 * length(g);
        volume[m] += (facing < 0.0f ? -1.0 : 1.0) * dot(a, cross(b, c)) / 6.0;
    }

    // Materials.
    std::vector<int> mat(fbx.materials.size());
    const float roughnessDefault = 0.15f;
    for (size_t i = 0; i < fbx.materials.size(); ++i) {
        const FbxMaterial& m = fbx.materials[i];
        const std::string name = lower(m.name);
        if (hasAny(name, {"glass", "crystal", "water", "ice", "liquid", "transparent"}) || m.opacity < 0.99f) {
            // Tint: the material's colour is the light let through by a typical thickness of it.
            float thickness = area[i] > 0.0 && volume[i] > 0.0 ? (float)(2.0 * volume[i] / area[i]) : 0.0f;
            if (!(thickness > 1e-4f * size) || thickness > 0.5f * size) thickness = 0.01f * size;
            const vec3 c = clamp01(m.diffuse, 0.01f, 1.0f);
            const vec3 sigma(-std::log(c.x) / thickness, -std::log(c.y) / thickness, -std::log(c.z) / thickness);
            const bool water = hasAny(name, {"water", "liquid", "ice"});
            const int medium = s.addMedium(water ? 1.333f : 1.52f, water ? 55.0f : 58.0f, sigma);
            mat[i] = s.addDielectric(air, medium);
            std::printf("  %-36s glass, %.1f mm thick on average\n", m.name.c_str(), 1000.0f * thickness);
            continue;
        }
        const char* kind;
        if (hasAny(name, {"mirror"})) {
            mat[i] = s.addMirror(clamp01(m.diffuse, 0.5f, 0.95f), 0.0f);
            kind = "mirror";
        } else if (hasAny(name, {"chrome", "steel", "iron", "metal", "alumin", "silver", "gold", "copper", "brass",
                                 "bronze", "nickel", "titanium", "pewter"})) {
            float r = roughnessDefault;
            if (hasAny(name, {"satin", "brushed", "matte", "rough"})) r = 0.3f;
            if (hasAny(name, {"polished", "chrome", "mirror"})) r = 0.03f;
            mat[i] = s.addMirror(clamp01(m.diffuse, 0.05f, 0.95f), r);
            kind = "metal";
        } else {
            mat[i] = s.addDiffuse(clamp01(m.diffuse, 0.0f, 0.9f));
            kind = "diffuse";
        }
        std::printf("  %-36s %s\n", m.name.c_str(), kind);
    }
    int untextured = -1;  // for triangles without a material
    s.triangles.reserve(numTris);
    for (size_t t = 0; t < numTris; ++t) {
        const int m = fbx.material[t];
        if (m < 0 && untextured < 0) untextured = s.addDiffuse(vec3(0.7f));
        Triangle tri;
        for (int c = 0; c < 3; ++c) {
            tri.p[c] = fbx.positions[3 * t + c];
            tri.n[c] = fbx.normals[3 * t + c];
        }
        tri.material = m >= 0 ? mat[m] : untextured;
        s.triangles.push_back(tri);
    }
    if (s.materials.size() > (size_t)kMaxMaterials - 8 || s.media.size() > (size_t)kMaxMedia)
        throw std::runtime_error("the model has too many materials (at most " + std::to_string(kMaxMaterials - 8) +
                                 ", of which " + std::to_string(kMaxMedia - 1) + " glass)");

    // The studio: a closed room around the model, normals inward.
    const float W = ext.x, H = ext.y, D = ext.z;
    const float radius = 0.5f * length(ext);  // of the model's bounding sphere
    const vec3 centre(0.0f, 0.5f * H, 0.0f);
    const float X = std::max(2.5f * size, 3.0f * radius), Y = std::max(2.0f * size, H + 2.5f * radius);
    const float zBack = std::max(2.0f * size, 3.5f * radius), zFront = std::max(4.0f * size, 5.0f * radius);
    const int floorMat = s.addDiffuse(vec3(0.80f, 0.77f, 0.72f));
    const int wallMat = s.addDiffuse(vec3(0.55f, 0.57f, 0.60f));
    s.addQuad(vec3(-X, 0, -zBack), vec3(0, 0, zBack + zFront), vec3(2 * X, 0, 0), floorMat);  // floor
    s.addQuad(vec3(-X, Y, -zBack), vec3(2 * X, 0, 0), vec3(0, 0, zBack + zFront), wallMat);   // ceiling
    s.addQuad(vec3(-X, 0, -zBack), vec3(2 * X, 0, 0), vec3(0, Y, 0), wallMat);                // back
    s.addQuad(vec3(-X, 0, zFront), vec3(0, Y, 0), vec3(2 * X, 0, 0), wallMat);                // front
    s.addQuad(vec3(-X, 0, -zBack), vec3(0, Y, 0), vec3(0, 0, zBack + zFront), wallMat);       // left
    s.addQuad(vec3(X, 0, -zBack), vec3(0, 0, zBack + zFront), vec3(0, Y, 0), wallMat);        // right

    // "Sun": a small square spotlight behind the model, to the left, 45 degrees up, whose cone
    // just covers the model. Its irradiance at the model is about 5 (a white surface facing it
    // looks about 1.3 times as bright as the exposure maps to white).
    const float elev = 45.0f * kPi / 180.0f;
    const vec3 toLight = normalize(vec3(-0.42f, 0.0f, -0.91f)) * std::cos(elev) + vec3(0, std::sin(elev), 0);
    const float dist = std::min(3.0f * radius, 0.9f * (Y - centre.y) / toLight.y);
    const vec3 lightPos = centre + toLight * dist;
    const float half = std::asin(std::min(0.95f, radius / dist)) * 180.0f / kPi;
    const float ls = 0.018f * dist;  // about 1 degree across, so the window's image is sharp
    const int sun = s.addEmitter(vec3(1.0f, 0.92f, 0.8f) * (5.0f * dist * dist / (ls * ls)),
                                 std::min(89.0f, half + 4.0f), 6.0f);
    vec3 t, b;
    makeBasis(-toLight, t, b);
    const float margin = 0.01f * size;
    s.lightRig.mode = LightRig::Orbit;
    s.lightRig.prims = {(int)s.prims.size()};
    s.lightRig.pivot = centre;
    s.lightRig.lo = vec3(-X + margin, margin, -zBack + margin);
    s.lightRig.hi = vec3(X - margin, Y - margin, zFront - margin);
    s.addQuad(lightPos - t * (0.5f * ls) - b * (0.5f * ls), t * ls, b * ls, sun);

    // Fill: a dim panel under the ceiling, in front of the model.
    const float fs = 1.2f * size;
    const int fill = s.addEmitter(vec3(0.8f, 0.88f, 1.0f) * (0.25f * Y * Y / (fs * fs)));
    s.addQuad(vec3(-0.5f * fs, Y * 0.999f, 0.3f * size), vec3(fs, 0, 0), vec3(0, 0, fs), fill);

    // Camera in front, a little to the right and above, framing the model and the floor in
    // front of it where its shadow falls.
    const vec3 target(0.0f, 0.36f * H, 0.35f * std::max(D, 0.4f * H));
    const float fov = 40.0f;
    const float frame = std::max(H, 0.8f * W) * 1.3f;
    const float camDist = std::min(0.92f * zFront, 0.5f * frame / std::tan(0.5f * fov * kPi / 180.0f) + 0.5f * D);
    const vec3 dir = normalize(vec3(0.28f, 0.22f, 1.0f));
    s.camera = {target + dir * camDist, target, vec3(0, 1, 0), fov, 0.0f, 0.0f};
    s.exposure = 1.0f;
    return s;
}
