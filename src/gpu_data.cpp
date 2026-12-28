// Scene tables and constants for the GPU backends.

#include "gpu_data.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace sppm {
namespace {

// Bounding volume hierarchy over the triangles, built top-down with the surface area heuristic
// evaluated at 16 candidate planes per axis ("binned SAH", Wald 2007).
class BvhBuilder {
public:
    BvhBuilder(const std::vector<Triangle>& tris, std::vector<GpuBvhNode>& nodes, std::vector<int>& order)
        : nodes_(nodes), order_(order) {
        refs_.resize(tris.size());
        for (size_t i = 0; i < tris.size(); ++i) {
            const Triangle& t = tris[i];
            Ref& r = refs_[i];
            r.lo = vmin(t.p[0], vmin(t.p[1], t.p[2]));
            r.hi = vmax(t.p[0], vmax(t.p[1], t.p[2]));
            r.c = (r.lo + r.hi) * 0.5f;
            r.index = (int)i;
        }
        nodes_.clear();
        nodes_.reserve(2 * tris.size());
        nodes_.push_back(GpuBvhNode{});
        split(0, 0, (int)refs_.size(), 0);
        order_.resize(refs_.size());
        for (size_t i = 0; i < refs_.size(); ++i) order_[i] = refs_[i].index;
    }

private:
    struct Ref {
        vec3 lo, hi, c;
        int index;
    };
    struct Bin {
        vec3 lo = vec3(kInf), hi = vec3(-kInf);
        int count = 0;
    };
    static constexpr int kBins = 16;
    static constexpr int kMaxLeaf = 8;

    static float area(vec3 lo, vec3 hi) {
        const vec3 e = hi - lo;
        return e.x < 0.0f ? 0.0f : 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
    static float axisOf(vec3 v, int a) { return a == 0 ? v.x : a == 1 ? v.y : v.z; }

    void split(int node, int begin, int end, int depth) {
        vec3 lo(kInf), hi(-kInf), clo(kInf), chi(-kInf);
        for (int i = begin; i < end; ++i) {
            lo = vmin(lo, refs_[i].lo);
            hi = vmax(hi, refs_[i].hi);
            clo = vmin(clo, refs_[i].c);
            chi = vmax(chi, refs_[i].c);
        }
        nodes_[node].lo = lo;
        nodes_[node].hi = hi;
        const int count = end - begin;
        auto leaf = [&]() {
            nodes_[node].first = begin;
            nodes_[node].count = count;
        };
        if (count <= 2 || depth >= kBvhMaxDepth) return leaf();

        // Cost in units of one triangle test, with a node visit costing about as much.
        float bestCost = kInf;
        int bestAxis = -1, bestPlane = 0;
        for (int a = 0; a < 3; ++a) {
            const float c0 = axisOf(clo, a), extent = axisOf(chi, a) - c0;
            if (!(extent > 0.0f)) continue;
            const float scale = kBins / extent;
            Bin bins[kBins];
            for (int i = begin; i < end; ++i) {
                const int b = std::min(kBins - 1, (int)((axisOf(refs_[i].c, a) - c0) * scale));
                bins[b].count++;
                bins[b].lo = vmin(bins[b].lo, refs_[i].lo);
                bins[b].hi = vmax(bins[b].hi, refs_[i].hi);
            }
            float rightArea[kBins];
            int rightCount[kBins];
            vec3 rlo(kInf), rhi(-kInf);
            int rc = 0;
            for (int b = kBins - 1; b > 0; --b) {
                rlo = vmin(rlo, bins[b].lo);
                rhi = vmax(rhi, bins[b].hi);
                rc += bins[b].count;
                rightArea[b] = area(rlo, rhi);
                rightCount[b] = rc;
            }
            vec3 llo(kInf), lhi(-kInf);
            int lc = 0;
            for (int b = 0; b < kBins - 1; ++b) {  // plane between bins b and b + 1
                llo = vmin(llo, bins[b].lo);
                lhi = vmax(lhi, bins[b].hi);
                lc += bins[b].count;
                if (lc == 0 || lc == count) continue;
                const float cost = area(llo, lhi) * lc + rightArea[b + 1] * rightCount[b + 1];
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = a;
                    bestPlane = b;
                }
            }
        }
        const float nodeArea = area(lo, hi);
        const float leafCost = (float)count;
        const float splitCost = 1.0f + (nodeArea > 0.0f ? bestCost / nodeArea : 0.0f);
        if (bestAxis < 0 ? count <= kMaxLeaf : (splitCost >= leafCost && count <= kMaxLeaf)) return leaf();

        int mid;
        if (bestAxis >= 0) {
            const float c0 = axisOf(clo, bestAxis), scale = kBins / (axisOf(chi, bestAxis) - c0);
            mid = (int)(std::partition(refs_.begin() + begin, refs_.begin() + end,
                                       [&](const Ref& r) {
                                           const int b = std::min(kBins - 1, (int)((axisOf(r.c, bestAxis) - c0) * scale));
                                           return b <= bestPlane;
                                       }) -
                        refs_.begin());
        } else {
            mid = begin + count / 2;  // all centroids coincide: any split will do
        }
        if (mid <= begin || mid >= end) mid = begin + count / 2;

        const int child = (int)nodes_.size();
        nodes_.push_back(GpuBvhNode{});
        nodes_.push_back(GpuBvhNode{});
        nodes_[node].first = child;
        nodes_[node].count = 0;
        split(child, begin, mid, depth + 1);
        split(child + 1, mid, end, depth + 1);
    }

    std::vector<Ref> refs_;
    std::vector<GpuBvhNode>& nodes_;
    std::vector<int>& order_;
};

// Checks the triangles and packs them, with their hierarchy, for the GPU.
void packMeshes(const Scene& scene, GpuScene& g) {
    if (scene.triangles.size() > (size_t)kMaxTriangles) throw std::runtime_error("too many triangles");
    for (const Triangle& t : scene.triangles) {
        if (t.material < 0 || t.material >= (int)scene.materials.size())
            throw std::runtime_error("triangle refers to a missing material");
        if (scene.materials[t.material].type == MAT_EMISSIVE)
            throw std::runtime_error("meshes cannot emit light");
    }
    std::vector<int> order;
    BvhBuilder(scene.triangles, g.bvh, order);
    g.triangles.resize(order.size());
    g.normals.resize(order.size());
    for (size_t i = 0; i < order.size(); ++i) {
        Triangle t = scene.triangles[order[i]];
        // Make the winding agree with the vertex normals: the kernels take the front side from it.
        if (dot(cross(t.p[1] - t.p[0], t.p[2] - t.p[0]), t.n[0] + t.n[1] + t.n[2]) < 0.0f) {
            std::swap(t.p[1], t.p[2]);
            std::swap(t.n[1], t.n[2]);
        }
        GpuTriangle& gt = g.triangles[i];
        gt = GpuTriangle{};
        gt.v0 = t.p[0];
        gt.material = t.material;
        gt.e1 = t.p[1] - t.p[0];
        gt.e2 = t.p[2] - t.p[0];
        GpuTriNormals& gn = g.normals[i];
        gn = GpuTriNormals{};
        gn.n0 = t.n[0];
        gn.n1 = t.n[1];
        gn.n2 = t.n[2];
    }
}

// Fresnel reflectance of a smooth interface for unpolarised light arriving at cosine cosI, from
// index ni into nt.
double fresnel(double cosI, double ni, double nt) {
    const double sin2T = (ni / nt) * (ni / nt) * (1.0 - cosI * cosI);
    if (sin2T >= 1.0) return 1.0;
    const double cosT = std::sqrt(1.0 - sin2T);
    const double rs = (ni * cosI - nt * cosT) / (ni * cosI + nt * cosT);
    const double rp = (nt * cosI - ni * cosT) / (nt * cosI + ni * cosT);
    return 0.5 * (rs * rs + rp * rp);
}

// Light that has been scattered many times inside a medium arrives at its surface from all
// directions alike. Seen from outside at an angle a, the surface then has radiance
//   E * T(a) * exitScale,
// with E the power that comes out per unit area and T = 1 - fresnel the share of light that passes
// the surface at that angle. The scale makes the radiance over all angles add up to E again.
float exitScale(float outside, float inside) {
    const int steps = 2048;
    double sum = 0.0;  // T averaged over the hemisphere, weighted by the cosine
    for (int i = 0; i < steps; ++i) {
        const double c = (i + 0.5) / steps;
        sum += (1.0 - fresnel(c, outside, inside)) * 2.0 * c / steps;
    }
    return (float)(1.0 / (kPi * sum));
}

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

}  // namespace

std::vector<unsigned char> packSceneTables(const Scene& scene, Constants& k) {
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
    if (scatters(scene.media[0]))
        throw std::runtime_error("medium 0 surrounds the camera, so it cannot scatter light");

    std::vector<Material> materials = scene.materials;
    for (Material& M : materials) {
        if (M.type != MAT_DIELECTRIC) continue;
        const Medium &front = scene.media[M.mediumFront], &back = scene.media[M.mediumBack];
        if (scatters(back)) M.exitFront = exitScale(front.ior, back.ior);
        if (scatters(front)) M.exitBack = exitScale(back.ior, front.ior);
    }

    // Which surfaces a photon inside a scattering medium can reach (see surfaceWithin in the kernels).
    std::vector<Medium> media = scene.media;
    for (size_t m = 0; m < media.size(); ++m) {
        Medium& medium = media[m];
        medium.firstPrim = medium.endPrim = medium.inMesh = 0;
        if (!scatters(medium)) continue;
        const auto borders = [&](int material) {
            const Material& M = scene.materials[material];
            return M.mediumFront == (int)m || M.mediumBack == (int)m;
        };
        for (size_t i = 0; i < scene.prims.size(); ++i) {
            if (scene.prims[i].type == PRIM_BOUND || !borders(scene.prims[i].material)) continue;
            if (medium.endPrim == 0) medium.firstPrim = (int)i;
            medium.endPrim = (int)i + 1;
        }
        for (const Triangle& t : scene.triangles)
            if (borders(t.material)) {
                medium.inMesh = 1;
                break;
            }
    }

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

    // Scene tables, packed into one buffer of 16-byte words: the kernels copy it into on-chip
    // memory (CUDA shared memory, OpenCL local memory) word by word.
    std::vector<unsigned char> tables;
    auto append = [&](const void* data, size_t bytes) {
        const size_t offset = (tables.size() + 15) & ~size_t(15);
        tables.resize(offset + bytes);
        std::memcpy(tables.data() + offset, data, bytes);
        return (int)offset;
    };
    append(scene.prims.data(), sizeof(Primitive) * scene.prims.size());
    k.matOffset = append(materials.data(), sizeof(Material) * materials.size());
    k.mediaOffset = append(media.data(), sizeof(Medium) * media.size());
    k.lightOffset = append(lights.data(), sizeof(Light) * lights.size());
    tables.resize((tables.size() + 15) & ~size_t(15));
    k.sceneWords = (int)(tables.size() / 16);

    k.numPrims = (int)scene.prims.size();
    k.numLights = (int)lights.size();
    return tables;
}

GpuScene prepareGpuScene(const Scene& scene, const RenderSettings& settings) {
    if (settings.width <= 0 || settings.height <= 0) throw std::runtime_error("invalid image size");
    GpuScene g;
    Constants& k = g.constants;
    k = Constants{};
    g.tables = packSceneTables(scene, k);
    for (const Medium& m : scene.media) g.translucent |= scatters(m);
    for (const Material& m : scene.materials) g.translucent |= maxComp(m.transmission) > 0.0f;
    k.width = settings.width;
    k.height = settings.height;
    k.maxCameraDepth = settings.maxCameraDepth;
    k.maxPhotonDepth = settings.maxPhotonDepth;
    k.maxWalkSteps = settings.maxWalkSteps;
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

    if (!scene.triangles.empty()) packMeshes(scene, g);
    k.numTris = (int)g.triangles.size();
    k.numBvhNodes = (int)g.bvh.size();
    return g;
}

void setGpuCamera(Constants& k, const CameraDesc& c, int width, int height) {
    const vec3 fwd = normalize(c.target - c.eye);
    const vec3 right = normalize(cross(fwd, c.up));
    const vec3 up = cross(right, fwd);
    const float th = std::tan(0.5f * c.vfovDeg * kPi / 180.0f);
    const float aspect = (float)width / (float)height;
    GpuCamera& g = k.cam;
    g.pos = c.eye;
    g.forward = fwd;
    g.right = right * (th * aspect);
    g.up = up * th;
    g.rightUnit = right;
    g.upUnit = up;
    g.lensRadius = c.lensRadius;
    g.focusDist = c.focusDist > 0.0f ? c.focusDist : length(c.target - c.eye);
    k.pixelAngle = 2.0f * th / (float)height;
}

}  // namespace sppm
