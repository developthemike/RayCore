// SPPM renderer: the OpenCL backend's host-side driver.
//
// It runs the kernels of renderer_opencl.cl, which the build embeds in the program, in the same
// order as the CUDA backend (renderer.cu): camera pass, grid build, photon pass, update. Where the
// CUDA backend calls CUB, it runs a reduction kernel (largest radius) and a three-kernel scan.

#include "backends.h"
#include "gpu_data.h"

#define CL_TARGET_OPENCL_VERSION 300
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS  // clCreateCommandQueue, which OpenCL 1.2 platforms need
#ifdef __APPLE__
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

extern const char kRendererOpenCLSource[];  // renderer_opencl.cl, embedded by the build

// Extension queries, for OpenCL headers that predate them.
#ifndef CL_DEVICE_SINGLE_FP_ATOMIC_CAPABILITIES_EXT
#define CL_DEVICE_SINGLE_FP_ATOMIC_CAPABILITIES_EXT 0x4231
#endif
#ifndef CL_DEVICE_GLOBAL_FP_ATOMIC_ADD_EXT
#define CL_DEVICE_GLOBAL_FP_ATOMIC_ADD_EXT (1 << 1)
#endif
#ifndef CL_DEVICE_NUM_THREADS_PER_EU_INTEL
#define CL_DEVICE_NUM_THREADS_PER_EU_INTEL 0x4255
#endif
#ifndef CL_DEVICE_SUB_GROUP_SIZES_INTEL
#define CL_DEVICE_SUB_GROUP_SIZES_INTEL 0x4108
#endif

using namespace sppm;

namespace {

// ---------------------------------------------------------------------------------------------
// Errors and handles
// ---------------------------------------------------------------------------------------------
std::string clErrorName(cl_int e) {
    switch (e) {
#define RC_ERROR(name) \
    case name: return #name;
        RC_ERROR(CL_DEVICE_NOT_FOUND)
        RC_ERROR(CL_DEVICE_NOT_AVAILABLE)
        RC_ERROR(CL_COMPILER_NOT_AVAILABLE)
        RC_ERROR(CL_MEM_OBJECT_ALLOCATION_FAILURE)
        RC_ERROR(CL_OUT_OF_RESOURCES)
        RC_ERROR(CL_OUT_OF_HOST_MEMORY)
        RC_ERROR(CL_BUILD_PROGRAM_FAILURE)
        RC_ERROR(CL_MAP_FAILURE)
        RC_ERROR(CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST)
        RC_ERROR(CL_INVALID_VALUE)
        RC_ERROR(CL_INVALID_DEVICE)
        RC_ERROR(CL_INVALID_CONTEXT)
        RC_ERROR(CL_INVALID_COMMAND_QUEUE)
        RC_ERROR(CL_INVALID_MEM_OBJECT)
        RC_ERROR(CL_INVALID_BUILD_OPTIONS)
        RC_ERROR(CL_INVALID_PROGRAM)
        RC_ERROR(CL_INVALID_PROGRAM_EXECUTABLE)
        RC_ERROR(CL_INVALID_KERNEL_NAME)
        RC_ERROR(CL_INVALID_KERNEL)
        RC_ERROR(CL_INVALID_ARG_INDEX)
        RC_ERROR(CL_INVALID_ARG_VALUE)
        RC_ERROR(CL_INVALID_ARG_SIZE)
        RC_ERROR(CL_INVALID_KERNEL_ARGS)
        RC_ERROR(CL_INVALID_WORK_DIMENSION)
        RC_ERROR(CL_INVALID_WORK_GROUP_SIZE)
        RC_ERROR(CL_INVALID_WORK_ITEM_SIZE)
        RC_ERROR(CL_INVALID_EVENT_WAIT_LIST)
        RC_ERROR(CL_INVALID_EVENT)
        RC_ERROR(CL_INVALID_OPERATION)
        RC_ERROR(CL_INVALID_BUFFER_SIZE)
        RC_ERROR(CL_INVALID_GLOBAL_WORK_SIZE)
#undef RC_ERROR
        case -1001: return "CL_PLATFORM_NOT_FOUND_KHR";
        default: return "error " + std::to_string(e);
    }
}

#define CL_CHECK(call)                                                                        \
    do {                                                                                      \
        const cl_int err_ = (call);                                                           \
        if (err_ != CL_SUCCESS)                                                               \
            throw std::runtime_error("OpenCL error: " + clErrorName(err_) + " (" __FILE__ ":" + \
                                     std::to_string(__LINE__) + ")");                         \
    } while (0)

// Owns one OpenCL object and releases it.
template <typename T, cl_int(CL_API_CALL* Release)(T)>
class Handle {
public:
    Handle() = default;
    explicit Handle(T h) : h_(h) {}
    ~Handle() { reset(); }
    Handle(Handle&& o) noexcept : h_(o.h_) { o.h_ = nullptr; }
    Handle& operator=(Handle&& o) noexcept {
        if (this != &o) {
            reset();
            h_ = o.h_;
            o.h_ = nullptr;
        }
        return *this;
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;

    T get() const { return h_; }
    T* replace() {  // for calls that return a new object through a pointer
        reset();
        return &h_;
    }
    void reset() {
        if (h_) Release(h_);
        h_ = nullptr;
    }
    explicit operator bool() const { return h_ != nullptr; }

private:
    T h_ = nullptr;
};

using Context = Handle<cl_context, clReleaseContext>;
using Queue = Handle<cl_command_queue, clReleaseCommandQueue>;
using Program = Handle<cl_program, clReleaseProgram>;
using Kernel = Handle<cl_kernel, clReleaseKernel>;
using Mem = Handle<cl_mem, clReleaseMemObject>;
using Event = Handle<cl_event, clReleaseEvent>;

// Kernel arguments: buffers, local memory sizes and plain values.
struct LocalBytes {
    size_t bytes;
};

void setArg(cl_kernel k, cl_uint i, const Mem& m) {
    const cl_mem h = m.get();
    CL_CHECK(clSetKernelArg(k, i, sizeof(cl_mem), &h));
}
void setArg(cl_kernel k, cl_uint i, LocalBytes l) { CL_CHECK(clSetKernelArg(k, i, l.bytes, nullptr)); }
template <typename T>
void setArg(cl_kernel k, cl_uint i, const T& v) {
    static_assert(std::is_arithmetic_v<T> && sizeof(T) == 4, "kernel scalars are 32-bit");
    CL_CHECK(clSetKernelArg(k, i, sizeof(T), &v));
}
template <typename... Args>
void setArgs(const Kernel& k, const Args&... args) {
    cl_uint i = 0;
    (setArg(k.get(), i++, args), ...);
}

// ---------------------------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------------------------
std::string deviceString(cl_device_id d, cl_device_info what) {
    size_t n = 0;
    if (clGetDeviceInfo(d, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
    std::string s(n, '\0');
    if (clGetDeviceInfo(d, what, n, s.data(), nullptr) != CL_SUCCESS) return {};
    while (!s.empty() && (s.back() == '\0' || s.back() == ' ')) s.pop_back();
    s.erase(0, s.find_first_not_of(' '));
    return s;
}

template <typename T>
T deviceValue(cl_device_id d, cl_device_info what) {
    T v{};
    return clGetDeviceInfo(d, what, sizeof(T), &v, nullptr) == CL_SUCCESS ? v : T{};
}

std::string platformString(cl_platform_id p, cl_platform_info what) {
    size_t n = 0;
    if (clGetPlatformInfo(p, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
    std::string s(n, '\0');
    if (clGetPlatformInfo(p, what, n, s.data(), nullptr) != CL_SUCCESS) return {};
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

struct Device {
    cl_platform_id platform = nullptr;
    cl_device_id id = nullptr;
    std::string name, platformName, version;
    cl_device_type type = 0;
    bool integrated = false;  // shares memory with the CPU
    cl_uint computeUnits = 0, clockMHz = 0;

    std::string describe() const {
        std::string kind = (type & CL_DEVICE_TYPE_GPU)   ? (integrated ? "integrated GPU" : "GPU")
                           : (type & CL_DEVICE_TYPE_CPU) ? "CPU"
                                                         : "accelerator";
        return name + " (" + kind + ", " + std::to_string(computeUnits) + " compute units; " +
               platformName + ", " + version + ")";
    }
};

// Every device that can build programs, in platform order.
std::vector<Device> findDevices() {
    std::vector<Device> out;
    cl_uint numPlatforms = 0;
    if (clGetPlatformIDs(0, nullptr, &numPlatforms) != CL_SUCCESS || numPlatforms == 0) return out;
    std::vector<cl_platform_id> platforms(numPlatforms);
    if (clGetPlatformIDs(numPlatforms, platforms.data(), nullptr) != CL_SUCCESS) return out;
    for (cl_platform_id p : platforms) {
        cl_uint n = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &n) != CL_SUCCESS || n == 0) continue;
        std::vector<cl_device_id> ids(n);
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, n, ids.data(), nullptr) != CL_SUCCESS) continue;
        for (cl_device_id id : ids) {
            if (!deviceValue<cl_bool>(id, CL_DEVICE_AVAILABLE) ||
                !deviceValue<cl_bool>(id, CL_DEVICE_COMPILER_AVAILABLE))
                continue;
            Device d;
            d.platform = p;
            d.id = id;
            d.name = deviceString(id, CL_DEVICE_NAME);
            d.platformName = platformString(p, CL_PLATFORM_NAME);
            d.version = deviceString(id, CL_DEVICE_VERSION);
            d.type = deviceValue<cl_device_type>(id, CL_DEVICE_TYPE);
            d.integrated = deviceValue<cl_bool>(id, CL_DEVICE_HOST_UNIFIED_MEMORY) != CL_FALSE;
            d.computeUnits = deviceValue<cl_uint>(id, CL_DEVICE_MAX_COMPUTE_UNITS);
            d.clockMHz = deviceValue<cl_uint>(id, CL_DEVICE_MAX_CLOCK_FREQUENCY);
            out.push_back(d);
        }
    }
    return out;
}

// The default: a GPU over other devices, a discrete GPU over an integrated one, then the most
// compute units times clock.
int bestDevice(const std::vector<Device>& devices) {
    auto rank = [](const Device& d) {
        return std::make_tuple((d.type & CL_DEVICE_TYPE_GPU) != 0, !d.integrated,
                               (double)d.computeUnits * (double)d.clockMHz);
    };
    int best = 0;
    for (int i = 1; i < (int)devices.size(); ++i)
        if (rank(devices[i]) > rank(devices[best])) best = i;
    return best;
}

bool hasExtension(const std::string& extensions, const char* name) {
    const size_t n = std::strlen(name);
    for (size_t pos = extensions.find(name); pos != std::string::npos; pos = extensions.find(name, pos + 1)) {
        const bool start = pos == 0 || extensions[pos - 1] == ' ';
        const bool end = pos + n == extensions.size() || extensions[pos + n] == ' ';
        if (start && end) return true;
    }
    return false;
}

// An optional OpenCL C 3.0 feature, such as __opencl_c_subgroups. (OpenCL 3.0 devices may offer
// a feature without the extension that used to provide it.)
bool hasFeature(cl_device_id d, const char* name) {
#ifdef CL_DEVICE_OPENCL_C_FEATURES
    size_t n = 0;
    if (clGetDeviceInfo(d, CL_DEVICE_OPENCL_C_FEATURES, 0, nullptr, &n) != CL_SUCCESS || n == 0) return false;
    std::vector<cl_name_version> features(n / sizeof(cl_name_version));
    if (clGetDeviceInfo(d, CL_DEVICE_OPENCL_C_FEATURES, n, features.data(), nullptr) != CL_SUCCESS) return false;
    for (const cl_name_version& f : features)
        if (std::strncmp(f.name, name, sizeof(f.name)) == 0) return true;
#else
    (void)d;
    (void)name;
#endif
    return false;
}

size_t roundUp(size_t n, size_t multiple) { return (n + multiple - 1) / multiple * multiple; }

// ---------------------------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------------------------
// As in the CUDA backend: pass n waits until pass n - kMaxInFlight has finished.
constexpr int kMaxInFlight = 4;
constexpr size_t kScanGroup = 256;  // RC_WG in renderer_opencl.cl
constexpr size_t kScanTile = kScanGroup * 8;  // RC_SCAN_TILE
constexpr size_t kPhotonGroup = 128;  // kPhotons' reqd_work_group_size

class OpenCLRenderer final : public Renderer {
public:
    OpenCLRenderer(const Scene& scene, const RenderSettings& settings, const Device& device);
    ~OpenCLRenderer() override;
    OpenCLRenderer(const OpenCLRenderer&) = delete;
    OpenCLRenderer& operator=(const OpenCLRenderer&) = delete;

    std::string deviceName() const override { return deviceName_; }
    void setCamera(const CameraDesc& camera) override;
    void updateLights(const Scene& scene) override;
    void reset() override;
    void renderPass() override;
    void synchronize() override { CL_CHECK(clFinish(queue_.get())); }
    int passes() const override { return pass_; }
    double photonsTraced() const override { return (double)pass_ * (double)rs_.photonsPerPass; }
    int width() const override { return W_; }
    int height() const override { return H_; }
    void readImage(std::vector<uint8_t>& pixels, float exposure, bool bgra) override;
    void readRadiance(std::vector<float>& rgb) override;
    void requestPreview(int w, int h, float exposure) override;
    bool previewPending() const override { return previewPending_; }
    const uint8_t* finishedPreview(int& w, int& h) override;

private:
    void buildProgram(const Device& device, bool translucent);
    Kernel kernel(const char* name, size_t requiredGroup);
    Mem buffer(size_t bytes, cl_mem_flags flags = CL_MEM_READ_WRITE, const void* data = nullptr);
    void zero(const Mem& m, size_t bytes);
    void run(const Kernel& k, size_t items, size_t group, cl_event* done = nullptr);
    void run2D(const Kernel& k, size_t w, size_t h, size_t gw, size_t gh);
    float invPasses() const { return pass_ > 0 ? 1.0f / (float)pass_ : 0.0f; }
    float invPhotons() const {
        const double photons = photonsTraced();
        return photons > 0.0 ? (float)(1.0 / photons) : 0.0f;
    }

    RenderSettings rs_;
    int W_ = 0, H_ = 0, numPixels_ = 0;
    cl_device_id device_ = nullptr;
    std::string deviceName_;
    Context context_;
    Queue queue_;
    Program program_;
    Kernel kCamera_, kMaxRadius_, kGridCount_, kScanTileSums_, kScanTileOffsets_, kScanTiles_,
        kGridFill_, kPhotons_, kUpdate_, kTonemap_, kRadiance_, kPreview_;
    size_t pixelGroup_ = 256;  // work-group size of the per-pixel kernels

    Constants k_{};
    size_t sceneBytes_ = 0;
    Mem tables_, constants_;
    Mem bvhNodes_, tris_, triNormals_;  // triangle meshes (a placeholder word when there are none)
    Mem ld_, tau_, radius_, vpPos_, vpNrm_, vpW_, phi_, maxRadius_, photonNext_;
    unsigned hashSize_ = 0;
    int scanTiles_ = 0;
    Mem bucketCount_, bucketStart_, tileSums_, entryPos_, entryVp_;
    Mem image_, hdr_;
    size_t photonGroups_ = 1, radiusGroups_ = 1;

    Event passDone_[kMaxInFlight];
    int pass_ = 0;
    long long submitted_ = 0;  // passes queued since construction (not reset with the image)

    // Window preview: scaled on the GPU, copied to a host-visible buffer (CL_MEM_ALLOC_HOST_PTR)
    // and mapped, without waiting. The mapping is the pixels finishedPreview returns; the next
    // requestPreview unmaps it.
    Mem previewDev_, previewPinned_;
    uint8_t* previewHost_ = nullptr;  // previewPinned_ mapped, or null
    size_t previewBytes_ = 0;
    Event previewDone_;
    bool previewPending_ = false;
    int previewW_ = 0, previewH_ = 0;
};

OpenCLRenderer::OpenCLRenderer(const Scene& scene, const RenderSettings& settings, const Device& device)
    : rs_(settings), W_(settings.width), H_(settings.height), numPixels_(settings.width * settings.height),
      device_(device.id) {
    // Check the scene and pack its tables (gpu_data.cpp, shared with the CUDA backend).
    const GpuScene gs = prepareGpuScene(scene, settings);
    k_ = gs.constants;
    sceneBytes_ = gs.tables.size();

    cl_int err = CL_SUCCESS;
    const cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (cl_context_properties)device.platform, 0};
    context_ = Context(clCreateContext(props, 1, &device_, nullptr, nullptr, &err));
    CL_CHECK(err);
    queue_ = Queue(clCreateCommandQueue(context_.get(), device_, 0, &err));
    CL_CHECK(err);
    buildProgram(device, gs.translucent);

    kCamera_ = kernel("kCamera", 128);
    kMaxRadius_ = kernel("kMaxRadius", kScanGroup);
    kGridCount_ = kernel("kGridCount", 0);
    kScanTileSums_ = kernel("kScanTileSums", kScanGroup);
    kScanTileOffsets_ = kernel("kScanTileOffsets", kScanGroup);
    kScanTiles_ = kernel("kScanTiles", kScanGroup);
    kGridFill_ = kernel("kGridFill", 0);
    kPhotons_ = kernel("kPhotons", kPhotonGroup);
    kUpdate_ = kernel("kUpdate", 0);
    kTonemap_ = kernel("kTonemap", 0);
    kRadiance_ = kernel("kRadiance", 0);
    kPreview_ = kernel("kPreview", 128);
    for (const Kernel* k : {&kGridCount_, &kGridFill_, &kUpdate_, &kTonemap_, &kRadiance_}) {
        size_t most = 0;
        CL_CHECK(clGetKernelWorkGroupInfo(k->get(), device_, CL_KERNEL_WORK_GROUP_SIZE, sizeof(most), &most, nullptr));
        while (pixelGroup_ > most && pixelGroup_ > 1) pixelGroup_ /= 2;
    }

    if (sceneBytes_ > deviceValue<cl_ulong>(device_, CL_DEVICE_LOCAL_MEM_SIZE))
        throw std::runtime_error("the scene tables do not fit the GPU's local memory");
    const size_t np = (size_t)numPixels_;
    const cl_ulong maxAlloc = deviceValue<cl_ulong>(device_, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
    if (maxAlloc > 0 && sizeof(cl_float4) * np * 8 > maxAlloc)
        throw std::runtime_error("the image is too large for this GPU's largest buffer (" +
                                 std::to_string(maxAlloc >> 20) + " MB)");

    tables_ = buffer(sceneBytes_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, gs.tables.data());
    constants_ = buffer(sizeof(Constants), CL_MEM_READ_ONLY);
    const cl_float4 placeholder{};
    auto meshBuffer = [&](const void* data, size_t bytes) {
        return bytes > 0 ? buffer(bytes, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, data)
                         : buffer(sizeof(placeholder), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, &placeholder);
    };
    bvhNodes_ = meshBuffer(gs.bvh.data(), sizeof(GpuBvhNode) * gs.bvh.size());
    tris_ = meshBuffer(gs.triangles.data(), sizeof(GpuTriangle) * gs.triangles.size());
    triNormals_ = meshBuffer(gs.normals.data(), sizeof(GpuTriNormals) * gs.normals.size());
    ld_ = buffer(sizeof(cl_float4) * np);
    tau_ = buffer(sizeof(cl_float4) * np);
    radius_ = buffer(sizeof(cl_float) * np);
    vpPos_ = buffer(sizeof(cl_float4) * np);
    vpNrm_ = buffer(sizeof(cl_float4) * np);
    vpW_ = buffer(sizeof(cl_float4) * np);
    phi_ = buffer(sizeof(cl_float4) * np);
    maxRadius_ = buffer(sizeof(cl_float));
    photonNext_ = buffer(sizeof(cl_int));
    hashSize_ = 1;
    while (hashSize_ < (unsigned)numPixels_ || hashSize_ < 64u) hashSize_ <<= 1;
    bucketCount_ = buffer(sizeof(cl_int) * (hashSize_ + 1));
    bucketStart_ = buffer(sizeof(cl_int) * (hashSize_ + 1));
    scanTiles_ = (int)((hashSize_ + 1 + kScanTile - 1) / kScanTile);
    tileSums_ = buffer(sizeof(cl_int) * scanTiles_);
    entryPos_ = buffer(sizeof(cl_float4) * np * 8);  // a visible point overlaps at most 2x2x2 cells
    entryVp_ = buffer(sizeof(cl_int) * np * 8);
    image_ = buffer(4 * np);

    // The persistent photon kernel needs about as many work-items as the GPU runs at once. OpenCL
    // has no occupancy query: Intel GPUs report their EUs as compute units, and each EU runs a few
    // threads of at most the widest sub-group's work-items; other GPUs hold 1536 to 2560
    // work-items per compute unit. More is harmless (work-groups that start late find no photons
    // left and end), so estimate high.
    const cl_uint units = std::max<cl_uint>(1, deviceValue<cl_uint>(device_, CL_DEVICE_MAX_COMPUTE_UNITS));
    size_t concurrent = (size_t)units * 2048;
    const std::string ext = deviceString(device_, CL_DEVICE_EXTENSIONS);
    if (hasExtension(ext, "cl_intel_device_attribute_query")) {
        const cl_uint threads = deviceValue<cl_uint>(device_, CL_DEVICE_NUM_THREADS_PER_EU_INTEL);
        size_t sizes[8] = {}, bytes = 0;
        size_t widest = 32;
        if (clGetDeviceInfo(device_, CL_DEVICE_SUB_GROUP_SIZES_INTEL, sizeof(sizes), sizes, &bytes) == CL_SUCCESS &&
            bytes >= sizeof(size_t))
            widest = *std::max_element(sizes, sizes + std::min<size_t>(bytes / sizeof(size_t), 8));
        if (threads > 0) concurrent = (size_t)units * threads * widest;
    }
    const size_t photonGroupsNeeded = ((size_t)settings.photonsPerPass + kPhotonGroup - 1) / kPhotonGroup;
    photonGroups_ = std::max<size_t>(1, std::min(concurrent / kPhotonGroup, photonGroupsNeeded));
    radiusGroups_ = std::max<size_t>(1, std::min<size_t>((np + kScanGroup - 1) / kScanGroup, (size_t)units * 4));

    setCamera(scene.camera);  // uploads the constants and resets the accumulation
}

OpenCLRenderer::~OpenCLRenderer() {
    // The handles release themselves; the queue must be idle and the pinned buffer unmapped first.
    if (!queue_) return;
    clFinish(queue_.get());
    if (previewHost_) {
        clEnqueueUnmapMemObject(queue_.get(), previewPinned_.get(), previewHost_, 0, nullptr, nullptr);
        clFinish(queue_.get());
    }
}

void OpenCLRenderer::buildProgram(const Device& device, bool translucent) {
    // OpenCL C version: 3.0 devices take CL3.0 (their CL_DEVICE_OPENCL_C_VERSION says 1.2), 2.x
    // devices CL2.0, the rest CL1.2. The kernels are 1.2 code; the newer versions add sub-groups
    // and C11 atomics, used where the device has them.
    int major = 1, minor = 2, cMajor = 1, cMinor = 2;
    std::sscanf(device.version.c_str(), "OpenCL %d.%d", &major, &minor);
    std::sscanf(deviceString(device_, CL_DEVICE_OPENCL_C_VERSION).c_str(), "OpenCL C %d.%d", &cMajor, &cMinor);
    const char* standard = major >= 3 ? "CL3.0" : cMajor >= 2 ? "CL2.0" : "CL1.2";
    const bool atLeast2 = major >= 3 || cMajor >= 2;

    // RAYCORE_OPENCL_PORTABLE=1 turns the optional features off, to rule them out when a driver
    // misbehaves (and to test the code every device can run).
    const char* portableEnv = std::getenv("RAYCORE_OPENCL_PORTABLE");
    const bool portable = portableEnv && *portableEnv && std::strcmp(portableEnv, "0") != 0;
    const std::string ext = deviceString(device_, CL_DEVICE_EXTENSIONS);
    const bool subgroups = !portable && atLeast2 &&
                           (hasExtension(ext, "cl_khr_subgroups") || hasExtension(ext, "cl_intel_subgroups") ||
                            (major >= 3 && hasFeature(device_, "__opencl_c_subgroups")));
    const bool vote = subgroups && hasExtension(ext, "cl_khr_subgroup_non_uniform_vote");
    // Float atomics use C11 atomics at device scope, optional in OpenCL C 3.0.
    const bool floatAtomics =
        !portable && atLeast2 && hasExtension(ext, "cl_ext_float_atomics") &&
        (deviceValue<cl_bitfield>(device_, CL_DEVICE_SINGLE_FP_ATOMIC_CAPABILITIES_EXT) &
         CL_DEVICE_GLOBAL_FP_ATOMIC_ADD_EXT) != 0 &&
        (major < 3 || hasFeature(device_, "__opencl_c_atomic_scope_device"));

    std::string common = std::string("-cl-std=") + standard + " -cl-fast-relaxed-math" +
                         " -DRC_SIZEOF_Primitive=" + std::to_string(sizeof(Primitive)) +
                         " -DRC_SIZEOF_Material=" + std::to_string(sizeof(Material)) +
                         " -DRC_SIZEOF_Medium=" + std::to_string(sizeof(Medium)) +
                         " -DRC_SIZEOF_Light=" + std::to_string(sizeof(Light)) +
                         " -DRC_SIZEOF_Constants=" + std::to_string(sizeof(Constants)) +
                         (translucent ? " -DRC_TRANSLUCENT=1" : "");
    const std::string features = std::string(subgroups ? " -DRC_SUBGROUPS=1" : "") +
                                 (vote ? " -DRC_VOTE=1" : "") + (floatAtomics ? " -DRC_FLOAT_ATOMICS=1" : "");

    auto build = [&](const std::string& options, std::string& log) -> bool {
        cl_int err = CL_SUCCESS;
        const char* source = kRendererOpenCLSource;
        program_ = Program(clCreateProgramWithSource(context_.get(), 1, &source, nullptr, &err));
        CL_CHECK(err);
        err = clBuildProgram(program_.get(), 1, &device_, options.c_str(), nullptr, nullptr);
        size_t n = 0;
        clGetProgramBuildInfo(program_.get(), device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
        log.assign(n, '\0');
        if (n > 0) clGetProgramBuildInfo(program_.get(), device_, CL_PROGRAM_BUILD_LOG, n, log.data(), nullptr);
        while (!log.empty() && (log.back() == '\0' || log.back() == '\n' || log.back() == ' ')) log.pop_back();
        if (err == CL_SUCCESS) return true;
        if (err != CL_BUILD_PROGRAM_FAILURE) CL_CHECK(err);
        return false;
    };

    std::string log;
    bool usedFeatures = !features.empty();
    if (!build(common + features, log)) {
        if (!usedFeatures) throw std::runtime_error("OpenCL kernels failed to build:\n" + log);
        // The device advertises a feature its compiler rejects: fall back to the portable kernels.
        std::fprintf(stderr, "OpenCL: the kernels failed to build with%s; using the portable ones.\n%s\n",
                     features.c_str(), log.c_str());
        usedFeatures = false;
        if (!build(common, log)) throw std::runtime_error("OpenCL kernels failed to build:\n" + log);
    }

    deviceName_ = device.name + " (OpenCL: " + device.platformName + ", " + device.version;
    if (usedFeatures) {
        deviceName_ += "; ";
        std::string list;
        if (subgroups) list += vote ? "sub-groups with votes" : "sub-groups";
        if (floatAtomics) list += std::string(list.empty() ? "" : ", ") + "float atomics";
        deviceName_ += list;
    }
    deviceName_ += ")";
}

// A kernel of the program. requiredGroup: its reqd_work_group_size, which the device must support
// (0: none).
Kernel OpenCLRenderer::kernel(const char* name, size_t requiredGroup) {
    cl_int err = CL_SUCCESS;
    Kernel k(clCreateKernel(program_.get(), name, &err));
    CL_CHECK(err);
    if (requiredGroup > 0) {
        size_t most = 0;
        CL_CHECK(clGetKernelWorkGroupInfo(k.get(), device_, CL_KERNEL_WORK_GROUP_SIZE, sizeof(most), &most, nullptr));
        if (most < requiredGroup)
            throw std::runtime_error(std::string("OpenCL kernel ") + name + " needs work-groups of " +
                                     std::to_string(requiredGroup) + ", the device allows " + std::to_string(most));
    }
    return k;
}

Mem OpenCLRenderer::buffer(size_t bytes, cl_mem_flags flags, const void* data) {
    cl_int err = CL_SUCCESS;
    Mem m(clCreateBuffer(context_.get(), flags, std::max<size_t>(bytes, 4), const_cast<void*>(data), &err));
    CL_CHECK(err);
    return m;
}

void OpenCLRenderer::zero(const Mem& m, size_t bytes) {
    const cl_int zero = 0;
    CL_CHECK(clEnqueueFillBuffer(queue_.get(), m.get(), &zero, sizeof(zero), 0, bytes, 0, nullptr, nullptr));
}

void OpenCLRenderer::run(const Kernel& k, size_t items, size_t group, cl_event* done) {
    const size_t global = roundUp(std::max<size_t>(items, 1), group);
    CL_CHECK(clEnqueueNDRangeKernel(queue_.get(), k.get(), 1, nullptr, &global, &group, 0, nullptr, done));
}

void OpenCLRenderer::run2D(const Kernel& k, size_t w, size_t h, size_t gw, size_t gh) {
    const size_t global[2] = {roundUp(w, gw), roundUp(h, gh)};
    const size_t group[2] = {gw, gh};
    CL_CHECK(clEnqueueNDRangeKernel(queue_.get(), k.get(), 2, nullptr, global, group, 0, nullptr, nullptr));
}

void OpenCLRenderer::setCamera(const CameraDesc& c) {
    setGpuCamera(k_, c, W_, H_);
    // Blocking, so k_ can change again right away; it runs after the passes already queued.
    CL_CHECK(clEnqueueWriteBuffer(queue_.get(), constants_.get(), CL_TRUE, 0, sizeof(Constants), &k_, 0,
                                  nullptr, nullptr));
    reset();
}

void OpenCLRenderer::updateLights(const Scene& scene) {
    Constants k = k_;
    const std::vector<unsigned char> tables = packSceneTables(scene, k);
    if (tables.size() != sceneBytes_ || k.numLights != k_.numLights)
        throw std::runtime_error("updateLights: the scene's tables changed shape");
    // Blocking, on the in-order queue: it runs after the passes already queued.
    CL_CHECK(clEnqueueWriteBuffer(queue_.get(), tables_.get(), CL_TRUE, 0, sceneBytes_, tables.data(), 0,
                                  nullptr, nullptr));
    reset();
}

void OpenCLRenderer::reset() {
    const size_t np = (size_t)numPixels_;
    zero(ld_, sizeof(cl_float4) * np);
    zero(tau_, sizeof(cl_float4) * np);
    zero(radius_, sizeof(cl_float) * np);
    zero(phi_, sizeof(cl_float4) * np);
    pass_ = 0;
}

void OpenCLRenderer::renderPass() {
    // Wait for the pass queued kMaxInFlight passes ago (usually long finished).
    Event& done = passDone_[submitted_ % kMaxInFlight];
    if (done) {
        const cl_event e = done.get();
        CL_CHECK(clWaitForEvents(1, &e));
        done.reset();
    }

    setArgs(kCamera_, tables_, LocalBytes{sceneBytes_}, constants_, bvhNodes_, tris_, triNormals_, ld_, radius_,
            vpPos_, vpNrm_, vpW_, pass_);
    run2D(kCamera_, (size_t)W_, (size_t)H_, 16, 8);

    // Grid cell size = largest gather diameter.
    zero(maxRadius_, sizeof(cl_float));
    setArgs(kMaxRadius_, radius_, numPixels_, maxRadius_);
    run(kMaxRadius_, radiusGroups_ * kScanGroup, kScanGroup);

    const int buckets = (int)hashSize_ + 1;
    zero(bucketCount_, sizeof(cl_int) * (size_t)buckets);
    setArgs(kGridCount_, vpPos_, numPixels_, maxRadius_, bucketCount_, hashSize_ - 1);
    run(kGridCount_, (size_t)numPixels_, pixelGroup_);
    setArgs(kScanTileSums_, bucketCount_, buckets, tileSums_);
    run(kScanTileSums_, (size_t)scanTiles_ * kScanGroup, kScanGroup);
    setArgs(kScanTileOffsets_, tileSums_, scanTiles_);
    run(kScanTileOffsets_, kScanGroup, kScanGroup);
    setArgs(kScanTiles_, bucketCount_, buckets, tileSums_, bucketStart_);
    run(kScanTiles_, (size_t)scanTiles_ * kScanGroup, kScanGroup);
    setArgs(kGridFill_, vpPos_, numPixels_, maxRadius_, bucketCount_, bucketStart_, entryPos_, entryVp_,
            hashSize_ - 1);
    run(kGridFill_, (size_t)numPixels_, pixelGroup_);

    zero(photonNext_, sizeof(cl_int));
    setArgs(kPhotons_, tables_, LocalBytes{sceneBytes_}, constants_, bvhNodes_, tris_, triNormals_, maxRadius_,
            bucketStart_, entryPos_, entryVp_, vpNrm_, phi_, hashSize_ - 1, photonNext_, pass_, rs_.photonsPerPass);
    run(kPhotons_, photonGroups_ * kPhotonGroup, kPhotonGroup);
    setArgs(kUpdate_, phi_, tau_, radius_, vpW_, numPixels_, rs_.alpha);
    run(kUpdate_, (size_t)numPixels_, pixelGroup_, done.replace());
    CL_CHECK(clFlush(queue_.get()));  // hand the pass to the GPU now
    ++pass_;
    ++submitted_;
}

void OpenCLRenderer::requestPreview(int w, int h, float exposure) {
    if (previewPending_ || w <= 0 || h <= 0) return;
    if (previewHost_) {  // the last preview's pixels are no longer needed
        CL_CHECK(clEnqueueUnmapMemObject(queue_.get(), previewPinned_.get(), previewHost_, 0, nullptr, nullptr));
        previewHost_ = nullptr;
    }
    const size_t bytes = (size_t)w * (size_t)h * 4;
    if (bytes > previewBytes_) {  // first preview, or the window grew
        previewDev_ = buffer(bytes, CL_MEM_WRITE_ONLY);
        previewPinned_ = buffer(bytes, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR | CL_MEM_HOST_READ_ONLY);
        previewBytes_ = bytes;
    }
    setArgs(kPreview_, ld_, tau_, radius_, W_, H_, w, h, invPasses(), invPhotons(), exposure, previewDev_);
    run2D(kPreview_, (size_t)w, (size_t)h, 16, 8);
    // Not a read into the mapped pointer: integrated GPUs (Intel's, at least) fail a transfer to
    // memory that is itself a mapped buffer.
    CL_CHECK(clEnqueueCopyBuffer(queue_.get(), previewDev_.get(), previewPinned_.get(), 0, 0, bytes, 0, nullptr,
                                 nullptr));
    cl_int err = CL_SUCCESS;
    previewHost_ = static_cast<uint8_t*>(clEnqueueMapBuffer(queue_.get(), previewPinned_.get(), CL_FALSE,
                                                            CL_MAP_READ, 0, bytes, 0, nullptr,
                                                            previewDone_.replace(), &err));
    CL_CHECK(err);
    CL_CHECK(clFlush(queue_.get()));
    previewPending_ = true;
    previewW_ = w;
    previewH_ = h;
}

const uint8_t* OpenCLRenderer::finishedPreview(int& w, int& h) {
    if (!previewPending_) return nullptr;
    cl_int status = CL_QUEUED;
    CL_CHECK(clGetEventInfo(previewDone_.get(), CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr));
    if (status < 0) throw std::runtime_error("OpenCL error: the preview failed (" + clErrorName(status) + ")");
    if (status != CL_COMPLETE) return nullptr;
    previewPending_ = false;
    w = previewW_;
    h = previewH_;
    return previewHost_;
}

void OpenCLRenderer::readImage(std::vector<uint8_t>& pixels, float exposure, bool bgra) {
    setArgs(kTonemap_, ld_, tau_, radius_, numPixels_, invPasses(), invPhotons(), exposure, bgra ? 1 : 0, image_);
    run(kTonemap_, (size_t)numPixels_, pixelGroup_);
    pixels.resize((size_t)numPixels_ * 4);
    CL_CHECK(clEnqueueReadBuffer(queue_.get(), image_.get(), CL_TRUE, 0, pixels.size(), pixels.data(), 0,
                                 nullptr, nullptr));
}

void OpenCLRenderer::readRadiance(std::vector<float>& rgb) {
    if (!hdr_) hdr_ = buffer(sizeof(cl_float) * 3 * (size_t)numPixels_);
    setArgs(kRadiance_, ld_, tau_, radius_, numPixels_, invPasses(), invPhotons(), hdr_);
    run(kRadiance_, (size_t)numPixels_, pixelGroup_);
    rgb.resize((size_t)numPixels_ * 3);
    CL_CHECK(clEnqueueReadBuffer(queue_.get(), hdr_.get(), CL_TRUE, 0, sizeof(float) * rgb.size(), rgb.data(), 0,
                                 nullptr, nullptr));
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Backend entry points (backends.h)
// ---------------------------------------------------------------------------------------------
void listOpenCLDevices() {
    const std::vector<Device> devices = findDevices();
    if (devices.empty()) {
        std::printf("OpenCL: no devices (is the GPU's OpenCL driver installed?)\n");
        return;
    }
    const int best = bestDevice(devices);
    std::printf("OpenCL devices (choose with --device N):\n");
    for (int i = 0; i < (int)devices.size(); ++i)
        std::printf("  %d: %s%s\n", i, devices[i].describe().c_str(), i == best ? "  [default]" : "");
}

std::unique_ptr<Renderer> createOpenCLRenderer(const Scene& scene, const RenderSettings& settings, int device) {
    const std::vector<Device> devices = findDevices();
    if (devices.empty())
        throw std::runtime_error("no OpenCL device found (is the GPU's OpenCL driver installed?)");
    if (device >= (int)devices.size())
        throw std::runtime_error("there is no OpenCL device " + std::to_string(device) + " (see --list-devices)");
    return std::make_unique<OpenCLRenderer>(scene, settings, devices[device < 0 ? bestDevice(devices) : device]);
}
