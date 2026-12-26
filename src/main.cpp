// RayCore: GPU progressive photon mapping with caustics (CUDA or OpenCL).

#include "image_io.h"
#include "model.h"
#include "preview.h"
#include "renderer.h"
#include "scene.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Options {
    std::string scene = "cornell";
    ModelOptions model;  // used when model.path is set
    bool setLight = false;
    float lightAzimuth = 0.0f, lightElevation = 0.0f;  // --light, degrees
    std::string output;
    int width = 0, height = 0;
    int passes = 2000;
    double seconds = 0.0;
    long long photons = 2000000;
    float radius = 2.0f;
    float exposure = 1.0f;
    uint32_t seed = 1;
    int saveEvery = 0;
    bool window = true;
    DeviceChoice device;
    bool listDevices = false;
};

void printUsage() {
    std::printf(
        "RayCore - GPU ray tracer with caustics (stochastic progressive photon mapping)\n"
        "\n"
        "usage: raycore [options]\n"
        "  --scene NAME      scene to render: %s (default cornell)\n"
        "  --model FILE      render a model from a binary FBX file, lit in a studio, instead\n"
        "  --model-up AXIS   the model's up axis if the file has it wrong: x, y, z, -x, -y, -z\n"
        "  --model-turn DEG  turn the model about the vertical axis\n"
        "  --light AZ,EL     direction of the main light in degrees: azimuth (0 = front,\n"
        "                    90 = right, 180 = behind, -90 = left) and elevation above the\n"
        "                    horizon. The program prints the scene's own at the start.\n"
        "  --width N         image width  (default depends on the scene)\n"
        "  --height N        image height (default depends on the scene)\n"
        "  --passes N        number of progressive passes (default 2000)\n"
        "  --time SEC        render for SEC seconds instead of a fixed pass count\n"
        "  --photons N       photons per pass, K/M suffixes allowed (default 2M)\n"
        "  --radius PX       initial photon gather radius in pixels (default 2)\n"
        "  --exposure E      exposure multiplier (default 1)\n"
        "  --seed N          random seed (default 1)\n"
        "  --out FILE        output PNG (default <scene>.png)\n"
        "  --save-every N    also write the image every N passes\n"
        "  --no-window       render without the live preview window\n"
        "  --backend NAME    cuda or opencl (default: cuda if there is a CUDA GPU, else opencl)\n"
        "  --device N        OpenCL device to use, from --list-devices (default: the fastest GPU)\n"
        "  --list-devices    list the GPUs the renderer can use, then exit\n"
        "  --help            show this message\n"
        "\n"
        "Preview window: drag = orbit, middle-drag = pan, wheel = zoom, right-drag or Shift+drag =\n"
        "move the light, +/- = exposure, S = save, R = reset view, L = reset light, Esc = quit.\n"
        "The image is saved automatically when the render completes.\n"
        "Backends in this build: %s.\n",
        sceneList(), backendsInBuild());
}

long long parseCount(const char* s) {
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    double mul = 1.0;
    if (end && (*end == 'k' || *end == 'K')) mul = 1e3;
    if (end && (*end == 'm' || *end == 'M')) mul = 1e6;
    return (long long)(v * mul);
}

bool parseArgs(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { printUsage(); std::exit(EXIT_SUCCESS); }
        else if (a == "--scene") o.scene = value();
        else if (a == "--model") o.model.path = value();
        else if (a == "--model-up") o.model.up = value();
        else if (a == "--model-turn") o.model.turnDeg = (float)std::atof(value());
        else if (a == "--light") {
            const std::string v = value();
            const char* s = v.c_str();
            char* end = nullptr;
            o.lightAzimuth = std::strtof(s, &end);
            bool ok = end != s && *end == ',';
            if (ok) {
                s = end + 1;
                o.lightElevation = std::strtof(s, &end);
                ok = end != s && *end == '\0';
            }
            if (!ok || !std::isfinite(o.lightAzimuth) || !std::isfinite(o.lightElevation)) {
                std::fprintf(stderr, "--light needs AZIMUTH,ELEVATION in degrees, e.g. --light -60,30\n");
                return false;
            }
            o.setLight = true;
        }
        else if (a == "--width") o.width = std::atoi(value());
        else if (a == "--height") o.height = std::atoi(value());
        else if (a == "--passes") o.passes = std::atoi(value());
        else if (a == "--time") o.seconds = std::atof(value());
        else if (a == "--photons") o.photons = parseCount(value());
        else if (a == "--radius") o.radius = (float)std::atof(value());
        else if (a == "--exposure") o.exposure = (float)std::atof(value());
        else if (a == "--seed") o.seed = (uint32_t)std::strtoul(value(), nullptr, 10);
        else if (a == "--out") o.output = value();
        else if (a == "--save-every") o.saveEvery = std::atoi(value());
        else if (a == "--no-window") o.window = false;
        else if (a == "--backend") {
            const std::string b = value();
            if (b == "cuda") o.device.backend = Backend::Cuda;
            else if (b == "opencl") o.device.backend = Backend::OpenCL;
            else {
                std::fprintf(stderr, "unknown backend: %s (cuda or opencl)\n", b.c_str());
                return false;
            }
        }
        else if (a == "--device") {
            o.device.device = std::atoi(value());
            if (o.device.device < 0) {
                std::fprintf(stderr, "--device must be 0 or more (see --list-devices)\n");
                return false;
            }
        }
        else if (a == "--list-devices") o.listDevices = true;
        else {
            std::fprintf(stderr, "unknown option: %s\n\n", a.c_str());
            printUsage();
            return false;
        }
    }
    if (o.photons < 1000 || o.photons > 200000000) {
        std::fprintf(stderr, "--photons must be between 1K and 200M\n");
        return false;
    }
    if (o.passes < 1 || o.radius <= 0.0f || o.exposure <= 0.0f || o.width < 0 || o.height < 0) {
        std::fprintf(stderr, "invalid --passes, --radius, --exposure, --width or --height\n");
        return false;
    }
    return true;
}

// Orbit camera for the preview window. It circles a target: the scene camera's, until a pan
// moves it.
struct Orbit {
    CameraDesc base;
    float yaw, pitch, dist;

    explicit Orbit(const CameraDesc& c) : base(c) {
        const vec3 off = c.eye - c.target;
        dist = length(off);
        yaw = std::atan2(off.x, off.z);
        pitch = std::asin(std::clamp(off.y / dist, -1.0f, 1.0f));
    }
    void rotate(float dx, float dy) {
        yaw -= 0.005f * dx;
        pitch = std::clamp(pitch + 0.005f * dy, -1.5f, 1.5f);
    }
    // Slides the camera and its target together, parallel to the image, so that whatever is at
    // the target's distance follows the mouse. dx and dy are fractions of the image's width and
    // height, and aspect is its width / height.
    void pan(float dx, float dy, float aspect) {
        const CameraDesc c = camera();
        const vec3 fwd = normalize(c.target - c.eye);
        const vec3 right = normalize(cross(fwd, c.up));
        const vec3 up = cross(right, fwd);
        const float viewHeight = 2.0f * dist * std::tan(0.5f * c.vfovDeg * kPi / 180.0f);  // at the target
        base.target += up * (dy * viewHeight) - right * (dx * viewHeight * aspect);
    }
    void zoom(float notches) { dist = std::clamp(dist * std::exp(-0.1f * notches), 0.2f, 50.0f); }
    CameraDesc camera() const {
        CameraDesc c = base;
        const float cp = std::cos(pitch);
        c.eye = base.target + vec3(cp * std::sin(yaw), std::sin(pitch), cp * std::cos(yaw)) * dist;
        return c;
    }
};

bool saveImage(Renderer& r, const std::string& path, float exposure) {
    std::vector<uint8_t> px;
    r.readImage(px, exposure);
    if (!writePNG(path, r.width(), r.height(), px.data())) {
        std::fprintf(stderr, "\nfailed to write %s\n", path.c_str());
        return false;
    }
    return true;
}

int run(const Options& opt) {
    if (opt.listDevices) {
        listDevices();
        return EXIT_SUCCESS;
    }

    const Scene baseScene = opt.model.path.empty() ? buildScene(opt.scene) : buildModelScene(opt.model);
    Scene scene = baseScene;  // with the main light where --light or the preview window put it
    float lightAz = 0.0f, lightEl = 0.0f;
    const bool movableLight = lightDirection(baseScene, lightAz, lightEl);
    const float baseAz = lightAz, baseEl = lightEl;
    if (opt.setLight) {
        if (!movableLight) throw std::runtime_error("this scene has no light that --light can move");
        lightAz = opt.lightAzimuth;
        lightEl = opt.lightElevation;
        placeLights(baseScene, scene, lightAz, lightEl);
    }
    RenderSettings rs;
    rs.width = opt.width > 0 ? opt.width : scene.width;
    rs.height = opt.height > 0 ? opt.height : scene.height;
    rs.photonsPerPass = (int)opt.photons;
    rs.initialRadiusPx = opt.radius;
    rs.seed = opt.seed;
    float exposure = scene.exposure * opt.exposure;
    const std::string out = opt.output.empty() ? scene.name + ".png" : opt.output;

    const std::unique_ptr<Renderer> gpu = createRenderer(scene, rs, opt.device);
    Renderer& renderer = *gpu;
    std::printf("GPU: %s\n", renderer.deviceName().c_str());
    std::printf("Scene '%s', %dx%d, %d photons/pass, ", scene.name.c_str(), rs.width, rs.height,
                rs.photonsPerPass);
    if (opt.seconds > 0.0) std::printf("%.1f s\n", opt.seconds);
    else std::printf("%d passes\n", opt.passes);
    if (movableLight) std::printf("Light: --light %.0f,%.0f\n", lightAz, lightEl);

    PreviewWindow window;
    const bool interactive = opt.window && window.create(rs.width, rs.height, "RayCore");
    if (interactive)
        std::printf("Preview: drag = orbit, middle-drag = pan, wheel = zoom, right-drag or Shift+drag = move "
                    "the light, +/- = exposure, S = save, R = reset view, L = reset light, Esc = quit\n");

    using Clock = std::chrono::steady_clock;
    const auto programStart = Clock::now();
    auto now = [&]() { return std::chrono::duration<double>(Clock::now() - programStart).count(); };

    Orbit orbit(scene.camera);
    double renderStart = now(), lastReport = -1.0, lastPresent = -1.0;
    bool done = false, saved = false, needPresent = false;

    for (;;) {
        if (interactive) {
            window.pump();
            if (!window.isOpen()) break;
            const PreviewWindow::Input in = window.takeInput();
            if (in.quit) break;
            bool moved = false;
            if (in.dragX != 0.0f || in.dragY != 0.0f) { orbit.rotate(in.dragX, in.dragY); moved = true; }
            if (in.panX != 0.0f || in.panY != 0.0f) {
                int cw = 0, ch = 0;
                window.clientSize(cw, ch);  // the image is stretched to fill it
                if (cw > 0 && ch > 0) {     // not minimized
                    orbit.pan(in.panX / (float)cw, in.panY / (float)ch, (float)rs.width / (float)rs.height);
                    moved = true;
                }
            }
            if (in.wheel != 0.0f) { orbit.zoom(in.wheel); moved = true; }
            if (in.resetView) { orbit = Orbit(scene.camera); moved = true; }
            if (moved) {
                renderer.setCamera(orbit.camera());
                renderStart = now();
                done = saved = false;
            }
            const bool dragLight = in.lightDragX != 0.0f || in.lightDragY != 0.0f;
            if (movableLight && (dragLight || in.resetLight)) {
                // Sideways turns the light about the vertical axis (a light behind the model
                // follows the mouse), up and down raise and lower it.
                const float oldAz = lightAz, oldEl = lightEl;
                lightAz = in.resetLight ? baseAz : lightAz - 0.3f * in.lightDragX;
                lightEl = in.resetLight ? baseEl : lightEl - 0.3f * in.lightDragY;
                placeLights(baseScene, scene, lightAz, lightEl);
                if (lightAz != oldAz || lightEl != oldEl) {
                    renderer.updateLights(scene);
                    renderStart = now();
                    done = saved = false;
                }
            }
            if (in.exposureSteps != 0) {
                exposure *= std::pow(2.0f, 0.5f * (float)in.exposureSteps);
                std::printf("\nexposure %.3f\n", exposure);
                needPresent = true;
            }
            if (in.resized) needPresent = true;
            if (in.save && renderer.passes() > 0 && saveImage(renderer, out, exposure)) {
                std::printf("\nwrote %s (%d passes)\n", out.c_str(), renderer.passes());
                saved = true;
            }
        }

        if (!done) {
            const double t = now() - renderStart;
            const bool finished = opt.seconds > 0.0 ? t >= opt.seconds : renderer.passes() >= opt.passes;
            if (finished) {
                renderer.synchronize();  // passes are queued ahead: let the last ones finish
                const double tEnd = now() - renderStart;
                done = true;
                std::printf("\rdone: %d passes, %.2f G photons in %.1f s (%.2f ms/pass)          \n",
                            renderer.passes(), renderer.photonsTraced() * 1e-9, tEnd,
                            1000.0 * tEnd / std::max(1, renderer.passes()));
                if (saveImage(renderer, out, exposure)) std::printf("wrote %s\n", out.c_str());
                if (movableLight && (lightAz != baseAz || lightEl != baseEl))
                    std::printf("light moved: --light %.0f,%.0f\n", lightAz, lightEl);
                saved = true;
                needPresent = true;
                if (!interactive) break;
            } else {
                renderer.renderPass();
                const int n = renderer.passes();
                const double tp = now() - renderStart;
                if (tp - lastReport >= 0.5) {
                    std::printf("\rpass %d  %.1f s  %.2f ms/pass  %.0f M photons/s   ", n, tp,
                                1000.0 * tp / n, renderer.photonsTraced() / tp * 1e-6);
                    std::fflush(stdout);
                    lastReport = tp;
                }
                if (opt.saveEvery > 0 && n % opt.saveEvery == 0) saveImage(renderer, out, exposure);
            }
        }

        if (interactive) {
            // The preview is scaled to the window and copied back while the GPU keeps rendering;
            // show it once it has arrived, then ask for the next one.
            int pw = 0, ph = 0;
            if (const uint8_t* px = renderer.finishedPreview(pw, ph)) {
                window.present(px, pw, ph);
                char status[96], title[320];
                if (done) std::snprintf(status, sizeof(status), "done, %d passes", renderer.passes());
                else std::snprintf(status, sizeof(status), "pass %d, %.1f s", renderer.passes(), now() - renderStart);
                if (movableLight)
                    std::snprintf(status + std::strlen(status), sizeof(status) - std::strlen(status),
                                  " - light %.0f,%.0f", lightAz, lightEl);
                std::snprintf(title, sizeof(title),
                              "RayCore - %s - %s - drag: orbit, middle-drag: pan, right-drag: light, wheel: zoom, "
                              "+/-: exposure, S: save, R/L: reset view/light",
                              scene.name.c_str(), status);
                window.setTitle(title);
            }
            // Each window update makes the desktop compositor share the GPU with the render (about
            // 4% at 30 updates a second), so refresh quickly while the image is changing fast and
            // less often as it settles: 30 a second just after a start or camera move, down to 4.
            const double t = now();
            const double interval = std::clamp((t - renderStart) / 8.0, 1.0 / 30.0, 0.25);
            const bool refresh = !done && (renderer.passes() == 1 || t - lastPresent >= interval);
            if ((needPresent || refresh) && !renderer.previewPending()) {
                int cw = 0, ch = 0;
                window.clientSize(cw, ch);
                renderer.requestPreview(cw, ch, exposure);
                lastPresent = t;
                needPresent = false;
            }
            if (done) window.wait(renderer.previewPending() ? 1 : 50);  // idle until there is input
        }
    }

    // Closing the window mid-render keeps the progress made so far.
    if (!saved && renderer.passes() > 0 && saveImage(renderer, out, exposure))
        std::printf("\nwrote %s (%d passes)\n", out.c_str(), renderer.passes());
    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parseArgs(argc, argv, opt)) return EXIT_FAILURE;
    try {
        return run(opt);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\nerror: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
