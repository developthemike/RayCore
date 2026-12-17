# RayCore

A CUDA-accelerated ray tracer in C++ that renders **caustics**: the bright, focused patterns
light makes after passing through a glass ball or a glass of water.

It uses **Stochastic Progressive Photon Mapping** (SPPM; Hachisuka & Jensen 2009) running on the GPU.

| `--scene cornell` | `--scene table` |
|---|---|
| ![Cornell box](renders/cornell.png) | ![Table](renders/table.png) |

`--scene bulb`: a red C7 Christmas light, switched on. Its proportions were measured from a
product photo. The red shadow on the table is light that passed through the coloured glass;
the shadows of the stem, the filament and the lead-in wires show inside it.

![Christmas light](renders/bulb.png)

## Features

- **Caustics**: through glass, water and nested glass/water interfaces, including caustics
  that are themselves seen through glass.
- **Glass of water**: a tapered glass with a water fill. Each surface knows the medium on
  both sides (glass/air, glass/water, water/air), so refraction between glass and water uses
  the correct relative index.
- **Dispersion**: the refractive index depends on wavelength (Cauchy model fitted to an
  Abbe number), so caustics get rainbow-tinted edges.
- **Absorption**: Beer-Lambert tint inside glass and water (and the coloured and black glass
  of the Christmas light).
- **Fresnel**: exact reflection/refraction weights, including total internal reflection.
- **Christmas light**: flame-shaped red glass, a glowing zigzag tungsten filament, a clear
  glass stem, a threaded nickel screw base, a black glass insulator and a solder contact,
  all built from analytic surfaces.
- **Shapes**: spheres, quads, disks, and quadrics of revolution at any orientation
  (cylinders, cones, spheroids, paraboloids, hyperboloids), with bounding-sphere groups.
- **Materials**: diffuse, glass/water, and metal from perfect mirror to glossy (GGX).
- **Lights**: quad, sphere and cylinder area lights, and soft-edged spotlights.
- **Live preview window** (Windows): watch the image converge, orbit the camera, adjust exposure.
- **No dependencies**: only the CUDA toolkit. The PNG writer and preview window are built in.

## Requirements

- An NVIDIA GPU. CUDA 13 supports Turing (RTX 20-series) and newer.
- CUDA Toolkit 12.x or 13.x.
- CMake 3.24 or newer.
- A C++17 host compiler: MSVC 2022+ on Windows, or GCC/Clang on Linux.

Tested on Windows 11 with an RTX 5090, CUDA 13.5 and Visual Studio 2026 (MSVC 19.52).
The code is portable, but it has not been tested on Linux. On Linux the preview window is
compiled out and the program renders straight to a PNG.

## Build

On Windows, open a **Developer PowerShell / x64 Native Tools prompt** for Visual Studio.
That puts `cl`, `cmake` and `ninja` on the PATH. Then:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The build targets the GPU in your machine (`CMAKE_CUDA_ARCHITECTURES=native`). To build for
other GPUs, list their architectures, e.g. `-DCMAKE_CUDA_ARCHITECTURES="86;89;120"`.

## Run

```powershell
build\raycore.exe                                       # Cornell box, live preview, saves cornell.png
build\raycore.exe --scene table                         # glass of water + crystal ball under a spotlight
build\raycore.exe --scene bulb                          # red Christmas light on a white table
build\raycore.exe --scene table --time 30 --no-window   # 30 seconds, no window
build\raycore.exe --width 1920 --height 1080 --passes 5000 --out big.png
```

| Option | Meaning | Default |
|---|---|---|
| `--scene NAME` | `cornell`, `table` or `bulb` | `cornell` |
| `--width N`, `--height N` | image size | per scene |
| `--passes N` | progressive passes | 2000 |
| `--time SEC` | render for a fixed time instead of a pass count | - |
| `--photons N` | photons per pass (`500K`, `4M`, ...) | 2M |
| `--radius PX` | initial photon gather radius in pixels | 2 |
| `--exposure E` | exposure multiplier | 1 |
| `--seed N` | random seed | 1 |
| `--out FILE` | output PNG | `<scene>.png` |
| `--save-every N` | also save every N passes | off |
| `--no-window` | no preview window | window on (Windows) |

**Preview window controls:**

| Input | Action |
|---|---|
| Left-drag | Orbit the camera |
| Wheel | Zoom |
| `+` / `-` | Change exposure |
| `S` | Save the image |
| `R` | Reset the view |
| `Esc` | Quit |

The image is saved automatically when the pass count or time limit is reached. Moving the
camera restarts the render.

**Speed:** on an RTX 5090 with the default 2M photons per pass, one pass takes about 1.0 ms
for the Cornell box (1024x1024) and 0.9 ms for the table (1280x720). The bulb has about 60
surfaces and takes about 1.55 ms. That is 1.3 to 2.2 billion photons per second, so the
default 2000 passes take 2 to 3 seconds. At 3840x2160 the bulb takes about 4.3 ms per pass.
The preview window adds 2 to 4%. Slower GPUs scale accordingly. To see the GPU's load, use
`nvidia-smi`: Task Manager's default 3D graph does not include CUDA work.

## How it works

A standard path tracer struggles with caustics from small lights. A caustic is light that
went from the lamp through glass onto a diffuse surface. A camera path can only find it by
randomly bouncing off the floor, through the glass, and exactly into the small lamp. That
almost never happens, so the result is noise. Photon mapping traces those paths from the
light instead. Each progressive pass has four steps, each a set of CUDA kernels
(`src/renderer.cu`):

1. **Camera pass** (`kCamera`): one thread per pixel follows the camera ray through mirrors,
   metal and glass, choosing reflection or refraction by Fresnel weight. It stops at the first
   diffuse surface. There it adds direct light with a shadow ray and stores a *visible point*:
   position, normal, throughput and search radius.
2. **Grid build** (`kGridCount`, CUB scan, `kGridFill`): visible points are inserted into
   a hashed uniform grid, using a counting sort so each cell's entries are stored together.
   A cell is twice as wide as the largest search radius, so each visible point overlaps at
   most 8 cells. The grid's size is therefore known in advance, with no read-back to the CPU.
   Neighbouring cells hash to neighbouring buckets, and threads of a warp that add to the
   same bucket combine their atomics.
3. **Photon pass** (`kPhotons`): each photon is emitted from a light and traced through the
   scene. At every diffuse bounce after the first, it adds its power to the visible points
   whose radius contains it (atomics, using 128-bit vector atomics on Hopper/Blackwell).
   Photons that passed through the glass ball or the water form the caustics. Path lengths
   vary a lot: about 3 bounces on average, but the longest of 32 photons often takes 12. So
   instead of one thread per photon, the kernel runs just enough threads to fill the GPU.
   Each warp fetches a new photon for every thread whose photon has ended, rather than
   waiting for its longest path.
4. **Update** (`kUpdate`): SPPM's progressive step shrinks each pixel's radius as photons
   accumulate. The estimate therefore converges to the exact solution: noise and blur both
   go to zero as passes increase.

Direct light comes from shadow rays and everything indirect comes from photons, so each light
path is counted exactly once. As a check, rendering with *only* photons (shadow rays turned
off) gives the same mean brightness to within 0.03%, for quad, sphere and cylinder lights.

Other details:

- **Dispersion**: when a path first reaches a dispersive medium it picks one wavelength. Its
  RGB weight is a CIE colour-matching-function response normalised to average 1 per
  channel. White light therefore stays white on average, but each wavelength refracts at
  its own angle.
- **Nested media**: every surface stores the medium in front of and behind it, so a ray
  always knows which indices of refraction and absorption apply. No medium stack is needed.
- **Sampling**: photons are emitted with a randomised low-discrepancy lattice (a new random
  shift every pass), and pixels use per-pixel shifted Kronecker sequences. Both converge
  faster than plain random numbers without producing patterns.
- **Glossy metal**: the camera path reflects off a microfacet normal drawn from the GGX
  distribution. On its own, that would show a small bright lamp in the metal only when a
  random reflection happens to hit it, which looks like fireflies. So the lamps are also
  sampled directly with shadow rays, and the two estimates are blended by multiple importance
  sampling.
- **Geometry**: the scenes are a few dozen analytic surfaces (spheres, quads, disks and
  quadrics of revolution such as cylinders, cones, spheroids and paraboloids). Each thread
  block copies them into shared memory and tests them in a flat loop. Constant memory would
  be the obvious place, but it is slow when the threads of a warp read different entries,
  as they do at every material and light lookup. A group of surfaces, such as the bulb's 46
  parts, can sit behind a bounding sphere, and a warp skips the whole group when none of its
  32 rays come near it.
- **Keeping the GPU busy**: the program queues up to four passes ahead and reads nothing back
  between passes, so the GPU never waits for the CPU. While it waits for the GPU, the CPU
  thread sleeps instead of spinning. The preview is scaled to the window on the GPU and
  copied back in the background. Every window update makes the Windows desktop compositor
  share the GPU, so the preview refreshes 30 times a second right after a start or camera
  move and slows to 4 times a second as the image settles.

## Code layout

| File | Contents |
|---|---|
| `src/renderer.cu` / `renderer.h` | CUDA kernels (intersection, materials, SPPM passes) and the host driver |
| `src/scene.h`, `src/scenes.cpp` | Scene description, building helpers, the built-in scenes |
| `src/vecmath.h` | Vector math, sampling, RNG, colour matching functions (host + device) |
| `src/main.cpp` | Command line, render loop, orbit camera |
| `src/preview.cpp` / `preview.h` | Win32 live preview window |
| `src/image_io.cpp` / `image_io.h` | Dependency-free PNG writer |

## Making your own scene

Add a function to `src/scenes.cpp` and register it in `buildScene()`. Building blocks:

```cpp
int air   = s.addMedium(1.0f, 0.0f, vec3(0.0f));                  // ior, Abbe number (0 = no dispersion), absorption
int glass = s.addMedium(1.5f, 40.0f, vec3(0.0f));
int clear = s.addDielectric(air, glass);                          // medium in front of / behind the surface
int lamp  = s.addEmitter(vec3(30.0f));                            // or addEmitter(radiance, coneDeg, softnessDeg) for a spot
int wall  = s.addDiffuse(vec3(0.7f));
int steel = s.addMirror(vec3(0.7f), 0.05f);                       // tint, roughness (0 = perfect mirror)
int edge  = s.withMedia(wall, glass, air);                        // copy of 'wall' that touches glass in front

s.addSphere(vec3(0, 0.5f, 0), 0.5f, clear);                       // normal points outward = front side
s.addQuad(corner, edgeU, edgeV, wall);                            // front side = cross(edgeU, edgeV)
s.addDisk(centre, normal, rInner, rOuter, material);
s.addCylinder(from, to, radius, material);                        // open tube
s.addCone(base, rBottom, rTop, height, material, inward);         // open truncated cone along +y

// Surfaces of revolution around any axis; y is measured along the axis from 'origin', and
// 'ref' fixes the rotation about it. Normals point away from the axis unless 'inward'.
s.addFrustum(origin, axis, ref, y0, r0, y1, r1, material, inward);       // radius r0 at y0, r1 at y1
s.addSpheroid(origin, axis, ref, yc, R, k, y0, y1, material, inward);    // r^2 = R^2 - k (y - yc)^2
s.addQuadric(origin, axis, ref, a, b, c, y0, y1, material, inward);      // r^2 = a y^2 + b y + c

int g = s.beginGroup();                                           // rays that miss the group's
/* ... add the parts of an object ... */                          // bounding sphere skip it
s.endGroup(g);

s.addGlassOfWater(base, rBottom, rTop, height, wall, bottom, fill, glassAir, glassWater, waterAir);
```

`addSpheroid` with k > 0 bulges (ellipsoid sections, like the bulb's glass and screw thread
crests); with k < 0 it pinches (hyperboloids, like the thread roots). Opaque surfaces that
touch coloured glass or water need `withMedia`, so that light reaching them is absorbed by
the medium it travelled through. Medium 0 (normally air) is the default on both sides.

Lights can be quads (emitting from their front side), spheres or cylinders. The scene should
be **closed**, e.g. inside a box: photons that escape are wasted, and nothing outside the
scene lights it.
