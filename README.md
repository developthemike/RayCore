# RayCore

A GPU ray tracer in C++ that renders **caustics**, the bright, focused patterns light makes
after passing through a glass ball or a glass of water, and **subsurface scattering**, the glow of
light inside wax, marble, jade or milk.

It uses **Stochastic Progressive Photon Mapping** (SPPM; Hachisuka & Jensen 2009) running on the
GPU, with CUDA on NVIDIA GPUs or OpenCL on GPUs of any vendor.

| `--scene cornell` | `--scene table` |
|---|---|
| ![Cornell box](renders/cornell.png) | ![Table](renders/table.png) |

`--scene bulb`: a red C7 Christmas light, switched on. Its proportions were measured from a
product photo. The red shadow on the table is light that passed through the coloured glass;
the shadows of the stem, the filament and the lead-in wires show inside it.

![Christmas light](renders/bulb.png)

`--scene translucent`: things light shines through, with a low sun behind them. The plaster ball
is opaque, so the side facing the camera is dark. The alabaster ball next to it is about as white,
but light scatters through it and it glows, as do the candle, the milk and the jade ring. The paper
screen lets light through too, and shows the shadow of the plant behind it.

![Candle, milk, jade, alabaster and paper lit from behind](renders/translucent.png)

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
- **Subsurface scattering**: light that enters wax, marble, jade or milk wanders about inside,
  each colour with its own mean free path, and comes out somewhere else. Works for any closed
  body, meshes included, and behind glass.
- **Diffuse transmission**: thin sheets such as paper, cloth and leaves pass part of the light
  to their other side.
- **Fresnel**: exact reflection/refraction weights, including total internal reflection.
- **Christmas light**: flame-shaped red glass, a glowing zigzag tungsten filament, a clear
  glass stem, a threaded nickel screw base, a black glass insulator and a solder contact,
  all built from analytic surfaces.
- **Shapes**: spheres, quads, disks, and quadrics of revolution at any orientation
  (cylinders, cones, spheroids, paraboloids, hyperboloids), with bounding-sphere groups.
- **Materials**: diffuse, thin translucent sheets, glass/water, scattering bodies, and metal
  from perfect mirror to glossy (GGX).
- **Lights**: quad, sphere and cylinder area lights, and soft-edged spotlights.
- **FBX import**: triangle meshes from binary FBX files, with their materials mapped to glass,
  metal, scattering bodies, thin sheets or diffuse, rendered in a studio with a low sun. Meshes use a BVH on the GPU.
- **Live preview window** (Windows, and Linux with X11): watch the image converge, orbit and
  pan the camera, adjust exposure.
- **Two GPU backends**: CUDA for NVIDIA GPUs, and OpenCL for GPUs of any vendor.
- **No dependencies** beyond the CUDA toolkit or OpenCL, and Xlib for the window on Linux. The
  PNG writer and preview window are built in.

## Requirements

- CMake 3.24 or newer.
- A C++17 compiler: MSVC 2022+ on Windows, or GCC/Clang on Linux.
- At least one GPU backend:
  - **CUDA**, for NVIDIA GPUs: CUDA Toolkit 12.x or 13.x. CUDA 13 supports Turing (RTX
    20-series) and newer.
  - **OpenCL**, for any GPU whose driver supports OpenCL 1.2 or newer: the OpenCL headers and
    ICD loader to build, and the GPU's OpenCL driver to run. On Ubuntu that is
    `opencl-headers` and `ocl-icd-opencl-dev`, plus `intel-opencl-icd` for Intel GPUs. On
    Windows the CUDA toolkit includes the headers and loader, so a CUDA build has both backends.
- For the preview window on Linux, the X11 headers: `libx11-dev` on Ubuntu. Without them the
  program renders straight to a PNG.

The CUDA backend was tested on Windows 11 with an RTX 5090, CUDA 13.5 and Visual Studio 2026
(MSVC 19.52). It also builds on Linux with CUDA 13.5 and GCC 15, but has not been run there.
Its code for subsurface scattering and thin sheets has not been run on an NVIDIA GPU yet: it
compiles, and emulated on a CPU its kernels gave the same images as the OpenCL ones, up to noise.
The OpenCL backend was tested on Ubuntu 26.04 with GCC 15 and Intel's compute
runtime 26.05, on an Intel Arc A550M and an Intel Iris Xe. The Linux preview window was tested
on the same machine's GNOME desktop, which runs X11 programs through XWayland.

## Build

On Windows, open a **Developer PowerShell / x64 Native Tools prompt** for Visual Studio.
That puts `cl`, `cmake` and `ninja` on the PATH. Then:

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

On Linux, for example Ubuntu with an Intel GPU:

```bash
sudo apt install cmake g++ opencl-headers ocl-icd-opencl-dev intel-opencl-icd libx11-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

The build includes each backend whose toolkit it finds, and the configure step prints which.
To require a backend or leave it out, pass `-DRAYCORE_CUDA=ON` or `OFF`, and likewise
`-DRAYCORE_OPENCL`. On Linux it also prints `RayCore preview window: X11`, or `none` if it
found no X11 headers.

The CUDA backend targets the GPU in your machine (`CMAKE_CUDA_ARCHITECTURES=native`). To build
for other GPUs, list their architectures, e.g. `-DCMAKE_CUDA_ARCHITECTURES="86;89;120"`. The
OpenCL kernels are compiled by the GPU driver when the program starts; the build embeds their
source in the executable.

## Run

```powershell
build\raycore.exe                                       # Cornell box, live preview, saves cornell.png
build\raycore.exe --scene table                         # glass of water + crystal ball under a spotlight
build\raycore.exe --scene bulb                          # red Christmas light on a white table
build\raycore.exe --scene translucent                   # candle, milk, jade and paper lit from behind
build\raycore.exe --scene table --time 30 --no-window   # 30 seconds, no window
build\raycore.exe --width 1920 --height 1080 --passes 5000 --out big.png
build\raycore.exe --model window.fbx --model-up z       # an FBX model, lit in a studio
build\raycore.exe --list-devices                        # the GPUs the renderer can use
build\raycore.exe --backend opencl --device 1           # OpenCL, on the second device listed
```

On Linux the program is `build/raycore`, with the same options. Where it cannot open a window,
such as over SSH without X forwarding, it says why and renders to the PNG.

| Option | Meaning | Default |
|---|---|---|
| `--scene NAME` | `cornell`, `table`, `bulb` or `translucent` | `cornell` |
| `--model FILE` | render a binary FBX model instead ([below](#importing-fbx-models)) | - |
| `--model-up AXIS` | the model's up axis, if the file has it wrong: `x`, `y`, `z`, `-x`, `-y`, `-z` | from the file |
| `--model-turn DEG` | turn the model about the vertical axis | 0 |
| `--light AZ,EL` | direction of the main light, in degrees ([below](#moving-the-light)) | the scene's |
| `--width N`, `--height N` | image size | per scene |
| `--passes N` | progressive passes | 2000 |
| `--time SEC` | render for a fixed time instead of a pass count | - |
| `--photons N` | photons per pass (`500K`, `4M`, ...) | 2M |
| `--radius PX` | initial photon gather radius in pixels | 2 |
| `--exposure E` | exposure multiplier | 1 |
| `--seed N` | random seed | 1 |
| `--out FILE` | output PNG | `<scene>.png`, or the model's file name |
| `--save-every N` | also save every N passes | off |
| `--no-window` | no preview window | window on |
| `--backend NAME` | `cuda` or `opencl` | CUDA if there is a CUDA GPU, else OpenCL |
| `--device N` | OpenCL device, numbered as `--list-devices` shows them | the fastest GPU |
| `--list-devices` | list the GPUs the renderer can use, then exit | - |

**Preview window controls:**

| Input | Action |
|---|---|
| Left-drag | Orbit the camera |
| Middle-drag | Pan: move the camera sideways, up and down |
| Right-drag, or Shift + left-drag | Move the light |
| Wheel | Zoom |
| `+` / `-` | Change exposure |
| `S` | Save the image |
| `R` | Reset the view |
| `L` | Reset the light |
| `Esc` | Quit |

The image is saved automatically when the pass count or time limit is reached. Moving the
camera or the light restarts the render.

### Moving the light

Each scene has a main light that can be moved: the sun in the table, translucent and model
scenes, the ceiling lamp in the Cornell box, and the key light and softbox together in the
bulb scene. Its direction is given as seen from the middle of the scene:

- **Azimuth**: 0 is from the front (the camera's side), 90 from the right, 180 from behind,
  and -90 from the left.
- **Elevation**: degrees above the horizon, where 90 is straight overhead.

In the preview window, right-drag sideways to swing the light around the scene, and up or down
to raise or lower it. The window title shows the direction. When the render finishes, the
program prints the matching option, such as `--light 117,35`, so the same lighting can be
rendered again without the window:

```powershell
build\raycore.exe --scene table --light 100,30            # the sun from the right
build\raycore.exe --model window.fbx --model-up z --light 160,30
build\raycore.exe --scene translucent --light 0,35        # from the front, plaster and alabaster look alike
```

The lights keep their brightness on the scene wherever they go. A light that would pass
through a wall or the ceiling moves closer instead and gets smaller in proportion, and a
spotlight's cone widens to cover the same area. The Cornell box's lamp slides across the
ceiling and stops at its edges.

**Speed:** on an RTX 5090 with the default 2M photons per pass, one pass takes about 1.0 ms
for the Cornell box (1024x1024) and 0.9 ms for the table (1280x720). The bulb has about 60
surfaces and takes about 1.55 ms. That is 1.3 to 2.2 billion photons per second, so the
default 2000 passes take 2 to 3 seconds. At 3840x2160 the bulb takes about 4.3 ms per pass.
The preview window adds 2 to 4%. Slower GPUs scale accordingly. To see the GPU's load, use
`nvidia-smi`: Task Manager's default 3D graph does not include CUDA work.

With OpenCL on an Intel Arc A550M laptop GPU, a pass takes about 10.8 ms for the Cornell box,
10.6 ms for the table and 18.5 ms for the bulb, so the default 2000 passes take 21 to 37
seconds. The translucent scene takes about 26 ms per pass, or 52 seconds, as photons take many
steps inside the milk and the wax. The integrated Iris Xe takes about 32 ms per pass for the
Cornell box. With the preview window open, the Arc's passes take less than 1% longer.

### Importing FBX models

`--model FILE` loads a binary FBX file and renders it in place of a built-in scene. Version
7.0 or newer is supported, which Blender, Maya, 3ds Max and Fusion export by default; ASCII
FBX is not. The importer:

- reads every mesh with its node transforms;
- converts the file's units to metres;
- triangulates polygons;
- keeps the file's normals, so smooth and hard edges look as modelled.

Each material becomes one of the renderer's materials, chosen by its name and values:

| Material | Becomes |
|---|---|
| name contains glass, crystal, water, ice, liquid or transparent, or opacity below 1 | glass, tinted by its diffuse colour; water if the name contains water, liquid or ice |
| name contains mirror | a perfect mirror |
| name contains a metal (steel, chrome, gold, aluminium, ...) | glossy metal; satin, brushed or matte make it rougher, polished or chrome smoother |
| name contains wax, candle, marble, alabaster, jade, milk, skin or soap, on closed meshes | a body that scatters light inside, in its diffuse colour |
| name contains paper, cloth, leaf (or leaves) or curtain, on open meshes | a thin sheet that passes on part of the light, in its diffuse colour |
| anything else | diffuse, in its diffuse colour |

If a name fits several rows, glass, mirror and metal win, so "milk glass" is glass and "gold leaf"
is metal. A scattering or thin-sheet name wins over an opacity below 1, and over "ice", so "rice
paper" is paper. Candlesticks, candle holders, soap dishes, soapstone, wallpaper, and waxed or
skinned things are not taken for wax, soap, paper or skin.

A glass material's colour is the colour of light that has crossed the glass once. The tint
comes from absorption inside the glass, scaled by the material's average thickness as
measured from its meshes. Glass meshes should therefore be closed and have thickness, as real
glass does. Textures are not read.

**Scattering bodies** are as dense as the real material, and their diffuse colour is the colour a
thick piece has. Two things to know:

- Their meshes must be closed, with no holes: light has to stay inside until it comes out through
  the surface. If any mesh with the material has a gap, the material is treated as if it had
  another name, usually as diffuse, and the material list says so. Give a marble floor made of a
  single plane its own material, so that a marble statue can still scatter light.
- Light travels at least 2 mm between collisions in the densest colour, because the renderer makes
  denser bodies too dark. Real marble and milk are 6 to 8 times denser than that and skin twice, so
  small things made of them look more translucent than they should, rather like wax. Their colour
  stays right. The list gives both distances. (Models that are rescaled keep their real density
  where it fits this limit.)

**Thin sheets** must be single surfaces without thickness. A closed mesh, such as a cushion or a
curtain modelled with two sides, stays diffuse, and the list says so. The diffuse colour is the
light the sheet does not absorb, of which 35% (cloth) to 50% (leaves) goes through. Lit from the
front, a sheet is therefore darker than a diffuse surface of the same colour.

The model stands on the floor of a grey studio, centred. It is rescaled only if it is smaller
than 5 cm or larger than 100 m. A small, bright "sun" shines on it from behind, on the left and
45 degrees up, so light through coloured glass falls on the floor in front of it. A dim panel
on the ceiling fills in the shadows. `--light` or a right-drag in the preview window moves the
sun. The camera looks at the model from the front, slightly right and above, and the preview
window can orbit, pan and zoom from there.

Some programs write a Y-up file whose model is actually Z-up, so the model lies on its back.
`--model-up z` stands it up, and `--model-turn 180` shows the other side.

The program lists the materials it found and what each became:

```
Model: 125478 triangles, 17 materials, 3.70 x 5.80 x 0.66 m (w x h x d)
  Cathedral Glass - Deep Blue          glass, 7.1 mm thick on average
  Lead Came                            diffuse
  Cathedral Stone                      diffuse
```

Scattering bodies and thin sheets are listed like this:

```
  Candle Wax                           wax, scatters light every 3.1 mm
  White Marble                         marble, scatters light every 2.3 mm (really 0.4 mm)
  Rice Paper                           paper, a thin sheet
  Marble Floor                         diffuse (its mesh is not closed, so it cannot scatter light inside)
```

A model can have up to 56 materials, at most 31 of them glass or scattering bodies, and
up to 16 million triangles.

## How it works

A standard path tracer struggles with caustics from small lights. A caustic is light that
went from the lamp through glass onto a diffuse surface. A camera path can only find it by
randomly bouncing off the floor, through the glass, and exactly into the small lamp. That
almost never happens, so the result is noise. Photon mapping traces those paths from the
light instead. Each progressive pass has four steps, each a set of GPU kernels. The CUDA
kernels in `src/renderer.cu` are described here; the OpenCL kernels in
`src/renderer_opencl.cl` do the same, with the differences listed [below](#the-opencl-backend):

1. **Camera pass** (`kCamera`): one thread per pixel follows the camera ray through mirrors,
   metal and glass, choosing reflection or refraction by Fresnel weight. It stops at the first
   diffuse surface. There it adds direct light with a shadow ray and stores a *visible point*:
   position, normal, throughput and search radius. The surface of a body that scatters light
   inside gets a visible point too.
2. **Grid build** (`kGridCount`, CUB scan, `kGridFill`): visible points are inserted into
   a hashed uniform grid, using a counting sort so each cell's entries are stored together.
   A cell is twice as wide as the largest search radius, so each visible point overlaps at
   most 8 cells. The grid's size is therefore known in advance, with no read-back to the CPU.
   Neighbouring cells hash to neighbouring buckets, and threads of a warp that add to the
   same bucket combine their atomics.
3. **Photon pass** (`kPhotons`): each photon is emitted from a light and traced through the
   scene. At every diffuse bounce after the first, and wherever it comes out of a scattering
   body, it adds its power to the visible points whose radius contains it (atomics, using
   128-bit vector atomics on Hopper/Blackwell).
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
- **Meshes**: imported triangles are kept in global memory behind a bounding volume
  hierarchy. It is built on the CPU with a binned surface-area heuristic (16 bins, up to 8
  triangles per leaf), and rays walk it with a small stack, nearer child first. Lighting uses
  the interpolated vertex normals. Ray offsets and the inside/outside test use the true
  triangle normal, so smooth shading never lets a ray leak through a surface. A stained-glass
  window of 125,000 triangles renders at about 2 ms per pass on an RTX 5090 (2.6 ms with
  OpenCL).
- **Keeping the GPU busy**: the program queues up to four passes ahead and reads nothing back
  between passes, so the GPU never waits for the CPU. While it waits for the GPU, the CPU
  thread sleeps instead of spinning. The preview is scaled to the window on the GPU and
  copied back in the background. Every window update makes the Windows desktop compositor
  share the GPU, so the preview refreshes 30 times a second right after a start or camera
  move and slows to 4 times a second as the image settles.

### Light inside things

A medium can scatter light as well as absorb it. A photon that enters a body of such a medium
goes on a **random walk**: it flies some distance, is absorbed there or sent off in a new
direction, and so on until it reaches the surface again and gets out. The walk is traced through
the actual shape, not looked up in a diffusion formula for a flat, endless slab, so thin parts,
edges, holes and things inside the body come out right.

- **Seeing the light**: each time a walk reaches the surface, the photon adds the share of its
  power that gets out to the visible points there. So the surface of a scattering body gathers
  the light that leaves it just as a diffuse surface gathers the light that arrives, and the
  progressive radius reduction works the same. Light that crosses the body without any
  collision is followed by the camera paths instead, which either stop at the surface or go
  straight on, by how much light gets through.
- **Colour**: each colour is scattered and absorbed at its own rate, so light that has come far
  through the candle is a deeper yellow. A step is drawn for one colour and weighted for all three
  in a way that keeps the photon's total power the same, so no photon gets bright enough to show
  as a speck.
- **Thin sheets** have no inside. A photon is reflected, passed to the other side or absorbed,
  and the camera gathers the light of one side or the other, chosen by how much each contributes.
- **Speed**: inside a body only its own surfaces can be in the way, so a step tests just those.
  A walk ends after 4096 steps, which only bodies hundreds of mean free paths thick can notice.
  The code for all this would slow the other scenes down by about a fifth, so the kernels are
  built with and without it, and those scenes run the version without.

One thing is approximate. Light that comes out is taken to have forgotten its direction, so it
leaves evenly in all directions apart from the Fresnel reflection at the surface. That holds
after a few collisions, less so for bodies only a few mean free paths thick. Three checks:

- A white body in an evenly lit white room must be invisible. It is, to within 0.2%, for
  refractive indices of 1.3 and 1.5. The worst case is an index of 1.0, which reflects no light
  back inside: a ball ten mean free paths across is then 2% too dark.
- Against a separate brute-force path tracer without this approximation, a solid ball is within
  1.3% in every colour channel (5% on its brightly lit top), a hollow globe with walls two mean
  free paths thick within about 3%, a thin sheet within 0.4% and the whole image within 0.2%.
- A ball made of triangles gives the same result as a true sphere, to within 0.2%.

### The OpenCL backend

The OpenCL kernels follow the CUDA kernels step for step and draw the same samples for the
same seed. Their renders match the CUDA renders in `renders/` to within the rendering noise
(PSNR 39 to 43 dB); `translucent.png` there is an OpenCL render. The differences:

- **CUB**: where the CUDA backend calls CUB (the largest radius, the prefix sum of the bucket
  counts), the OpenCL backend runs its own reduction kernel and a three-kernel scan.
- **Warps**: warp operations become sub-group operations, used where the device has them.
  These are one atomic per sub-group to fetch photons (`cl_khr_subgroups`,
  `cl_intel_subgroups` or OpenCL 3.0 sub-groups), skipping bounding groups together
  (`cl_khr_subgroup_non_uniform_vote`) and float atomic adds (`cl_ext_float_atomics`).
  Without them the kernels use plain OpenCL 1.2: one atomic per photon, each ray skips a group
  on its own, and float adds by compare-and-swap. The start-up line names the features in use.
  The environment variable `RAYCORE_OPENCL_PORTABLE=1` turns them off, to rule them out when a
  driver misbehaves.
- **Translucency**: the CUDA kernels that trace rays are compiled twice, with and without the
  code for scattering media and thin sheets (a template argument). The OpenCL kernels are compiled
  when the program starts, so only the version the scene needs is built (`RC_TRANSLUCENT`).
- **Grid build**: each entry has its own atomic; there is no combining of a warp's atomics.
  The scene tables go in local memory, OpenCL's name for shared memory.
- **No 64-bit integers**: the sample sequences and the grid's cell hash are computed from
  32-bit halves, with the same results. Many GPUs, Intel's among them, emulate 64-bit integer
  arithmetic, which is slow, and Intel's compiler got it wrong: a carry out of a 64-bit
  addition corrupted the high bits, and a ghost copy of the image appeared 255 pixels higher.
- **Photon threads**: OpenCL cannot report how many threads a kernel can run at once, so the
  number of work-items for the photon pass is estimated. On Intel GPUs the estimate is EUs ×
  threads per EU × the widest sub-group; on other GPUs it is 2048 per compute unit.

## Code layout

| File | Contents |
|---|---|
| `src/renderer.h` | The renderer interface, and `createRenderer`, which picks a backend |
| `src/backends.cpp` / `backends.h` | Backend and device choice, `--list-devices` |
| `src/gpu_data.cpp` / `gpu_data.h` | The scene tables and constants both backends upload, and the mesh BVH builder |
| `src/renderer.cu` | CUDA kernels (intersection, materials, SPPM passes) and the CUDA host driver |
| `src/renderer_opencl.cl` | OpenCL kernels, the same steps as the CUDA kernels |
| `src/renderer_opencl.cpp` | OpenCL host driver: device setup, kernel build, passes, preview |
| `cmake/embed_text.cmake` | Embeds the OpenCL kernel source in the executable |
| `src/scene.h`, `src/scenes.cpp` | Scene description, building helpers, the built-in scenes |
| `src/light_rig.cpp` | Moving a scene's main light (`--light`, right-drag) |
| `src/fbx.cpp` / `fbx.h` | Binary FBX reader, with its own zlib inflate: meshes, transforms, materials |
| `src/model.cpp` / `model.h` | `--model`: maps the FBX materials, builds the studio, lights and camera |
| `src/vecmath.h` | Vector math, sampling, RNG, colour matching functions (host + device) |
| `src/main.cpp` | Command line, render loop, orbit camera |
| `src/preview.cpp` / `preview.h` | Live preview window: the interface and the Win32 version |
| `src/preview_x11.cpp` | The X11 version of the preview window, for Linux |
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
int wax   = s.addMedium(1.45f, 0.0f, vec3(0.08f, 0.35f, 1.3f),    // absorption and
                        vec3(30.0f, 32.0f, 34.0f));               // scattering, per unit of length
int candle = s.addDielectric(air, wax);                           // surface of a body of wax
int paper = s.addDiffuse(vec3(0.5f), vec3(0.4f));                 // thin sheet: reflects 50%, passes on 40%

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

s.lightRig.mode = LightRig::Orbit;                                // let --light and right-drag move
s.lightRig.prims = {(int)s.prims.size()};                         // the light added next,
s.lightRig.pivot = aim;                                           // turning it about 'aim',
s.lightRig.lo = roomLo; s.lightRig.hi = roomHi;                   // inside this box
s.addQuad(corner, edgeU, edgeV, lamp);
```

`addSpheroid` with k > 0 bulges (ellipsoid sections, like the bulb's glass and screw thread
crests); with k < 0 it pinches (hyperboloids, like the thread roots). Opaque surfaces that
touch coloured glass or water need `withMedia`, so that light reaching them is absorbed by
the medium it travelled through. Medium 0 (normally air) is the default on both sides.

A medium with a scattering coefficient needs a closed body around it, made of surfaces that name
the medium on their inner side. Its surface can also be a glass wall, as for the milk. Light goes
1 / (absorption + scattering) between collisions on average. The shorter that is compared with the
body, the more solid the body looks; the less it absorbs compared with what it scatters, the paler.
To use measured values, such as those of [Jensen et al.
2001](https://graphics.stanford.edu/papers/bssrdf/), take the *reduced* scattering coefficient
and convert to scene units: in the translucent scene one unit is 10 cm, so values per mm are
multiplied by 100. Some limits:

- The mean free path should stay above 0.002 units. Rays start 0.0002 units off a surface, which
  makes denser bodies 1 to 4% too dark.
- Opaque things inside a scattering body need `withMedia`, or its light passes through them.
- Medium 0 and the medium the camera is in cannot scatter.

Lights can be quads (emitting from their front side), spheres or cylinders. The scene should
be **closed**, e.g. inside a box: photons that escape are wasted, and nothing outside the
scene lights it.
