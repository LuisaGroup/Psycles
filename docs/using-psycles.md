# Using Psycles

[Back to Psycles](../README.md) · [Gallery](render-gallery.md)

## Build and render a test scene

Start with [platform dependencies](../BUILD.md#prerequisites). These commands assume a single-configuration Ninja build, the pinned LuisaCompute submodule, OpenImageIO and a working CPU fallback backend. The example builds just the CPU backend. The fixture needs no downloaded scene or NanoVDB files.

```sh
git clone --recurse-submodules https://github.com/LuisaGroup/Psycles.git
cd Psycles
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPSYCLES_ENABLE_USD=OFF -DPSYCLES_BUILD_BLENDER_PLUGIN=OFF \
  -DPSYCLES_ENABLE_LUISA_FALLBACK=ON -DPSYCLES_ENABLE_OPENIMAGEIO=ON \
  -DPSYCLES_ENABLE_LUISA_CUDA=OFF -DPSYCLES_ENABLE_LUISA_DX=OFF \
  -DPSYCLES_ENABLE_LUISA_HIP=OFF -DPSYCLES_ENABLE_LUISA_VULKAN=OFF \
  -DPSYCLES_ENABLE_LUISA_METAL=OFF -DPSYCLES_ENABLE_LUISA_METAL4=OFF \
  -DPSYCLES_ENABLE_LUISA_SIMD=OFF
cmake --build build --parallel 2 --target psycles_render_pbrt_scene \
  psycles_bridge_pbrt_tests psycles_pbrt_material_tests
ctest --test-dir build -R '^psycles.bridge_pbrt(_materials)?$' --output-on-failure -j1
build/bin/psycles_render_pbrt_scene tests/fixtures/pbrt/gbuffer.pbrt \
  --backend fallback --scheduler megakernel --spectrum hero_4 --gbuffer \
  --spp 64 --seed 17 --report report.json --exr linear.exr --png preview.png
```

The example writes a 96 × 64 PNG, a linear EXR with extra surface data and a JSON report. Check `complete`, `finite`, `min_spp`, `max_spp` and the reported approximations. For GPU rendering, USD or Blender, enable the corresponding options and follow the [build and packaging guide](../BUILD.md). After installing the extension, select **Psycles** in Blender’s **Render Properties → Render Engine**.

## Scene inputs

| Input | Entry point | Scope |
| --- | --- | --- |
| Blender | [Extension](../src/bridge/blender/addon/psycles/) or `psycles_render_blender_scene` | F12 and viewport integration. The standalone CLI consumes an exported scene package. [Cycles compatibility](cycles-compatibility.md) tracks tested shader nodes, passes and gaps. |
| OpenUSD | `psycles_render_usd_scene` | Composed stages, instances, curves, volumes, UDIMs and Ptex. Material translation includes UsdPreviewSurface and subsets of [OpenPBR via MaterialX](usd_openpbr.md), [PxrSurface](usd_pxr_surface.md) and MDL. Check importer diagnostics, particularly for layered materials and proprietary nodes. |
| [PBRT-v4](pbrt-v4.md) | `psycles_pbrt_inspect`, `psycles_render_pbrt_scene` | Native parsing, includes, spectra, participating media and [PBRT material models](pbrt-materials.md). The CLI runs Psycles transport. It records the requested PBRT integrator and sampler and reports substitutions. Some analytic shapes are tessellated. |
| [Smaray SMS v3](smaray.md) | `psycles_render_sms_scene` | Native binary input, authored subdivision with OpenSubdiv, static grooms and separate reflection and transmission limits. Some absorption and scattering inputs remain unsupported. |
| Embedding | [C++ scene types](../include/psycles/scene/scene.h), [C ABI](../include/psycles/bridge/capi/api.h), [Python](../src/bridge/capi/psycles_core.py) | Construct and update a scene database, compile a session and request film passes. Available settings depend on the binding. |

For Python, add the installed `bin/` to `sys.path` and call `import psycles_core`.
The `PsyclesRuntime` component installs the module beside its native library.
When using the source tree, add `src/bridge/capi/` and pass the library path
to `psycles_core.load_capi(path)` or set `PSYCLES_CAPI_LIB`.

**MaterialX in the camera scene.** [Camera at Dusk](render-gallery.md#camera-at-dusk) uses [scalar-strength tangent normal maps](https://github.com/AcademySoftwareFoundation/MaterialX/blob/v1.39.3/libraries/stdlib/stdlib_defs.mtlx#L2603-L2610) (`ND_normalmap_float`) and [surface mixes](https://github.com/AcademySoftwareFoundation/MaterialX/blob/v1.39.3/libraries/stdlib/stdlib_defs.mtlx#L3526-L3530) (`ND_mix_surfaceshader`). The mix keeps both surface closures. A factor of zero selects the background and one selects the foreground. The importer supports nested mixes with scalar or texture masks. Branch-specific media and dispersion are unsupported. Normal maps use the mesh tangent frame. A Standard Surface material can route one map to both `normal` and `coat_normal`, as the camera body does.

Standard Surface also accepts explicit world-space vectors for the base normal, coat normal and tangent. The importer rotates these directions once on Y-up stages and preserves them on Z-up stages. A connected map takes precedence over a constant. Its shading normal is already in the renderer’s frame.

## Rendering architecture

1. **Translate once.** Each frontend resolves source assets, material bindings and transforms into a shared scene database. The compiler lowers material graphs to Cycles Shader Virtual Machine operations and closures. Supported paths use direct JIT translation or bytecode evaluation. OSL scripts need the Luisa OSL build.
2. **Choose transport.** The core defaults to a Cycles-style path tracer, linear RGB and tabulated Sobol. Other samplers include Sobol-Burley, PMJ02BN and Independent. The PBRT CLI defaults to RGB and accepts `--spectrum xyz3` or `--spectrum hero_4`. See [camera models](#camera-models) for optical projection and wavelength sampling.
3. **Trace and shade.** The megakernel keeps a path together. Wavefront schedulers split work into queues that can suspend and resume on resource misses. The C++ engine defaults to `megakernel`, while the USD CLI defaults to `wavefront-staged`. Select the latter explicitly for large scenes with paging.
4. **Resolve the film.** Request linear passes for numerical comparisons. Display transforms change the appearance of highlights and saturated colors. OpenColorIO support covers affine shader color transforms where available.

The renderer includes direct lighting, debug integrators and manifold caustics (MNEE and SMS). [SPPM](sppm.md) gathers selected specular paths on surfaces and in media. It has finite-radius bias and restrictions on lights and interfaces. Its separate passes already contribute to Combined. The [integrator registry](../src/render/integrators/registry/registry.cpp) also includes experimental BDPT, PSSMLT, MMLT, Veach MLT, gradient-domain PT and ReSTIR PT. Their scheduler, feature and frontend coverage varies.

**Material choices matter.** PBRT coated materials use a stochastic layer walk. The PBRT CLI leaves optional rough GGX energy compensation off for single-scattering comparisons. `--multi-ggx` enables it on eligible bare rough glass and metal. USD OpenPBR thin sheets use their own `--openpbr-thin-scatter` control, default `multi`. The [material tests](pbrt-materials.md) distinguish declaration coverage, numerical checks and rendered comparisons.

## Camera models

Psycles selects the projection when it builds the ray-generation kernel. The USD renderer uses the standard camera by default. It supports thin-lens depth of field and can opt into an authored Classic 3DE distortion model, an OpenCV pinhole or fisheye distortion model (`OmniLensDistortionOpenCvPinholeAPI` / `OmniLensDistortionOpenCvFisheyeAPI`), or a compound lens. The PBRT-v4 frontend reads realistic camera prescriptions through the same lens loader.

For a USD perspective camera, select `--camera-model authored --enable-depth-of-field`. Save the following as `scene.usda` to test a singlet, a circular stop and a triangle at the focus distance. The stage uses `metersPerUnit = 1`. USD film apertures are tenths of a stage unit, so 0.24 × 0.16 gives a 24 × 16 mm sensor.

```usda
#usda 1.0
(
 metersPerUnit = 1
 upAxis = "Y"
)
def Camera "Eye" {
    float horizontalAperture = 0.24
    float verticalAperture = 0.16
    float focalLength = 0.5
    float focusDistance = 0.887
    custom asset psycles:lens:file = @./singlet.dat@
    custom float psycles:lens:stopDiameterMm = 8
    custom float[] psycles:lens:abbeNumbers = [60, 0, 0]
}
def Mesh "Card" {
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-0.17,-0.10,-0.887),(0.16,-0.10,-0.887),(0,0.135,-0.887)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
}
def DomeLight "Sky" {
    color3f inputs:color = (0.35,0.45,0.65)
    float inputs:intensity = 1.0
}
```

Save the following as `singlet.dat` beside the USD layer. Rows run from the subject to the sensor. Each gives a signed radius in mm, spacing in mm, the refractive index on the sensor side and the clear diameter in mm. The final row is a stop. The optional stop override caps the physical opening at 8 mm. The prescription determines the focal length and pupil, so changing the camera’s nominal f-number alone will not resize this stop.

```text
50  5  1.5  22
-50 2  1    22
0   0  0    18
```

Run the USD renderer with a wavelength-sampling spectrum such as Hero4. The log should report three surfaces, a 50.85 mm effective focal length, an 8 mm stop and `dispersion=abbe_hero`.

```sh
build/bin/psycles_render_usd_scene --usd scene.usda --camera /Eye \
  --camera-model authored --enable-depth-of-field --spectrum hero_4 \
  --backend vk --scheduler wavefront-staged --width 960 --height 640 \
  --sampler pmj02bn --spp 64 --out-exr linear.exr --out-png preview.png
```

- **Focus and exposure.** The renderer calibrates focus at the design wavelength and samples the exit pupil. Rays blocked by the stop contribute zero. The sensor weight includes obliquity and the probability of sampling that pupil point. Check the linear EXR before adjusting display exposure.
- **Dispersion.** Supply one Abbe number per row, with zero for air, stops or an achromatic medium. A two-term Cauchy model estimates refractive index from wavelength. The camera follows the hero wavelength through the lens, including cemented glass interfaces. Omit the array or set all entries to zero to disable dispersion.
- **Texture filtering.** The primary ray and its two differentials share a physical pupil point and wavelength. Neighboring film positions are one full-frame pixel apart, independent of sample count and film tiling.

Check the `PSYCLES_CAMERA_MODEL` log for the surface count, sensor diagonal, effective focal length and dispersion mode. The compound model covers geometric refraction and vignetting. It does not simulate internal reflections or diffraction. See [Camera at Dusk](render-gallery.md#camera-at-dusk) for the gallery settings.

## Fitting a scene in memory

Virtual texturing (VT) and out-of-core acceleration structures (OOC) are opt-in. Use `--scheduler wavefront-staged` with the PBRT renderer for paging. **Enabling VT without a positive cap selects automatic budgeting.** The planner reserves room for geometry builds and checks live memory again after the top-level acceleration structure is ready. It accounts for the film, light data, queues, scratch, a safety margin and the actual page formats. It fits the whole atlas when possible and admits a smaller working set under pressure.

| Frontend | Automatic | Fixed at 1 GiB |
| --- | --- | --- |
| PBRT and Smaray | `--vt-mib auto` | `--vt-mib 1024` |
| USD | `--vt-budget-mb auto` | `--vt-budget-mb 1024` |
| Blender CLI | `--virtual-texture-cache` | `--virtual-texture-cache --vt-cache-mb 1024` |

A fixed cap limits the atlas and slot data. The planner still has to allocate a minimum set of slots for each active format. Other allocations still count against device memory. Pages upload on demand, and the atlas stays fixed while the scene is in use. The [residency guide](partition-residency.md#global-vt-admission) covers environment precedence, pressure handling and memory counters. The same guide describes [paging authored placements](partition-residency.md) independently of shared meshes. The [Moana gallery render](render-gallery.md#moana-island-scene) kept all active authored placements.

### Rendering in one process

The PBRT, USD and Smaray batch tools can divide a frame into film windows. Each window reuses the same compiled kernels, acceleration structures, wavefront queues and texture cache. Each window uses the original camera and full-frame coordinates. The output sink receives each pixel once.

| Option | Behavior |
| --- | --- |
| `--film-tile auto` (default) | With automatic VT and a live memory estimate, keep the full film when it fits. If it competes with active pages, test progressively smaller windows along the longer dimension. |
| `--film-tile off` | Keep the requested film or crop in one piece. |
| `--film-tile 2048x1536` | Bound the output area of each window, even with a fixed VT cap. Working buffers can extend beyond this area for filtering. |

Automatic planning pairs 262,144 active paths with a 2 GiB target for texture pages. It scales this target with the adaptive queue, up to the total page demand. A smaller queue limit stays in force. The planner can accept a modest shortfall to avoid splitting for a few extra pages. These are sizing targets. Actual space depends on the film passes, formats, build reserves and other applications. The log reports the grid, working dimensions and filter border.

Tiling requires a complete path-tracing batch. Progressive updates, motion batches, SPPM and diagnostic path traces keep their original schedule. The library API opts in via `EngineConfig::batch_film`. In a tiled render the RGB volume filter includes five pixels of support per filtering round. Built-in spectral volume sampling does not use that history. Adaptive direct lighting adds support for its 16 × 16 probe cells when active.

The decoded host cache has its own budget. Keep `--vt-host-cache-mb auto` on the USD CLI for automatic sizing. A positive value fixes the limit in MiB, while zero selects eager decoding of regular images. The shared `PSYCLES_VT_HOST_CACHE_MB` environment override also accepts a numeric limit. The planner starts from 6 GiB and allows at most a quarter of the available host memory left after future reservations. It expands past 6 GiB only when the entire regular image set fits that allowance. With no memory query, it keeps the 6 GiB fallback. Watch source decodes as well as GPU page reloads. A PNG can require repeated full-file decodes even when the GPU never evicts a page.

**Watercolor camera 1** ran on one RX 9070 XT using Vulkan, a 4096 × 3072 film, XYZ3, tabulated Sobol, seed 17, depth 15, Gaussian filtering, multi-GGX, uncompressed automatic VT, 4 GiB OOC and 262,144 wavefront slots.

| Run | Sampling | Process time | Page loads |
| --- | ---: | ---: | ---: |
| 4 spp, four separate windows | 16.18 s | 150.80 s | 372,482 |
| 4 spp, one process with the same four windows | 6.31 s | 43.92 s | 108,412 |
| 1,024 spp, four separate windows | 588.19 s | 747.93 s | 465,967 |
| 1,024 spp, one process with two automatic windows | 584.16 s | 682.84 s | 118,142 |

The 4 spp comparison uses the same binary. The 1,024 spp rows compare the earlier four-launch workflow with the integrated build, including different compile times. Process time sums launch to exit and excludes external stitching. The earlier workflow took 778.32 s through assembly. The automatic atlas fit the full 2,602 MiB demand and had no reloads. Linear RGB RMSE against the assembled frame was 1.80 × 10⁻⁷.

### Measured VT performance

One RX 9070 XT (16 GiB), Vulkan, staged wavefront, Hero4 spectral, Independent sampler, seed 17, 64 spp. Both settings used the same executable and full frame with uncompressed VT and a 4 GiB acceleration cache. These are the second runs in a two-pass test with reversed order.

| Scene | Film | VT cap (MiB) | Atlas (MiB) | Reloads | Sampling | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bistro | 2048 × 1152 | 1024 | 1,024 | 32,070,270 | 88.59 s | 95.18 s |
| Bistro | 2048 × 1152 | auto | 4,332 | 0 | 12.60 s | 19.11 s |
| Watercolor | 2048 × 1536 | 1024 | 1,024 | 5,271,258 | 33.12 s | 65.95 s |
| Watercolor | 2048 × 1536 | auto | 2,602 | 0 | 13.04 s | 44.80 s |
| BMW M6 | 2048 × 1463 | 1024 | 80 | 0 | 2.28 s | 4.15 s |
| BMW M6 | 2048 × 1463 | auto | 80 | 0 | 2.28 s | 4.16 s |

Bistro and Watercolor repeatedly uploaded the same pages under a 1 GiB cap. Giving them enough space manually also prevented reloads. On BMW the entire atlas fit in 80 MiB under either policy. Sampling includes texture service. Wall time includes loading, JIT compilation and file output, so cache state matters. See the [commands, both run orders, memory peaks and linear image errors](vt-benchmark.md).

**Test coverage.** The automatic budget was tested on Windows with Vulkan, DirectX 12 and HIP on the RX 9070 XT, with additional PBRT scene and spectral film checks on CPU `fallback`. CUDA, Metal, Metal 4 and SIMD are build options with separate toolchain requirements. This round did not test them. Device capabilities, driver versions and scene features determine available schedules and storage modes.

## Development

- [Build options, render CLIs and Blender packaging](../BUILD.md)
- [Architecture](architecture.md) and [contributor guide](../DEVELOP.md)
- [Compatibility and known gaps](cycles-compatibility.md) and [per-path comparison tools](cycles-path-trace.md)
- [Blender scene benchmarks](scene-benchmark.md) and [historical optimization measurements](optimization.md)

Psycles source is distributed under the [MIT license](../LICENSE). Third-party code and the [rendered examples](render-gallery.md) have separate terms.
