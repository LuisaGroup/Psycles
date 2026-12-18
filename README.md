# Psycles

Psycles is a Cycles-compatible, DCC-agnostic renderer built on LuisaCompute's multistage C++ DSL, XIR compiler, and runtime JIT. It implements Blender Cycles 5.2/5.3's Shader Virtual Machine (SVM) — including OSL via Luisa OSL (`NODE_OSL_SCRIPT`) — closure state machine, geometry/attribute contracts, and a host-polymorphic pluggable render core (**Spectrum** [`srgb`, `xyz3`, `hero_4`, `hero_8`, `one`], **Sampler** [`tabulated_sobol`, `sobol_burley`, `pmj02bn`, `independent`], **Integrator** [`cycles_path`, `direct_lighting`, `debug_ao`, `debug_albedo`, `debug_normal`], and **Caustics** [`none`, `mnee`, `sms`]) natively across GPU (`hip`, `dx`, `vk`, `metal`, `metal4`) and CPU (`fallback`, `simd`) backends.

All material and scene evaluation domains — **surface, background, light emission, volume, and true/bump displacement** — compile and execute natively through Cycles SVM (`DirectJitTranslator` + bytecode VM fallback) with no legacy `SurfaceProgram` or separate CPU reference renderer, feeding Blender (`psycles_blender` C API v2), OpenUSD/Hydra (`Psycles::frontend_usd`), standalone C++/Python (`Psycles::capi` / `python/psycles_core.py`), or CLI workflows.

## Out-of-core rendering on one GPU

[![Moana Island Scene](docs/images/moana-island-scene-preview.jpg)](docs/images/moana-island-scene.jpg)

Psycles renders the full [Moana Island Scene](https://www.disneyanimation.com/resources/moana-island-scene/) with subdivision surfaces, Ptex textures, 6.9 million curves, and the underwater volume. Out-of-core geometry and a 1 GiB texture cache keep all 39.4 million partitioned instances available to rays, including those outside the camera view.

**4K at 1,024 spp in under half an hour.** In a Vulkan benchmark on a single 16 GB Radeon RX 9070 XT, Psycles rendered `shotCam` at 4096 × 1716 in **29 min 2 s** from launch to exit, including scene loading and compilation. Sampling took 26 min 9 s.

## Documentation Map

- **Usage & Build:** [BUILD.md](BUILD.md) — prerequisites, CMake options, render CLIs, C API & USD frontends, shader caching, test suites, troubleshooting
- **System Design:** [docs/architecture.md](docs/architecture.md) — DCC-decoupled contracts, pluggable Spectrum/Sampler/Integrator/Caustics plugins, unified megakernel & coroutine scheduling
- **Optimization & Benchmarks:** [docs/optimization.md](docs/optimization.md) — DirectJit SVM, SSA stack elimination, M3M wavefront/queue/emissive optimizations, backend tuning, and full benchmark tables
- **Cycles Compatibility:** [docs/cycles-compatibility.md](docs/cycles-compatibility.md) — supported domains, OSL/spectral/caustics support, specialization invariants, known gaps, verification policy
- **Benchmark & Diagnostics:**
  - [docs/scene-benchmark.md](docs/scene-benchmark.md) — equal-pass Blender Cycles vs Psycles multi-backend benchmark runner
  - [docs/cycles-path-trace.md](docs/cycles-path-trace.md) — per-path 344-AOV RNG/state differential oracle
- **Contributor Guide:** [DEVELOP.md](DEVELOP.md) — codebase layout, Cycles semantic/performance policies, multi-instance & DCC-decoupling invariants, regression gates

## Quick Start

### Clone, Build, and Test

```bash
git clone --recurse-submodules https://github.com/LuisaGroup/Psycles.git
cd Psycles
cmake -S . -B build -G Ninja
cmake --build build --parallel 32
ctest --test-dir build --output-on-failure -j1
```

Psycles pins `third_party/LuisaCompute` (`next@d260a3eaa`) as a CMake subdirectory. Useful CMake switches:

- `-DPSYCLES_LUISA_DIR=/path/to/LuisaCompute` to use an external LuisaCompute checkout or symlink (auto-detects `./LuisaCompute` when `third_party/LuisaCompute` is absent)

- `-DPSYCLES_ENABLE_LUISA_SIMD=ON` to build the packet-vectorized CPU SIMD backend alongside `fallback`
- `-DPSYCLES_ENABLE_USD=ON` *(default `ON`)* to build `psycles_frontend_usd` (`Psycles::frontend_usd`, plus the optional Hydra `HdPsyclesRenderDelegate` when `pxr` is found)
- `-DPSYCLES_BUILD_BLENDER_PLUGIN=ON` *(default `ON`)* to build `psycles_blender` for the Blender extension
- `-DLUISA_COMPUTE_ENABLE_VK_XIR_SPIRV=OFF` to build the DXC-based Vulkan path instead of native XIR-to-SPIR-V
- `-DPSYCLES_ENABLE_LUISA=OFF` for a dependency-free contract/compiler-only build

See [BUILD.md](BUILD.md) for platform packages, GPU SDK setup, and selective CTest targets.

### Render

Built-in Blender-free C++ minimal core demo & Luisa smoke demo:

```bash
./build/bin/psycles_render_core_minimal --backend=fallback --width=128 --height=128 --samples=16
./build/bin/psycles_luisa_render_demo output.ppm fallback 640 400 256
```

Normalized Blender scene package on any enabled backend (`hip`, `dx`, `vk`, `metal`, `fallback`, `simd`):

```bash
./build/bin/psycles_render_blender_scene /path/to/export-package output.ppm vk 1920 1080 256
```

Use `--spectrum=srgb|xyz3|hero_4|hero_8|one`, `--sampler=tabulated_sobol|sobol_burley|pmj02bn|independent`, `--integrator=cycles_path|direct_lighting|debug_ao|debug_albedo|debug_normal`, and `--caustics=none|mnee|sms` (along with `--spectral-mode=none|hero4|xyz3`) as documented in [BUILD.md](BUILD.md#render-clis). On multi-GPU AMD systems with an integrated GPU at index 0, set `HIP_VISIBLE_DEVICES=1` for `hip`.

### Blender Extension (Blender 4.2+ / 5.x)

Psycles ships as a first-class Blender Extension (`blender_addon/psycles/`) backed by an in-process shared C ABI v2 library (`psycles_blender`) with zero-disk vectorized scene sync, multi-threaded host scene/shader preparation, mesh and compiled-session caching across F12 and viewport renders, Spectrum/Sampler/Caustics property UI (`blender_addon/psycles/properties.py`), Cycles Shader Editor & material/world/light/pass panel compatibility, progressive F12 + render-border execution, and non-blocking native 3D viewport rendering with fast camera-only (`psycles_session_update_camera`) navigation:

```bash
cmake --build build --target psycles_blender --parallel 32
python tools/package_blender_addon.py --build-dir build --blender /path/to/blender --output psycles.zip --install
```

Once installed, select **Psycles** under **Render Properties → Render Engine** to render directly in Blender's viewport and F12 render window. See [BUILD.md](BUILD.md#building--packaging-the-blender-extension) for packaging, platform, and validation details.

## Showcase

Tonemapped previews from 256 spp `wavefront-staged` renders (combined gallery size `440.5 KiB` JPEG) paired with freshly verified post-merge (`2efc6c84`, `LuisaCompute next@d260a3eaa`) `integration_s` timings vs Blender Cycles 5.3.0:

| Scene | Scene |
| :---: | :---: |
| ![BMW27 (960x540, 256 spp)](docs/images/bmw27.jpg)<br/>**`bmw27`** — 960×540 · `dx` **1.052 s** *(3.08×)* · `vk-xir` **1.060 s** | ![Monster Under the Bed (1024x1024, 256 spp)](docs/images/monster.jpg)<br/>**`monster`** — 1024×1024 · `vk-xir` **4.742 s** *(2.82×)* |
| ![The Lone Monk (1440x1080, 256 spp)](docs/images/lone-monk.jpg)<br/>**`lone-monk`** — 1440×1080 · `dx` **4.436 s** *(3.00×)* | ![Classroom (1920x1080, 256 spp)](docs/images/classroom.jpg)<br/>**`classroom`** — 1920×1080 · `vk-xir` **5.929 s** *(2.87×)* |
| ![Barbershop Interior (2048x858, 256 spp)](docs/images/barbershop.jpg)<br/>**`barbershop`** — 2048×858 · `dx` **13.866 s** *(1.76×)* | |

## Verified Backend Performance Summary

Post-merge Psycles (`2efc6c84`, pluggable render core M1–M4 + M3M optimizations on `LuisaCompute next@d260a3eaa`, AMD Ryzen 9 9950X3D + AMD Radeon RX 9070 XT) compared against previously captured official **Blender Cycles 5.3.0** (`02f0899d78e3`) baselines across all 5 canonical scenes:

### GPU — 256 spp (`wavefront-staged`, `chunk=0`, Warm `r1` `integration_s`) vs Cycles 5.3.0 HIPRT

| Scene | Cycles 5.3.0 HIPRT | Psycles `hip` | Psycles `dx` | Psycles `vk-xir` | Best Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bmw27` (960×540) | 3.238 s | 1.277 s *(2.54×)* | **1.052 s** *(3.08×)* | 1.060 s *(3.06×)* | **3.08× (`dx`)** |
| `monster` (1024×1024) | 13.348 s | 6.056 s *(2.20×)* | 5.005 s *(2.67×)* | **4.742 s** *(2.82×)* | **2.82× (`vk-xir`)** |
| `lone-monk` (1440×1080) | 13.315 s | 6.454 s *(2.06×)* | **4.436 s** *(3.00×)* | 4.537 s *(2.94×)* | **3.00× (`dx`)** |
| `classroom` (1920×1080) | 17.046 s | 7.418 s *(2.30×)* | 6.715 s *(2.54×)* | **5.929 s** *(2.87×)* | **2.87× (`vk-xir`)** |
| `barbershop` (2048×858) | 24.368 s | 15.642 s *(1.56×)* | **13.866 s** *(1.76×)* | 14.590 s *(1.67×)* | **1.76× (`dx`)** |

### CPU — 64 spp (`megakernel`, Warm-Cache Mean `r1–r2`) vs Cycles 5.3.0 CPU

| Scene | Cycles 5.3.0 CPU | Psycles `fallback` | Psycles `simd` (W8) | Best Speedup |
| --- | ---: | ---: | ---: | ---: |
| `bmw27` (960×540) | 2.894 s | 2.592 s *(1.12×)* | **2.515 s** *(1.15×)* | **1.15× (`simd`)** |
| `monster` (1024×1024) | 12.686 s | **10.149 s** *(1.25×)* | 11.569 s *(1.10×)* | **1.25× (`fallback`)** |
| `lone-monk` (1440×1080) | 22.948 s | **15.832 s** *(1.45×)* | 16.171 s *(1.42×)* | **1.45× (`fallback`)** |
| `classroom` (1920×1080) | 24.498 s | **19.847 s** *(1.23×)* | 19.895 s *(1.23×)* | **1.23× (`fallback`)** |
| `barbershop` (2048×858) | 37.492 s | **26.598 s** *(1.41×)* | 30.523 s *(1.23×)* | **1.41× (`fallback`)** |

First/warm JIT timings, spectral/caustics/plugin benchmarks, prior parity RMSE checks, and compiler/scheduler strategy breakdowns are in [docs/optimization.md](docs/optimization.md). Unsupported shader/geometry features fail cleanly with explicit compiler diagnostics rather than silent approximations; see [docs/cycles-compatibility.md](docs/cycles-compatibility.md).
