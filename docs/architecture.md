# System Architecture

Psycles translates Blender Cycles scenes, OpenUSD stages, or standalone API scenes into an immutable typed scene/graph contract, compiles shader networks directly into Cycles 5.2/5.3 SVM bytecode, and executes the complete renderer on LuisaCompute across GPU (`hip`, `dx`, `vk`, `metal`, `metal4`) and CPU (`fallback`, `simd`) backends using a host-polymorphic pluggable render core.

For performance strategies and verified post-merge measurements, see [optimization.md](optimization.md). For compatibility boundaries, see [cycles-compatibility.md](cycles-compatibility.md).

---

## 1. End-to-End Pipeline (DCC-Decoupled)

```text
Blender (`src/adapter/`, `src/blender_bridge/`, `blender_addon/`)
  OR OpenUSD/Hydra (`src/frontend_usd/`, `hd_psycles_render_delegate`)
  OR C++/Python (`psycles_capi`, `python/psycles_core.py`, `DirectMaterialBuilder`)
    -> Immutable Scene & ShaderGraph Contract (`include/psycles/contract/`)
    -> Native Cycles SVM IR, Bytecode & Tables (`src/compiler/`, `src/sampling/`)
    -> Pluggable Luisa Render Core (`Spectrum`, `Sampler`, `Integrator`, `Caustics`)
    -> Unified `is_coro` Megakernel / `wavefront-staged` Execution & EXR I/O (`src/luisa/`, `src/io/`)
```

All material evaluation consumers — **surface, background, light emission (including OSL `NODE_OSL_SCRIPT`), volume, and true/bump displacement** — share this single native SVM execution pipeline. No legacy pre-SVM surface evaluator or secondary displacement bridge remains, and core/compiler/`capi`/`frontend_usd` targets have zero dependency on Blender (`adapter/` or `frontend_blender`).

---

## 2. Scene Contract & Frontends

- **Contracts (`include/psycles/contract/`):**
  - Immutable `SceneSnapshot` produced from atomic `SceneDelta` updates with stable resource IDs (never raw Luisa handles or GPU pointers).
  - Typed `ShaderGraph` (`surface`, `volume`, `displacement` roots plus bump projection), domain-aware mesh attributes (`point`, `corner`, `face`), ribbon and round curves, and `RenderSettings` (`PixelWindow` region render, plugin configs, caustics settings).
- **Blender Adapter & C API v2 (`src/adapter/`, `src/blender_bridge/`, `blender_addon/psycles/`):**
  - Preserves Blender node sockets, defaults, node-group recursion, mapping transforms, and light/world trees. Explicit diagnostics report unsupported nodes/sockets cleanly.
  - `PsyclesRenderParams` exposes `spectrum_model`, `sampler_model`, `caustics_method`, `sms_unbiased`, and `sms_max_trials`; `psycles_session_update_camera` enables fast camera-only viewport re-renders.
- **Standalone C API & USD Frontend (`src/capi/`, `src/frontend_usd/`):**
  - `psycles_capi` (`PSYCLES_CORE_CAPI_VERSION == 1`) provides synchronous and async viewport sessions (`PsyclesCoreEngine`, `PsyclesCoreSceneBuilder`, `PsyclesCoreSession`, `PsyclesCoreViewportTask`) wrapped by `python/psycles_core.py`.
  - `psycles_frontend_usd` parses `.usda` stages (`UsdSceneSession`) into `SceneDatabase`/`SceneDelta` and optionally compiles `HdPsyclesRenderDelegate` when OpenUSD (`pxr`) is present.

---

## 3. Native Cycles SVM Compiler & Material Runtime

- **Compiler (`src/compiler/`):**
  - Performs Cycles graph transformations, constant folding, stack liveness/allocation, and emits typed SVM words + `ShaderJump` tables (`surface`, `volume`, `displacement` offsets).
  - `BOTH` displacement shaders emit bump prefix evaluation (`P` + derivative save/restore with updated shading normal `N`) falling through cleanly into the surface SVM stream.
  - Emits both linear word streams (for `BytecodeVmTranslator`) and structured `SvmBlockIr` (for `DirectJitTranslator`), alongside `ShaderEntryUsage` per-domain opcode/stack/noise bounds.
- **Scene Upload & Binding (`src/luisa/path_tracer_scene*.cpp`, `src/luisa/path_tracer_cycles_svm_*.cpp`):**
  - Translates static meshes (with true native SVM displacement prepass in `path_tracer_displacement_scene.cpp`), ribbon and round curves, `KernelObject` transforms/flags, `KernelShader` closure/emission metadata, and texture/attribute heap bindings.
  - `PathCyclesSvmKernelGlobals` supplies lazy transform and triangle/curve attribute lookups directly from device buffers without eager per-hit vertex expansion.
- **Volume Execution (`src/luisa/path_tracer_volume_*.cpp`, `src/luisa/volume_*.cpp`):**
  - Ordered volume stack tracking up to 8 active phases sharing a unified closure allocator.
  - Camera-dependent majorant hierarchy (`volume_majorant_hierarchy.cpp`) and native SVM density/absorption/scattering/emission evaluation for both main and shadow rays.
- **Subsurface Scattering (`src/render/transport/surface/subsurface_random_walk_component.cpp`, `src/luisa/path_kernel_subsurface*.cpp`):**
  - Random-walk and Burley BSSRDF continuation integrated with the staged coroutine path without repeating primary ray traversal after a subsurface exit hit.

---

## 4. Pluggable Core & Unified Coroutine Scheduling

- **Host-Polymorphic Plugins (Zero Device Virtual Dispatch):**
  - **Spectrum (`include/psycles/render/spectra/spectrum.h`):** `srgb` (3-lane RGB default with zero spectral LUT uploads and zero extra sidecar bytes on `DirectLightTaskCall`), `xyz3` (3-channel CIE-XYZ importance sampling with mixed-PDF collapse for dispersion, rough-dispersion 3-lane MIS, and unbiased MNEE/SMS local collapse), `hero_4`, `hero_8`, and `one`. `SampledSpectrum` uses register-friendly `Float`/`Float3`/`Float4`/`std::array<Float4, 2>` variants (never GPU `Local<float>`).
  - **Sampler (`include/psycles/render/samplers/sampler.h`):** `tabulated_sobol` (Cycles 5.3 parity), `sobol_burley`, `pmj02bn`, and `independent`.
  - **Integrator (`include/psycles/render/integrators/integrator.h`):** `cycles_path` (full path transport), `direct_lighting`, `debug_ao`, `debug_albedo`, and `debug_normal` with `IntegratorCapabilities` controlling which queues/stages materialize.
  - **Caustics (`path_kernel_caustics*.cpp`):** `none`, `mnee`, and `sms` (biased or multi-trial unbiased) with detached GPU caustics queue support (`CausticsTaskCall`).
- **Entrypoints & Multi-Instance Isolation (`include/psycles/render/schedule/renderer.h`, `engine_config.h`, `path_tracer_env_config.cpp`):**
  - `LuisaPathTracerBackend::compile_scene` specializes scene geometry, light distribution (`LightDistributionPayloadGpu`), LightTree (`src/sampling/`), and `cycles_svm` tables into an immutable compiled scene.
  - `create_session` isolates tuning inside per-session `RenderTuningConfig` (environment variables are parsed strictly once in `src/render/schedule/env_config.cpp`), enabling concurrent sessions inside one host process.
- **Unified `is_coro` Pipeline & Scheduler-Owned Tiling (`src/render/schedule/pipeline.cpp`, `src/render/schedule/executor.cpp`):**
  - The same DSL path program records both **`megakernel`** (`is_coro == false`, unsplit loop with local register `LocalRegisterFilmAccumulator`) and **`wavefront-staged`** (`is_coro == true`, `$suspend` coroutine boundaries, `AtomicBufferFilmAccumulator`, and detached shadow/caustics queues).
  - `RenderSettings::window` defines region/border rendering, while GPU watchdog row splitting, `wavefront_frame_capacity` throttling, and cache-shared `SurfaceSortShaderCache` surface sorting are owned internally by the schedulers; guiding milestones belong to the `IntegratorInstance`.
- **Pass Routing & Output (`src/luisa/path_kernel_film*.cpp`, `src/io/`):**
  - Supports Combined, Normal, Albedo, Diffuse/Glossy/Transmission direct/indirect, Emission, Background, Volume Direct/Indirect, and diagnostic 344-AOV `PsyTraceNNN` capture, writing 32-bit float multilayer OpenEXR (`ViewLayer.<pass>.<component>`) alongside diagnostic PFM outputs.
