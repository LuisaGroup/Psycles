# System Architecture

Psycles translates Blender Cycles scenes, OpenUSD stages, or standalone API scenes into an immutable typed scene/graph contract, compiles shader networks directly into Cycles 5.2/5.3 SVM bytecode, and executes the complete renderer on LuisaCompute across GPU (`hip`, `dx`, `vk`, `metal`, `metal4`) and CPU (`fallback`, `simd`) backends using a host-polymorphic pluggable render core.

For performance strategies and verified post-merge measurements, see [optimization.md](optimization.md). For compatibility boundaries, see [cycles-compatibility.md](cycles-compatibility.md).

---

## 1. End-to-end pipeline

```text
bridge/{blender/import,cycles,usd/import,pbrt,sms,capi}
  -> scene/{SceneSnapshot,SceneDelta,ShaderGraph,RenderSettings}
  -> compiler/{graph,svm,osl} and host sampling data
  -> render/world with schedule/memory
  -> compiler/{lowering,svm/device,direct,osl/device} and render/shaders
  -> render/{integrators,transport,sensors,lenses,spectra,samplers}
  -> render/schedule and render/sensors/film
  -> io, bridge/{blender/plugin,usd/hydra,capi} or CLI
```

This is the data flow. See [module boundaries](module-layout.md) for link
direction and [execution paths](render-architecture.md) for the distinction
between a recorded coroutine, an explicit queue and a global estimator phase.
Shader consumers share node and closure implementations across surfaces,
background, light emission, volumes and displacement. Scene and host compiler
libraries build independently of Blender, USD and LuisaCompute.

## 2. Scene Contract & Frontends

- **Contracts (`include/psycles/scene/`):**
  - Immutable `SceneSnapshot` produced from atomic `SceneDelta` updates with stable resource IDs (never raw Luisa handles or GPU pointers).
  - Typed `ShaderGraph` (`surface`, `volume`, `displacement` roots plus bump projection), domain-aware mesh attributes (`point`, `corner`, `face`), ribbon and round curves, and `RenderSettings` (`PixelWindow` region render, plugin configs, caustics settings).
- **Blender Adapter & C API v2 (`src/bridge/blender/import/`, `src/bridge/blender/plugin/`, `src/bridge/blender/addon/psycles/`):**
  - Preserves Blender node sockets, defaults, node-group recursion, mapping transforms, and light/world trees. Explicit diagnostics report unsupported nodes/sockets cleanly.
  - `PsyclesRenderParams` exposes `spectrum_model`, `sampler_model`, `caustics_method`, `sms_unbiased`, and `sms_max_trials`. `psycles_session_update_camera` enables fast camera-only viewport re-renders.
- **Standalone C API & USD Frontend (`src/bridge/capi/`, `src/bridge/usd/import/`):**
  - `psycles_capi` (`PSYCLES_CORE_CAPI_VERSION == 1`) provides synchronous and async viewport sessions (`PsyclesCoreEngine`, `PsyclesCoreSceneBuilder`, `PsyclesCoreSession`, `PsyclesCoreViewportTask`) wrapped by `src/bridge/capi/psycles_core.py`.
  - `psycles_frontend_usd` parses `.usda` stages (`UsdSceneSession`) into `SceneDatabase`/`SceneDelta` and optionally compiles `HdPsyclesRenderDelegate` when OpenUSD (`pxr`) is present.

---

## 3. Native Cycles SVM Compiler & Material Runtime

- **Compiler (`src/compiler/`):**
  - Performs Cycles graph transformations, constant folding, stack liveness/allocation, and emits typed SVM words + `ShaderJump` tables (`surface`, `volume`, `displacement` offsets).
  - `BOTH` displacement shaders emit bump prefix evaluation (`P` + derivative save/restore with updated shading normal `N`) falling through cleanly into the surface SVM stream.
  - Emits both linear word streams (for `BytecodeVmTranslator`) and structured `SvmBlockIr` (for `DirectJitTranslator`), alongside `ShaderEntryUsage` per-domain opcode/stack/noise bounds.
- **Scene Upload & Binding (`src/render/world/`, `src/render/shaders/context/`):**
  - Translates static meshes (with true native SVM displacement prepass in `src/render/world/`), ribbon and round curves, `KernelObject` transforms/flags, `KernelShader` closure/emission metadata, and texture/attribute heap bindings.
  - `PathCyclesSvmKernelGlobals` supplies lazy transform and triangle/curve attribute lookups directly from device buffers without eager per-hit vertex expansion.
- **Volume Execution (`src/render/integrators/transport/volume/`, `src/render/volumes/`):**
  - Ordered volume stack tracking up to 8 active phases sharing a unified closure allocator.
  - Camera-dependent majorant hierarchy (`src/render/volumes/`) and native SVM density/absorption/scattering/emission evaluation for both main and shadow rays.
- **Subsurface Scattering (`src/render/integrators/transport/surface/subsurface_random_walk_component.cpp`, `src/render/integrators/transport/surface/subsurface.cpp`):**
  - Random-walk and Burley BSSRDF continuation integrated with the staged coroutine path without repeating primary ray traversal after a subsurface exit hit.

---

## 4. Pluggable Core & Unified Coroutine Scheduling

- **Host-Polymorphic Plugins (Zero Device Virtual Dispatch):**
  - **Spectrum (`include/psycles/render/spectra/spectrum.h`):** `srgb` (3-lane RGB default with zero spectral LUT uploads and zero extra sidecar bytes on `DirectLightTaskCall`), `xyz3` (3-channel CIE-XYZ importance sampling with mixed-PDF collapse for dispersion, rough-dispersion 3-lane MIS, and unbiased MNEE/SMS local collapse), `hero_4`, `hero_8`, and `one`. `SampledSpectrum` uses register-friendly `Float`/`Float3`/`Float4`/`std::array<Float4, 2>` variants (never GPU `Local<float>`).
  - **Sampler (`include/psycles/render/samplers/sampler.h`):** `tabulated_sobol` (Cycles 5.3 parity), `sobol_burley`, `pmj02bn`, and `independent`.
  - **Integrator (`include/psycles/render/integrators/integrator.h`):** `path` (full path transport), `direct_lighting`, `debug_ao`, `debug_albedo`, and `debug_normal` with `IntegratorCapabilities` controlling which queues/stages materialize.
  - **Custom runners** implement BDPT, PSSMLT, MMLT, Veach MLT, GDPT, ReSTIR PT and the standalone NRC comparison. The optional `--nrc-cache` attachment to `path` shares the normal recorder and delays the final film commit.
  - **Caustics (`src/render/integrators/transport/caustics/`):** `none`, `mnee`, and `sms` (biased or multi-trial unbiased) with detached GPU caustics queue support (`CausticsTaskCall`).
- **Entrypoints & Multi-Instance Isolation (`include/psycles/render/schedule/renderer.h`, `engine_config.h`, `src/render/schedule/env_config.cpp`):**
  - `LuisaPathTracerBackend::compile_scene` specializes scene geometry, light distribution (`LightDistributionPayloadGpu`), LightTree (`src/render/lights/tree.cpp`), and `cycles_svm` tables into an immutable compiled scene.
  - `create_session` isolates tuning inside per-session `RenderTuningConfig` (environment variables are parsed strictly once in `src/render/schedule/env_config.cpp`), enabling concurrent sessions inside one host process.
- **Unified `is_coro` Pipeline & Scheduler-Owned Tiling (`src/render/schedule/pipeline.cpp`, `src/render/schedule/executor.cpp`):**
  - The same DSL path program records both **`megakernel`** (`is_coro == false`, unsplit loop with local register `LocalRegisterFilmAccumulator`) and **`wavefront-staged`** (`is_coro == true`, `$suspend` coroutine boundaries, `AtomicBufferFilmAccumulator`, and detached shadow/caustics queues).
  - `RenderSettings::window` defines region/border rendering, while GPU watchdog row splitting, `wavefront_frame_capacity` throttling, and cache-shared `SurfaceSortShaderCache` surface sorting are owned internally by the schedulers. Guiding milestones belong to the `IntegratorInstance`.
- **Pass Routing & Output (`src/render/sensors/film/`, `src/io/`):**
  - Supports Combined, Normal, Albedo, Diffuse/Glossy/Transmission direct/indirect, Emission, Background, Volume Direct/Indirect, and diagnostic 344-AOV `PsyTraceNNN` capture, writing 32-bit float multilayer OpenEXR (`ViewLayer.<pass>.<component>`) alongside diagnostic PFM outputs.
