# Optimization Architecture & Benchmark Reference

This guide describes shader specialization, wavefront scheduling and backend tuning. Performance figures and hardware configurations refer to the historical benchmark at [Psycles 2efc6c84](https://github.com/LuisaGroup/Psycles/commit/2efc6c840e0806d9cf2d4e3b51c6d79f2d61f100) with [LuisaCompute d260a3eaa](https://github.com/LuisaGroup/LuisaCompute/commit/d260a3eaacca325fa89ccf357bc28405ebee46a1). Source links follow the current [module layout](module-layout.md).

---

## 1. Execution Model Overview

Psycles lowers every Cycles shader domain — **surface, background, light emission (including OSL `NODE_OSL_SCRIPT`), volume, and true/bump displacement** — into native Cycles 5.2/5.3 SVM word streams and executes them through a unified `bool is_coro` LuisaCompute C++ DSL implementation across both GPU and CPU targets:

| Target Family | Scheduler | Shader Translation | Hardware / Runtime Stack |
| --- | --- | --- | --- |
| GPU (`hip`, `dx`, `vk`) | `wavefront-staged` (default benchmark path) | DirectJit SVM (`<= 80` shaders/bucket) + bytecode VM fallback | HIP / HIPRT 3.0, DirectX 12 SM 6.6+, Vulkan 1.4 (`vk-xir` & `vk-dxc`) |
| CPU (`fallback`, `simd`) | `megakernel` (`is_coro == false`) | DirectJit SVM | LLVM 24 ORC JIT, Embree 4.4.1, oneTBB 2023.1.0 |

---

## 2. DirectJit Cycles SVM & Pluggable Core Zero-Overhead Design

1. **Dual-Mode SVM Translation (`DirectJitTranslator` vs `BytecodeVmTranslator`):**
   - `DirectJitTranslator` specializes each distinct shader group directly into structured Luisa DSL control flow rather than running a dynamic bytecode PC loop at runtime (`src/compiler/direct/translator.cpp`).
   - Domains/buckets within the configured shader/weight budgets compile through `DirectJitTranslator`, while larger unpartitioned tables fall back to `BytecodeVmTranslator`.
2. **Virtual SSA Stack Slots (`Stack::direct_jit`):**
   - DirectJit replaces `Local<float>` arrays with per-case virtual SSA scalar slots and lazy mutable variables (`src/render/shaders/context/stack.cpp`) only inside conditional scopes, eliminating function-wide stack `alloca`s and cross-shader PHI merges.
3. **Host-Side Plugin Polymorphism (Zero Device Virtual Dispatch):**
   - `SpectrumPlugin`, `SamplerPlugin`, `IntegratorPlugin`, and `Caustics` dispatch strictly on the host during Luisa DSL AST recording.
   - `SampledSpectrum` (`include/psycles/render/spectra/value.h`) uses chunked vector registers (`Float` for `one`, `Float3` for `srgb`/`xyz3`, `Float4` for `hero_4`, `std::array<Float4, 2>` for `hero_8`) rather than GPU `Local<float>`.
   - Default `srgb` uploads **0** spectral LUTs and keeps the `224 B` `DirectLightTaskCall` ABI and `bmw27` coroutine footprint (`frame_fields=49, frame_bytes=196`) at **0 extra overhead**.
4. **Compile-Time Domain, Feature & Hemispherical Pruning:**
   - Single-pass structural routine grouping in [`surface_buckets.cpp`](../src/render/schedule/sorting/surface_buckets.cpp) (with `cached_surface_buckets` reuse across coroutine/executor builds) partitions heavy multi-material scenes cleanly and specializes closures/attributes (`ClosureUsage`, `KernelShader`, lazy `TransformState`).
   - `DirectLightingContext` records an `opaque_upper_hemisphere` normal guard from populated opaque BSDFs, skipping lower-hemisphere emissive-triangle proposals (`from_position`) and BSDF `evaluate_light` calls when guaranteed opaque.
   - `closest_event` caches `surface_shader_id` across the traversal-to-surface boundary for non-volume/non-VT kernels so `emit_surface_shader_id()` avoids redundant hit shader lookups ([`closest_event.cpp`](../src/render/integrators/transport/events/closest_event.cpp), [`pipeline.cpp`](../src/render/schedule/pipeline.cpp)).
5. **Pre-Packed Light Tables & Constant Background Inlining (M3M):**
   - [`instances_upload.cpp`](../src/render/world/instances_upload.cpp) packs 64 B `EmissiveTriangleGeometryGpu` records (world-space vertices, area, geometric normal, packed shader/emission metadata). [`upload.cpp`](../src/render/world/upload.cpp) emits compact `LightDistributionPayloadGpu` records and adaptive CDF guide bins (`8192` / `32768` / `65536`).
   - `PathKernelConfig::inline_constant_background()` inlines constant-emission backgrounds directly inside closest-hit resolution (eliminating the `shade_background` subroutine on constant-sky scenes such as `bmw27`: `4 -> 3` subroutines), configurable via `RenderTuningConfig::inline_constant_background` (`PSYCLES_INLINE_CONSTANT_BACKGROUND` in `src/render/schedule/env_config.cpp`).
6. **Safe Native Fast Math:**
   - Production kernels compile with `enable_fast_math = true` (using `rsqrt` normalizations enforced by `tests/test_luisa_shader_performance_policy.py`), while CPU LLVM backends omit `nnan`/`ninf` poison flags to keep Cycles IEEE edge predicates exact.
   - Spherical triangle NEE (`include/psycles/render/integrators/transport/lighting/spherical_triangle.h`) uses `warp_active_any(uses_solid_angle)` when `compute_warp_size() > 1u` (`simd`, `hip`, `dx`, `vk`) and plain scalar branching when `compute_warp_size() == 1u` (`fallback`).

---

## 3. Wavefront Coroutine Scheduling, Surface Sorting & Joined Visibility

When running with `wavefront-staged` on GPU (`src/render/schedule/executor.cpp`, `src/render/schedule/pipeline.cpp`):

- **Path storage.** Staged paths keep live state in scheduler-owned frames. The megakernel records the same transport without cuts. Both route direct light and manifold results through the owning sample, preserving the event flags and depth captured before suspension. Film accumulation selects local or atomic writes at recording time.
- **Session-Cached Surface Sorting:** `make_surface_sort_handler_factory()` shares a `SurfaceSortShaderCache` across compatible bucket boundaries, avoiding duplicate radix-sort kernel compilation.
- [Surface tasks](../src/render/integrators/transport/surface/tasks.h) prepare the scatter and direct-light inputs before the task group. PT keeps the scatter commit in the parent. Visibility can be a child or share the same frame. Both paths honor transport suspensions, retries and the final join.
- To measure placement in a staged USD render, compare the default with `--parallel-surface-tasks 0` (mark both regions inline) and with `LUISA_CORO_DISABLE_TASK_FUSION=1` plus `--parallel-surface-tasks 1` (keep automatic tasks separate). The environment switch affects the whole compilation. Record frame domains, admissions, actual visibility counts and texture reloads alongside the timings. Admission bytes describe the logical live fields on that transition. Hardware traffic also depends on slot padding, cache reuse and generated loads.
- [Scheduler planning](../src/render/schedule/coro/scheduler_factory.h) quotes the frame pools, scheduling buffers and transient peak together before choosing the frame capacity.

---

## 4. Backend-Specific Compilation & Tuning (`LuisaCompute@d260a3eaa`)

- **DirectX 12 (`dx`):** Targets SM 6.6+ with native `[WaveSize(32)]` on RDNA 4 (`gfx1201`), fast-bind resource paths, and DXIL `-O3` optimization pipelines.
- **Vulkan (`vk-xir` default vs `vk-dxc`):** Defaults to native XIR-to-SPIR-V (`LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV=ON`) with subgroup-size caching and `d260a3eaa` barrier/descriptor/retirement optimizations.
- **ROCm HIP (`hip`):** Compiles via HIP LLVM + `comgr` + HIPRT 3.0; set `HIP_VISIBLE_DEVICES=1` on dual-GPU AMD APU+dGPU hosts.
- **CPU (`fallback` & `simd`):** LLVM 24 ORC JIT + Embree 4.4.1 + oneTBB 2023.1.0 with `d260a3eaa` batched coro frame copies and W8 packet vectorization (`PSYCLES_ENABLE_LUISA_SIMD=ON`).

---

## 5. Post-Merge Benchmark Reference (`2efc6c84` on `LuisaCompute@d260a3eaa`)

Psycles timings below were freshly measured on commit `2efc6c84` (Windows 11, AMD Ryzen 9 9950X3D + AMD Radeon RX 9070 XT, `chunk=0` single-call render, progressive timing telemetry fixed in `c6fb7584`, `--print-render-utilization` off). Cycles 5.3.0 (`02f0899d78e3`) reference timings come from the previously captured equal-work 15-pass baseline on the same machine (`vk-dxc` was not re-built/benchmarked post-merge).

### Testbed Configuration

| Component | Spec |
| --- | --- |
| Host CPU / GPU | AMD Ryzen 9 9950X3D (16C/32T) / AMD Radeon RX 9070 XT (`gfx1201`, `HIP_VISIBLE_DEVICES=1`) |
| Toolchains | ROCm 10.1.0 / HIP + HIPRT 3.0, Vulkan 1.4 (`vk-xir`), D3D12 SM 6.6+ (`dx`), LLVM 24 + Embree 4.4.1 + oneTBB 2023.1.0 |
| Schedulers & Profile | GPU: `wavefront-staged`; CPU: `megakernel`; `srgb` + `tabulated_sobol` + `path` + `enable_fast_math=true` |

### GPU Results — 256 spp (`wavefront-staged`, Warm `r1` `integration_s`) vs Cycles 5.3.0 HIPRT

| Scene (Resolution) | Cycles 5.3.0 HIPRT | Psycles `hip` | Psycles `dx` | Psycles `vk-xir` | Best GPU Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bmw27` (960×540) | 3.238 s | 1.277 s *(2.54×)* | **1.052 s** *(3.08×)* | 1.060 s *(3.06×)* | **3.08× (`dx`)** |
| `monster` (1024×1024) | 13.348 s | 6.056 s *(2.20×)* | 5.005 s *(2.67×)* | **4.742 s** *(2.82×)* | **2.82× (`vk-xir`)** |
| `lone-monk` (1440×1080) | 13.315 s | 6.454 s *(2.06×)* | **4.436 s** *(3.00×)* | 4.537 s *(2.94×)* | **3.00× (`dx`)** |
| `classroom` (1920×1080) | 17.046 s | 7.418 s *(2.30×)* | 6.715 s *(2.54×)* | **5.929 s** *(2.87×)* | **2.87× (`vk-xir`)** |
| `barbershop` (2048×858) | 24.368 s | 15.642 s *(1.56×)* | **13.866 s** *(1.76×)* | 14.590 s *(1.67×)* | **1.76× (`dx`)** |

#### GPU `r0` / Warm `r1` Session JIT, `render_call_s`, and Coroutine Footprint (`DirectLightTaskCall` = 224 B)

| Scene | `hip` (`r0`/`r1` JIT, `call_s`) | `dx` (`r0`/`r1` JIT, `call_s`) | `vk-xir` (`r0`/`r1` JIT, `call_s`) | Coro `[sub, fields, bytes]` (`dx`) |
| --- | ---: | ---: | ---: | --- |
| `bmw27` | 2.12 s / 0.12 s *(1.309 s)* | 3.37 s / 0.10 s *(1.080 s)* | 2.76 s / 0.12 s *(1.083 s)* | `[3, 49, 196]` |
| `monster` | 5.21 s / 0.19 s *(6.103 s)* | 14.28 s / 0.17 s *(5.058 s)* | 10.44 s / 0.29 s *(4.785 s)* | `[5, 61, 244]` |
| `lone-monk` | 3.98 s / 0.18 s *(6.531 s)* | 16.60 s / 0.16 s *(4.517 s)* | 10.25 s / 0.24 s *(4.616 s)* | `[4, 53, 212]` |
| `classroom` | 7.13 s / 0.23 s *(7.518 s)* | 66.65 s / 0.22 s *(6.818 s)* | 23.40 s / 0.31 s *(6.029 s)* | `[4, 55, 220]` (`hip`: `[5, 55, 220]`) |
| `barbershop` | 17.14 s / 0.78 s *(15.731 s)* | 103.60 s / 0.86 s *(13.964 s)* | 45.22 s / 0.97 s *(14.676 s)* | `[8, 92, 416]` |

On `bmw27` with 64-spp progressive chunking (`4×64 spp`, verifying fix `c6fb7584`), cumulative `integration_s` / `pass_output_s` / `render_call_s` measured `1.060 s / 0.104 s / 1.166 s` (`dx`), `1.292 s / 0.107 s / 1.402 s` (`hip`), and `1.073 s / 0.096 s / 1.171 s` (`vk-xir`).

### Pluggable Plugin & Spectral / Caustics Matrix (`dx` `wavefront-staged`, 256 spp, Warm `r1`)

| Scene (Resolution) | Variant | Warm `r1` `integration_s` | Warm `r1` JIT | Coro `[sub, fields, bytes]` |
| --- | --- | ---: | ---: | --- |
| `bmw27` (960×540) | `--spectrum=srgb` *(default)* | 1.074 s | 0.095 s | `[3, 49, 196]` |
| `bmw27` (960×540) | `--spectrum=xyz3` | 1.118 s | 0.144 s | `[3, 50, 200]` |
| `bmw27` (960×540) | `--spectrum=hero_4` | 1.138 s | 0.144 s | `[3, 51, 204]` |
| `bmw27` (960×540) | `--spectrum=hero_8` | 1.277 s | 0.160 s | `[3, 55, 220]` |
| `bmw27` (960×540) | `--spectrum=one` | 1.049 s | 0.140 s | `[3, 48, 192]` |
| `bmw27` (960×540) | `--sampler=tabulated_sobol` / `sobol_burley` / `pmj02bn` / `independent` | 1.058 s / 1.074 s / 1.046 s / 1.059 s | 0.092–0.102 s | `[3, 49, 196]` |
| `bmw27` (960×540) | `--integrator=path` / `direct_lighting` | 1.044 s / 0.336 s | 0.106 s / 0.077 s | `[3, 49, 196]` / `[4, 29, 116]` |
| `bmw27` (960×540) | `--integrator=debug_ao` / `debug_albedo` / `debug_normal` | 0.184 s / 0.178 s / 0.184 s | 0.050–0.054 s | `[3, 26, 104]` |
| `bundle_v4_noclamp` (320×180) | `--caustics=mnee` (`srgb` / `xyz3` / `hero_4`) | 0.309 s / 0.330 s / 0.327 s | 0.125–0.182 s | `[4, 54, 216]` / `[4, 58, 232]` / `[4, 56, 224]` |
| `bundle_v4_noclamp` (320×180) | `--caustics=sms --sms-unbiased` (`srgb` / `xyz3` / `hero_4`) | 6.955 s / 7.359 s / 7.141 s | 0.121–0.184 s | `[4, 54, 216]` / `[4, 58, 232]` / `[4, 56, 224]` |

### CPU Results — 64 spp (`megakernel`, Warm-Cache Mean `r1–r2`) vs Cycles 5.3.0 CPU

| Scene (Resolution) | Cycles 5.3.0 CPU | `fallback` (Warm Mean) | `simd` W8 (Warm Mean) | Best CPU Speedup | `r0` / `r1` JIT (`fallback` \| `simd`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bmw27` (960×540) | 2.894 s | 2.592 s *(1.12×)* | **2.515 s** *(1.15×)* | **1.15× (`simd`)** | 1.52 s / 0.07 s \| 7.51 s / 0.05 s |
| `monster` (1024×1024) | 12.686 s | **10.149 s** *(1.25×)* | 11.569 s *(1.10×)* | **1.25× (`fallback`)** | 4.35 s / 0.14 s \| 16.76 s / 0.11 s |
| `lone-monk` (1440×1080) | 22.948 s | **15.832 s** *(1.45×)* | 16.171 s *(1.42×)* | **1.45× (`fallback`)** | 3.70 s / 0.14 s \| 16.31 s / 0.11 s |
| `classroom` (1920×1080) | 24.498 s | **19.847 s** *(1.23×)* | 19.895 s *(1.23×)* | **1.23× (`fallback`)** | 5.02 s / 0.18 s \| 20.66 s / 0.14 s |
| `barbershop` (2048×858) | 37.492 s | **26.598 s** *(1.41×)* | 30.523 s *(1.23×)* | **1.41× (`fallback`)** | 21.98 s / 0.50 s \| 84.03 s / 0.54 s |
