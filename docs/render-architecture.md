# Render ownership and migration

Inventory at 2f79b1bc, LuisaCompute ece16c7f. There are 380 files directly in
src/luisa. Directory names below describe ownership, not public include changes.

## Dependency direction

* Core utilities and scene contracts own SceneSnapshot, SceneDelta, graph and
  data types. They must build without Luisa, a DCC or an image codec.
* Sampling depends on contracts. IO can consume sampling (lens prescriptions).
  The host compiler consumes contracts and IO (linear light and illuminants)
  and emits SVM IR and bytecode. Device SVM evaluation stays in the backend.
  Keep Psycles::contract as the compatibility archive. Psycles::core already
  aggregates frontends and is not a suitable dependency for these leaves.
* PBRT, SMS, USD and Blender adapters produce inputs. Scene preparation owns
  derived geometry, upload and invalidation. Residency owns page lifetime,
  VT/OOC requests and replay eligibility. Neither chooses an estimator.
* Render owns sensors, spectra, samplers, film, materials, lights, volumes,
  transport, scheduling, passes and integrators. Keep the existing engine link
  boundary during moves. Blender bridge, Hydra, C API and CLI are outer clients.
  Split Hydra from USD ingestion before making the latter a leaf.

Use the base interfaces and category organization of
[LuisaRender](https://github.com/LuisaGroup/LuisaRender/blob/next/src/base/CMakeLists.txt)
and the [Mitsuba layout](https://github.com/mitsuba-renderer/mitsuba3/blob/master/src/CMakeLists.txt).
Register factories in the existing host registries, preserve numeric IDs and
defaults, add the implementation to the matching CMake list and exercise the
factory through a public entry point. Record only selected DSL operations.
Do not introduce a device vtable or require a dynamic plugin loader.

## Actual execution paths

Cycles path uses path_kernel_pipeline and its cut policy. Direct lighting and
debug preview use maybe_suspend. None of these seven CustomIntegratorRunner
implementations enters that common coroutine path.

| Runner | Local traversal today | Algorithm-owned work |
|---|---|---|
| BDPT | BidirWavefrontTracer closest and shadow, CPU mega | camera/light vertices, connections, MIS and splats |
| PSSMLT | closest and single-output shadow | bootstrap, primary sample replay, mutations and acceptance |
| MMLT | camera/light closest and single-output shadow | depth/strategy selection, bootstrap and chain updates |
| Veach MLT | dedicated direct, bootstrap and mutation kernels | mutation selection and acceptance |
| GDPT | closest for base and offsets, CPU mega | correlated shifts, gradients and Poisson reconstruction |
| ReSTIR PT | tracer clears, separate batched trace_closest_gs_k | reservoir generation, shifts and spatial reuse |
| NRC | dedicated train and render tracing | suffix targets, optimization, EMA and inference |

Shared intersection kernels do not imply identical BSDF, volume, spectral,
sensor or miss handling. Require explicit capability checks before substitution.

## Migration gates

1. Isolate host compilation, then move shared bidirectional code and NRC model
   internals out of integrators. Keep installed headers and link surfaces stable.
2. Share queue parity and trace/clear ordering first. Preserve BDPT command
   batching and ReSTIR fused clears. Keep the original branch as the oracle.
3. Introduce typed camera/light continuations and shadow requests carrying
   logical sample, dimension, bounce, medium, wavelengths, forward/reverse PDF,
   throughput and destination. Use host-selected scalar or suspendable recording.
   Scheduler owns frame capacity, compact/sort, tiles, memory reservations and
   dispatch. On a miss retry from the same RNG address before committing film,
   reservoir, chain or training writes. Drain shadows before phase barriers.
4. Keep standalone NRC as comparison. Bind an optional session pass at recording
   time. Reserve model/optimizer plus peak query, chain and scratch storage before
   allocation. Invalidate on incompatible scene or feature changes. Train on
   suffix radiance in the local frame, apply prefix throughput and MIS once at
   query consumption and never also accumulate that suffix. Validate bias and
   any continuation correction separately. No pass means no buffers or hooks.
5. Sensor factories own ray sampling, reciprocal importance/PDF, pupil rejection,
   aperture/time dimensions and wavelength-dependent optics. Keep exact lens and
   Zernike implementations behind the same contract. Spectrum factories own
   wavelength sampling, representation and film conversion. Test reciprocity,
   wavelength weights and inactive specialization before changing camera code.

For each migration compare an accepted same-pin build with matching scene,
settings, seed, SPP, resolution and cache state. Check linear EXR channels,
nonfinite pixels, max and percentile errors, energy and outliers. Use paired
multiple seeds for estimator changes. Record cold/warm JIT, first pixel, peak
memory, reloads, stage counts and timings on Moana, ALab, PBRT and Cycles.
Keep ABI/export and host CTest gates separate from device acceptance.

## Working on this branch

* Add host sources to the relevant object target in cmake/PsyclesHost.cmake.
  IO owns optional codec dependencies. Keep their link dependencies on the
  compatibility archive too. Run the psycles_host_layers CTest for direct include
  rules and the psycles_wavefront_step test for queue ownership.
* Add render plugins to PSYCLES_ENGINE_INTEGRATOR_SOURCES,
  PSYCLES_ENGINE_SPECTRUM_SOURCES or PSYCLES_ENGINE_SAMPLER_SOURCES in
  cmake/PsyclesLuisaSources.cmake. Declare the factory and add its instance in
  the matching category registry. Shared bidirectional code belongs in transport.
* For an immediate stream use begin_wavefront_step with a zero-based iteration.
  Fused or batched recording uses wavefront_step and records the clear itself.
  The returned queue references must stay alive through recording.
* The NRC comparison runner owns one NrcPass. Initialize once with the device
  and light bounds. Prepare storage before writing training chains, finalize
  targets, run optimizer steps, then trace render records and evaluate into film.
  All operations share one stream. Only this runner currently supplies the
  required records. General path hooks and admission against the global memory
  budget remain migration gates.
