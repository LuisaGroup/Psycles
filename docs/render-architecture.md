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
debug preview share the primary closest-hit recorder and its cut policy. None of these seven CustomIntegratorRunner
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

## Implemented boundaries

`Psycles::scene` and `Psycles::compiler` are independently linkable host
archives. `Psycles::contract` retains the original aggregate. Use
`Psycles::cycles_graph` to adapt a normalized graph. The optional Blender JSON
frontend supplies the same symbols when enabled. No engine dependency flows
through the scene or compiler targets. The two configurations in
[BUILD.md](../BUILD.md#common-configure-presets) exercise the real link lines.

| Owner | Implementation and build boundary |
|---|---|
| Host contracts, sampling, IO, compiler | `cmake/PsyclesHost.cmake` owns objects and compatibility archive |
| Device SVM | `psycles_device_svm_objects` owns the Cycles op implementations and JIT translator |
| Volume and light sampling | `psycles_volume_objects` and `psycles_light_objects` feed the DSL archive |
| Sensor | `psycles_sensor_objects` owns the bidirectional projective camera and reverse PDF |
| Spectrum, sampler, integrator | Separate object targets supply factories in the engine |
| Shared traversal | `psycles_transport_objects` owns bidirectional transport. The scheduler owns host recording and bounded batches |
| Scene and residency | `scene/` owns upload, instances, acceleration and delta application. `residency/` owns attribute budgets. Other VT and OOC implementations remain at backend root |
| Film and passes | `film/` owns pass routing. `passes/nrc/` owns the neural model, training records, inference and delayed resolve |

All backend directories in this table are under `src/luisa`. See
`cmake/PsyclesRenderTargets.cmake` for the target graph. Category objects
enter the same final libraries as before. The File API test checks transitive
target dependencies and the generated library arguments. The include test
also guards private cross-category includes. These checks cover extracted
layers. Existing private root headers remain a source of coupling.

## Adding and testing a component

1. Put host sources in the matching object target, and render sources in the
   matching list in `cmake/PsyclesLuisaSources.cmake`. The DSL archive owns
   device op implementations. The engine consumes it and records the renderer.
2. For integrator, sampler and spectrum plugins, implement the host instance,
   add its factory in the corresponding registry and keep existing names and
   defaults. Resolve capabilities before recording. Exercise the registration
   through a scene or CLI. Ensure the disabled path records no extra operations.
3. Add an isolated backend fixture with `psycles_add_luisa_backend_test`.
   Include a scalar reference and a staged case where supported. Run
   `psycles_host_layers`, `psycles.link_graph` and `psycles.capi_exports`.
4. Keep `sample_camera_dimensions` as the owner of filter, lens and time
   dimensions. The projective bidirectional sensor has no pupil model.
   Perspective supports projection in both directions. Orthographic currently
   generates rays only. A future optical instance must declare reverse support,
   consume the wavelength selected by the spectrum instance and return sensor
   weights and rejection consistently. Do not silently substitute perspective
   for an exact lens or polynomial fit.

## Recording transport

`SampleWaves` keeps the original plane order and caps BDPT at 131072 lanes
and GDPT at 32768 base lanes. GDPT expands each base path into four shifts.
MMLT, PSSMLT and GDPT use `ImmediateWavefront::walk`. Each walk restarts on A.
The scheduler traces before clearing the output counter. PSSMLT and MMLT
use `shadows` for a single destination. BDPT keeps paired command lists and
two splat targets. ReSTIR keeps fused tracing. These are host dispatch loops.
The reusable primary closest-hit recorder emits a real Coro cut for direct
lighting and debug preview when staged recording is selected.

The next subpath migration must carry camera or light origin and direction,
logical sample and dimension, medium, wavelengths, path throughput, directional
PDFs, vertex destination and pending shadow destination through a continuation.
Trace, shade and shadow completion are scheduler boundaries. Keep MLT selection,
reconstruction, spatial reuse and optimization outside individual ray programs.
A queue drain must precede phase changes. Until replay support exists, do not
evict pages on behalf of a custom runner based only on estimated free memory.

## NRC session and tests

Construct `NrcPass` once per device, grid and precision. Create a fresh pass
when these change. `plan` and `prepare` use the same buffer list for retained
bytes and peak replacement storage. This reports the allocation requirement.
Global residency admission is still pending. The optimizer updates MLP and hash
EMA on one stream before publishing a step. `NrcInference` binds the same
query and film layout for portable FP32 and native cooperative-vector FP16.
The standalone runner is the current production caller.

At an eligible non-delta hit, first record analytic emission. A cache query
replaces local NEE and scattering. Resolve the prefix plus the predicted
suffix weighted by throughput and reflectance and commit the sample once.
A delta hit continues. Local film indices and full-raster RNG keys are distinct.
The synthetic frozen test exercises event routing, packed records, padding and
delayed resolve in serial and Coro producers with a fixed network. The online
NRC test checks convergence and persistence separately. Neither proves a
general Cycles pass. Binding it to other estimators still requires a compatible
pre-NEE hook, delayed completion and replay-safe training and film writes.
