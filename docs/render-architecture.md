# Render ownership and migration

The initial inventory at Psycles 2f79b1bc, LuisaCompute ece16c7f, found
380 files directly under `src/luisa`. The branch also contains the upstream
source splits and Coro fixes at Psycles 8dc86939, LuisaCompute 7b55122b.
The public include layout and existing plugin vtables are preserved.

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

[LuisaRender base](https://github.com/LuisaGroup/LuisaRender/blob/next/src/base/CMakeLists.txt)
groups the pipeline and component interfaces. Its
[category builds](https://github.com/LuisaGroup/LuisaRender/blob/next/src/CMakeLists.txt)
register implementations separately. Mitsuba also splits
[core, render and component categories](https://github.com/mitsuba-renderer/mitsuba3/blob/master/src/CMakeLists.txt)
and documents their [responsibilities](https://mitsuba.readthedocs.io/en/stable/src/developer_guide.html).
Here the engine assembles category object targets. Factories and virtual
calls stay on the host during DSL recording. The recorded device program
contains only selected operations and has no plugin loader or vtable.

## Actual execution paths

Cycles path uses path_kernel_pipeline and its cut policy. Direct lighting and
debug preview share the primary closest-hit recorder and its cut policy.
All seven custom runners below use explicit dispatch on the public base.
The last column identifies work that still needs a phase boundary.

| Runner | Local traversal at 2f79b1bc | Algorithm-owned work |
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
| Execution | `psycles_execution_objects` builds serial and coroutine entry points, sample ordering and scheduler construction |
| Shared traversal | `psycles_transport_objects` owns bidirectional transport. The scheduler owns host recording and bounded batches |
| Scene and residency | `scene/` owns upload, instances, acceleration and delta application. `residency/` owns attribute budgets. Other VT and OOC implementations remain at backend root |
| Film and passes | `film/` owns pass routing. `psycles_pass_objects` builds the budget provider. `passes/nrc/` owns the model, training records, inference and delayed resolve |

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
   Built-in factories live in `integrator_registry.cpp`, `sampler_registry.cpp`
   and `spectrum_registry.cpp`. External host code calls the corresponding
   registry’s `register_plugin` before creating a session. For an integrator,
   set `IntegratorKind::custom` and `plugin_name` to its unique factory name.
   See `tests/test_luisa_integrator_plugins.cpp` for both execution modes.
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

`execution/path_program.cpp` selects serial, per-sample and Coro entry
points and binds film accumulation. The updated Luisa pin handles merge
phis in the Coro compiler. No artificial cut is inserted for a constant
integrator. The full plugin test exercises this case alongside built-ins.

`scheduler::SubpathProgram` is defined in `scheduler/subpath_program.h`.
Supply typed buffer and uniform arguments plus a recorder parameterized by
`PathCoroutineCutPolicy`. The program records one scalar shader by default.
An explicit `wavefront_staged` request records a Luisa coroutine and verifies
that `intersect_closest` names a non-entry continuation. Frame capacity is a
limit on concurrent paths. Dispatch the entire logical batch, retain the
program and payloads through completion and index RNG by full raster address.
The main executor and the subpath share launch, frame compaction and refill
settings in `scheduler/wavefront_config.h`.

This version handles resident inputs. Call `prepare_resident_subpath` before
recording a raw traversal. It waits for VT preflight, prepares eager direct
textures and geometry, and requires all partition cells to fit. It provides
no page-fault retry or partition streaming.

The next bidirectional migration must carry camera or light origin and direction,
logical sample and dimension, medium, wavelengths, path throughput, directional
PDFs, vertex destination and pending shadow destination through a continuation.
Trace, shade and shadow completion are scheduler boundaries. Keep MLT selection,
reconstruction, spatial reuse and optimization outside individual ray programs.
A queue drain must precede phase changes. Until replay support exists, do not
evict pages on behalf of a custom runner based only on estimated free memory.

## Planning memory across components

The value type in [render_memory.h](../include/psycles/core/render_memory.h)
is host-only. A component calls `request(existing, required)` for each owned
buffer and `merge` for disjoint allocations with overlapping lifetimes. The
sum saturates at the maximum 64-bit unsigned value.

| Field | Meaning |
|---|---|
| `current` | Bytes already held by the component |
| `additional` | New allocations while old buffers may still be in flight |
| `retained` | Bytes after replaced buffers retire, retaining excess capacity on reuse |
| `peak()` | Current plus additional while both can be live |

For example, growing a 32-byte buffer to 64 bytes requires a 64-byte new
allocation and can temporarily use 96 bytes. A later 16-byte request reuses
that 64-byte buffer. Include only growth when adding to live telemetry.

The [optional provider](../include/psycles/render/schedule/memory/render_memory.h) is a second
host interface on a plugin factory and its running instance. Implement
`plan_render_memory` on the factory using empty buffer handles. Implement the
same method on the runner using its current buffers, and use the same typed
buffer visitor to allocate them. The registry resolves explicit plugin names
before default kinds. A plugin without this interface contributes no declared
pass bytes. Override `uses_wavefront_frames` on a factory that specializes
a requested wavefront schedule to a serial kernel. The planning decision
must match the selected recorder. Test explicit names and kind defaults.
An extent change re-enters the live audit even with a reusable kernel.

`execution/render_memory.cpp` performs host queries. Scene admission reserves
the retained pass payload in the Stage D ledger. During the live OOC budget
audit, pass growth is combined with upcoming SPPM and wavefront allocations.
The scheduler owns its frame and queue estimate separately. A traversal
without geometry replay cannot trim resident BLAS to finance a pass.
Estimates exclude allocator padding, driver caches and kernel binaries.
The frame size reported by the recorder is a logical size and does not
measure physical VRAM. Existing wavefront estimates are structural estimates.

## NRC session and tests

Construct `NrcPass` once per device, grid and precision. Create a fresh pass
when these change. `plan` and `prepare` use the same buffer list for retained
bytes and peak replacement storage. The cold query uses empty handles
without compiling the networks. The optimizer updates MLP and hash
EMA on one stream before publishing a step. `NrcInference` binds the same
query and film layout for portable FP32 and native cooperative-vector FP16.
The standalone runner is the current production caller.

In `path_only` mode the runner omits the pass, network shaders, optimizer,
query buffers, training and inference. The same prefix recorder targets
`DirectFilm` and can suspend before each closest intersection. Its serial
and staged variants share the film guard used by delayed inference.
Cache-enabled modes use `CachedPrefix` and retain serial training and
render kernels with the original phase order. Profile fields
`frame_bytes` and `frame_capacity` report the logical frame and concurrent
slots. They exclude scheduler scratch, queues and allocator overhead.
`pass_peak_bytes` covers the neural pass only.

Run `psycles_luisa_nrc_tests fallback --transport [file.bin]` to compare
two seeds, full images and nonzero-origin crops through public sessions.
The optional file contains interleaved float32 pixels per pass in the order
documented in `tests/test_luisa_nrc.cpp`. Run `psycles.nrc_frozen_device_fallback`
for fixed network weights, event keys, delta continuation, secondary spread,
misses, emission and delayed commit. The online test is `psycles.luisa_nrc_fallback`.
It also keeps one trained model while growing and shrinking a render window.
When profiling, check `pass_current_bytes`, `pass_additional_bytes`,
`pass_retained_bytes` and `pass_peak_bytes` before each allocation.

At an eligible non-delta hit, first record analytic emission. A cache query
replaces local NEE and scattering. Resolve the prefix plus the predicted
suffix weighted by throughput and reflectance and commit the sample once.
A delta hit continues. Local film indices and full-raster RNG keys are distinct.
These tests cover the standalone estimator and fixed-network responses.
Binding a pass to other estimators still requires a compatible
pre-NEE hook, delayed completion and replay-safe training and film writes.
