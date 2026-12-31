# Render ownership and migration

The [module map](module-layout.md) lists public and private paths. Update C++
includes and rebuild consumers after a module move. Exported C entry points,
serialized plugin identifiers and CLI switches keep their existing names.

## Dependency direction

* Core utilities and scene contracts own SceneSnapshot, SceneDelta, graph and
  data types. They must build without Luisa, a DCC or an image codec.
* Each renderer category owns its portable math and any corresponding DSL code.
  The host sensor, lens, light and sampler targets only require the public host headers.
  Lens file parsing belongs to IO and uses host lens calibration. Lens tables are relative
  to their own base, so the optics code has no dependency on pixel filter storage.
  The host compiler consumes contracts and IO (linear light and illuminants)
  and emits SVM IR and bytecode. Device SVM evaluation belongs to `render/shaders/svm`.
  Link each component by its owner. Host targets have no adapter dependencies.
* PBRT, Smaray, USD and Blender adapters produce inputs. Scene preparation owns
  derived geometry, upload and invalidation. Residency owns page lifetime,
  VT/OOC requests and replay eligibility. Neither chooses an estimator.
* Render owns sensors, spectra, samplers, film, surfaces, lights, volumes,
  transport, scheduling and integrators. Blender, Hydra, the C API and CLI are outer clients.
  USD import and the Hydra delegate have separate targets.

[LuisaRender base](https://github.com/LuisaGroup/LuisaRender/blob/next/src/base/CMakeLists.txt)
groups the pipeline and component interfaces. Its
[category builds](https://github.com/LuisaGroup/LuisaRender/blob/next/src/CMakeLists.txt)
register implementations separately. Mitsuba also splits
[core, render and component categories](https://github.com/mitsuba-renderer/mitsuba3/blob/master/src/CMakeLists.txt)
and documents their [responsibilities](https://mitsuba.readthedocs.io/en/stable/src/developer_guide.html).
Here the engine assembles category object targets. Factories and virtual
calls stay on the host during DSL recording. The recorded device program
contains only selected operations and has no plugin loader or vtable.

`core/device` owns expression folding and the thread-local recording scope.
Host inversion and device transforms share `core::transform`, with separate
`core/transform.h` and `core/device/transform.h` entry points. Device math
is compiled with the recording helpers. The object target depends only on Luisa DSL and portable
headers. The plain `FeatureSet` describes the capabilities resolved by
`platform`. Only `Psycles::platform` links the device core objects, alongside
profiling and hardware probes. Its library type follows the engine's. When the engine is shared, the application and the engine
must use the same platform library. Embedding the context in their common
static archive would give each module a different thread-local binding.
Run `psycles.link_graph` and `psycles.luisa_cycles_film_routing_fallback`
to check this boundary. The latter records from a client, calls film code
in the engine and verifies the untouched guard slots of omitted passes.

## Actual execution paths

The shared path uses `render/schedule/pipeline.cpp`. Direct lighting and
debug preview reuse the primary closest-hit recorder. On the reference
revision `8dc86939` with LuisaCompute `7b55122b`, seven independent
runners used explicit dispatch loops. The table also covers SPPM, which
shares the main camera path.

| Estimator | Current independent work | Phase boundary |
| --- | --- | --- |
| BDPT | Camera and light tasks meet at the same sample's join | Enumerate strategies, connect, evaluate visibility and splat |
| PSSMLT | A camera walk with subsurface and shadow continuations | Bootstrap, primary-sample replay, mutation and acceptance |
| MMLT | Paired bootstrap walks and ordered mutation walks | Choose strategy, complete connections and update chains |
| Veach MLT | One selected proposal per chain with suspendable retracing and connection | Selection, normalization and acceptance |
| GDPT | Base path followed by four independent neighbor tasks | Publish replay inputs, reduce gradients and reconstruct with Poisson |
| ReSTIR PT | Candidate walk and visibility with separate reuse programs | Finalize reservoirs, apply temporal and spatial reuse and accumulate |
| NRC | Serial or staged camera prefix, model inference and delayed resolve | Suffix targets, optimization and EMA publication |
| SPPM | Photon segments and the shared camera path, with staged fault replay | Build photon maps, gather and update radii |

GDPT and ReSTIR PT reserve shared frames only for staged walks. The
same typed visitor measures and allocates private buffers for each layout.

ReSTIR PT prepares its [candidate shaders](../src/render/integrators/restir_pt/candidates.cpp)
during executor construction. The [candidate walk](../src/render/integrators/restir_pt/walk.cpp)
retains the original pixel and sample address. The [bounce](../src/render/integrators/restir_pt/bounce.h)
resolves visibility before a dependent update to the live reservoir.
The [candidate storage](../src/render/integrators/restir_pt/buffers.h) has
no access to history or film. The [integrator](../src/render/integrators/restir_pt/plugin.cpp)
owns temporal and spatial reuse, the film write and the history swap.
Run `psycles.restir_subpaths_vk` to compare scalar and staged walks on
a nonzero crop, with and without reuse.

SPPM uses the camera pipeline with a photon phase. Each estimator declares
its own support for materials, sensors and traversal.

## Transport invariants

1. Keep host compilation independent of LuisaCompute. Put shared bidirectional
   operations and NRC model internals under `integrators/transport`.
2. Keep estimator-wide phases separate from individual path steps. Complete
   visibility and writeback before consuming a path's proposal or reservoir.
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
archives. `Psycles::bridge_cycles` adapts a normalized graph. Blender JSON,
USD import and Hydra each have a separate target. `Psycles::engine` needs
none of these adapters. The two configurations in
[BUILD.md](../BUILD.md#common-configure-presets) exercise the real link lines.

| Owner | Implementation and build boundary |
|---|---|
| Host contracts, portable renderer components, IO, compiler | `cmake/PsyclesHost.cmake` declares independent host libraries |
| Compiler | `src/compiler/CMakeLists.txt` declares VM, direct JIT, OSL and translator targets |
| Shader implementations | `render/shaders` owns contexts, nodes, closure construction and OSL services |
| Scene preparation | `render/world` owns bindings, geometry, acceleration and deltas. `world/shaders` compiles, finalizes and uploads the scene tables |
| Resources and dispatch | `render/schedule` owns kernels, sessions, queues, Coro and memory including OOC and VT |
| Film | `render/sensors/film` owns layout, sample counts, accumulation, readback and pass access |
| Camera | `render/sensors` handles raster and reverse PDF, `render/lenses` maps pupil and projection |
| Estimators | `render/integrators` selects plugins and estimator phases |
| Transport | `render/integrators/transport` owns bidirectional tasks, surface, volume, direct and caustic transport |
| Neural cache | `render/integrators/transport/nrc` owns model, training, inference and delayed resolve |
| SPPM | `integrators/sppm` orders iterations, `integrators/transport/photon` owns the maps and gathers |

Paths starting with `render/` are relative to `src/`. Each category declares
its source files explicitly. See `cmake/PsyclesRenderTargets.cmake` for the
assembly of DSL and engine objects. The File API test checks actual target
dependencies, source membership and generated link lines. The include test
also checks private headers, public ownership and application include paths.

## Adding and testing a component

1. Put host sources in the matching object target, and render sources in the
   matching category `CMakeLists.txt` under `src/`. The DSL archive owns
   device op implementations. The engine consumes it and records the renderer.
2. For integrator, sampler and spectrum plugins, implement the host instance,
   add its factory in the corresponding registry and keep existing names and
   defaults. Resolve capabilities before recording. Exercise the registration
   through a scene or CLI. Ensure the disabled path records no extra operations.
   Register a built-in in [integrators](../src/render/integrators/registry/registry.cpp),
   [samplers](../src/render/samplers/registry.cpp), [spectra](../src/render/spectra/registry.cpp),
   [lenses](../src/render/lenses/lens.cpp), [sensors](../src/render/sensors/sensor.cpp)
   or [manifold solvers](../src/render/integrators/transport/manifold/registry.cpp).
   External host code calls the corresponding
   registry’s `register_plugin` before creating a session. For an integrator,
   set `IntegratorConfig::plugin_name` to its unique factory name. The default
   is `path`. Return tile and cache support from the plugin before planning.
   The host resolves names once for recording. Device code has no name switch.
   See `tests/test_luisa_integrator_plugins.cpp` for both execution modes.
3. Add an isolated backend fixture with `psycles_add_luisa_backend_test`.
   Include a scalar reference and a staged case where supported. Run
   `psycles_host_layers`, `psycles.link_graph` and `psycles.capi_exports`.
4. Keep `sample_camera_dimensions` as the owner of filter, lens and time
   dimensions. The two camera dimension indices live in `render/sensors/dimensions.h`.
   Bounce and volume slots belong to `render/integrators/transport/dimensions.h`. Samplers only
   receive sample, hash and dimension. Volume expansion uses the same sample and
   bounce offset with zero hash across pixels. The projective bidirectional sensor
   has no pupil model.
   Perspective supports projection in both directions. Orthographic currently
   generates rays only. The [optical lens bench](../tools/optics/README.md)
   covers the exact compound, Zernike and fitted projections. Their immutable
   lens bindings specialize the same primary and refill recordings. Coefficients
   stay in the calibration table. A projective-only runner cannot provide the
   corresponding path PDF and rejects these lenses.

## Material reloads and cache lifetime

Keep the [USD session](../include/psycles/bridge/usd/import/scene_loader.h)
alive across imports that belong to the same editing session. Rendering
another sample or updating a camera uses the existing scene. The renderer
does no extra material file I/O for those operations.

During a full OpenUSD import, workers share one snapshot per normalized
shader path. The [archive](../src/bridge/usd/import/shader_assets.h)
compares its bytes against the session's last successful import. Identical
bytes reuse the immutable MaterialX document or the matching MDL preset.
An in-place edit can preserve both size and modification time, so a full
reload reads each referenced file once. Each changed document is parsed
once even if several workers request it.

A successful replacement publishes only the documents still referenced.
A failed replacement keeps the previous archive available. Closing the
session releases the archive. Compiled shaders, device residency and on-disk
pipeline caches have separate lifetimes. Use the per-format `files_read`,
`documents_parsed` and `documents_reused` counters in `UsdLoadStats`
to diagnose import work. Set `PSYCLES_USD_LOAD_PROFILE=1` to see the same
counts under `shader_files` in `PSYCLES_USD_LOAD_PROFILE_JSON`. A fresh CLI
process starts a new import session. Exercise parallel reads with `psycles.usd_shader_assets`
and real OpenUSD reloads with `psycles.luisa_usd_import_fallback`.

### Source lifetime during scene compilation

A single-frame client can transfer a shared snapshot with
`Engine::compile_owned_scene`. The USD and Smaray renderers alias the
session snapshot so the database, geometry and adapter lookup tables have
one lifetime. The Blender CLI transfers its imported snapshot after
recording the counts used for reporting.
Animation, Ptex verification and incremental callers keep their source
through the borrowing `compile_scene` API.

The mesh light table consumes the final upload geometry. The compiler
finishes host transfers, releases the owner and upload copies, then preloads
the partitions. The cache owns its records and publishes its own tables.
An unsuccessful static build releases partial banks before retrying the
page layout. The memory planner sees the resulting allocation before
committing texture storage.

## Recording transport

`SampleWaves` keeps the original plane order and caps BDPT at 131072 lanes
and GDPT at 32768 base lanes. GDPT expands each base path into four shifts.
Record independent work through `scheduler::await_tasks`. It runs each
task directly in the serial specialization and records a structured
`$await` with named `$async` regions in a staged program. Each group waits
for all its children, including nested work and retries, before the same
parent resumes. Different samples can still make progress independently.
PT and Direct Lighting share the [surface task group](../src/render/integrators/transport/surface/tasks.h).
Resolve any geometry and texture misses and check the radiance cache
before preparing a vertex. Evaluate the receiving BSDF, light selection,
MIS and scatter sample while the closure pool is live. Only the prepared
continuation and visibility inputs cross into the group.

PT records `material_commit` with `$async_inline`. The compiler can finish
that work in the current continuation before admitting `nee`. The next
bounce waits for visibility, including any light shader and shadow retry.
A rejected light sample only commits the scatter. Direct Lighting can
have two independent visibility queries, one for an environment sample
and one for a light sample. It issues a group when both are valid.

When several material buckets share a visibility stage, constant emitters
go straight to `intersect_shadow`. The resident path evaluates other
emitters at the surface. With texture replay, `shade_light_nee` retries
uncommitted proposals on a fault. Only surviving samples reach the
intersection stage. The closure pool stays local to each bucket.
The shared stage preserves
the incident direction for subsurface scattering and the hit instance
for paths that may cross a volume boundary.

Without that shared stage, a producer can trace the first shadow segment
itself. An opaque blocker or a miss can finish the query before any
`intersect_shadow` dispatch. A transparent hit enters `shade_shadow` and
can request another intersection. Texture, geometry and partition misses
keep their own replay points. Count queries in the collector separately
from scheduler resumptions.

The staged scheduler can collect ready rays from several producers before
launching an intersection batch. `PSYCLES_WAVEFRONT_COLLECT_INTERSECT`
controls this policy for both closest-hit and shadow continuations present
in the root domain. By default, closest-hit collection applies when surface
sorting is supported and at least three material buckets are active. In that
case a separate partition traversal stage also enables shadow collection.
The single-stage default drains ready shadows without waiting for more
producers, so that paths can rejoin the next main batch promptly. Collection
changes when the scheduler drains an existing queue. It does not add a per-light queue,
change the spatial sort key or relax a parent's wait for visibility.

Placement is a JIT decision. The compiler may retain a wide last task
in the parent when no other task can run alongside it. Physical frame
counts can therefore differ between specializations. An inline task
still honors its own suspensions and the group still joins.

`schedule/path_program.cpp` selects serial, per-sample and Coro entry
points and binds film accumulation. The updated Luisa pin handles merge
phis in the Coro compiler. No artificial cut is inserted for a constant
integrator. The full plugin test exercises this case alongside built-ins.

`scheduler::SubpathProgram` is defined in `schedule/coro/subpath_program.h`.
Supply typed buffer and uniform arguments plus a recorder parameterized by
`PathCoroutineCutPolicy`. The program records one scalar shader by default.
On supported devices `wavefront_staged` records a Luisa coroutine and verifies
that `intersect_closest` names a non-entry continuation. Frame capacity is a
limit on concurrent paths. Dispatch the entire logical batch, retain the
program and payloads through completion and index RNG by full raster address.
The main executor and the subpath share launch, frame compaction and refill
settings in `schedule/wavefront_config.h`.

BDPT, PSSMLT, MMLT and Veach MLT record the selected traversal, connection,
shadow, mutation and film shaders during executor setup. The selected
integrator owns its kernels. The optional private host interface
`DepthSpecializedKernels` lets reset and camera updates refresh captured
depths without rebuilding the executor. Use `bidir::subpath_depth` for the
specialization key and the storage shape. Veach switches between a direct
program and a shared direct/indirect program at the indirect depth boundary.
Only dispatch-time storage depends on the number of pixels and chains.
Measure setup, the first sample range and subsequent ranges separately.
A structural scene update or a sampler that first learns the total sample
count can still rebuild the executor.

[RunnerInstance](../src/render/integrators/registry/runner.h) and the PT
cache pass call `prepare_resident_subpath` with the selected replay stages.
After preflight, each resource class without a replay handler must fit
in memory. Staged programs can bind texture, geometry and partition
handlers. Validate every declared boundary in every frame domain before
planning storage. A repeated name alone cannot establish a valid binding.
Scalar recordings use eager residency for these subpath programs.

The SPPM megakernel loads all geometry before the first photon launch.
The staged path can replay geometry faults. Photons can replay texture
misses in either mode. The `psycles.sppm_replay_fallback` and
`psycles.sppm_replay_vk` tests compare the combined, surface and volume
layers, photon counts and cache activity against resident rendering.

The `psycles.path_frame_fallback` and `psycles.path_frame_vk` tests compare
a textured plate with resident inputs, VT, OOC and both caches. They check
each domain's continuation inputs against local stores and incoming mappings.
A second fixture lights a diffuse floor through a secondary texture lookup
on a nonzero crop. It checks each visibility admission against its join
in a forced split, compares automatic placement with the all-inline
control and covers ordered single-sample batches and a concurrent
three-sample frame. Only the last comparison
allows the measured FP32 atomic summation spread at high magnitudes.

Run `psycles.resident_walks_fallback` and `psycles.resident_walks_vk` to
compare ReSTIR PT and BDPT with VT, OOC and both enabled against fully
resident inputs. The USD fixture starts with no resident acceleration
structures and checks actual texture decodes, geometry imports, sample
counts and each linear RGB channel.

`schedule/coro/subpath_walk.h` accepts start, intersection and shade recorders.
A step emits at most one successor. The caller supplies the depth interval.
The scheduler preserves the logical lane through refill and compaction.
[BDPT](../src/render/integrators/bdpt/program.h) joins camera and light
walks before enumerating connections. Each task keeps its own stream,
vertices and count. The light walk returns its final RNG state for
strategy sampling. Visibility uses the same scheduler as traversal.
Run `psycles.bdpt_subpaths_vk` to compare staged and serial recording.

[SurfaceStep](../src/render/integrators/transport/bidir/step.h) evaluates
bidirectional scattering, forward and reverse PDFs and edge weights.
Check remaining depth before drawing the next BSDF sample. A rejected
endpoint must leave the stream at the same dimension for replay.
[ConnectionSurface](../src/render/integrators/transport/bidir/connection_surface.h)
takes an optional target for a vertex connection. A splat obtains its
camera PDF separately. Vertex addressing and the position convention
belong to the connection recorder and are fixed when recording.

[PSSMLT](../src/render/integrators/pssmlt/program.h) can suspend once
for a closest hit and again for that step's visibility test.
[MMLT](../src/render/integrators/mmlt/program.h) pairs independent camera
and light dimensions during bootstrap. A mutation runs the camera walk
first because the light walk consumes its strategy and chain state.
Complete visibility before accepting a proposal. The shared
[Metropolis step](../src/render/integrators/transport/mlt/metropolis.h)
handles splats, acceptance, commit and rollback. Each estimator supplies
the proposal weight. Run `psycles.pssmlt_subpaths_vk` and
`psycles.mmlt_subpaths_vk` to check the two recorders.

Use [ordered draws](../src/render/samplers/dimensions.h) for stateful
two- and three-dimensional samples. C++ argument evaluation order cannot
define the random stream. An increasing cursor and the component order
are separate contracts. The reference PCG stream and MMLT endpoint draws
consume x first. PSSMLT light shapes, MLT scatter, SMS and the initial PMJ
point consume the last component first. [NRC](../src/render/integrators/transport/nrc/stream.h)
maps light choice and shape (x, y) to offsets (2, 1, 0), followed by BSDF
offsets (5, 4, 3) and roulette at 6. Its low 24 bits differ from the high
24 bits used for primary samples. Use `psycles.mlt_stream_dimensions_vk` and
`psycles.nrc_frozen_device_vk` to check these mappings against fixed words
and primary-sample addresses independently of final pixel error.

For Veach MLT the [same subpath recorder](../src/render/integrators/transport/bidir/walk.h)
supports the scalar BDPT reference, Veach bootstrap and fixed-length
proposals. The bootstrap draws camera first. A proposal draws light first,
uses no roulette, and only draws camera samples when the light prefix
succeeds. Each cut has a unique queue name. Direct sampling, bootstrap and
proposals share one arena. Store RNG and normalization by logical chain.

During a staged Veach mutation, each chain selects a strategy locally.
Lens, caustic and multichain proposals suspend at retrace and reconnection.
The manifold proposal suspends before each directional solve so the Newton
system stays local to that continuation. The full proposal cuts before
endpoint visibility and the two-pass density calculation. A chain executes
one mutation strategy and waits for the result before acceptance and
global normalization.

Run `psycles.veach_proposals_vk`
to force all 257 chains through the bidirectional proposal with 128 slots.

[GDPT](../src/render/integrators/gdpt/program.h) finishes the base walk
and publishes its bounce, lighting and visibility records by logical lane.
Four shift tasks read the prefix and return separate gradients. Subsurface
work, shadow visibility and reconnection suspend inside the walks. Keep
replay records outside recyclable frames. Run `psycles.gdpt_subpaths_vk`
to compare the gradients and reconstruction.

Keep MLT selection, reconstruction, spatial reuse and optimization outside
individual ray programs. Drain queues before phase changes. Do not evict
pages for custom runners without retry support. Sharing a traversal primitive
does not add spectral, optical or medium support to an estimator.

### Independent sample checks

Custom camera walks use the top-down raster address in
[pixel_index.h](../src/render/sensors/pixel_index.h) and the absolute
sample index. A work queue may store a local pixel and move a path to a
different lane. Derive its random stream from the full raster coordinates.
BDPT uses separate camera and light streams. GDPT replays each base stream
for its shifts. ReSTIR uses the full address for candidate and reuse draws.
An empty first-sample queue cannot disable future visibility or shading.
Specialize those phases only if the compiled closure set excludes them.

Run the three [independent sample tests](../tests/independent_samples.h)
on scalar fallback and Vulkan where available.

```sh
ctest --test-dir build -R 'psycles[.](bdpt|gdpt|restir)_samples_(fallback|vk)$' --output-on-failure
```

The fixture checks finite RGBA, exact sample counts and a zero exterior.
It compares a 12-sample batch with separate renders for two seeds. A crop
agrees with the full raster for direct BDPT connections without splats,
GDPT primal output and ReSTIR without reuse. With spatial reuse, neighbors
outside the crop may change the answer. Compare batches over the same crop
in that case. Keep the separate full-estimator tests for connections,
reconstruction and temporal history.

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
buffer visitor to allocate them. The registry resolves an explicit plugin key or the configured default. A plugin without this interface contributes no declared
pass bytes. Override `uses_wavefront_frames` on a factory that specializes
a requested wavefront schedule to a serial kernel. The planning decision
must match the selected recorder. Test explicit names and the default selection.

A factory with a configuration-wide limit on concurrent work can implement
`BoundedWavefrontProvider`. The scheduler uses the smaller of that limit and
the user's frame budget in both the initial scene estimate and the recorded
program. Residency pressure can reduce the budget further. A change of
integrator discards the previous plugin's limit. Declare a bound only if it
covers every phase and any subsequent film extent or sample batch.

- BDPT bounds its paired camera and light tasks by the logical sample wave.
  Include all active parent and child domains in the scheduler quote.
- PSSMLT and MMLT reuse their slots across bootstrap, initialization and
  mutations. The larger of the bootstrap tile and maximum chain count bounds
  their frame storage. A smaller user budget causes Coro refill and leaves
  both the chain count and sample addresses intact.
- Veach MLT can dispatch a full film of direct paths. NRC can dispatch a
  full film of prefix paths. Neither uses the chain limit or the size of
  the first crop as a persistent limit.

An extent change re-enters the live audit even with a reusable kernel.
The request carries the scheduler, pixel and sample counts, bounce limit,
subsurface capability and shader count. A progressive request with no finite sample count must cover
the capped batch. Use `MeasureBuffers` and `ReserveBuffers` from
`schedule/memory/buffer_plan.h` on one list. Charge the actual scheduler
plan once alongside the vertex, model and estimator buffers.

[Surface tasks](../src/render/integrators/transport/surface/tasks.h) release
the closure pool before visibility. For a separate child, the admission
record counts parent slots feeding that child once and reports the remaining
continuation state separately. Visibility, manifold lighting and miss replay
use scheduler frames.
[Path execution](../src/render/schedule/executor.cpp) sizes the pool from the
recorded graph and the bound residency handlers. It verifies the frame,
queue and transient charges against the live scheduler before dispatch.
The MLT splat film also uses its owner's reservation. Integrators must not
issue private device buffer allocations outside the scheduler's visitors.

[GDPT](../src/render/integrators/gdpt/buffers.h) counts reconstruction
and gradient storage on every backend. A replay prefix belongs to its
logical lane and stays live until the last shift finishes.
[ReSTIR PT](../src/render/integrators/restir_pt/buffers.h) budgets primary
data, candidate emission, reservoirs and optional temporal history.
The scheduler accounts for transient path state. Device queue sizes and
offsets must fit their index types before allocation.
[The storage test](../tests/test_integrator_storage.cpp) exercises fresh
reservations, growth, retained storage and history rotation on a real device.

[SPPM photon storage](../src/render/integrators/transport/photon/buffers.h)
uses the same visitors. The early estimate includes a possible surface
guiding domain until object flags are known. After scene upload, use actual
receiver, light and caster counts. Scene-owned light and caster records
are already charged to Stage C. The pass owns its private triangle cache,
per-domain photon records and guiding arrays, shared scratch, counters and
optional film planes.

Staged SPPM uses one Coro program for surface and volume photons. Each
`photon_segment` continuation advances the next visibility segment. A fault
suspends on the missing VT page, acceleration structure or instance cell
using the same bindings as the eye path. Resume regenerates the attempt
from its logical photon ID, iteration and domain. Publish the photon,
guiding weights and estimator counters only on success. The retry limit
is 256 per photon. A domain finishes before its CSR is built and both
maps finish before the eye pass. The radius update stays at the iteration
boundary.

The frame plan caps concurrent photons at the smaller of the logical
launch and executor capacity. The recorded frame width can further lower
this limit. The scalar and explicit wavefront paths keep the two retry
queues instead. Run `psycles.sppm_replay_vk` with the USD CLI, NumPy and
OpenImageIO to check refill and forced misses against resident output.

For a reset, recompute the photon layout from the new kernel signature.
The executor releases the previous map and drains its stream before
allocating the replacement. Budget the positive difference over live
storage in this case. A reused map incurs no additional charge. Test
the 64-triangle guiding threshold, partial scan blocks, both film planes,
volume-only guiding and size changes in the storage suite.

`schedule/memory/render_memory.cpp` performs host queries. Scene admission reserves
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
`OnlineCache` owns warmup, suffix generation, target construction, optimizer
steps and publication. A prefix binding records the published version and
a monotonic sequence. Consume it once before preparing, training or resizing.
The standalone NRC integrator and the optional Cycles attachment share this
code.

The standalone prefix and training rays share [RadianceWalk](../src/render/integrators/transport/nrc/walk.h)
for hits, misses, direct lighting, continuation and MIS. The prefix carries
camera throughput. Training restarts the weights at each stored rough
vertex and folds intervening specular transport into the edge. Both model
implementations [form targets](../src/render/integrators/transport/nrc/targets.h)
backwards using `direct_rad + edge_emit + edge_beta * L_next`. Apply
finite-value checks and the radiance bound at every step. Only valid
vertices append a sample and only slots inside capacity may write.
A training tail uses local reflectance. Applying camera throughput there
would weight the same suffix twice.

The [portable](../src/render/integrators/transport/nrc/portable.cpp) and
[cooperative](../src/render/integrators/transport/nrc/cooperative.cpp)
kernels share hash-grid addressing, target construction and film resolve.
Hardware selection requires cooperative vectors enabled on the device
and a reported configuration. Verify selected precision and published
model version separately from traversal mode. Compare frozen inference
before profiling online training. Parallel gradient ordering can change
a trained model even with identical input streams.

In `path_only` mode the runner omits the pass, network shaders, optimizer,
query buffers, training and inference. The same prefix recorder targets
`DirectFilm` and can suspend before each closest intersection. Its serial
and staged variants share the film guard used by delayed inference.
The standalone cache-enabled modes use `CachedPrefix` with serial training
and a separately selectable prefix traversal. Profile fields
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

### Attaching NRC to the ordinary path

Set `IntegratorConfig::use_nrc` or pass `--nrc-cache` to the Blender scene or
USD CLI with `path`. Keep `--integrator nrc` as the standalone comparison.
The attachment is off by default. In `path_only` mode the normal executor
runs without a cache. With training enabled, [`path/cache.cpp`](../src/render/integrators/path/cache.cpp) binds an
optional `SurfaceCache` to the standard scalar or staged path recorder and
submits one sample per launch. It does not record a second camera tracer.
After emission, roulette and successful replay, a valid hit terminates the
walk before direct lighting and scattering. A miss writes an invalid query.
Prefix radiance and counts are private. The resolve alone commits the sample
to the destination film. A captured query view must be rebound when its
extent changes.

The current model predicts one RGB suffix. `integrators/transport/nrc/support.h` rejects
unsupported spectra, participating media, active manifold or photon
caustics, per-event light clamps and light decomposition. Training still
requires fully resident inputs. This is an approximate estimator. Treat
online image comparisons separately from the zero-step parity check.
Run `psycles.nrc_attachment_fallback` and `psycles.nrc_attachment_vk` to
exercise public sessions, untrained parity and a trained primary-hit response.
