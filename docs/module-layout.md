# Project layout and migration gates

Use the same module path under `include/psycles/` and `src/`. The public tree
contains contracts needed by consumers. Keep recorders, concrete implementations,
private payloads and third-party SDK details in the implementation tree. A
header-only library can have no implementation directory. A private component
can have no public directory. Never add placeholder files to make the trees
identical.

## Module map

The map describes the compiled targets. Each row names a relative
directory shared by both trees unless the public column says otherwise.

| Directory | Public surface | Implementation ownership |
|---|---|---|
| `core` | IDs, constants, matrices, fast division and memory budgets | Portable affine transforms and arithmetic. Link `Psycles::host_core` without scene or device libraries. |
| `scene` | Scene descriptions, graph, snapshots and deltas | Scene database, graph invariants and derived host attributes |
| `io` | Image and prescription IO, color transforms | Readers, writers and optional OIIO and OCIO integration |
| `bridge/blender/import`, `bridge/blender/plugin` | Import and plugin entry points | JSON graph conversion and host lifecycle respectively |
| `bridge/blender/addon/psycles` | Python extension under `src/` only | Blender registration, UI, scene sync, and in-memory export. Package the contents at the ZIP root. |
| `bridge/blender/cycles` | Normalized Blender node graph adapter | Convert normalized inputs without a JSON dependency |
| `bridge/usd/graph` | USD network builder | Convert Preview Surface, MaterialX, MDL and Pxr networks without opening a stage or loading the USD SDK |
| `bridge/usd/import`, `bridge/usd/hydra` | Scene loader and optional delegate | Keep stage reading independent of imaging and the engine |
| `bridge/pbrt`, `bridge/smaray` | Loaders | Convert PBRT and Smaray (.sms) inputs |
| `bridge/capi` | `api.h` | Native sessions, viewport tasks and the `psycles_core.py` binding |
| `compiler/graph` | Graph and program construction | Graph normalization, differentiation, constant folding and material lowering |
| `compiler/svm` | IR and bytecode | Encode and validate programs, report per-entry scene image dependencies, and select the VM recorder for bytecode |
| `compiler/direct` | Private | Static specialization, dead-code elimination, structural sharing and direct JIT |
| `compiler/translator.{h,cpp}` | Shader translation | Select the recording strategy shared by direct JIT and the bytecode VM |
| `compiler/graph/osl` | Script nodes and socket schema | Read script metadata, sockets and graph properties |
| `compiler/osl` | Script binding | Translate compiled scripts through XIR to a Luisa callable for both execution strategies |
| `core/device` | Optional device expressions, recording scope, launch data packing, vector math, transforms and geometric sampling | `psycles_device_core_objects` uses Luisa DSL and core data only |
| `platform` | Device options, probes, feature selection, numerical intrinsics and storage | `Psycles::platform` packages one instance of the device core for all clients |

| Directory under `render/` | Public surface | Implementation ownership |
|---|---|---|
| `world` | Private | Prepare and update geometry, instances, resources and acceleration structures |
| `world/shaders` | Private | Compile scene shader tables, pack object and geometry attributes after displacement, and upload runtime data |
| `schedule` | Engine, recording options, diagnostics and scheduler policies | Select an execution mode and manage submission, tiles and retries |
| `schedule/coro` | Private | Frame and residency bindings for Luisa continuations and task groups |
| `schedule/sorting` | Private | Material buckets, shader and ray keys, and typed resume sorting handlers. `PSYCLES_WAVEFRONT_RAY_ORDER` accepts `off` (the default) or `main` for partitioned traversal. |
| `schedule/memory` | Portable OOC and VT options and the memory provider | Plan capacity and lifetimes. Private `ooc` and `vt` service misses. `oidn3_stripes.h` schedules feature and output rows. `OidnReadback` manages the mapped output frame, copy stream and staging slot events. |
| `integrators` | Host plugin contract | Estimators, phase boundaries and a standalone NRC reference entry |
| `integrators/registry` | Private | Built-in factories, runner adapters and registration |
| `integrators/transport/bidir`, `integrators/transport/mlt` | Private | Shared subpaths, endpoint visibility, primary sample storage and batches |
| `integrators/transport/traversal`, `integrators/transport/events` | Private | Scene queries, camera hits, background and emissive events |
| `integrators/transport/direct` | Private | Direct-light continuations |
| `integrators/transport` | Path state and shared transport rules | Camera/light continuation, visibility, MIS, PDF and medium updates |
| `integrators/transport/manifold` | Private | MNEE and SMS solvers and shared manifold walk |
| `integrators/transport/nrc` | Internal pass contract | Prefix queries, training targets, optimization, EMA, model lifetime and inference |
| `integrators/sppm` | Private | SPPM plugin, supported paths and per-sample photon and camera ordering |
| `integrators/transport/photon` | Private | Photon emission, persistent photon maps and gathers |
| `integrators/transport/ris` | Private | Reservoir sampling, tiled NEE proposals, ReSTIR path records, replay and reuse |
| `integrators/transport/shift` | Private | Shared geometry, measure conversions and visibility for reconnection and path shifts |
| `shaders/context` | Shading data and service interfaces | Stack, cursor, attributes, scene lookups and invocation state |
| `shaders/nodes` | Reusable node functions | Evaluate graph operations |
| `shaders/closures` | Closure parameters, tags and storage | Allocate closures and prepare surface and phase parameters, interface optics and energy compensation |
| `shaders/svm` | Private | Execute compiled bytecode using the common shader operations |
| `shaders/osl` | Private | Script invocation, attribute lookup and closure conversion |
| `shaders/lobes` | Local surface scattering | Evaluate and sample a lobe or weighted BSDF mixture, including forward and reverse PDFs and discrete masses |
| `shaders/phases` | Local volume scattering | Define phase parameters, project the closure pool and sample and evaluate the phase mixture |
| `integrators/transport/surface` | Surface interactions | Resolve primitive [bindings](../src/render/integrators/transport/surface/geometry/binding.h), shade the hit and advance the ray using the sampled event |
| `integrators/transport/subsurface` | Beam diffusion | Subsurface walks, intersections and path state |
| `integrators/transport/volume` | Medium stack and traversal | Evaluate the stack along a segment, track collisions and integrate transmittance |
| `world/lights` | Light parameters, environment coordinates, emitter distributions and light trees | Build and upload lights, link masks, environment proposals and tree bounds |
| `integrators/transport/lighting` | Analytic, mesh and background proposals | Sample emitters, traverse the light tree and evaluate matching PDFs |
| `integrators/transport/mis` | Private | Combine forward and next-event light proposals |
| `sensors` | Raster conventions, shutter and detector response | Pixel filter, time and pupil dimensions, ray assembly and reverse importance |
| `lenses` | Aperture sampling, prescription calibration and tables | Projection, distortion, pupil acceptance, dispersion, ray differentials and weights |
| `spectra`, `samplers` | Host plugin contracts | Sampled values, LUTs, wavelength sampling and conversion, or random sequences and addressing |
| `sensors/film` | Filter and light-pass operations | Accumulation, sample counts, AOVs, resolution and readback |
| `sensors/film/oidn3` | Optional OIDN 3 spatial pass | Pinned TZA reader, fused quantized Luisa kernels, row buffers and linear RGBA reconstruction. The session owns the filter and downloads each completed band. |

## Building a shader graph

Compile all materials for one scene with `svm::compile_shader_table`. The
[batch compiler](../include/psycles/compiler/svm/compiler.h) owns the attribute,
image and IES identifiers referenced by every local program in that table.
When inspecting individual programs, reuse one `svm::ShaderBatchCompiler`
per table and pass the appropriate `ShaderCompileContext` for each graph.
Separate scenes have separate identifiers.

Use a single domain builder directly or start with [the typed builder](../include/psycles/compiler/graph/direct_builder.h)
for a material described by parameters. The [surfaces](../src/compiler/graph/surface_builder.cpp),
[volumes](../src/compiler/graph/volume_builder.cpp) and
[emitters](../src/compiler/graph/emitter_builder.cpp) builders create ordinary
scene graphs. Private [texture](../src/compiler/graph/texture_builder.cpp)
helpers own UV mapping, color spaces and environment coordinates. A dual world builds two background
branches and selects the camera branch using the light path node.

The [USD builder](../include/psycles/bridge/usd/graph/builder.h) resolves
format-specific sockets, units and image references. Link it with
`Psycles::usd_graph` to lower an in-memory network independently of stage I/O.
The [bridge registry](../include/psycles/bridge/registry.h) creates a fresh set
of direct and USD builders for each caller. Link `Psycles::bridge_registry`
only for discovery. A compiler-only target links neither adapter.

Use the [surface layer helpers](../include/psycles/compiler/graph/surfaces/layers.h)
for tints, diffuse transmission and coverage masks. Resolve input links on
demand so the owning node keeps its ID while the adapter visits upstream
textures. The adapter chooses when a cutout is active and how to scale a
transmission factor. The compiler keeps opacity equal to the threshold
inside the mask and wires the shared normal into the translucent branch.

For an interface above a diffuse or translucent substrate, pass literal or
linked gains to [layered_dielectric](../include/psycles/compiler/graph/surfaces/layered_dielectric.h).
The adapter resolves authored values and the compiler shares one partition
across the layers. A linked gain can supply a color for the tint and a scalar
for normalization. Keep both reads lazy so an unused lobe loads no textures.
The glass and its Fresnel gate must use the same normal and IOR.

An adapter with a complete graph can submit it directly. Keep source-specific
names, socket coercion and unit conversions in the adapter. The Blender importer
normalizes node trees and the Cycles adapter reads normalized closure trees.
Both produce the same graph representation as the typed builder. Validation,
optimization and lowering to an executable shader belong to the compiler.

Use `compiler/graph/osl` to describe script sockets and inspect compiled .oso
code. Each lowered node owns its analysis. The attribute requests, closure
capacity and feature mask use the same results as
[the SVM binding](../src/compiler/svm/nodes/osl.cpp), which assigns stack
locations and emits an instruction. [The OSL translator](../src/compiler/osl/translator.cpp)
lowers a script to a Luisa XIR callable for both direct JIT and bytecode VM.
[The runtime](../src/render/shaders/osl/script.cpp) passes shader globals,
writes numeric results and sends closure entries to a surface or volume consumer.

A script can expose several closure sockets. Each linked closure has its own
graph leaf and Mix weight. Repeated uses of a socket share the leaf. Numeric
outputs stay together, with no closure list when only values are requested.
The selected output name participates in the callable cache key. Straight-line
closure expressions have per-output storage bounds. For unknown control flow
the compiler conservatively checks the entire script.

The [graph budget](../src/compiler/graph/closure_budget.cpp) counts each
finalized node once. `total` includes worst-case volume stack use and
`surface` bounds surface storage independently. A script's absorption and
emission entries contribute coefficients without reserving phase slots.

## Shading and scattering

The shared [path flags](../include/psycles/render/path_flags.h) describe
transport history and pass routing. Keep the bit allocation in this header.
Shader nodes, film and spectrum plugins read the same bits as the integrator.
Ray visibility remains a separate mask in the scene ABI. Headers and
implementations in `render/shaders` and `render/spectra` cannot include
integrators. Raster projection and pixel footprints belong to the sensor.
Bounce updates to ray differentials belong to transport.

* Record ambient occlusion and bevel queries through the shader service
  interface. Surface transport supplies traversal, source identity, sampler
  coordinates and OOC miss reporting. The recorded shader owns no traversal
  object. Curve shading, path hits and bidirectional walks read the same world
  geometry through `world/geometry/curve_access.h`.
* SVM and OSL share the host-side recording operations in
  [shaders/closures](../src/render/shaders/closures). Decode node inputs in
  the language adapter. Construct the same typed closure for either language.
  Closure preparation enforces available storage and handles glossy filtering,
  holdout and replacement of a subsurface exit. Keep these mutations out of BSDF evaluation.
* Add physical parameters to
  [parameters.h](../include/psycles/render/shaders/closures/parameters.h).
  Keep slot layout and lazy loads in
  [pool.h](../include/psycles/render/shaders/closures/pool.h) and the closure
  implementation. A surface header can use the typed parameters and forward
  declarations without including the full shader context.
* Implement surface evaluation, sampling and PDFs in
  [shaders/lobes](../src/render/shaders/lobes). A lobe
  describes one scattering distribution. Construct material graphs under
  `compiler/graph/surfaces` and prepare their closures in `shaders/closures`.
  The lobes component builds without the engine's hit and continuation stages.
  A lobe returns its unweighted response.
  The mixture applies each retained weight once. GGX compensation returns
  scale and darkening to the closure builder, which updates both the color
  and sampling weight. Preserve discrete mass and solid-angle densities as
  different quantities when computing forward and reverse probabilities.
* Implement angular scattering at a medium interaction in [shaders/phases](../src/render/shaders/phases).
  [The phase mixture](../include/psycles/render/shaders/phases/mixture.h)
  selects a component and reports the marginal direction PDF. Free-flight
  sampling, medium stack changes, light selection and the MIS between
  strategies belong to transport. A phase must work with both volume
  transport and subsurface walks without knowing their path state.
* Both subsurface walks share the [entry lobe](../src/render/shaders/lobes/subsurface.cpp)
  and the [phase function](../src/render/shaders/phases/subsurface.h).
  [Directional guiding](../src/render/integrators/transport/subsurface/guiding.h)
  chooses between the physical phase and a Dwivedi proposal. Its caller
  owns random dimensions, distance sampling and proposal weights.
* Use [emission_setup](../src/render/shaders/closures/basic.h) for surface
  emitters and backgrounds. It decodes the mixed RGB weight when a spectral
  destination is active. When the source provides physical samples, pass the
  scaled samples alongside the RGB proxy to preserve their spectrum.
* Use the [medium setup functions](../src/render/shaders/closures/medium.h)
  for native nodes and [OSL entries](../src/render/shaders/osl/volume.cpp).
  [Volume evaluation](../src/render/shaders/context/volume.cpp) produces
  extinction, scattering and emission. The volume stack supplies object and
  shader IDs, controls the order of entries and requests an optional phase set.
  Accumulate extinction even when the phase pool is full. Store scattering
  and its spectral weight only after successfully allocating a phase.
  Copy the merged phase prefix and its sample weights into the bounded phase
  set. The volume integrator can sample it without reading shader storage.
  The volume stack oracle checks
  phase count, parameters and weights against the captured reference.
* Test a new model in isolation and through both the shader and integrator
  entry points. Include mixed closures, zero capacity and transport in both
  directions. Check the shared path tracer before changing a numeric convention.

### Adding an OSL volume closure

Declare the name and argument count in [the tag table](../src/compiler/osl/closures.h).
The translator preserves OSL argument order. Supported inputs include
`absorption()`, `henyey_greenstein(g)`, `rayleigh()`, `draine(g, alpha)`,
`fournier_forand(backscatter, ior)`, `anisotropic_vdf(albedo, extinction, g)`
and `emission()`. The weight of `absorption()` gives the absorption coefficient.
The VDF multiplies extinction by albedo to obtain its scattering coefficient.
OSL expression weights, graph Mix factors and object density each apply once.
The compiler diagnoses unsupported volume closures such as `medium_vdf`.

Use the homogeneous sampler for proven constant scripts. A global read, linked
input or unrecognized operation keeps spatial tracking active. Cover both
strategies with `psycles.osl_graph` and `psycles.luisa_cycles_svm_osl_fallback`.
With Blender, OSL and the CPU backend enabled, `psycles.blender_osl_volume`
compiles a real script, exports its graph and compares linear render results
against native volume nodes and a clear scene.

## Blender export and import

Keep operations used by both in-memory sync and offline conversion under
[the extension's export package](../src/bridge/blender/addon/psycles/_export).
It owns object and hair extraction, node links, settings and build identity.
Importing a helper must work without registering Blender UI or loading the
renderer. Keep registration and engine lifetime in the extension. Only the
offline converter explicitly requests script compilation. Preserve bytecode
that is already present when synchronizing a running scene.

[SceneExport](../src/bridge/blender/addon/psycles/_export/scene.py)
assigns shader and object indices, primitive offsets and placements and
collects camera, lighting and world records. The caller supplies the stream
and chooses file or in-memory delivery. Both use the same little-endian
geometry writer for native `CURVES` and particle hair. Native hair carries
object-space control points and radii, per-strand material slots and a
separate transform for each placement. Share evaluated curve data only
when material bindings also match. Keep the emitter and particle hair
on their own object indices. [TriangleMesh](../src/bridge/blender/addon/psycles/_export/mesh.py)
reads triangle order, split normals, sharp faces, generated coordinates,
UVs and vertex colors while Blender owns the evaluated mesh. Inline
instances use v2 and binary instance records use v3. Both exporters write
the active UV and its named layer to one span. Rebase both references on
a cache hit. An absent UV is null in the bundle and empty in the mesh.
An authored all-zero map remains a real layer. Indexed meshes keep the
control cage UVs and generate the refined layer during evaluation. Device
upload supplies zero coordinates for meshes with no UVs and keeps the
availability bit clear.

The optional [Blender USD hook](../src/bridge/blender/addon/psycles/usd_curves.py)
uses the open stage and the Blender IDs provided by the importer. It fills
empty native curve slots only for unambiguous whole-object bindings. It
never opens a stage during rendering or resolves materials by display name.
The extension registers and removes the hook with the render engine.
[Import settings](../BUILD.md#importing-hair-from-usd) control which
materials are available to the hook.

Each evaluated graph owns its material requests. A node edit can change
the requested color layer while retaining the same Blender material
pointer. Reinspect that graph before selecting attributes. The separate
[mesh and compiled scene caches](../src/bridge/blender/addon/psycles/scene_cache.py)
can reuse work across syncs. Mesh cache hits must rebase all binary spans
to the current output stream. Exercise camera-only edits, vertex edits and
a repeated particle hair export after changing the shader input.

The [offline manifest](../tools/blender_scene_manifest.py) and the benchmark
exporter import these same helpers. Register new exporter dependencies in
[exporter_identity.py](../tools/exporter_identity.py). A benchmark cache key
covers the code it runs, including helpers in the packaged extension.

Build the native importer tests against `Psycles::bridge_blender_import`.
They exercise scene contracts and shader translation without a rendering
device. Use the Blender tests to feed real exported bundles into this
importer, then test a packaged extension against the native engine.

## Naming and ownership

* Use the shortest unambiguous name within a category. For example,
  `render/shaders/closures/microfacet_energy.cpp`, `render/sensors/camera.cpp` and
  `render/integrators/transport/nrc/kernels.h`. Retain algorithm and format names where
  they distinguish two implementations. Preserve third-party attribution.
* Public includes start with `psycles/` and follow the module map. Old
  forwarding headers and link aliases are retired with their callers. Each
  library exposes a single namespaced target. Link the engine and the selected
  adapters independently and rebuild downstream consumers.
* Keep CLI applications in `apps/`, platform integrations in `bridge/`,
  and external dependency configuration in `cmake/`. List source files
  explicitly in their owning targets. Register a new category in its build
  list, registry, boundary tests and a test exercising its actual entry point.

## Dependency and execution rules

1. Build scene and host compiler archives with Luisa disabled. No scene,
   compiler-host or portable rendering header may import a DCC or device API.
   The engine links without Blender and USD. Imports produce scene contracts.
   Plugin and C API targets consume the engine at the outer edge.
2. VM and direct translators consume the same shader table. OSL has its own
   binding and translation boundary. Both translators call shared shader
   implementations. Disabled features must generate no device operations.
3. World construction owns resource identity. Memory planning combines
   simultaneous allocations and phase-local peaks before allocating frames
   and caches. The scheduler owns queue capacity, tile origin, refill, retry,
   compaction and barriers. Estimators provide typed payloads and phase work.
4. Keep scalar megakernel and staged recording over shared traversal rules.
   Preserve RNG address and dimension, forward and reverse PDFs, spectral
   weights, clamps, visibility and volumes. Commit each sample once, after
   resolving any misses. Keep MLT bootstrap and acceptance, reservoir reuse,
   gradient reconstruction and NRC publication as global phases.
5. A cache query replaces a suffix at an eligible event. Apply prefix weight
   once, skip duplicate scattering and direct lighting, and continue at delta
   vertices. Keep inference-only validation separate from online training.
   The default path must allocate no NRC buffers.
6. Sensor and lens selection happens on the host. A projected sample carries
   ray, differentials and optional weight. Count blocked pupils as black.
   The [physical and wavefront models](../tools/optics/README.md) reuse the
   same aperture and wavelength draws and require lens-aware camera paths.

## Order and evidence

* Establish an accepted, pinned reference. Separate host archives and bridges,
  split lens and sensor code and migrate includes to their owning modules.
* Move and shorten files by owner with individual reviewable commits. Refresh
  generators and private includes in the same change. Check file sizes,
  generated headers, broken includes and direction of dependencies.
* Split build targets for VM, direct, OSL, shading, platform and render
  components. Check generated link commands and object membership in host,
  headless and full builds. Test the optional dependency configurations.
* Separate world state, film and session headers. Share typed traversal and
  memory accounting before replacing per-estimator dispatch. Keep previous
  entry points available for comparisons until the matching fixture passes.
* Exercise public C exports, the Blender bridge, host CLI tools, scalar
  fallback and serialized GPU tests. Compare same-pin Cycles, PBRT, Moana and
  ALab renders using identical settings. Record channel coverage, nonfinite
  values, outliers, signed error, sample audits, stage counts and cache state.
  Use paired seeds when the estimator changes. Report hardware or SDK gaps
  explicitly.

See [render ownership and validation](render-architecture.md) for the runner
inventory and migration evidence.
