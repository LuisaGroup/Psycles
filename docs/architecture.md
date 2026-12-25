# Psycles architecture

A client submits a host scene and a render request. A compiled scene owns the
device resources. A session renders absolute sample ranges into a film. The
following diagram shows data flow. CMake dependency direction is described
in [the module map](module-layout.md).

```text
apps / DCC / Python
        |
bridge adapters  -->  scene snapshot + deltas  -->  compiler
                              |                        |
                              v                        v
                        render/world  <---  shader programs and bindings
                              |
                     render/schedule  <-->  schedule/memory
                              |
                     render/integrators
                              |
                  integrators/transport
                   /          |          \
       sensors + lenses    shaders      lights
       spectra + samplers  surfaces     volumes
                              |
                       sensors/film  -->  IO or client output
```

## Host inputs and public APIs

The [scene contract](../include/psycles/scene/scene.h) uses stable IDs.
A `SceneSnapshot` describes a consistent input revision. Updates through
`SceneDelta` preserve object identity and let clients keep unchanged work.
The scene and host compiler have independent link tests with Luisa disabled.

Adapters under `bridge/` translate external formats and normalize input
spellings. Blender bundle import and normalized Cycles graph conversion
share `psycles::adapter::blender`. The normalized graph can be used without
the JSON reader. USD import is independent of the optional Hydra imaging
delegate. PBRT and Smaray loaders produce the same scene contract.

The [standalone C API](../include/psycles/bridge/capi/api.h) is version 1.
Its [Python binding](../src/bridge/capi/psycles_core.py) covers construction,
synchronous rendering and asynchronous viewport work. The separate
[Blender ABI](../include/psycles/bridge/blender/plugin/api.h) is version 3.
The extension lives beside that bridge under `src/bridge/blender/addon/psycles`.
Test both ABIs independently of the C++ namespace layout.

## Compilation and execution

`compiler/graph` normalizes and analyzes the host graph. `compiler/svm`
owns typed bytecode, stack allocation and surface, volume and displacement
entries. Preserve the bump prefix and fallthrough into the surface entry.
`compiler/translator.h` declares the shared translation interface. `compiler/direct` specializes
structured IR and `compiler/osl` binds and translates supported scripts.

Runtime interpretation lives in
[render/shaders/svm](../src/render/shaders/svm/interpreter.cpp).
Direct lowering and the VM share node operations under `render/shaders/nodes`.
Shader services resolve attributes, textures and transforms. Closure nodes
construct records. `surfaces` and `volumes` own physical evaluation, sampling
and PDFs. Shared transport applies those operations to path state.

[Engine](../include/psycles/render/schedule/renderer.h) takes a device and
[EngineConfig](../include/psycles/render/schedule/engine_config.h).
`compile_scene` prepares meshes, curves, materials, textures, lights,
displacement and acceleration structures in `render/world`. An optional
initial request informs memory planning. `create_session` binds the compiled
scene, render settings, selected host plugins and film resources. Capability
checks precede kernel recording. Virtual calls and plugin lookup happen on
the host. A disabled feature contributes no device dispatch.

## Scheduling and transport

The scheduler specializes the path recorder into a scalar megakernel or a
supported Coro execution mode. The shared bidirectional walks also have
explicit queued references. The scheduler controls dispatch, queue
compaction, sorting, frame capacity, internal tiles and residency replay.
A client window remains a crop in full-raster coordinates. Each sample keeps
its absolute random address across suspension, compaction and retry.

The estimator owns path contributions and phase boundaries. For example,
mutations wait for bootstrap, spatial reuse waits for its candidate set and
Poisson reconstruction waits for the complete gradient image. The optional
NRC pass predicts a suffix at an eligible path event. The final film resolve
applies the prefix weight once. The [transport guide](render-architecture.md)
lists execution modes, restrictions, tests and the standalone comparison.

### Storage accounting

Before allocating, query a plugin's `RenderMemoryProvider`. Before growing
an existing session, ask the live runner. The same typed list drives
`MeasureBuffers` and `ReserveBuffers`. Already resident bytes contribute to
`current`. A replacement contributes its entire new size to `additional`
while the old allocation remains live. The peak is their saturated sum.
`retained` describes the capacity after retirement. Shared Coro frames and
scheduler scratch have separate owners. See [residency](partition-residency.md)
for OOC and VT.

## Sensors, lenses and spectra

The sensor maps raster, filter, time and random dimensions into a camera
sample. A lens samples the aperture, projects the primary and differential
rays and supplies optical weights. Keep the same pupil point, path, time and
wavelength for neighboring rays. Preserve the forward and reverse PDF
conventions. Apply the optical weight once. The spectrum plugin owns
wavelength representation, hero collapse and film conversion.

| File pair under `render/spectra` | Responsibility |
| --- | --- |
| `value.h`, `value.cpp` | Register-backed values and wavelength packets |
| `sample.h`, `sample.cpp` | Wavelength sampling and spectral evaluation |
| `lut.h`, `lut.cpp` | Host and device lookup tables |
| `cache.h`, `cache.cpp` | Owned table reuse and uploads |
| `conversion.h`, `conversion.cpp` | Color conversion operations |

The film owns accumulation, pass routing, per-pixel counts and readback.
Optional storage uses the same immutable layout in the planner, allocator,
path kernels and resolve kernels. A one-pixel window still has a real pixel.
The output sink receives the requested passes in the requested window.

## Cache lifetime

| Owner | Reused work | Invalidation boundary |
| --- | --- | --- |
| Blender scene export | Material requests for pointiness and named curve colors | New graph evaluation, including shader edits that preserve the material pointer |
| Blender mesh cache | Extracted geometry across repeated syncs, including camera edits | Geometry changes, key changes, bounded eviction, frame or subframe changes, file switch or explicit clear |
| USD import | Workers share one file read per shader path and one parse per changed document or preset | Current load completes |
| `UsdSceneSession` | Immutable MDL and MaterialX documents from the last successful load | A new load compares bytes, reparses changed documents and drops unreferenced entries |
| Recording scope | Outlined DSL functions and keyed variants for one immutable policy | Recording exits, leaving compiled kernels with their callees |
| Engine | Compiled film accessors shared by its sessions | A new engine has its own device and layout |
| Compiled scene and render session | Device data, compatible kernels, estimator buffers and cache state | Relevant scene changes, specialization changes, capacity growth or owner destruction |
| Luisa and backend caches | Persistent compatible shader and pipeline artifacts | Backend cache keys and configured cache policy |

Rendering more samples does not re-import USD materials. Reopening the same
asset in the same USD session reads the referenced files to detect edits even
when their sizes and timestamps are unchanged. Inspect `UsdLoadStats` for
file reads, parses and reuse. Separate these counters from shader JIT and
texture or geometry page traffic when measuring a warm render.
