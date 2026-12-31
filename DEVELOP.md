# Developing Psycles

Psycles translates host scene descriptions into specialized LuisaCompute
programs. Keep the host scene and compiler usable on their own. See
[BUILD.md](BUILD.md) for dependencies and [AGENTS.md](AGENTS.md) for
instructions specific to coding agents.

## Find the owner

Public interfaces live in `include/psycles/`. Implementations and private
headers live in `src/` under the same module path. For example, the public
spectrum sample interface is [sample.h](include/psycles/render/spectra/sample.h)
and its implementation is [sample.cpp](src/render/spectra/sample.cpp).
A private integrator needs no installed headers.

| Change | Owner |
| --- | --- |
| IDs, arithmetic, transforms, memory accounting | `core` |
| Host data, snapshots, deltas and validation | `scene` |
| Image and lens files, color management | `io` |
| Shader graphs, bytecode, direct lowering, OSL translation | `compiler` |
| Device expressions, recording, bindings, transforms, vector and sampling math | `core/device` |
| Capability probing, native intrinsics, storage and OS support | `platform` |
| Geometry, bindings, acceleration and device scene updates | `render/world` |
| Kernel execution, Coro, queues, tiling, OOC and VT budgets | `render/schedule` |
| Estimator math and global algorithm phases | `render/integrators/<name>` |
| Shared transport, caustics, SPPM and neural cache hooks | `render/integrators/transport` |
| Shader execution, node evaluation and closure construction | `render/shaders` |
| Local BSDF response, phase functions, mixtures and matching PDFs | `render/shaders/lobes`, `render/shaders/phases` |
| Hit handling, medium traversal and light sampling | `render/integrators/transport/surface`, `render/integrators/transport/volume`, `render/integrators/transport/lighting` |
| Raster sampling, detector response, AOVs and film | `render/sensors` |
| Apertures, optical projection, transmission and differentials | `render/lenses` |
| Random sequences, wavelengths, conversion and spectral LUTs | `render/samplers`, `render/spectra` |
| Blender and Cycles, PBRT, Smaray, USD and Hydra, C and Python APIs | `bridge` |
| Shipped programs, development utilities, regression fixtures | `apps`, `tools`, `tests` respectively |

The [module map](docs/module-layout.md) gives the detailed boundaries.
Read the [transport guide](docs/render-architecture.md) for registration,
memory planning and execution examples.

## Code style

- Use C++20. Match the surrounding file's indentation, braces and line
  endings. Use descriptive `snake_case` for files and functions, and
  `PascalCase` for types. Give units to quantities such as `wavelength_nm`,
  `focal_length_mm` and `capacity_bytes`. Avoid abbreviations with multiple
  meanings. Keep established rendering terminology such as BSDF, MIS and PDF.
- Prefer a short name that is unambiguous inside its module. Use
  `render::Engine`, `render::PathScheduler` and `render::detail::SceneData`. Do not
  repeat a backend or renderer name on every file or type. Retain precise compatibility terms
  for Cycles ABI fields, imported metadata, reference fixtures and licenses.
- Use `psycles::<module>` for owned APIs. All format adapters use
  `psycles::adapter::<format>`. Blender import, its native plugin and the
  normalized Cycles graph share `psycles::adapter::blender`. Use
  `psycles::compiler::svm` for bytecode and `psycles::render::shaders`
  for execution. Keep TU-local helpers in an anonymous namespace and shared
  implementation details in the owner's private headers.
- Include the declaring header directly. Use `<psycles/...>` for installed
  headers and quoted relative includes for private ones. Keep headers
  independently compilable and acyclic. Move users with an interface change.
  Remove obsolete forwarding headers, unused factories and duplicate helpers.
  Expose one canonical namespaced CMake target per library. Link the engine and
  each adapter directly. Move build and package consumers with a target rename.
- Prefer named values, constrained templates and typed payloads. Keep resource
  ownership explicit. Use RAII for handles and temporary state. A non-owning
  view needs a lifetime that covers its last asynchronous consumer.
- Write comments that explain contracts, units, numerical constraints and
  synchronization. Preserve upstream attribution. Keep every first-party
  source and header within 2,000 lines. Split by responsibility before the
  limit is reached.
- List every source in its owning CMake target and every public header in
  [PsyclesHeaders.cmake](cmake/PsyclesHeaders.cmake). Avoid source globs,
  global include directories and transitive access to optional SDKs.

## Extend the renderer

1. Define the smallest useful host contract and choose its category. Implement
   the factory and instance in that category. Register the factory explicitly
   under a stable key. Check unsupported combinations before planning.
2. Add the implementation to its category target. For a new integrator,
   start with [the registry](src/render/integrators/registry/registry.cpp).
   Put the plugin in its own directory. Keep estimator-specific barriers
   there and put reusable ray walks in transport.
3. Give the scheduler one typed description of storage requirements for a
   cold start and for an existing session. Include transient queues,
   retained capacity, replacements and growth. Reserve against that same
   description. Cover zero work, limits, resizing and allocation failure.
4. Test construction through the registry and an actual adapter or application.
   Verify both enabled and disabled behavior. Preserve public C symbols,
   C structs and external scene semantics across internal moves. For an
   intentional rename, migrate the in-tree callers, examples and tests,
   document the new spelling and remove the old entry point. Rebuild
   consumers after moving installed headers.

## Engineering invariants

### Host and device

Select plugins and specialize the DSL on the host. Avoid device virtual
calls, name switches and branches for disabled features. Use capabilities
for execution decisions. Guard warp operations with actual device support
and keep scalar fallback usable. Use native fast math, hardware texture
filtering and the vector math normalization helpers. Keep spectra in
register-backed representations.

Keep per-engine options in `EngineConfig`. Read environment overrides at
the application boundary via `apply_psycles_env_overrides`. Never capture the
first device, scene or environment in a function-local static. Use
`core::device::record_once` for a stateless recording and
`core::device::record_variant` for an explicit structural key. Keep immutable
LUTs and compiled resources at the narrowest owner that supports reuse.
Cache data by all inputs that can change its meaning. Include content edits
and removal in reload tests. Invalidate a compiled program only when its
structure changes.

Do not put scene, driver or renderer workarounds into LuisaCompute.
Publish a tested upstream change before advancing the gitlink. Record both
SHAs when comparing results.

### Coroutine tasks

Use a single host-recorded path for serial and staged execution. Publish the
inputs before the group. Each sibling owns its output and its random stream.
Use an ordinary `Callable` for shared work, including work that suspends.

```cpp
$await {
  $async("material_sample") { scatter = sample_material(surface); };
  $async("nee") { accumulate_direct(surface); };
};
continue_path(scatter);
```

The end of `$await` joins every task started by this parent lane. This includes
nested tasks, replay, pending writebacks and work that only updates a buffer.
Other lanes remain independent. Keep phase barriers such as reservoir reuse
or Poisson reconstruction outside the per-path group. Use `dsl::await_()`
with chained `.async(name, body)` calls, or `dsl::async_(name, body)` inside
the group body, when macros are disabled. The group is anonymous. Every
task has a nonempty recording-time name.

### Rendering semantics

- Use the native Cycles source and linear passes for Cycles compatibility.
  Preserve SVM words and stack addressing, shader jump entry points, bump
  fallthrough, attribute residency, closure budgets, feature masks and RNG
  dimensions. Report reachable unsupported features with a compiler diagnostic.
  Avoid a second host renderer for testing.
- Preserve absolute sample indices, full-raster pixel identity, shutter,
  pupil and wavelength dimensions. Use identical transport, BSDF, volume,
  MIS, PDF, clamp and film rules across execution modes. Keep throughput
  and lens transmission accounting explicit and apply each weight once.
- Keep scheduling independent of the estimator. The scheduler owns frame
  limits, queues, compaction, sorting, internal tiles, residency and replay.
  A render window is a user crop. Complete any required residency retry
  before committing output. Drain visibility work before reductions,
  mutation acceptance, reservoir reuse, reconstruction or model publication.
- Treat a conditional cache query as a transport decision. Resolve each
  delayed sample exactly once. Keep a comparison path and check analytical
  and fixed-weight fixtures before measuring a trained model.

## Tools and references

Keep the offline exporter and its identity inputs, packaging, benchmarks
and repository checks in `tools/`. They support the documented entry
points and share a content-based scene cache. Put reusable utilities under
the narrowest relevant directory.

| Directory | Responsibility |
| --- | --- |
| `tools/pbrt/` | Corpus runs, preflight, CPU references and image reports |
| `tools/probes/` | Blender shader input generation, binding audits and coverage gates |
| `tools/cycles_path_trace/` | External observer patch, schema, decoding and event comparisons |
| `tools/diagnostics/` | Profiling, memory reports, pixel inspection and image previews |
| [tests/reference/cycles](tests/reference/cycles/README.md) | Reproduce original input scenes, native observations and fixture extraction |

Use exact CMake targets or executable paths with
`tools/diagnostics/profile_psycles_kernels.py bench --tests`. Build the producer
and collect fresh reports together. Benchmark schema 2 uses a single `kernels`
list for Luisa and Psycles. Compare equal test binaries, kernel names and shapes.
A missing, failed or incomplete measurement cannot establish a speedup.

Keep local experiments and job launchers outside the repository. A new
tool needs a maintained use case, a documented invocation and a check
using the real entry point. Take input and output paths from the caller.
Keep captured artifacts and reference data separate from scripts.

### Profile a render

Configure a separate build with `-DLUISA_COMPUTE_ENABLE_TRACY=ON` and the
device options from [BUILD.md](BUILD.md). The platform target builds the
matching Luisa Tracy client. For CUDA, exercise the path benchmark and the
full film workflow with the following commands.

```sh
cmake --build build-tracy --config Release --target psycles_luisa_sample_dispatch_film_tests
ctest --test-dir build-tracy -C Release -R 'psycles\.(host_profile|luisa_sample_dispatch_film)_cuda$' --output-on-failure -j 1
```

Start the capture utility from the pinned Tracy revision before running a
render to save a live timeline. Set `PSYCLES_HOST_PROFILE_JSON` to a unique
writable file per process for a Chrome trace and zone summary at normal exit.
Check `tracy_available`, `dropped_events` and the completed zone counts.
The same benchmark test in a Tracy-off build checks that no file is written.
On Windows, if Tracy reports a DbgHelp `SymInitialize` failure, set
`TRACY_SYMBOL_OFFLINE_RESOLVE=1` for the profiled process to defer call stack
symbol resolution. Named zones and frame marks remain available.

A persistent path request on CUDA uses the same stage coroutine with the
per-thread state machine. OptiX ray programs cannot use the block barriers
required by persistent workers. The trace reports `psycles.schedule.state_machine`
and the renderer warns that worker and fetch limits do not apply.

Use a separate build with Tracy and the cost model off for timings. The
profiler reads `PSYCLES_LUISA_DIR` from the environment or the build cache.

```sh
python -B tools/diagnostics/profile_psycles_kernels.py bench --build-dir build-gpu --run-dir profiling_runs/bench --backends cuda --tests psycles_luisa_sample_dispatch_film_tests
python -B tools/diagnostics/profile_psycles_kernels.py capture --build-dir build-gpu --run-dir profiling_runs/film --backend cuda --test psycles_luisa_sample_dispatch_film_tests --kernel film_clear --tool all
```

Use an exact benchmark name. Nsight Systems records all launches in the
marked range. Nsight Compute collects counters for the first launch only.
For a multi-launch render such as `path_wavefront_staged`, inspect the
`--tool nsys` timeline before attributing counters to a particular shader.

## Verification

Run the checks from the repository root.

```sh
python -B tools/lint.py
git diff --check
```

The lint command checks module ownership, public headers, source size,
recording lifetimes, shader policy, path schema and the binding oracle.
Use `--source-only src/render` to narrow the local C++ checks while editing.
Use `--format json` for machine-readable diagnostics. Adapter names are
allowed at the external boundary. Legacy namespaces, forwarding headers,
device includes in portable core and captured device state in static
storage are errors. These lexical checks complement compilation and tests.

For a configured test build, run `cmake --build <build> --target psycles_lint`
or `python -B tools/lint.py --build <build> --config Release`. This also
checks the actual CMake link graph for this checkout. Add positive and
negative examples to `tests/test_lint.py` when extending a rule.

Use [the build configurations](BUILD.md#common-configure-presets) and run
the affected tests with `ctest --test-dir <build> --output-on-failure`.
On shared hosts honor the resource queue. Serialize device tests on each GPU.

| Scope | Required evidence |
| --- | --- |
| Layout or build | Clean host-only and headless builds, standalone headers, source ownership, CMake File API graph and actual consumer links |
| Interfaces or packaging | C exports and Python smoke tests, installed CLI, isolated runtime package and Blender extension with a clean dependency search path |
| Kernel or scheduling | Scalar and supported GPU tests, fixed seeds, nonzero-origin crops, awkward capacities, exact sample counts, stage and memory telemetry |
| Estimator or Luisa pin | Controlled reference and candidate runs, multiple paired seeds, native oracle and representative PBRT, Cycles, ALab and Moana scenes |

Match the scene revision, backend, compiler settings, pin, integrator, seed,
resolution, sample count, memory limits and cache state. Separate scene load,
shader compilation, first complete sample, rendering and output. Report
cold and repeated warm measurements, per-stage timing, peak VRAM, misses
and cache reloads. Leave `LUISA_CORO_WAVEFRONT_STATS` unset for timing.
Run a separate pass with `LUISA_CORO_WAVEFRONT_STATS=1` to collect stage
counts. Setting the variable to zero still enables collection. Confirm
that the instrumented run produces the same sample counts and image.
Compare all linear EXR channels, data windows, finite
values, counts, energy, error percentiles and worst pixels. Use the
[first divergent event](docs/cycles-path-trace.md) to diagnose mismatches.
Keep existing thresholds and report unavailable backends explicitly. See
[the scene benchmark](docs/scene-benchmark.md) for pinned comparisons.
