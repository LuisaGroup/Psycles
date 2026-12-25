# Native PBRT-v4 input

`Psycles::bridge_pbrt` reads a PBRT source file and its dependencies into a shared `SceneDatabase`. A separate inspection executable uses the same loader as the full path tracer. Loading does not run PBRT, invoke another DCC, export a scene or rewrite source assets.

## Build

Use the same generator, dependency prefix, C++20 toolchain and LuisaCompute checkout as the rest of Psycles. A minimal invocation for an installation with those dependencies on the search path is

```sh
cmake -S . -B build-pbrt -G Ninja -DCMAKE_BUILD_TYPE=Release -DPSYCLES_BUILD_TESTS=ON -DPSYCLES_BUILD_APPS=ON -DPSYCLES_ENABLE_OPENIMAGEIO=ON -DPSYCLES_ENABLE_OCIO=ON -DPSYCLES_ENABLE_LUISA=ON -DPSYCLES_ENABLE_LUISA_FALLBACK=ON -DPSYCLES_ENABLE_LUISA_VULKAN=ON -DPSYCLES_ENABLE_USD=OFF -DPSYCLES_BUILD_BLENDER_PLUGIN=OFF
cmake --build build-pbrt --target psycles_pbrt_inspect psycles_bridge_pbrt_tests psycles_render_pbrt_scene
ctest --test-dir build-pbrt -R '^psycles.bridge_pbrt$' --output-on-failure
```

OpenImageIO supplies texture and EXR support. Compressed sources need zlib. NanoVDB inputs need zlib and headers providing `nanovdb/util/IO.h`. If necessary pass `-DPSYCLES_PBRT_NANOVDB_INCLUDE_DIR=/path/to/include`. The upstream PBRT source tree is only used for reference tools and comparisons. No PBRT libraries are linked into the product.

## Run

The examples assume a single-config build and an output directory outside the source package. On Windows append `.exe` as appropriate. The authored film filename is metadata. Only explicit command-line output paths are written.

```sh
build-pbrt/bin/psycles_pbrt_inspect "$SCENES/watercolor/camera-1.pbrt" --parse-only --report parse.json
build-pbrt/bin/psycles_pbrt_inspect "$SCENES/watercolor/camera-1.pbrt" --inspect --report scene.json
build-pbrt/bin/psycles_render_pbrt_scene tests/fixtures/pbrt/gbuffer.pbrt --backend fallback --spectrum xyz3 --gbuffer --spp 64 --seed 17 --report report.json --exr linear.exr --png preview.png
```

`--parse-only` validates syntax, references and dependency paths. `--inspect` constructs and checks shared scene objects. `--strict` rejects recorded approximations at construction. Unsupported parameters produce diagnostics. Neither a successful parse nor an imported scene guarantees that material semantics match another renderer.

For a full-frame render after a device, host and disk capacity check, an example using Vulkan is

```sh
build-pbrt/bin/psycles_render_pbrt_scene "$SCENES/killeroos/killeroo-simple.pbrt" --backend vk --device-index 0 --scheduler wavefront-staged --spectrum xyz3 --multi-ggx --width 2048 --height 2048 --pixelbounds 0,2048,0,2048 --spp 64 --seed 17 --vt-mib auto --ooc-mib 4096 --frame-capacity 262144 --adaptive-capacity --report result.json --png preview.png --exr linear.exr
```

The raster dimensions, pixel window and sample count are explicit here. Film dimensions default to the source when unspecified. Supplying only width or height retains the original aspect ratio within rounding. Bounds are `x0,x1,y0,y1`, with exclusive upper endpoints. The image report includes actual sample bounds, timings, emitted warnings and measured resource statistics. Texture and BLAS cache budgets cannot constrain instance tables, acceleration scratch, the driver or frame buffers. Check their counters in the render log.

## Experimental environment caustics

The PBRT frontend can opt into Psycles' stochastic progressive photon mapping
with a single static image-based infinite light. The example uses scene-space
radii and emits a separate batch for each enabled estimator on every iteration.

```sh
build-pbrt/bin/psycles_render_pbrt_scene "$SCENES/dambreak/dambreak0.pbrt" \
    --backend vk --scheduler wavefront-staged --spectrum xyz3 --multi-ggx \
    --width 2048 --spp 64 --seed 17 --no-sample-limit \
    --sppm-world --sppm-radius 1.2 --sppm-photons 1048576 \
    --sppm-volume --sppm-volume-radius 2 --sppm-stats \
    --exr caustics.exr --report caustics.json
```

For an unclamped PT comparison omit all `--sppm-*` arguments and keep
`--no-sample-limit`. A progressive estimate cannot obey a per-camera-sample
Film `maxcomponentvalue` bound. The CLI requires explicit permission to
disable that bound. The default PT path still honors the film setting.

* Combined includes the caustics estimates. Inspect the linear SPPM and
  SPPMVolume passes separately. Do not add them to Combined again.
* The surface radius is required. The volume radius defaults to the surface
  radius. The default photon count is the number of pixels in the render window.
  Like other density estimates these passes have finite-radius bias.
* The light proposal uses the equal-area image distribution with a uniform
  component. It requires NEE. Constant, portal-restricted and multi-environment
  worlds are unsupported. Analytic lamps remain in ordinary path tracing.
  Analytic photon guiding and photon RIS are disabled in this mode.
* The importer marks single-material triangle placements using dielectric,
  thin dielectric or conductor as interfaces. Diffuse, diffuse transmission,
  coated diffuse and coated conductor placements support reflection gathering.
  Other shapes and shaders continue to use normal path tracing. They are not
  approximated by a substitute photon shader.
* Volume gathering requires a participating medium. Infinite-light photons
  begin in vacuum and carry the medium selected by each crossed interface.
  Only a specular chain ending at a gathered scattering event contributes to
  this estimate. Other paths, including subsequent scattering, use PT.
* Run `python tests/test_pbrt_sppm.py build-pbrt/bin/psycles_render_pbrt_scene`
  to test a glass slab, an oriented medium, an opaque blocker and matched PT.
  The test requires NumPy and the Python bindings for OpenImageIO.

## Supported paths and limits

- `Include` and `Import` resolve filenames relative to the initial scene directory. Scopes, named definitions, object instances, coordinate systems, face winding and material/medium bindings survive construction. The foreign-directory test follows a nested Include, Import, Include and PLY chain. No visibility culling or population cap is applied.
- Perspective and orthographic cameras use the shared projection. A realistic camera uses a compound-lens model with curved interfaces, refraction, a circular stop and blocked-ray rejection. Lens radii, aperture diameters, spacing and film diagonal are specified in millimetres. Focus distance is in metres. A textured aperture and motion other than the supported interpolation are reported as unsupported.
- A physical pupil sample is reused for neighboring film positions at one-pixel spacing. Its area density includes both the radial box and a full-support proposal. The sensor factor is `cos(theta)^4 / (p_area * z_rear^2)`. Blocked samples count as zero without a retry. Focus uses paraxial cardinal points. The proposal is independent from PBRT's empirical exit-pupil table. The model does not simulate film stock response or wavelength-dependent lens elements.
- Triangle meshes, PLY, transformed instances and cubic curves retain authored placements. Independent curve spans use the shared strand implementation. Bilinear patches are split into triangles. Sphere, cylinder and disk use a finite tessellation controlled by `--radial-segments`. Lens and geometry tests distinguish these approximations from unsupported input. Loop subdivision, displacement and disconnected fans have dedicated tests.
- Environment EXRs use the PBRT equal-area octahedral map. Portal restrictions are evaluated against the current ray origin. Direct lookup of the original map differs from PBRT's rectification filter. The diagnostic uses two disjoint colored windows, a gap and a receiver.
- For a constant infinite light restricted by a portal, PBRT converts the source spectrum to a single image texel. Blackbodies retain their peak-normalized power and sampled spectra retain their magnitude. The optional illuminance scale uses the one-texel hemisphere quadrature. A uniform light without a portal keeps its photometric normalization. The portal conversion integrates at 1 nm using the CIE observer data from the [pinned PBRT source](https://github.com/mmp/pbrt-v4/blob/b606ad9939ba076952c99e3a1a3e0a5d10f37fd9/src/pbrt/util/spectrum.cpp) under [Apache 2.0](licenses/pbrt-v4.txt). The resulting texel uses linear sRGB. Named optical spectra, RGB round trips and the treatment of colors outside the working gamut remain approximations.
- The importer supplies volumetric coefficients and density fields. Uniform grids and NanoVDB use shared volume data. The procedural cloud evaluates warped gradient noise continuously at the medium point and bounds its density over [0,1]. Host density agreement does not demonstrate matching path transport.
- Gaussian reconstruction uses a midpoint histogram at 32 bins per pixel of support radius. It subtracts the edge density and picks the exact interval in a separable CDF. The shared 1024-float camera table holds the probability knots and a 256-entry starting index. It supports up to 765 intervals per axis. Floating point accumulation can differ from the upstream 2D conditional distribution. Box filters retain the shared Cycles convention. Unequal horizontal and vertical radii are rejected. Reports identify the effective Psycles sampler separately from the PBRT sampler. Halton, Sobol and ZSobol requests use Psycles tabulated Sobol.
- `--spectrum xyz3` selects three spectral samples. The stock PBRT renderer uses a different wavelength estimator. Texture emitters preserve native color initially and use the registered illuminant tables where supported. Raw color parameters, procedural textures and non-emission colors can still use different reconstruction or filtering than PBRT. The report lists approximations for the active scene.
- The film detector supports CIE and tabulated camera sensitivities with the authored white balance and ISO. A finite film `maxcomponentvalue` enables sample limiting.
- `--multi-ggx` selects the optional rough dielectric and conductor energy compensation in [PBRT material controls](pbrt-materials.md). Leave it off for direct comparison with PBRT's single-scattering microfacet model. The option leaves delta events, thin sheets and explicit layered walks alone. The compensated case is a camera-path comparison and has known importance-mode energy limitations.
- The authored `maxdepth` or a CLI `--max-depth` counts scattering events starting with direct illumination. Transparent boundary crossings have their own limit. The JSON report records `depth_includes_direct` so older results can be distinguished.
- The rendering CLI uses Psycles path transport. PBRT integrator names, depths and sampler requests are preserved for the audit. BDPT, SPPM and other independent PBRT transport estimators are not reproduced by this frontend.
- `--gbuffer` emits world-space `ViewLayer.P.X/Y/Z` accumulated over camera samples and `ViewLayer.P.A` for accepted surface coverage, geometric `N`, shading `Ns`, and albedo. Divide the position by coverage on visible pixels. The comparison tool uses the recorded camera transform to enter the reference coordinate system. Opaque first hits are the primary control. Mixed surfaces and transparency may have different visibility semantics. UV, depth gradients and variance are not provided by this mode.

### Film sample response

The PBRT entry point defaults to `sensor`. Use `--no-sample-limit` to disable the response. `--max-component-value T` supplies a positive sensor threshold for a controlled test, including when the source does not set one. Without a finite threshold all modes are inactive. The report records the effective mode, threshold and override flag.

| `--sample-limit-mode` | Effect |
| --- | --- |
| `sensor` | Scale each complete camera sample uniformly when its largest exposed sensor channel exceeds T. This matches the PBRT film policy. |
| `hue` | Scale the signed sum of unbounded colors to the accumulated limited luminance, respecting the sensor ceiling. This keeps the pixel's sampled chromaticity. A single outlier can dominate the hue. |
| `consistent` | Recover a fraction of the clipped energy based on agreement among samples. The result may exceed T. No final rescaling or clipping is applied. Requires T greater than zero. |

For consistent mode, let X be a nonnegative, exposed sensor sample. Split it into a bounded part b with the usual sensor scale and a residual r = X − b. Accumulate B = Σb, R = Σr, Q = Σ dot(r,r) across the N completed camera samples, including zeros. Define S = dot(R,R), U = dot(B,B), V = max(0,(N Q − S)/(N − 1)). Recover weight w = clamp(1 − V/S, 0, 1) × U/(U + V). For N ≤ 1, zero residual energy or a zero denominator, use w = 0. The estimate is (B + w R)/N. The vector sums can be accumulated in the signed output basis because both scale factors are scalar. All squared lengths are measured in sensor space. We store R/N and the scaled, centered moment Q − S/N using Welford’s recurrence to avoid overflow and cancellation.

This is a biased finite-sample estimator. Under independent sampling with finite variance its weight tends to one for nonzero residual mean. Under low-discrepancy sampling the variance estimate is heuristic. An isolated residual contributes no extra energy. Repeated similar outliers can still reinforce one another. Both extended modes need 16 additional bytes per active film pixel. Translation motion accumulates the same statistics across shutter strata on the host.

These modes apply to equal-weight camera samples with the PBRT frontend's nonnegative box and sampled Gaussian filters. They do not change Cycles direct or indirect light clamps. Progressive photon estimates require `--no-sample-limit` and a separate estimator. Alpha, sample counts and auxiliary passes bypass this response.

## Check surface and volume depth

For a matched CPU check, point `PBRT` at an installed pbrt-v4 executable.
These tests read scene-linear EXRs using NumPy and OpenImageIO. They use
the fallback device unless a different backend is specified.

```sh
APP=build-pbrt/bin/psycles_render_pbrt_scene
python tests/test_pbrt_path_depth.py "$APP" --reference "$PBRT" --spp 256
python tests/test_pbrt_shadow_paging.py "$APP"
```

The first test counts scattering events using a diffuse enclosure and a
scattering sphere with a null boundary. At zero depth the camera can
still see emitters and attenuated background light. The second test
checks a ray passing through a gap in a cold mesh, including when only
one path is traced for inspection.

## Geometry and queue admission

Ordinary imports leave mesh partitioning off. `--mesh-block-triangles N` splits finalized triangle meshes into contiguous ranges of at most N triangles. Adding `--spatial-mesh-blocks` lets the importer group nearby triangles in object space after displacement and normal generation. Both modes keep all triangles, corner data, isolated points and material bindings. Shared vertices may appear in multiple blocks. The importer keeps area emitters, medium boundaries, mixed materials, subsurface materials and unresolved material declarations in contiguous order.

The optional planner bins triangle centroids on a grid with at most 64 cells per axis. It recursively divides occupied cells by bounding box surface area times triangle count. It keeps the original ranges if the estimate fails to improve or if more than `max(65536, triangle_count / 8)` source runs would be needed. This estimate only addresses overlap. Actual GPU residency also depends on active rays, shadow paths and queue size.

To match source triangles, use `PbrtMeshBlock::source_triangle(local)` with the block's source shape. In a JSON report, each entry of `mesh_blocks` with an empty or absent `source_runs` array maps local index i to `first_triangle + i`. Otherwise select the last pair `[local, source]` where `local <= i` and return `source + i - local`. This indexes the finalized mesh before partitioning. The accelerator's geometry and primitive IDs can change. A ray hitting a shared edge at an equal floating-point distance can select either adjacent triangle when the build order changes.

For a Windows validation run, first produce a CPU `--inspect --report` with the chosen partition options. Pass the same options, that report as `--partition-report` and matching `--planning-evidence` to `tools/pbrt/pbrt_visual.py`. The queue checks coverage, world identity and the primitive map fingerprint. To cap persistent mesh data, specify both `--persistent-mesh-mib` and `--local-geometry-mib`. Insufficient resident capacity fails the run. Frame state, acceleration structures, textures, transient buffers and host allocations need separate headroom.

The Windows queue uses `Local\Psycles.SerialGpuQueue` for the complete selected batch, including its device and startup checks. By default a live renderer blocks admission. The optional `--cpu-reference PATH` only recognizes the pinned PBRT CPU executable at the specified path under its restricted small-window argument contract. It does not override memory limits or allow other rendering processes. Set `--curve-span-limit` only after checking curve memory against the device. `--binding-audit` records the runtime material bindings for `tools/pbrt/pbrt_material_audit.py`. Diagnostic windows and depth overrides belong in distinct output roots.

## Reproduce the corpus gates

The audit pins [mmp/pbrt-v4-scenes](https://github.com/mmp/pbrt-v4-scenes/tree/30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572) and the [official PBRT-v4 implementation](https://github.com/mmp/pbrt-v4/tree/b606ad9939ba076952c99e3a1a3e0a5d10f37fd9). The directory resolution rule and source semantics follow the [v4 file format](https://pbrt.org/fileformat-v4). A clean Git tree supplies every `.pbrt` and `.pbrt.gz` file. The pinned manifest contains 98 entries with a WorldBegin and 72 excluded fragments, including five unreferenced files. The procedural `clouds/clouds.pbrt` and the two named NanoVDB cloud scenes are separate entries.

Use Python 3.10 or newer, NumPy and OpenImageIO Python bindings. Choose fresh output directories. Each gate is separate so a memory limit or an untested scene cannot masquerade as a pass.

```sh
python tools/pbrt/pbrt_corpus.py "$SCENES" evidence --gate inventory
python tools/pbrt/pbrt_corpus.py "$SCENES" evidence --gate parse --exe build-pbrt/bin/psycles_pbrt_inspect --threads 1
python tools/pbrt/pbrt_corpus.py "$SCENES" evidence --gate build --exe build-pbrt/bin/psycles_pbrt_inspect --threads 1
python tools/pbrt/pbrt_corpus.py "$SCENES" evidence --gate smoke --exe build-pbrt/bin/psycles_render_pbrt_scene --threads 1 --full-frame-from evidence --width 48 --spp 1 --spectrum xyz3 --entry '^killeroos/'
python tools/pbrt/pbrt_report.py audit evidence
```

The smoke example intentionally selects one group. Omit `--entry` to request every entry. Use `--launch-mib`, `--reserve-mib` and `--timeout` to bound large scenes on Windows. `--resume` skips recorded attempts. Use another output root for retries and pass all roots to the report from oldest to newest. A 48-pixel smoke only checks loading, sample completion and image finiteness. A separate Windows queue, `tools/pbrt/pbrt_visual.py`, verifies a frozen runtime and runs full images under a serial GPU mutex. It records settings, sample audits, timings and memory telemetry. `tools/pbrt/pbrt_visual_report.py` cross-checks finished EXRs against independently generated upstream windows and retains each attempt.

The visual queue now passes `--vt-mib auto` to the renderer by default.
Use a numeric `--vt-mib` for reproducible fixed-budget runs. See
[global VT admission](partition-residency.md#global-vt-admission).
Measured preflight retains its 1 GiB startup allowance when actual page
demand is unknown. The renderer makes the final decision on the live heap.

For the separate host-directed policy in measured mode
(`--planning-evidence` with `--startup`), set an optional `--vt-max-mib`
to let each frame use idle memory for textures. For example,
`--vt-mib 1024 --vt-max-mib 6144` starts from a 1 GiB budget and allows
growth to at most 6 GiB. The startup probe always uses the base budget.
The estimate reserves geometry, queue, film and possible BLAS cache
expansion before offering up to three quarters of the remaining headroom
to VT. The renderer allocates atlas space only for the requested pages.
The accepted plan in `events.jsonl` records the allowance and the actual
command in `settings.json` records the chosen budget. Existing memory
guards still apply. Estimates cannot guarantee peak residency.

A CPU-only reference command for the center of Watercolor is

```sh
python tools/pbrt/pbrt_reference.py "$SCENES" watercolor/camera-1.pbrt reference/watercolor --source-repo "$PBRT_SOURCE" --pbrt "$PBRT_EXE" --bounds 960,1088,720,816 --size 2048 1536 --spp 64 --threads 1 --run
```

Only the Film resolution literals are changed in the in-memory stdin stream, whose exact bytes are saved. The official renderer runs from the original entry directory with explicit `--spp` and `--pixelbounds`. No quick mode or fitted exposure is used. Paired numbers are linear EXR measurements over the named window. Independent sampling patterns, spectral response, visibility definitions, material approximations and finite sample noise can all affect them.
