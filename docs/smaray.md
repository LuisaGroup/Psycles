# Rendering a Smaray scene (.sms v3)

`psycles_render_sms_scene` opens the original archive through
`Psycles::bridge_smaray` and builds a shared Psycles scene. The renderer
uses the archive's camera paths, placements, per-face materials, UVs, and
embedded images. An optional texture root resolves missing archive keys,
including external environment maps. Valid embedded images take precedence.

C++ callers include `<psycles/bridge/smaray/scene_loader.h>` and use
`psycles::adapter::smaray::SmaraySceneSession::load_sms_file`. The adapter
owns file decoding and scene conversion. The `--sms` input option selects
the archive. The `sms` caustics algorithm belongs to manifold transport.

Build with OpenImageIO for image output. Uniform refinement also requires the
OpenSubdiv CPU library. CMake looks for its config package when
`PSYCLES_SMS_OPENSUBDIV` is on. Set `OpenSubdiv_DIR` when the package lives
outside the normal search path. The `psycles.bridge_smaray` test covers the binary
reader, topology, material wiring, and recovery from invalid input.

## Inspect and render

```sh
psycles_render_sms_scene --sms scene.sms --texture-root assets --subdivision indexed --inspect-only
psycles_render_sms_scene --sms scene.sms --texture-root assets --camera /camera \
    --backend vk --scheduler wavefront-staged --width 2048 --height 1080 \
    --subdivision indexed --queue-size 65536 --vt-mib 576 --vt-source-blocks auto \
    --ooc-mib 1536 --ooc-disk-dir cache --seed 0 --spp 256 \
    --progress-spp 8 --checkpoint --depth-pass --out-exr beauty.exr --out-png beauty.png
```

Choose a camera path reported by the reader. The example queue and cache sizes
are independent controls. Allow additional space for the top-level acceleration
structure, procedural primitives, shader data, scratch, and film. Monitor
system memory as well as device memory. The out-of-core mode can use mapped
host allocations for refined data.

* `--subdivision authored` is the default. It expands the specified levels
  into ordinary triangles. This can exhaust memory on large assets.
* `--subdivision indexed` evaluates the same finite levels one prototype at
  a time. Eligible smooth, single-material meshes retain indexed quads with
  two exact triangles per face. The renderer groups faces in object space
  when this reduces the bounds at both levels. A permutation maps candidates
  back to the original primitive indices for shading and self-exclusion.
  The remaining supported meshes use ordinary triangles. Indexed mesh
  emitters, moving instances, volume boundaries, partition templates, and
  local AO on indexed objects currently produce a diagnostic.
* `--subdivision adaptive --subdiv-pixel-error 0.25` uses the indexed
  representation where possible. Set the full image dimensions and select
  a perspective camera even for an inspection run. For each subdivided
  prototype, the importer projects the change after one Catmull-Clark step
  through all relevant placements and estimates a common refinement level.
  Each extra step is assumed to reduce smooth-patch chord error by four.
  This is an estimate, especially near extraordinary vertices. Every mesh
  keeps at least its authored level, including those outside the camera
  gate. Inspect the reported extra triangles before allocating the full
  device scene.
* `--subdivision control` explicitly selects the control polygons. This changes
  the geometry and should be labeled separately in benchmark results.
* `--verify-refinement` evaluates the retained topology and checks counts on
  the CPU. `--strict` rejects archive import warnings. Review renderer
  diagnostics separately.

`--vt-source-blocks auto` permits direct use of compatible embedded block
textures. `decode` forces the regular decode path. `--progress-spp` splits
the requested sample sequence while retaining the film, total sequence
length, and seed. With `--checkpoint`, intermediate files go into
`spp<N>` subdirectories. Use separate output directories for each run.
`--exposure` applies to the display PNG. Use the linear EXR for comparisons.

## Semantics and limits

File settings supply the depth and pixel filter. The SMS path uses separate
reflection and transmission limits. `--transmission-depth` overrides the
transmission budget. `--shared-depth` requests the shared Cycles limit.
Filter-glossy, bias, radiance clamping, fog and postprocessing metadata are
reported separately. The backend uses its own light transport.

Partially transmissive Standard Surface materials use separate opaque and
transmissive closures. The glass weight is `(1 - metalness) * transmission`.
This keeps the glass tint out of the diffuse color. For a solid interface,
the importer compensates for the square root applied to the Principled
transmission color. Finite absorption depth and extra transmission roughness
remain unsupported. Check the warnings for additional unsupported nodes
and missing images.

Static grooms use round cubic intersections. B-splines extrapolate the
endpoint positions and repeat their radii. Catmull-Rom uses clamped ends and
linearly varying radii. The SMS ribbon-normal flag changes shading only.
An authored `linearCurve` setting selects round linear segments. Deformation
motion samples are reported and skipped.

Standard Hair maps melanin, pheomelanin, color, the two roughness controls,
IOR, tilt and lobe tints into the Chiang path. Its diffuse term uses a
Lambertian closure. Expect differences from the source hair model, especially
for diffuse fibers. See [geometry storage](partition-residency.md#geometry-storage)
for experimental packed layouts.

`--depth-pass` writes the Psycles camera Z pass to `ViewLayer.Depth.Z`.
It records sample zero at the first qualifying camera surface using the
data-pass alpha threshold. Misses use `1e10`. It measures axial distance
for perspective cameras. The source renderer's filtered radial distance
has different semantics. `--aovs` requests the supported named passes.
Arbitrary source light path expressions are currently metadata.
