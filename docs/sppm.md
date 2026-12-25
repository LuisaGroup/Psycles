# Surface and volume caustics in the USD renderer

Use stochastic progressive photon mapping (SPPM) for a selected set of
specular light paths. Pick one or more triangle meshes as **casters**,
for example the two boundaries of a glass slab. Mark **receivers** such
as the sand below the water. Volume gathering can also run without a
surface receiver. Select constant distant or area lights and keep their
composed intensity and exposure fixed when comparing methods.

Select `--integrator sppm` to run the progressive estimator. It records
the shared camera transport and replaces selected caustic paths with
the photon estimate. It requires marked casters and sources. It does
not replace arbitrary diffuse indirect lighting. The older
`--caustics-method sppm` selection on a path request resolves to the
same estimator before memory planning. A separate manifold solver or
a different integrator cannot consume those photons.

## Reproduce the test scene

Run the standalone test from the repository root. It needs NumPy,
OpenImageIO with Python bindings and the built USD renderer. Use a new
output directory for each run. Substitute your local executable path.

```sh
python tests/test_usd_sppm.py build/bin/psycles_render_usd_scene \
    --backend vk --out scratch/caustics
```

The test creates its own USD layers. For a second render of its rectangular
light example, use the same geometry and change the sample budget.

```sh
build/bin/psycles_render_usd_scene \
    --usd scratch/caustics/area_main/scene.usda --camera /Camera \
    --material-purpose full --backend vk --scheduler wavefront-staged \
    --width 128 --height 64 --spp 64 --seed 1 --max-bounces 8 \
    --no-reflective-caustics --no-refractive-caustics \
    --integrator sppm --caustics-casters Interface \
    --caustics-receivers Bed --caustics-lights Sun \
    --sppm-photons 65539 --sppm-radius 0.08 --sppm-stats --sppm-pass \
    --out-exr scratch/caustics/rect.exr
```

The two `--no-*-caustics` switches in this comparison control conventional
path tracing. The photon walk samples both reflection and transmission
at marked interfaces.

For a slab, fog and spectral tests, use the companion test. The optional
first step needs NumPy and OpenVDB's Python module. It can run in a
different Python environment from the rendering tests. Omit both the
generator and `--vdb-dir` for the homogeneous-only medium tests.

```sh
python tests/generate_sppm_vdb.py scratch/grids
python tests/test_usd_sppm_volume.py build/bin/psycles_render_usd_scene \
    --backend vk --vdb-dir scratch/grids --out scratch/volume
```

To add the volume estimate to an existing SPPM render with a scattering
medium, include `--include-volumes --sppm-volume`. Add
`--sppm-volume-radius 0.15 --sppm-volume-pass` to choose the initial
radius in world units and inspect the volume layer. Either volume option
also enables the estimator. The default volume radius inherits
`--sppm-radius`. A pure absorber attenuates photons and has zero
in-scattering.

## Choose emitters and read the film

* `--caustics-lights` selects lights that also participate in ordinary
  illumination. On the qualifying path the photon estimate replaces the
  competing connection. A direct path that misses the caster can still
  see the light.
* `--photon-only-lights` moves named analytic lights out of ordinary light
  sampling. Give an exact name or full prim path. Use this only for a
  dedicated source. An inactive USD prim must first be made active in the
  input layer stack. A photon-only source still uses its composed power.
* `--sppm-pass` and `--sppm-volume-pass` write the linear surface and
  volume contributions to `ViewLayer.SPPM.R/G/B` and
  `ViewLayer.SPPMVolume.R/G/B`. Combined includes both, once. Subtracting
  them cannot reconstruct the ordinary lighting the estimator replaced.
* `--sppm-stats` reports attempts, paths reaching a specular event,
  deposited photons, multi-interface paths, nonempty gathers, merges and
  page replays. Gathering can reuse a photon at many points. The optional
  counters and readback add overhead.

## What one iteration estimates

Each iteration advances the camera by one sample per pixel. The two
photon maps use independent random sequences. `--sppm-photons N`
allocates N attempts **per active map**. The default count equals the
render-window pixel count. A VT or geometry miss retries the same
attempt before publishing any record. Transmission, reflection and
path limits account for both halves of a connection.

The emitter samples a light and a point on a candidate first interface.
An intervening caster owns that path instead. At each vertex the shared
surface sampler picks among eligible GGX, Beckmann, thin glass and
transparent closures. The pick weight enters the PDF. Smooth interfaces
use discrete mass and rough interfaces use density per solid angle.
A null crossing consumes transparent depth without creating a caustic.
Shadow and light linking apply to the path, including the first actual
specular scatter. A paged shadow, a transparent continuation and a volume
boundary can occur on any segment.

* **Surface**. Each eligible eye vertex gathers incident power on a disk
  of area `π R²` on the same oriented receiver. Photon density already
  includes the incidence cosine. The surface BSDF evaluation removes
  the redundant cosine. All eligible visits in a camera path use the
  same radius. Their total match count M advances the effective count
  from N to `N' = N + (2/3) M` and scales the squared radius by
  `N' / (N + M)` when M is positive. This state survives batch boundaries
  in the same render.
* **Volume**. A track-length sample represents flux integrated along
  illuminated, outgoing specular segments. A reservoir picks one sample
  across those segments using inverse distance density weights. The
  segment to this point receives its own visibility and attenuation.
  A wall farther along that segment cannot erase the earlier contribution.
  An eye collision gathers incident flux in a ball of volume
  `4 π R³ / 3` and evaluates the phase function. The camera estimator
  already includes the scattering coefficient and distance PDF. At
  iteration i (starting at zero), `R = R₀ (i + 1)^(-1/7)`. This tends
  to zero while the cumulative sample count times the ball volume grows.

The light walk estimates **uncollided** flux up to an eye-side scattering
event. Continuing the camera path handles higher scattering orders.
It does not create a second random walk of diffuse or multiply scattered
light-side photons. The estimate includes attenuation through homogeneous
and heterogeneous media, with the same stack and transmittance machinery
as a shadow ray. Volume gathering distinguishes the containing regions
using a boundary bit set for up to 63 local instances plus the world,
and a 64-bit order-independent fingerprint for larger sets.

## Quality and memory

Surface records cost 80 bytes per attempt. Volume gathering adds 64 bytes
per attempt. Each map has a four-byte head per hash bucket, with bucket
count rounded up to a power of two. The maps share two four-byte replay
indices per attempt. Progress and iteration counts use 12 bytes per pixel.
Each requested pass adds 16 bytes per pixel. Budget separately for the
caster table, film, queues, textures, acceleration structures and scratch.

`--sppm-radius` is in renderer world units. Start with a radius covering
a few photon spacings. Check the ratio of nonempty gathers to visible
points and inspect the separate layer. Very large radii blur structure and
can merge nearby pieces of the same surface. A tiny radius can leave
isolated bright samples. This is a density estimate with finite-radius
bias.

For scenes using USD volumes, include `--include-volumes`. To preserve the
native scalar lattice in a dense upload, use `--volume-grid-max-dim 0`.
The native mode accepts axis permutations and sign changes and rejects
oblique grids. Check the memory requirement before enabling it. The
default maximum dimension is 512. Surface displacement and bump remain
independent of the photon budget. To evaluate adaptive subdivision and
the authored displacement network, use `--subdiv-level adaptive`,
`--subdiv-pixel-error 0.25`, `--subdiv-offscreen auto` and
`--enable-displacement`.

## Transport conventions and limits

The host selects `BsdfTransport` while building the kernel. Directions
point away from the interface. With `eta = n_next / n_previous`, the
half-vector Jacobian enters both value and PDF. Physical radiance applies
`1 / eta²` to refraction values. The default camera keeps Cycles reduced
radiance and its existing delta convention. Importance on the light walk
uses the adjoint shading-normal factor
`abs((wi·Ns)(wo·Ng) / ((wi·Ng)(wo·Ns)))` per closure, where wi points
to the previous vertex. The reverse PDF uses shader data rebuilt from
the opposite side. Solid-angle densities and matched atom masses are
separate queries.

RGB, XYZ3 and Hero4 use at most four lanes. Spectral light and camera
paths share an iteration wavelength sample. Dispersive paths use a hero
wavelength on the light side and collapse a copy of the eye state at
the merge. The ordinary camera continuation retains its own state.
The method requires constant area or distant emitters, triangle
interfaces and evaluable triangle surface receivers for the surface
map. It does not sample the environment, emissive meshes, arbitrary
diffuse light chains or curve caustic interfaces. Conventional path
tracing handles unselected paths. Kernel estimates have finite-radius
bias and can blur thin features near a boundary.
