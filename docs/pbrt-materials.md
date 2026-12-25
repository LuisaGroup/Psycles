# PBRT-v4 materials

The native PBRT importer builds shared shader graphs. `psycles.closure.scattering`
holds physical models without changing Cycles' Principled, glass, or hair
defaults. The sample and evaluate implementations share templated arithmetic
between the scalar regression and the Luisa kernel. The compiler reserves two
closure slots for a physical model. The tests cover both 64-byte and 80-byte
strides. No renderer dependency on PBRT is required.

## Reference and attribution

* The upstream [materials](https://github.com/mmp/pbrt-v4/blob/b606ad9939ba076952c99e3a1a3e0a5d10f37fd9/src/pbrt/materials.cpp),
  [interfaces and fibers](https://github.com/mmp/pbrt-v4/blob/b606ad9939ba076952c99e3a1a3e0a5d10f37fd9/src/pbrt/bxdfs.cpp),
  [layer model](https://github.com/mmp/pbrt-v4/blob/b606ad9939ba076952c99e3a1a3e0a5d10f37fd9/src/pbrt/bxdfs.h),
  and [beam diffusion](https://github.com/mmp/pbrt-v4/blob/b606ad9939ba076952c99e3a1a3e0a5d10f37fd9/src/pbrt/bssrdf.cpp)
  are pinned to `b606ad9939ba076952c99e3a1a3e0a5d10f37fd9`.
* The ten measured-file inputs come from the [official scenes](https://github.com/mmp/pbrt-v4-scenes/tree/30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572).
  The generated tests reference these files at their original paths.
* The optics data contains the wavelength knots for 14 metal eta/k spectra
  and seven glasses, and the tabulated medium presets. The generator reads
  `util/spectrum.cpp` and `media.cpp` from the pinned Git object. The generated
  file identifies the source, edits and attribution. The original upstream
  license is [Apache 2.0](licenses/pbrt-v4.txt). Attribution includes Matt
  Pharr, Wenzel Jakob, Greg Humphreys and Weta Digital for PhysLight code.

## What each test establishes

A compiled graph checks the binding and SVM layout. A numerical probe compares
one scattering event or distribution to the original PBRT library. A paired
render also includes geometry, lighting, color, transport, filtering, and the
film. Agreement at any one of those stages leaves the other stages to test.

| Family | Parsed and compiled input | Model and scope | Numerical control | Render chart |
|---|---|---|---|---|
| Interface, none, empty | Boundary, media, alpha | A transparent crossing or pure volume boundary. Two distinct non-vacuum media on one surface produce a diagnostic. | Interface transmission and absence of a surface lobe | diffusion |
| Diffuse | Bounded reflectance, texture, normal | Cosine-weighted reflection in the shading frame, including bumped surfaces. The geometric normal still determines ray offsets. | Matched cosine sample and density | uniform, normalmaps |
| Diffuse transmission | R, T, scale | Two hemispheres, selection by packet maximum, bounded channels | Both hemispheres, both modes, black inputs | uniform |
| Dielectric | Scalar, named glass, inline or SPD, independent axes | Visible-normal GGX, smooth and eta-one events, wavelength-dependent Snell and Fresnel | TIR, both sides, Jacobian, delta mass, eta squared, 7 glass curves | uniform, spectra |
| Thin dielectric | Scalar or wavelength-dependent eta | Incoherent parallel interfaces, straight-through transmission, no bulk refraction | Reflection mass `2F/(1+F)`, complementary transmission | uniform, spectra |
| Conductor | Eta and k or reflectance, anisotropy | Complex Fresnel, independent GGX axes. Convert reflectance to k after texture and wavelength evaluation. | Inversion, delta, complex metal, 14 optical functions | uniform, spectra, normalmaps |
| Coated diffuse | Interface GGX, substrate, depth, albedo, phase, thickness | Finite walk, reverse-interface sampling and MIS. Stochastic comparisons below. | Smooth, rough and participating layers | uniform |
| Coated conductor | Interface and substrate axes, interface eta, metal eta/k or R | Same walk with metal relative to coating IOR | Rough substrate, clear and participating layers | uniform, spectra |
| Hair | Absorption, reflectance or pigments, beta_m/n, tilt | Four longitudinal and azimuthal lobes. The cylinder profile rotates the ribbon frame at the hit. | Neutral, colored, minimum width, lossless TT | fiber |
| Subsurface | Named, sigma pair or reflectance/mfp | Dielectric interface plus tabulated beam diffusion. Exit search uses scene material identity. | Table and inverse, radial PDF and exit response | diffusion |
| Measured | RGL files, relative or directional phi, wavelength grid | Visible-normal and luminance inverse warps. Reduced symmetries unsupported by PBRT are rejected. | Ten corpus files, angular and near-pole probes | measured, angular |
| Mix | Named pair, nested mixtures, texture amount | Whole-material selection. The hash uses stable material names in place of process-local pointers. | Unit dome covers probabilities, endpoints and nested decisions | uniform, mixture |

For a PBRT diffuse material, both incident and outgoing directions must
lie in the same shading hemisphere. Strongly tilted vertex or bump normals
can put a valid light direction below the geometric tangent plane. The
PBRT closure uses the same test in sampling, evaluation and the PDF.
See `tests/reference/check_pbrt_diffuse_frames.py`.

The `path` and `volpath` integrators honor the authored `regularize`
parameter. After a non-specular scattering event, each eligible GGX
roughness axis below 0.3 becomes `clamp(2 * alpha, 0.1, 0.3)`. This acts
on alpha after any roughness remap. It also applies to the substrate of a
coated conductor. The independent `--multi-ggx` flag controls energy
compensation.

An area light with a constant zero alpha texture remains available for
light sampling even though it has no intersectable surface. A varying
alpha texture still controls cutout visibility, including where its value
is zero. See `tests/reference/check_pbrt_hidden_area.py`.

### Conventions and limits

Both directions point away from the hit. The value carried by the shared
interface is `f * abs(dot(next, Ns))`. Continuous densities are per solid
angle. Discrete events carry their probability mass and have zero continuous
density. Refraction's half-vector Jacobian affects both the density and the
value. The radiance factor of `1 / eta_relative²` affects the transmitted
value once. The importance correction uses geometric and shading normals.
The default Cycles transport convention stays separate.

The tangent for anisotropic axes, oriented measurements and normal maps is an
object-space `surface_dpdu` attribute, transformed to world space. Authored S
wins over UV derivatives unless the interpolated tangent has zero length.
The derivative uses a compensated UV determinant. A singular parameterization
selects an orthonormal basis around the face normal. The importer Gram-Schmidt projects against the
shading normal. The normal map is raw data. The back-hit convention for
directional measured materials negates the three local coordinates. Isotropic
corpus tables do not require a tangent when their projected-area rows agree.

The following differences must be considered when evaluating an image.

* RGB mode samples complex indices and measured data at 610, 550 and 460 nm
  and a dispersive dielectric at the Fraunhofer d line. Spectral paths retain
  the original optical and measured knots. Each measured record must contain
  its wavelength grid and samples, even for RGB rendering. The scene validator
  rejects incomplete records before upload. General RGB texture upsampling,
  pigments, illuminants, and the sensor follow the Psycles spectrum plugin.
* The layer model reproduces PBRT's proportional-density approach. The path
  estimator uses the sampled walk weight. MIS uses a separate directional
  estimate. That estimate need not integrate to one. The implementation uses
  a separate walk random stream. Its exact random sequence differs from
  PBRT. At constant interface IOR all wavelengths share the same propagation
  and survival decisions. A wavelength-dependent interface uses the hero
  direction and terminates the other lanes. Do not read layer tests as a proof of
  unbiasedness or a normalized directional density.
* Flat fibers are ray-facing strips. The PBRT cylindrical profile keeps the
  same surface point and signed offset while rotating the normal across a
  strip. Oriented ribbons retain their endpoint normals. This does not
  change the standard curve profiles of other frontends. The 61 geometric
  checks cover isolated intersections and leave curved, overlapping or
  highly displaced hair for production validation.
* The diffusion profile uses a 100 by 64 table with Catmull-Rom evaluation.
  Spatial density is per area, including the projected cosine, axis weights,
  channel choice and probability of selecting one matching exit. RGB can
  choose a channel while spectral transport uses the hero. The radius search
  truncates at the 0.999 quantile. A profile test does not exercise traversal,
  displacement, or boundaries between two different non-vacuum media.
* PBRT's CPU direct texture filtering, transparent path counting, camera ray
  generation and sampling sequence may differ. A matching seed controls
  repeatability within one renderer. No cross-renderer shared sequence or
  exposure adjustment is assumed.

## Coverage of the pinned scene declarations

The inventory of scene tree `30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572`
reached all 98 entry variants and compiled 13,684 declarations. Counts include
repeated declarations across variants and unused named materials. The probe
does not build meshes, validate per-hit bindings or render the 98 entries.

| Family | Entries with this declaration | Declarations |
|---|---:|---:|
| Interface or empty | 4 interface, 1 empty | 4 interface, 1 empty |
| Diffuse | 77 | 4,413 |
| Diffuse transmission | 44 | 1,623 |
| Dielectric | 59 | 316 |
| Thin dielectric | 2 | 2 |
| Conductor | 47 | 406 |
| Coated diffuse | 73 | 6,600 |
| Coated conductor | 30 | 161 |
| Hair | 11 | 11 |
| Subsurface | 4 | 4 |
| Measured | 7 | 25 |
| Mix | 27 | 118 |

## Numerical controls

The test-only adapters link directly against unmodified single-precision
`pbrt_lib`. The baseline runs here used the Windows CPU build. Relative L2
means the Euclidean error divided by the reference norm. Scalar draw and
directional-density comparisons are kept separate.

* The interface probe ran 819,200 draws across ten controls and both transport
  modes. There were no validity, delta-event or sampled-eta disagreements.
  Worst case relative RMS was 3.30e-6 for sample throughput, 4.06e-7 for
  fixed-direction response and 3.81e-7 for fixed-direction density.
* The optical probe scanned 78,981 wavelength values at 0.125 nm spacing.
  The maximum absolute difference was 2.39e-7. In 27,104 sampled rays the
  maximum direction difference was 1.34e-7 and weight difference was 4.77e-7.
* The beam probe covers (eta, g) of (1.33, 0), (1.5, 0.6), (1.4, -0.3)
  and (1.1, 0.9). The table entries and integrated profile matched exactly.
  Across 65,536 cases the maximum per-group relative RMS was 1.43e-7 for
  the radial response, 1.73e-7 for its PDF, 5.02e-5 for sampled radius,
  1.98e-8 for inversion and 7.39e-8 for exit Fresnel.
* The layer probe uses 65,536 observations per control and transport mode.
  It reports mean differences and six paired standard errors plus an
  absolute tolerance of 0.0003. For rough coated metal in radiance mode the
  mean red walk estimator was 0.501170 in Psycles and 0.499065 in PBRT.
  The evaluated hemispherical integrals were 0.558772 and 0.558565.
  The corresponding MIS proxy integrals were 2.07885 and 2.08222. The
  walk versus evaluation discrepancy exists inside both implementations.
* At minimum longitudinal and azimuthal fiber roughness, averaging the
  sampled green response over 65,536 radiance samples gave 0.4662001
  and 0.4662000. The fixed-direction PDF relative RMS of 0.00394 exceeded
  the nominal comparison tolerance. The TT-only diagnostic compares the two
  single-precision implementations separately to a normalized Bessel density
  in double precision.
* The measured spectral probe uses seven views and two modes per file. On
  286,720 draws, 1,534 were rejected by both implementations. No validity
  disagreement occurred on this stream. The largest per-file relative L2
  for sampled throughput was 1.10e-5. Supplying the same angular coordinates
  to both interpolants gave worst-case relative L2 errors below 3.46e-7 for
  response and 3.04e-7 for PDF. On a separate stream, one grazing sample
  in the metallic tensor straddled the hemisphere test, with z of about
  -0.000026 and +0.000061 respectively.

### Layered and smooth limits

The [coating and glass controls](../tests/reference/pbrt_layer_controls.md)
include actual compiled SVM payloads, PBRT layer event traces, independent
light and BSDF sampling, front and back glass, normal and tilted frames, and
the transition to discrete sampling. The control with a unit-spectrum disk of
angular radius atan(150/800), centered on the normal-incidence gold reflection,
gave these means across 8,192 light samples and 8,192 BSDF samples. The figures
are averages of three fixed XYZ3 wavelengths with one standard error.

| Estimator | Psycles CPU fallback | PBRT CPU |
|---|---:|---:|
| Light alone | 0.32302 ± 0.00362 | 0.32173 ± 0.00359 |
| BSDF alone | 0.27587 ± 0.00358 | 0.27341 ± 0.00358 |
| Combined with power weights | 0.30099 ± 0.00309 | 0.29999 ± 0.00313 |

The disagreement between the two single-strategy estimators is present in
both implementations. Agreement of the combined estimators does not establish
unbiasedness. At a tilted frame the stochastic PDF may change on a round trip
between world and local coordinates. In this disk test replacing the sampled
directional PDF with the recomputed one changed the final mean by
0.000845 ± 0.001727.

At normal incidence the conductor's reflection PDF is D(h)/4. In a uniform
area scan of 4,097 directions over disk radius 2 alpha, the ratio of mean
density to the double-precision formula at alpha 0.001 was 0.99999986 in
Psycles and 1.05354 in the pinned renderer. At alpha 0.04472136 the ratios
were 0.99999997 and 1.00001865. The Cartesian form avoids subtracting a
near-unit squared cosine in the polar calculation. Another small, deterministic
difference comes from attenuation. At optical depth 0.01, PBRT FastExp gives
0.99001432 and exp gives 0.99004983.

### Optional microfacet energy compensation

The default PBRT control is single scattering. `--multi-ggx` enables the
Cycles directional energy approximation only on bare rough conductors and
dielectrics. It leaves thin interfaces, discrete events and the internal
coating walk unchanged. The GGX proposal and densities are the same with
either setting. The radiance evaluation and sample numerator get the same
directional multiplier. Importance uses the transposed direction and, for
transmission, the reversed IOR. An adjoint of a directional approximation
does not in general conserve energy in both directions.

At view cosine 0.8, the near-mirror camera furnace changed from 0.461514 to
1.00219. The importance result for this control was 0.912689. The two
eta-normalized glass camera tests gave 1.00038 and 0.993909. Their importance
counterparts gave 1.5233 and 0.734205. Use the single-scatter setting for the
upstream comparison. The optional mode does not claim a reciprocal,
energy-conserving rough glass model.

### Measured half-vector pole

The stable projection uses `atan2(length(m.xy), m.z)`. At small angles
`acos(m.z)` can return zero after rounding. Keep the full-angle result as
well as the diagnostic split. The complete Blue Agat angular comparison
had relative L2 errors of 0.01914 for response and 0.78655 for density.
After excluding five samples with `sin(theta_m) < 0.001`, the same errors
were 0.008825 and 0.003485. The full result is important for this sharp peak.

In the separate 392-direction grid the analytical mirror direction yielded
a zero PDF in both implementations. Computing azimuth pi in float left six
small nonzero transverse components from 7.71e-9 to 2.48e-7. All six PBRT
densities rounded to zero. The stable Blue Agat PDF ranged from 25.3136 to
184.4693 per steradian. The scalar sample-versus-evaluation discrepancy
improved from 0.073715 to 0.0000678. These numbers alone do not establish
image agreement.

## Paired XYZ3 charts

These are historical development checks of different material revisions
against the pinned PBRT CPU executable. Each render used the authored chart
camera, explicit box filter, independent sampling and 256×128 full film.
Values are full-frame root mean squared differences in scene-linear RGB.
Different random sequences and integration conventions contribute. A single
64-spp difference is not a convergence bound.

| Chart | Samples | Seed | Linear RMSE |
|---|---:|---:|---:|
| Uniform | 64 | 47 | 0.045155 |
| Mixture | 64 | 47 | 0.067739 |
| Spectra | 64 | 47 | 0.175233 |
| Spectra, second seed | 256 | 93 | 0.084415 |
| Diffusion | 64 | 47 | 0.065626 |
| Fiber before the cylindrical profile | 64 | 47 | 0.017868 |
| Fiber with the cylindrical profile | 64 | 47 | 0.011798 |
| Normal maps | 64 | 47 | 0.032072 |
| Measured | 64 | 47 | 0.067643 |
| Angular | 64 | 47 | 0.022456 |

The fiber case uses one-segment controls. Its default cylinder region still
had RMSE around 0.0228. The normal-map check separately analyzes tangent
orientation, geometric-normal clipping and the bump masking term. It uses
the fixture's known direct and ambient inputs. These are analytic components,
not separately rendered AOVs.

## Reproducing the checks

Use the normal Psycles build with Luisa fallback and the PBRT frontend.
Keep all renderer outputs in a fresh directory. The paths below are examples
for a shell in the Psycles checkout. On Windows use the corresponding
executables in `bin` and configure the compiler environment first.

```sh
cmake --build build --parallel 1 --target psycles_render_pbrt_scene psycles_scattering_tests psycles_pbrt_material_tests psycles_luisa_scattering_tests psycles_luisa_scattering_packets_tests
ctest --test-dir build -j 1 --output-on-failure -R 'scattering_models|psycles[.]bridge_pbrt_materials'
build/bin/psycles_luisa_scattering_packets_tests fallback --xyz3-only
build/bin/psycles_luisa_scattering_packets_tests fallback --xyz3-multi
python -B tests/reference/generate_material_charts.py out/maps --corpus ../pbrt-v4-scenes
python -B tests/reference/generate_measured_tensor.py out/tensors
build/bin/psycles_pbrt_material_tests tests/fixtures/pbrt/materials out/maps out/tensors
```

For the material-only inventory, use the official manifest from the frontend
corpus tool. Every camera entry is parsed in a separate process from a foreign
working directory. Native Include and Import resolution uses the initial
scene's directory, including compressed fragments. The inventory then invokes
the production material builder for every declared material, including unused
named declarations, and compiles the graphs to SVM. This does not construct
meshes or test per-shape bindings. Failures and pending entries remain distinct.

```sh
python -B tools/pbrt/pbrt_corpus.py ../pbrt-v4-scenes out/corpus --gate inventory
python -B tests/reference/check_pbrt_materials.py --exe build/bin/psycles_pbrt_material_tests --manifest out/corpus/manifest.json --corpus ../pbrt-v4-scenes --out out/declarations
```

Use a separate build directory with the pinned PBRT checkout and initialized
submodules. This optional CMake hook adds tests only in that build. The
upstream compilation stays C++17. The scalar sampler probes use C++20.

```sh
cmake -S ../pbrt-v4 -B out/oracle -DCMAKE_BUILD_TYPE=Release -DCMAKE_PROJECT_PBRT-V4_INCLUDE:FILEPATH="$PWD/tests/reference/pbrt_probes.cmake"
cmake --build out/oracle --parallel 1 --target psycles_pbrt_probes pbrt_exe
out/oracle/pbrt_surface_probe --xyz3 580.4422 551.709412 447.877228 > out/interfaces.csv
out/oracle/pbrt_optical_probe > out/optics.csv
out/oracle/pbrt_beam_probe > out/beam.csv
out/oracle/pbrt_layer_probe > out/layer.csv
out/oracle/pbrt_measured_probe out/tensors/directional.bsdf
out/oracle/pbrt_measured_probe out/tensors/relative.bsdf
out/oracle/pbrt_measured_probe out/tensors/sigma.bsdf
```

The deliberately reduced tensor tests the importer's error path. Avoid
passing it to PBRT, which exits on unsupported symmetry reduction. To
regenerate named optics and their license use
`python tests/reference/generate_optical_data.py ../pbrt-v4`.

The chart comparison needs Python with NumPy and OpenImageIO. The command
below runs each reference and candidate sequentially. The fixtures use an
explicit box filter, independent sampling, matching full films and an
unmodified maximum depth. The runner records elapsed time independently
from the frontend's compile, integration, and render timings. It verifies
the final sample-count range and checks EXRs for nonfinite values. The
28 by 28 interior regions are fixed before rendering.

```sh
python -B tests/reference/run_material_pairs.py --out out/comparison --pbrt out/oracle/pbrt --psycles build/bin/psycles_render_pbrt_scene --fixture-dir out/maps --fixture-dir out/tensors --spectrum xyz3 --spp 64 --seed 47 --charts uniform mixture spectra diffusion fiber normalmaps measured angular
```

The mixture chart has two separate checks. At one sample per pixel black
pixels and visibly lit pixels identify which of two whole materials was
selected. At 64 or more samples the linear mean is compared with the
specified mixture probability. Use `--charts mixture --spp 1` in a separate
output directory for the first check.

The chart runner defaults to CPU fallback with XYZ3. The reference always
uses PBRT's native spectral transport. A reused
reference directory should contain `<chart>.exr` files from the identical
inputs and settings. The command accepts multiple `--reference-dir` arguments
to replace `--pbrt`. It refuses ambiguous input matches or reused output paths.
