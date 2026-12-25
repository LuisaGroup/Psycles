# Spectral lens bench

The existing compound lens plug-in accepts a conventional PBRT lens, a physical optical train, a field-dependent wavefront or a calibrated approximation. Select an experimental model with a lower-case **`.lensx`** asset. Existing perspective cameras and PBRT prescriptions keep their original projections.

The normal path integrator records the selected lens on the host. It supports both the scalar backend and staged execution. Runners that use the projective bidirectional sensor cannot generate a matching reverse projection and density for these models. They reject the combination. Physical reverse tracing in the FP64 probe is a separate test of the lens.

## First frame on CPU

Configure [Psycles](../../BUILD.md) with apps, tests, USD and the Luisa fallback backend enabled. The FP64 probe links only the portable host lens and IO targets. The device benchmark also requires the engine. Use the configured SDK versions when staging runtime dependencies. Install NumPy for the Python tools and the OpenImageIO Python package for spectral EXR output.

Run from the repository root with a new output directory. The command below selects the CPU tests. Run the registered `optical_camera_vk` test separately on a Vulkan device.

```sh
cmake --build build --target psycles_optical_ray_probe psycles_optical_ray_bench psycles_optical_prescription_tests psycles_optical_camera_tests psycles_render_usd_scene
ctest --test-dir build -R 'psycles[.]optical_(prescription|models|camera_fallback)$' --output-on-failure
python -B tools/optics/suite.py bench
build/bin/psycles_render_usd_scene --usd bench/chart50-Orchard50.usda --camera /Bench/Eye --camera-model authored --enable-depth-of-field --backend fallback --scheduler wavefront-staged --spectral-mode hero4 --width 432 --height 288 --spp 32 --seed 17 --sampler pmj02bn --strict --material-purpose full --max-bounces 2 --no-nee-ris-adaptive --nee-ris-candidates 1 --gaussian-filter 1 .33333333 --out-exr chart.exr --out-png chart.png
```

Use `--backend vk` with a Vulkan build. Check the `PSYCLES_CAMERA_MODEL` line for the optical layout, surface count, spectral mode and proposal. The linear film is the comparison target. The native PNG is a convenience output. Keep exposure and view transform constant within any pair. The examples use a 24 × 16 mm active area, square pixels and a 3:2 raster. The small point targets, wide-angle test and tilt studies do not share an effective f-number. Their absolute irradiances should differ.

The generated `index.json` describes the entry stages. They use relative references and can be moved together. Suggested comparisons use the same command with a different `--usd` path.

| Generated stage stems | What to inspect |
|---|---|
| `chart28-Cove28`, `chart28-Cove28Sphere` | Wide-angle edge detail after removing the polynomial and conic terms |
| `points85-Linden85`, `points85-Linden85Sphere` | Out-of-focus highlights at different depths and field angles |
| `points50-WaveBase`, `points50-WaveComa`, `points50-WaveAxial` | Exaggerated signed OPD controls |
| `conjugates-WaveBase`, `conjugates-WaveTilt` | Three separated conjugates and a tilted plane of focus |
| `arcade-Orchard50Shift`, `pitch-Orchard50` | Vertical rise versus pitching the body |
| `lamps-bareMixed`, `lamps-pairMixed`, `lamps-pairGhost` | Coating, direct illumination and internal reflections |
| `orrery-Orchard50`, `rings-Linden85`, `deck-Cove28` | Night observatory. Use six or more bounces and increase samples |

### Spot radii and centroids

Use the point array to check magnification, orientation and defocus before interpreting a photographic image. The source plane distances are measured from the sensor. The reference integrates a finite 36-sided emitter and the circular pupil independently of the renderer. It projects the ray to the sensor, includes the obliquity and solid angle factors, and integrates the radius-one, sigma-1/3 reconstruction filter over the affected pixels.

```sh
build/bin/psycles_render_usd_scene --usd bench/points50-WaveBase.usda --camera /Bench/Eye --camera-model authored --enable-depth-of-field --backend fallback --scheduler wavefront-staged --spectral-mode hero4 --width 2112 --height 1408 --spp 896 --seed 17 --sampler pmj02bn --strict --material-purpose full --max-bounces 2 --no-nee-ris-adaptive --nee-ris-candidates 1 --gaussian-filter 1 .333333333 --exr-color-space linear --out-exr dots.exr --out-png dots.png
python -B tools/optics/array_meter.py dots.exr radii.json --reference
```

Use a fresh report path. Supply `--reference` only for the unmodified `points50-WaveBase` case above. For other full 3:2 array frames, omit this flag and inspect the reported spot positions and second moments. The Python reader needs the OpenImageIO bindings. It measures linear Rec.709 luminance at nine columns and five depths. The scene includes additional targets outside the measurement grid.

The reference lattice only seeds the search. Each patch follows its own spot, fits the local background in an annulus and retains signed residuals within the circular measurement window. The radius is 65 pixels at 2112 pixels wide and scales with width. Inspect `partial_window` and `background_peak_fraction` before comparing large or strongly shifted spots. Window clipping and overlap can bias the moments. The measured radii include the finite source and pixel filter. The different distances also change the vertical field angle.

### The Meridian Room

Run `python -B tools/optics/meridian.py observatory bench` after building the suite. The generator models a tabletop telescope, a brass armillary sphere, a compass, an etched chart, a caged reading lamp and a harbour outside the room. A seeded function generates all five enamel, wood, metal and paper maps. The maps are authored in sRGB. The resulting USD stages and sibling files can be moved together. No external images or downloaded models are needed.

Start with `observatory/Harbour-Orchard50.usda` using the same USD command, increasing the bounce limit to six. Use `Coast-Linden85.usda` or `Quay-Cove28.usda` for independent compositions. `Desk-Orchard50Residual.usda` adds a phase plate. If the suite contains calibration banks, the corresponding `Guide` and `Fit` files share the camera position and focus wherever the subject lies within the fit interval. Select `--plain` at generation time for a separate, texture-free control.

For the full-resolution comparison, first generate the calibration banks and the calibrated suite as described below. Generate a fresh room from that suite with `python -B tools/optics/meridian.py room calibrated`. Run the following from the source root with Vulkan enabled. Save outputs for each arm separately.

```sh
build/bin/psycles_render_usd_scene --usd room/Harbour-Orchard50Guide.usda --backend vk --device-index 0 --scheduler wavefront-staged --width 3840 --height 2560 --spp 16384 --seed 17 --spectral-mode hero4 --sampler pmj02bn --enable-depth-of-field --exr-color-space linear --wavefront-frame-capacity 524288 --no-nee-ris-adaptive --nee-ris-candidates 1 --out-exr guide.exr --out-png guide.png --camera /Bench/Eye --strict --material-purpose full --camera-model authored --gaussian-filter 1 .333333333 --max-bounces 6 --transparent-bounces 16 --texture-limit 0 --reconcile-json guide.json
```

For the approximate arm use `Harbour-Orchard50Fit.usda` and unique output names. Both images sample through a calibrated pupil. Guide follows the surface prescription at every attempted point and includes a conservative component in the proposal. Fit approximates the aperture, output position, momentum and throughput. A given sample index can pick different rays between these two arms. Report the linear difference between the images alongside the held-out optical tests and the repeatability of each estimate. To audit completed samples set `PSYCLES_SAMPLE_AUDIT=1` on the renderer process.

### Focus checks

A physical lens uses its paraxial d-line conjugate unless declared fixed. Marginal rays and other wavelengths generally meet the axis elsewhere. To find the best full-aperture focus setting for a point on a subject, scan lens extension through object vergence and trace from the point onto the sensor.

```sh
python -B tools/optics/focus.py build/bin/psycles_optical_ray_probe bench/Orchard50.lensx focus.json --target-mm 0 0 2300 --range-m 1 10
```

The point uses the camera's optical frame in millimetres, positive z toward the subject. The result compares the nominal setting and a selected setting under D65 with CIE Y weighting. The objective is the geometric RMS radius about the polychromatic centroid, including throughput, vignetting and projected solid angle. The final comparison uses a rotated, four-times denser pupil lattice and 5 nm spacing. Check `clipped` before choosing a setting at the search boundary. This is a sampled local search for a single point. It does not measure full-frame sharpness, model diffraction or modify the USD camera.

### Tilted tabletop

`python -B tools/optics/incline.py dials` generates two views of the same engraved bench. Both use a 50 mm thin lens with a 20 mm pupil, the same sensor, lens centre, extension and 28° downward camera pitch. In `Level.usda` the lens plane is parallel to the sensor. In `Incline.usda` it rotates about its centre so that the conjugate plane passes through all three dials. The exact setting and nominal coordinates are in `dials.json`.

Render the two stages with the first-frame command, changing the filenames and using at least 720 × 480, 96 spp and four bounces. Use `python -B tools/optics/incline.py dials --measure level.exr incline.exr` to measure the signed contrast of the 36-cycle engraving on each dial. The tool maps pixel centres back to the bench using chief rays, then fits a constant, two spatial slopes and the two quadratures of the fundamental harmonic in a fixed annulus. Its in-phase coefficient is normalized to the fundamental of an ideal black and white square wave. A small negative result can indicate contrast reversal under defocus. This measurement includes the film filter and illumination. It only applies to these two undistorted thin-lens poses.

### Scene interface

USD reads a custom asset on the selected camera. The stage below uses metres per scene unit. Physical lenses use the active diagonal, focus distance and aperture **diameter**. The stop override can close an iris. It cannot enlarge an element.

```usda
#usda 1.0
(
    metersPerUnit = 1
)
def Camera "Eye" {
    float horizontalAperture = 0.24
    float verticalAperture = 0.16
    float focalLength = 0.50
    float focusDistance = 2.3
    custom asset psycles:lens:file = @./Orchard50.lensx@
    custom float psycles:lens:stopDiameterMm = 7
}
```

The PBRT-v4 frontend accepts the same file in a `realistic` camera's `lensfile`, with its normal film diagonal, focus and aperture settings. This extension is specific to Psycles. Keep the original camera description when using upstream PBRT. The C++ entry point is [load_lens_prescription](../../include/psycles/io/lens_prescription.h). A `.lensx` file supplies all its dispersion data internally.

### Recording and updates

* [Scene data](../../include/psycles/scene/optical_program.h) store the layout version and structural choices separately from calibration words. Word addresses start at the lens table. The sensor supplies the table base and owns the pixel filter, raster origin, sample time and wavelength selection.
* [Compound projection](../../src/render/lenses/compound.cpp) binds the structure to the camera program. Replacing a table with new numbers reuses the recording. Changing the surface sequence, OPD basis, spectral behavior, transport strategy or a required interpolation stencil changes the program. The registered lens object holds no current camera.
* For the same physical pupil draw and optical branch, the projected ray and its two neighbors differ by one full-raster pixel along each axis. A window, an internal tile and the number of dispatched samples leave this pitch unchanged. Geometry-only probes for texture residency use a direct ray at the reference wavelength.
* The lens returns either one scalar weight or per-wavelength weights. Blocked pupils count as black samples. A collinear packet retains each lane through coating and absorption. Geometric dispersion uses the transport sampler's single hero selection. Exposure and film normalization remain outside the lens.

## Prescriptions and units

Files have one declaration per line. `#` starts a comment. Names contain no whitespace. Lengths are mm except where indicated, angles are degrees and wavelengths are vacuum nm. Specify **diameters** for clear apertures. Local +z points from the film toward the scene. Both ends of the optical train are in air. List surfaces in increasing nominal vertex z, starting with the rear element.

```text
psycles-optics 1 physical
glass crown abbe 1.5168 64.17
coating ar 1 1.38 0 99.64
sphere 0 -52 22 crown ar
sphere 5 52 22 air ar
stop 6 12
transport direct
```

| Declaration | Interpretation |
|---|---|
| `glass name constant n` or `glass name abbe nd Vd` | Fixed index or two-term Cauchy approximation constrained at F, d and C |
| `glass name sellmeier B1 C1 B2 C2 B3 C3` | Three terms with wavelength in µm and C in µm². Use actual catalog coefficients for anomalous partial dispersion |
| `glass name sampled count nm1 n1 …` | Linear interpolation of index. Sample tables must cover 360–830 nm |
| `extinction name count nm1 sigma1 …` | Power attenuation coefficient in inverse mm. A bulk segment has power factor exp(−sigma × distance) |
| `coating name count n1 k1 thickness1 …` | Coherent stack, sensor side first. Each film has constant real index, nonnegative extinction index and thickness in nm |
| `stop z diameter`, `blades count angle` | Optional polygon inscribed in the opening, with a blade normal at the given azimuth |
| `plane z diameter medium film` | The medium on the scene side of the face. Use `-` for an uncoated surface |
| `sphere z R diameter medium film` | Signed center at local z = −R relative to the vertex |
| `asphere z R diameter medium film K A4 A6 A8 A10 A12` | Conic with curvature c = −1/R (zero for R = 0), plus even radial powers. Aᵢ is in mm to the power 1−i |
| `pose dx dy rx ry` | Whole lens shift and rotation about the rear reference vertex, sensor stays fixed |
| `group pivot_z dx dy rx ry` | Local transformation of subsequent elements about a nominal pivot. Reset with five zeros. Applied before whole-lens pose |
| `fixed`, `nominal_focal mm` | Keep authored vertex distances. A fixed afocal bench also requires a nominal focal length |
| `traversal loop` or `traversal unrolled` | Default dynamic traversal or static shape sequence. Unrolling is available for paths without internal reflections |
| `residual clearance diameter` | Add a reciprocal thin phase plate this far beyond the front bound. Supply field-independent `mode` lines below |

The sag is `c r² / (1 + sqrt(1 − (1 + K)c²r²)) + Σ Aᵢrⁱ`. Air gaps, cemented elements and mechanical clearance are prescription responsibilities. Use non-intersecting surfaces with a single accessible root. The solver bounds an asphere by the axial slab and cylinder, safeguards Newton steps and uses an analytic normal. Plane and sphere intersections have their own fast paths. Focus is the near-infinity root of the paraxial conjugate at the d line, with centered groups. Subsequent pose or decenter can move best focus. Use the spot measurements to examine this difference.

### Paths, radiometry and sampling

* `transport direct` evaluates the primary transmitted sequence with Fresnel and absorption. `geometric` is a control with unit interface transmission for valid rays.
* `transport ghosts 2` sums valid double reflections only. `ghosts 4` includes double and quadruple reflections. `combined 2 0.125` mixes primary and double-reflection paths with a proposal mass of 1/8 for ghosts. The probability controls variance. It does not dim the reflection. Use the combined image alone or add the two **disjoint linear** estimates.
* The sampler draws an independent 24-bit ticket from a pixel hash and global sample index. It uses positive probabilities over feasible index sequences and weights the selected sequence by the inverse of its actual ticket mass. It never retries a blocked ray. The aperture and sequence sampling preserve subsequent path dimensions.
* With an area proposal on a plane parallel to the sensor, the irradiance factor is `cos⁴(theta) / (z² p_A)`. A tilted pupil uses `cos_s cos_p / (distance² p_A)`. Film areas and sampling densities use the same mm convention. The standard physical proposal mixes a 17 × 17 Cartesian grid of local rectangles with a conservative projected bound. Its density includes both components even where they overlap. A missed cell in training cannot remove optical support.
* Propagation uses per-interface unpolarized **power**. The coating solver computes separate coherent complex s and p amplitudes inside each stack, reverses layer order for reverse incidence and tracks absorption. The device interpolates a wavelength and angle table. It does not transport a Jones vector through a scene or interfere different ghost paths. Optical invariance accounts for refractive changes of solid angle. Both end media are air.
* When wavelengths take different paths, the active spectrum implementation selects a primary wavelength and collapses the packet once. For wavelength-dependent coating power or absorption with common ray geometry, each lane keeps its own attenuation. A black primary lane cannot discard the other wavelengths. The pupil and path PDF factors are shared. Both initial and recycled paths follow the same rule.
* The neighboring differential rays start one actual film pixel away with the same physical pupil point, time, wavelength and path. Both initial and recycled paths use the same projection. The host specializes optical structure at kernel generation and binds coefficients in the existing calibration buffer. Standard cameras and older lenses keep their previous tracing code. Layout changes, topology, mode indices and proposal kind enter the session signature and VT preflight key.

## Author a wavefront

```text
psycles-optics 1 wavefront
thin 50 18 20
blades 9 4
pose 0 0 0 3
wavelength 550
projection -0.02 0.002
mode 4 0 0 0 -535 0 0 112
mode 3 1 1 1 360 0 0 0
mode 3 -1 1 -1 360 0 0 0
```

`thin f aperture reference` fixes the lens focal length, physical opening and **reference diameter** independently. Closing the stop samples a smaller part of the same wavefront. The last number on `pose` is tilt around +y. With a sensor point S relative to the vertex, aperture vector P and lens normal n, use s = −n·S and the normalized homogeneous direction −fS − (s − f)P. There is no division by the conjugate distance near infinity. `projection k1 k2` scales the tangential part of S by 1 + k1|H|² + k2|H|⁴ for a normalized field H.

A `mode n m field_n field_m c0 c1 c2 cf` contributes

```text
q = (reference_nm / wavelength_nm)^2 - 1
W_nm += (c0 + c1*q + c2*q*q + cf/focus_m) * Z(n,m,pupil) * Z(field_n,field_m,H)
```

The default reference is the d line. Use real unit-disk RMS normalization, positive m for cosine, negative m for sine, 0 ≤ n ≤ 12 and n−|m| even. The sensor field here is the negative physical film displacement divided by half the gate diagonal. The device generates Cartesian products and their analytic gradients. In ambient air the pupil gradient of optical length adds to the two transverse direction components. Recover the forward longitudinal component from unit length and reject evanescent directions. Piston cannot change a ray. Wavefront tilt can express a lateral spectral displacement. Use the separate radial projection for chief-ray distortion. Pupil clipping still affects flux. For the optional phase plate on a physical lens, field order must be zero.

### Calibrate on a physical prescription

From the repo root with a fresh output directory, these commands build three independent calibrations. Use the corresponding platform suffix for each executable.

```sh
mkdir fits
probe=build/bin/psycles_optical_ray_probe
for lens in Cove28 Orchard50 Linden85
do
  python -B tools/optics/fit.py "$probe" "tools/optics/lenses/$lens.lensx" "fits/$lens.lensx"
  python -B tools/optics/metrology.py "$probe" "tools/optics/lenses/$lens.lensx" "fits/$lens.lensx" "fits/$lens-holdout.json"
done
python -B tools/optics/suite.py calibrated --fits fits
```

* The direct reference integrates optical path in double precision. Training uses centered, rotationally symmetric systems with one circular stop and a connected, star-shaped pupil. It samples 21 field radii, 17 wavelengths and four focus positions. The fit models a moving pupil mask separately from exit coordinates, chief ray, through-power and OPD. Fit positions and power as separate functions. Fit optical path relative to a reference sphere using both values and slopes, with Huber reweighting. A scalar OPD alone cannot encode the full 4D transport.
* The degree-8 position, degree-6 transmission and degree-10 OPD fits are evaluated as Cartesian polynomials. The radial field solve is retained in `.npz`. The runtime bank (`PSYFIT02`) contains 65 × 49 rows of 149 floats at each of four focus values. The host interpolates focus. The generated lens names a relative `.pfit` and repeats the physical source so that stale optics, gate, aperture or out-of-range focus can be rejected. Refit after changing the glass, spacing, iris, zoom or gate. The default focus range is 1 to 100 m.
* `*-Orchard50Fit` uses the **approximate** map. Its table traffic can dominate on a GPU. Measure both cost per attempt and cost per accepted ray on your target device before choosing it for performance. `*-Orchard50Guide` uses only its pupil proposal and traces the **exact** train for every draw. The latter keeps 1/16 of the conservative area distribution and evaluates the combined area density. A mask approximation may increase variance but cannot silently delete a supported exact ray. `*-Orchard50Fixed` tests unrolled exact traversal.
* Run the same fit and metrology commands separately for [Maple65](lenses/Maple65.lensx). It is a fourth optical design held out during method development. It requires its own calibration. Holdouts test interpolation at new wavelengths, field points and focus settings. They do not establish agreement with a manufactured lens.

### Fit wavefront data from a bench

`measurements.py template.lensx measurements.npz solved.lensx --method qr` performs a joint uncertainty-weighted fit with pivoted QR. The default `--method svd` supports a relative singular value cutoff. Both solvers use double precision, column scaling, optional regularization and robust reweighting. Restrict `--terms` to the identifiable coefficients, e.g. `--terms 0` at one wavelength and focus.

Use equal-length arrays `x_mm`, `y_mm`, `field_x`, `field_y`, `nm`, `focus_m` and a Boolean `valid`. Supply one or more observables `opd_nm`, `slope_x`, `slope_y` and corresponding positive standard uncertainties `sigma_opd_nm`, `sigma_slope_x`, `sigma_slope_y`. Slopes are dimensionless derivatives with respect to physical pupil coordinates. A missing observable is not a zero. Use the same reference sphere, field origin, chief ray and pupil radius throughout. Fit piston and tilt together on masked pupils. On the right half disk, the mean of the normalized tilt 2x is 8/(3π), so a marginal projection of piston would create a false tilt.

A lab comparison would need dark and flat frames, a calibrated reticle for distortion, a pupil image at each aperture, narrowband point arrays at several signed fields and distances, through-focus stacks and an independent wavefront sensor or phase retrieval. Record actual sensor pitch, orientation, radiometry, temperature and transmission. Hold back entire settings for evaluation. The included numerical controls use designed optics and synthetic data.

## Wave optics and ghost controls

```sh
probe=build/bin/psycles_optical_ray_probe
python -B tools/optics/psf.py bench/Orchard50.lensx spot.npz --probe "$probe" --samples 384 --nm 550 --focus 2.3 --field 0.49 --azimuth 30 --phase --point
python -B tools/optics/diffraction.py bench/WaveHex.lensx hex.exr --stop 4 --step 10 --samples 384
python -B tools/optics/ghost.py "$probe" bench/pairMixed.lensx disk --attempts 262144 --width 384 --pilot 49152
```

The first command measures a local monochromatic response. The second integrates spectral PSFs in linear Rec.709 using CIE matching functions and D65, conserving flux during sensor binning. `--phase` includes coating phase on the exact prescription. The last command uses an independent pilot to allocate samples among all reflection pairs. A uniform component retains support across the launch pupil. It sends rays from a finite disk through each of the double-reflection paths independently. Camera and source directions share the double-precision surface solver but sample different domains. The disk's reference uses a circular analytic source and box pixels. Its generated USD approximation has 512 sides. Use a large independent sample count to compare image energy and centroid in each of the direct, ghost and total layers.

The physical `--point` experiment samples transverse direction cosines at the detector. For a given object point and direction, it solves for a sensor intercept by tracing the prescription, then checks the physical apertures along that ray. Let `q` be the intercept, `q0` the detector reference, `p` the transverse direction into the lens in air and `L` the optical path to the source. The phase length for the angular transform is `L + p·(q-q0)`. Its gradient with respect to p gives the displacement on the sensor. See `tests/test_optical_models.py` for an analytical parallel plate and a reciprocity check through three prescriptions.

For an ideal Lambertian point, the amplitude includes the square root of the projected solid-angle Jacobian. On parallel planes in air, take `A = ∂q_object/∂q_sensor` at fixed p. The ray transfer matrix is symplectic, so `∂p_object/∂p_sensor` at fixed object point is `A⁻ᵀ`. The density is `1/|det A|`. A singular matrix, an unresolved root or a change of orientation in the illuminated pupil invalidates this experiment. This local single-branch solver cannot certify that no disconnected branches exist.

The optional `--phase` includes coating phase, using separate scalar s and p channels. A centered FFT gives a local intensity response for each wavelength. Throughput is retained separately from the normalized PSF. The idealized port experiment below uses both `--point` and phase by default.

For comparing a prescription with its fitted equivalent, omit `--point` and `--phase`. This keeps one fixed sensor location and approximates the final path by a segment to the emitter. The geometric fit has no inter-field piston reference or complex coating phase. It replaces its reference sphere with the distance to that emitter exactly once. These two *local* PSFs measure representation error under a common approximation. Use the finite-conjugate point solve to check absolute throughput against source-side rays.

The scalar approximation assumes a local patch in air, incoherent source wavelengths, a smooth pupil mapping and no interfering reflection orders. A sharp transmission boundary, high numerical aperture or a strongly varying field needs further sampling and potentially a vector calculation. Check `opd_step_cycles`, the bounded pupil, retained detector energy and convergence as pupil resolution increases. More FFT padding changes detector pitch. It cannot repair an undersampled wavefront. Setting `--depth` changes the physical object distance. The field radius is normalized by half the gate diagonal and azimuth is in the sensor frame.

`fibers.py` demonstrates a disjoint source channel in a dark observatory. Generate the receiver with `emit`. Its two collimators have black tips. Render that USD stage through the same lens and gate, then run `collect` and `resolve`.

```sh
python -B tools/optics/fibers.py emit ports
build/bin/psycles_render_usd_scene --usd ports/seven.usda --camera /Bench/Eye --camera-model authored --enable-depth-of-field --backend fallback --scheduler wavefront-staged --spectral-mode hero4 --width 480 --height 320 --spp 128 --seed 17 --sampler pmj02bn --strict --material-purpose full --max-bounces 5 --no-nee-ris-adaptive --nee-ris-candidates 1 --gaussian-filter 1 .33333333 --out-exr seven.exr --out-png seven.png
python -B tools/optics/fibers.py collect ports "$probe" seven signal.exr 480 --samples 384 --step 10
python -B tools/optics/fibers.py resolve signal.exr seven.exr combined.exr --stage ports/seven.usda
```

The resolver checks the calibrated stage, lens, gate, sensor pitch and signal metadata. With a matching `launch.json` alongside the base EXR it can also check the recorded camera settings. For a manually rendered plate, supply the original `--stage` and verify the renderer settings separately.

Each idealized port sends light only toward the lens. It is a direct source term with its own spectrum and subpixel sensor location. It neither illuminates the room nor appears in the geometric integrator. Visibility is checked against the generated triangles. Recompute the response if the source, aperture, image size, field, camera or optics change. This is a controlled superposition experiment with known geometry. It cannot model general scene-wide diffraction or infer the phases of an arbitrary RGB image.

## Measuring performance

Run `psycles_optical_ray_bench lens.lensx fallback 28.8444102 2.3 1e9 524288 6 337` in a fresh directory with an absolute lens path. The final arguments are the diagonal, focus, stop limit, number of rays, batches and seed. The executable writes `bench.json` and `sample.f32`. It measures a primary ray **and its differentials**. Separate host setup, AST construction, shader compile, first dispatch, steady-state dispatch, the cost per attempted bundle and the cost per transmitted bundle. A high acceptance rate can increase downstream shading work at fixed spp. Compare linear error at matched wall or render time as well as fixed samples. Do not compare a cold unrolled kernel against a warm dynamic one. The optical program uses a separate cache layout for shared-geometry spectral attenuation. The benchmark also writes `packet.f32` in that specialization.

For pitch tests, append `rays 160` after the seed to select a 160-column sensor with a 3:2 aspect ratio. Use `edges 160` to include wavelengths near the calibration endpoints. Pass the same value to `audit.py --width 160` when checking the dump. The image width defaults to 4096 for ray benchmarks. This width changes differential spacing only.

The three film samples use one physical pupil point. A one-pixel offset moves the radial field coordinate by at most two divided by the image diagonal in pixels. The separation between the two offset samples is at most √2 times this bound. For a diagonal of at least `3 × (fields − 1)` pixels, at most two adjacent interpolation intervals occur, so the generated kernel can reuse the three boundary rows. It retains distinct interpolation fractions and field frames for the primary and each differential. A smaller frame uses independent interpolation. The specialization uses the full film extent, including for tiled rendering.

For a separate instrumented run append `stats` after the seed. The benchmark asks Luisa to write `optical-cost.json`. The available fields depend on the backend, driver and shader compiler. A missing field or file means no measurement. Report vendor register usage separately from any SPIR-V estimates. This profile can change compilation and bypass shader cache reads. Use a fresh directory and the default uninstrumented command for timings.

### Matched render costs

Use the calibrated stages generated above and an unused results directory. Install the OpenImageIO Python bindings for reading the multi-channel EXRs.

```sh
python -B tools/optics/compare.py build/bin/psycles_render_usd_scene calibrated/chart50-Orchard50.usda scores50 --backend fallback --width 288 --spp 144 --reference-spp 4096 --seeds 17 81 211 5609
```

The command checks that the generated entry stages agree outside the lens path. It records executable, stage and prescription hashes, CLI arguments, logs, actual sample counts, and linear EXRs. `Loop` and `Fixed` both trace exact surfaces. `Guide` changes the proposal while retaining exact tracing. `Fit` changes the optical transfer. Select a subset with `--arms Loop Fit` for stages that only have the fitted variant.

One independent pilot estimates the spp for a comparable cost, capped at four times the nominal spp. Use `--cost render_s` for sampling or `--cost wall_s` for warmed process time including scene load. The estimate cannot force equal times. Examine actual times, paired MSE × time ratios and standard errors in `scores.json`. The tests use a precomputed calibration. Account for its generation time separately if it cannot be amortized.

Two independent Loop images at the requested reference spp are averaged. A quarter of their squared difference estimates the MSE of that average under independent sampling. The report preserves both raw and corrected MSE, omitting ratios with nonpositive corrected values. Relative luminance bias uses the linear Rec.709 coefficients. It is a difference against a finite-sample estimate of the simulated lens. These comparisons do not establish agreement with a measured camera.

## Local comparison viewer

Place PNGs with a fixed view transform next to the linear EXRs. Save a manifest under the common results directory. The page only needs local files and a browser.

```json
{
  "title": "Optical bench",
  "pairs": [{
    "id": "field",
    "title": "Edge detail",
    "group": "Wide",
    "note": "Same focus, exposure and scene. Only the aspheric terms change.",
    "a": {"name":"Spherical control", "src":"sphere.png", "files":{"EXR":"sphere.exr"}},
    "b": {"name":"Cove28", "src":"wide.png", "files":{"EXR":"wide.exr"}},
    "rows": [["Field","28 mm"]],
    "crops": [["Edge",0.8,0.5,3]]
  }]
}
```

```sh
python -B tools/optics/viewer.py results/book.json results/index.html
```

Each pair must have the same pixel dimensions. Crop positions are normalized raster coordinates from the upper left, followed by zoom. Optional `reports` entries hold `title`, paragraphs in `text`, and a rectangular `table` including its header. All referenced images, EXRs and logs must be under the manifest directory. Generate a new page after changing a manifest.

Each report may also contain a `plots` list. Each plot supplies a title, the unit of its horizontal axis, strictly increasing sample locations in `x`, the vertical limits in `range`, and up to six named traces in `series`. For example, `{"title":"Sensor response","unit":"nm","x":[450,550,650],"range":[0,1],"series":[["Relative power",[0.4,0.6,0.5]]]}` defines a three-point plot. The lines connect measured points for viewing. Use the arrow keys or a pointer to inspect the actual values and the legend buttons to hide individual curves.

## Provenance and references

The example designs and procedural geometry were created for this bench. The prescriptions are illustrative simulations, with no physical production tolerances or commercial lens calibration. Dispersion and absorption data in the glass records derive from the [SCHOTT catalog at refractiveindex.info](https://github.com/polyanskiy/refractiveindex.info-database/tree/master/database/data/specs/schott/optical) under its [public domain dedication](https://github.com/polyanskiy/refractiveindex.info-database). The designs use a few catalog materials. They do not represent SCHOTT camera products.

* [SCHOTT TIE-29, Refractive Index and Dispersion](https://media.schott.com/api/public/content/aaa572afd854434fb7b3faa4bc46103f?v=c0f4fa52)
* [Byrnes, Multilayer optical calculations](https://arxiv.org/abs/1603.02720)
* [GalSim Zernike and double Zernike conventions](https://galsim-developers.github.io/GalSim/_build/html/zernike.html)
* [GalSim diffraction and optical PSFs](https://galsim-developers.github.io/GalSim/_build/html/phase_psf.html)
* [PBRT, Realistic Cameras](https://pbr-book.org/3ed-2018/Camera_Models/Realistic_Cameras)
* [Chen et al., Precomputed Lens Transport Maps](https://arxiv.org/abs/2605.04017) motivates keeping visibility, mapping and power separate. The implementation here fits polynomials and pupil tables. It uses no learned weights.
