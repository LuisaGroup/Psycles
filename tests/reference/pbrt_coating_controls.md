# Paired spectral coating checks

These checks compare the unmodified PBRT-v4 CPU BxDF library at
`b606ad9939ba076952c99e3a1a3e0a5d10f37fd9` and the independent scalar
instantiation of the Psycles production layer equations. Build
`pbrt_coating_probe` with the isolated CMake hook in `pbrt_probes.cmake`.
The runtime renderer does not link to PBRT. Use corpus tree
`30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572` as `scene_root` and pass the
actual wavelengths reported by the XYZ3 packet tests.

```sh
nm="580.4422 551.709412 447.877228"
pbrt_coating_probe --xyz3 $nm "$scene_root" 16384 317 cyan green boulangerie simple_kick > bistro.csv 2> bistro.inputs.csv
pbrt_coating_probe --xyz3 $nm "$scene_root" 16384 359 gold orb_inner orb_floor > gold_orb.csv 2> gold_orb.inputs.csv
pbrt_coating_probe --xyz3 $nm "$scene_root" 16384 409 aniso_x aniso_y gold_aniso_x gold_aniso_y > aniso.csv 2> aniso.inputs.csv
pbrt_coating_probe --xyz3 $nm "$scene_root" 16384 479 identity slab gold_identity gold_slab > slab.csv 2> slab.inputs.csv
pbrt_coating_probe --xyz3 $nm "$scene_root" 16384 499 absorbing scatter scatter_two scatter_deep > fog.csv 2> fog.inputs.csv
pbrt_coating_probe --xyz3 $nm "$scene_root" 16384 521 gold_absorbing gold_scatter gold_scatter_two gold_scatter_deep > fog_gold.csv 2> fog_gold.inputs.csv
pbrt_coating_probe --balance --xyz3 $nm "$scene_root" cyan green boulangerie simple_kick orb_inner orb_floor gold aniso_x aniso_y gold_aniso_x gold_aniso_y > balance.csv
```

## Conditions and interpretation

The Bistro constants are at source texel (1024,1024), numbering from the
top left of each 2048-square PNG. The two wood images require palette expansion.
After expanding the PNG data and decoding sRGB, use PBRT's RGBAlbedoSpectrum
at the stated three wavelengths in both solvers. This isolates the layer.
The roughness and unfiltered texel values are fixed inputs. A camera ray
can see a different filtered albedo, UV, normal and incident lighting.

| Source base color | Encoded 8-bit RGB | Authored roughness |
| --- | --- | --- |
| MASTER_Wood_Painted_Cyan | 165, 195, 206 | 0.03 |
| MASTER_Wood_Painted_Green | 140, 139, 140 | 0.5 |
| MASTER_Boulangerie | 231, 121, 82 | 0.05 |

Gold uses the original Au eta and k spectra from `killeroos/spds`, interface
roughness 0.02 and substrate roughness 0.002. Its bare comparison removes
the coat, keeps both substrate axes, and restores the metal's relative
optical constants in air. Both solvers remap roughness with sqrt exactly
once. The SIMPLE KICK and orb controls use the authored constants. The
floor is the bright endpoint of the checker texture. Other rows exercise
rotated anisotropy, unit IOR, optical thickness 0.35 and colored scattering
with g = 0.34 and 2, 10 or 32 maximum internal events. The multiple scattering
here is the physical walk *between* interfaces and through the participating
layer. Bare GGX lobes are single-scatter in all controls.

Each observation is a mean of three unit-incident spectral radiances.
These are dimensionless reflectance ratios under unit white illumination.
The averages do not include a film response or photometric weighting.
`bare`, `coated` and difference `gain` use sampled projected weight / PDF.
`top` and `inside` separate the immediate reflection and the paths entering
the coat. `hemi` integrates the explicit projected BSDF over a uniform
hemisphere. `proxy` integrates the estimated MIS density, which need not
be normalized for LayeredBxDF. A disk of angular radius atan(150/800) is
centered on the mirror direction or offset by 20 degrees. `disk` and
`hit` use independent light and BSDF samples. `power` combines them with
the directional MIS density. Never use the internal walk probability as
a density on the external hemisphere.

Paired standard errors include covariance from identical outer random draws.
Different layer walks have different local random streams. Radiance and
importance modes use common samples, so they are correlated. A single large
standardized residual among thousands of correlated quantities is insufficient
to infer a directional bias. Inspect the absolute residual, standard errors
and repeat with independent seeds. Sharp lobe hemispherical estimates may
be substantially noisier than the disk comparisons.

## Exit density audit

The two inner directions of a reciprocal refraction pair are w toward the
exit and −w back into the layer. The exterior direction is d. A substrate
or phase sample has density p per unit internal solid angle. The competing
transmission sample drawn from d has density q = PDF(d,−w,transmission).
PBRT-v4 `src/pbrt/bxdfs.h` lines 571–592 and 619–643 use the forward exit
density r = PDF(−w,d,transmission) in the second power term. That density
is per unit external solid angle. Production compatibility follows this
choice. In `--balance`, the ratio of the two conditional transmission
densities is checked against the GGX visible-normal and Snell Jacobians,

    q / r = eta² × abs(w.z / d.z) × G1(d) / G1(w).

The unmodified PBRT dielectric PDF permits both lobes in the reference
adapter. Divide by 1−F to recover each conditional density. Compare the
result to each local transmission-only PDF. At the Killeroo gold normal
pair, p ≈ 39.7887, q ≈ 143.2395 and r ≈ 63.6620. Combining weights as
q²/(q²+p²) + p²/(p²+r²) gives ≈ 1.20927 for this pair. Combining both
proposals in the internal solid angle instead gives exactly one. This
pairwise value does not specify a film exposure.

A separate *test-only* control can be built without changing any renderer.
Copy `include/psycles/render/integrators/transport/surface/lobes/layered.h` to a scratch include tree,
and prepend the scratch include directory to the coating probe's include
path. In `connect`, change only the second competitor
`mis(proposal,e.pdf)` to
`mis(proposal,S::glass_eval(d,-w,p.top,p.eta,!radiance,Branch::transmission).pdf)`.
Keep e.value, the sample, the attenuation and the outer directional PDF.
Re-run with identical seeds. Both official columns and the local sample,
bare, top, inside, hit and proxy values should stay unchanged. The explicit
integrals may change. This control intentionally differs from upstream.
The production library, production headers and optical constants stay
untouched.
