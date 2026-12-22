# PBRT coating and dielectric controls

The programs below are optional test targets. The native importer and renderer
have no PBRT library dependency. Build the oracle against unmodified PBRT
`b606ad9939ba076952c99e3a1a3e0a5d10f37fd9` using the CMake hook in
`tests/reference/pbrt_probes.cmake`. Use scene tree
`30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572` for the examples.
Each command writes evidence in the current directory. Use separate empty
directories when collecting more than one run.

## Reference events

The trace adapter wraps the actual interfaces inside PBRT's LayeredBxDF.
It records recursive Sample_f calls, their random variates, modes, permitted
branches, projected weights, densities and delta markers. It compares the
result to the upstream unwrapped call. The control replays each recorded
interface through the scalar implementation of the Psycles closures.
The outer layer statistics compare independent internal walks. They need
statistical agreement, since the two renderers use different local RNGs.

```sh
pbrt_layer_events_probe --xyz3 580.4422 551.709412 447.877228 "$SCENES" gold 32768
pbrt_layer_events_probe --xyz3 580.4422 551.709412 447.877228 "$SCENES" inner 8192 --direct
pbrt_layer_events_probe --xyz3 580.4422 551.709412 447.877228 "$SCENES" gold 1536 --limits 1.5
```

Use `gold`, `inner`, `checker`, `black` or `logo` for the layered controls.
Use `glass` with `--direct` to test the outer dielectric, including reciprocal
IOR and transmitted directions from either side. The limits sweep accepts
1, 1.05 and 1.5 and explicitly sets alpha after the usual roughness remap.
The sweep includes values immediately above and below the smooth boundary,
a diffuse base and both smooth and rough conductors. In `boundary.csv`
base = −1 denotes diffuse. The mass column averages the discrete sample
density over all draws, with zero assigned to the continuous events.
The delta column is the observed probability of a discrete event.
The separate continuous PDF of the coated stack can be nonzero even when
the evaluated value is zero, due to the additive uniform term in the
upstream directional MIS estimate.

## Compiled shader replay

```sh
psycles_pbrt_material_tests --dump-coated-svm "$SCENES/killeroos/killeroo-coated-gold.pbrt" "$OUT/gold"
psycles_pbrt_material_tests --dump-coated-svm "$SCENES/lte-orb/lte-orb-rough-glass.pbrt" "$OUT/orb"
psycles_luisa_scattering_packets_tests fallback --xyz3-layer "$OUT/gold/layer_0.bin"
psycles_luisa_scattering_packets_tests fallback --xyz3-direct "$OUT/orb/layer_1.bin"
psycles_luisa_scattering_packets_tests fallback --xyz3-frame "$OUT/orb/layer_3.bin"
psycles_luisa_scattering_packets_tests fallback --xyz3-direct "$OUT/orb/layer_0.bin" 0.8
```

The binary test input contains only the compiler payload and any optical
tables. Use captures generated locally with the corresponding build.
The importer prints the material name with each index. For the pinned
orb scene, 0 is BackGroundMat, 1 is InnerMat, 2 is LTELogo and 3 is OuterMat.
For BackGroundMat supply 0 or 0.8 as an explicit post-texture stack endpoint.
This separates material response from image filtering, UVs and camera rays.
The probe uses the production dispatcher at a fixed XYZ3 triplet from
stratum coordinate .43 and first hero channel. Values are equal-weight
averages of three spectral samples. This test does not apply film response.

## Angular tests

The direct controls condition on a single unoccluded emitter with unit spectrum.
They use common area samples in both renderers. Disk proposals use a half-degree
radius or the angular radius atan(150/800) of the gold key at the origin.
The larger disk moves off-axis by 20 and 45 degrees. The panel uses the
authored orb camera and area vertices with a floor probe at (0, 0, −.2).
These isolate angular response. They omit the production light-selection
distribution, shadows and geometric path history.

`direct.csv` reports BSDF f, f times incident projected cosine, the explicit
directional density, light density and conditional direct terms. Its hit
column is the complement evaluated with light samples. In `combined.csv`
the BSDF term uses an independently sampled BSDF path. Compare the resulting
sum to the corresponding reference sum. Power weights match Psycles and PBRT
CPU path in vacuum. The balance columns also cover PBRT volpath in vacuum.
Each row reports standard errors, not a deterministic per-pixel tolerance.

The frame test rotates the entire setup. It calls the same shader's evaluator
again at its sampled world direction. The layer's direction hash depends on
floating-point bits, so round trips through the material frame can change
the stochastic MIS PDF. Compare the change in conditional MIS contribution
and its paired standard error. The continuous PDF is distinct from an
internal path-space density. Never use the latter for directional MIS.

Run the angular comparison with Python 3.10 or newer, using an independent
directory for each call. Match the model and use 8192 directions per set
on both sides. Include `--glass` for the outer dielectric and
`--tilted` for the rotated frame.

```sh
python tests/reference/check_pbrt_layer_angular.py --reference "$ORACLE" --shader "$DEVICE"
```

The gate uses six combined standard errors and the explicit arithmetic
allowances documented in the script. The logged rows retain the original
discrepancies. This checks one conditional emitter at a time, without making
a convergence claim about the full scene.
