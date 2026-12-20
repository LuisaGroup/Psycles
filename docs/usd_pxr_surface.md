# RenderMan surface inputs in the USD frontend

Psycles reads a selected `ri` surface terminal directly from USD. The
translation evaluates the supported lobes with the shared SVM closures.
It does not run RenderMan or apply photon intensity calibration.

## Glass and diffuse transmission

For a dielectric interface, glass uses `glassIor`, `glassRoughness` and
the shading normal. For Fresnel reflectance `F` the relative weights are

- `reflectionGain * F` on reflection
- `refractionGain * refractionColor * (1 - F)` on transmission

The two multipliers act independently. A missing reflection gain with
active refraction defaults to one for compatibility. A connected gain
or tint is evaluated before BSDF sampling. `thinShadow` permits a
straight shadow path tinted by the refraction weight. Explicitly set
it to zero to isolate refracted paths in a lighting control.

`diffuseGain` scales front diffuse color. Double-sided diffuse can
supply its own back color via `diffuseBackUseDiffuseColor` and
`diffuseBackColor`. When `diffuseDoubleSided` is enabled,
`diffuseTransmitGain * diffuseTransmitColor` adds a separate translucent
closure. The color includes upstream corrections. Explicit gains can
yield a total above one. This mapping does not normalize the lobes
into a convex mixture. Closure selection probabilities still sum to one.

These rules follow the documented [glass controls](https://renderman.atlassian.net/wiki/spaces/REN28/pages/1390218840/Glass%2BParameters)
and [diffuse controls](https://renderman.atlassian.net/wiki/spaces/REN28/pages/1390218268/Diffuse%2BParameters).
The opaque specular and coat mapping is an approximation. The frontend
does not reproduce every layered or multiple-scattering feature of
PxrSurface. The tests measure analytic responses and do not establish
pixel parity with PRMan.

## Checking the translation

Run `python tests/test_usd_pxr_surface.py path/to/psycles_render_usd_scene --backend vk`.
Use `--out` with a fresh folder to retain the layers, logs and linear EXRs.
The first set of controls uses opposing red and cyan emitters with one
bounce and thin shadows disabled. A second set checks both surface and
volume caustic passes with one or two transmissions across the interface.
Halving transmission gain should scale the two cases by one half and
one quarter respectively.
