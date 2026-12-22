# OpenPBR thin dielectric sheets

The USD frontend exposes a scattering control for the thin dielectric lobes of
MaterialX OpenPBR Surface. For example, these commands select the default
model and the single-scattering control.

```sh
psycles_render_usd_scene --usd scene.usda --camera /Camera --openpbr-thin-scatter multi
psycles_render_usd_scene --usd scene.usda --camera /Camera --openpbr-thin-scatter single
```

| Option | Base reflection and transmission |
| --- | --- |
| `multi` | Use the dielectric energy estimate from the GGX tables. Reflection scales the GGX lobe. Transmission adds a cosine lobe and samples the combined PDF. |
| `single` | Evaluate just the single-scattering GGX lobes. A rough surface can lose energy in this mode. |
| `cycles` | Apply the legacy Cycles mirror energy compensation on both sides. This isolates the compensation while retaining the OpenPBR interface and roughness. |

For the native APIs set `open_pbr_thin_scattering` on the USD import
options, or choose the Principled node property `ThinWallScattering`
(`MULTI`, `SINGLE`, `CYCLES`). The default property `AUTO` selects `MULTI` for
`LayerModel=OPENPBR` and preserves the Cycles default for other Principled
nodes. A material set using a single model specializes the shader at
recording time. Mixed sets select the mode from the closure instruction.
The control leaves coat, fuzz, opacity and path bounce limits unchanged.

## Material interpretation

Each hit on a thin wall represents an entire two-sided sheet. An inner and
outer shell can therefore produce four sheet interactions on a straight
ray. Geometry opacity controls presence at each interaction. The transmitted
color gives the absorption tint at normal incidence. The thin dielectric
does not create a bulk medium from transmission depth or scatter. A thin
subsurface lobe separately splits diffuse energy between hemispheres.

The smooth untinted window with equal exterior media has reflectance
`2 F / (1 + F)` for interface Fresnel reflectance `F`. The OpenPBR sheet
path without an active interference film follows the
[Adobe BSDF](https://github.com/adobe/openpbr-bsdf/blob/38f6f0dbb012a09e7778ff133bdafbb38aac127c/impl/openpbr_bsdf.h)
approximation that applies the transmission dye to the transmitted
component. The [OpenPBR thin-wall model](https://academysoftwarefoundation.github.io/OpenPBR/#model/thin-walledmode)
also describes summing the internal reflections with absorption. That
exact smooth solution can return less reflected light in absorbed color
channels. The rough lobe energy estimate in Psycles uses the existing
Cycles tables and can differ from Adobe's multiple-scattering lobe.

## Reproduction

Run `python tests/test_usd_openpbr_sheet.py path/to/psycles_render_usd_scene --backend vk`
with NumPy and OpenImageIO. The script generates a unit directional light
and an orthographic camera. It checks projected single-scatter GGX values,
the compensation ordering for this high-roughness fixture, the implicit
default, transmission tint and invariance to bulk medium parameters.
The usual thin-wall and microfacet scattering tests cover mixed instructions,
sample and evaluation PDFs, and spectral paths.
