# Gallery render notes

[Back to the gallery](../README.md#render-gallery)

All seven frames were rendered with Psycles on a single AMD Radeon RX 9070 XT (16 GiB) using Vulkan and the staged wavefront scheduler. The table gives the original film size. The README uses smaller JPEGs at the same aspect ratio. Sampling measures the render loop. Wall time includes scene preparation, compilation, rendering and output in the measured invocation. Export, prior asset preparation and the gallery display transform are outside the timer.

| Scene | Film | Sampling (s) | Wall (s) | View EV |
| --- | ---: | ---: | ---: | ---: |
| Moana Island Scene | 4096 × 1716 | 2,036.14 | 2,222.90 | 0 |
| Jungle Ruins | 4096 × 2304 | 1,338.83 | 1,414.66 | -3 |
| Netflix Animation Studios ALab | 4096 × 2731 | 429.93 | 475.16 | 0 |
| OpenPBR Shader Playground | 3840 × 2160 | 301.30 | 413.01 | 0 |
| da Vinci’s Workshop | 3840 × 2160 | 2,318.09 | 2,440.95 | -9.5 |
| Watercolor | 4096 × 3072 | 589.01 | 778.32 | 0 |
| Camera at Dusk | 3840 × 2560 | 8,004.99 | 8,013.83 | +1.0761 |

Camera at Dusk reached 65,536 spp. Each other frame reached 1,024 spp. These runs used different builds, settings, scenes and cache states. For a comparison that changes a single budget setting see the [VT measurements](vt-benchmark.md).

## Subdivision

The USD renderer supports end-to-end adaptive Catmull–Clark subdivision. OpenSubdiv evaluates the limit surface with matching edge samples between adjacent faces. The camera and all placements of a shared mesh determine the refinement rates. A pixel target controls visible detail. Offscreen faces keep a configurable rate so reflections and shadows still see the mesh.

`--subdiv-level adaptive --subdiv-pixel-error 0.25 --subdiv-offscreen auto --enable-displacement`

The adaptive path preserves separate refinement for point-instancer prototypes and faces that need the original Ptex or displacement parameterization. The pixel threshold is a target. The `auto` setting alone chooses uniform levels per mesh, which can include level zero. It is the default in the USD CLI for this revision.

| Scene | How this frame was tessellated |
| --- | --- |
| Moana | Adaptive, 0.25 px. 35,023 meshes produced 48,274,939 triangles on the adaptive path. Displacement enabled. |
| Jungle Ruins | Evaluated Blender geometry. All 137 exported meshes had adaptive subdivision off. |
| ALab | Adaptive, 0.25 px. 3,424 meshes produced 12,328,934 triangles on the adaptive path. Displacement enabled. |
| OpenPBR | USD `auto` from the renderer defaults. Uniform levels per mesh. |
| da Vinci | USD `auto` selected explicitly. Uniform levels per mesh. |
| Watercolor | Four displaced PLY shapes refine their longest edges at 0.25, 0.25, 0.05 and 0.025 world units. |
| Camera at Dusk | USD default (`auto`). The shot contains 18 placements of 15 geometries and 8,489,409 logical triangles. |

## Memory and scheduling

| Frame | Renderer VRAM (GiB) | OS process (GiB) | Board (GiB) | Host RSS (GiB) | Path capacity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Moana | 11.53 | — | 14.47 | 49.21 | 131,072 |
| Jungle Ruins | 9.32 | — | 13.66 | 27.59 | 524,288 |
| ALab | 10.27 | — | — | 17.44 | 786,432 |
| OpenPBR | 10.15 | — | — | 23.86 | 1,048,576 |
| da Vinci | 12.33 | — | — | 70.31 | 131,072 |
| Watercolor | 8.35 | 8.44 | 12.92 | 14.08 | 262,144 |
| Camera at Dusk | 9.77 | 9.85 | 13.91 | 9.89 | 524,288 |

The README uses the renderer’s peak device-local usage for each process. The OS process column is a separate Windows counter. Board usage includes other applications. Peaks are sampled independently and can occur at different times. A dash means no matching counter was recorded. Host RSS is the process working set. Path capacity is the number of staged wavefront path states.

| Frame | VT budget (MiB) | Atlas (MiB) | VT device (MiB) | BLAS budget (MiB) | VT reloads | VT evictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Moana | 1,024 | 1,024.00 | 1,441.33 | 1,536 | 292,466 | 321,989 |
| Jungle Ruins | 1,152 | 1,154.25 | 1,162.68 | 1,280 | 825,958 | 829,062 |
| ALab | 3,584 | 3,543.50 | 4,012.96 | 1,536 | 0 | 0 |
| OpenPBR | 2,048 | 2,048.00 | 2,058.85 | 1,536 | 0 | 0 |
| da Vinci | 1,024 | 1,020.50 | 1,327.88 | 1,536 | 2,708,584 | 2,849,146 |
| Watercolor | auto 2,602 | 2,602.00 | 2,604.33 | 4,096 | 0 | 0 |
| Camera at Dusk | 7,680 | 7,680.00 | 7,687.15 | 4,096 | 23,070,078 | 23,152,250 |

VT and acceleration budgets are separate from measured VRAM. Device VT includes allocations beyond the atlas. Older builds could round atlas rows above the requested budget, as in Jungle Ruins. All shown runs recorded zero BLAS evictions.

## Display pipeline

For every frame, read the linear Rec.709 RGB channels of `ViewLayer.Combined` from the EXR. Apply the exposure in the table, then use the **AgX** view for the **sRGB** display in Blender 5.3.1’s OpenColorIO configuration with no creative look. Downsampling uses Lanczos3. The EXRs are unchanged. The renderer’s own preview PNG may use a different transform.

To recreate the display step at 0 EV, run the following with OpenImageIO and the full Blender config directory available. Replace `1` after `--mulc` with `2^EV` evaluated as a number for other exposures.

```sh
oiiotool --noautocc --colorconfig /path/to/config.ocio input.exr \
  --ch R=ViewLayer.Combined.R,G=ViewLayer.Combined.G,B=ViewLayer.Combined.B \
  --iscolorspace "Linear Rec.709" --mulc 1 \
  --ociodisplay:from="Linear Rec.709" sRGB AgX -d uint8 -o display.png
```

## Moana Island Scene

[Original scene](https://www.disneyanimation.com/resources/moana-island-scene/) · [Dataset terms](https://media.disneyanimation.com/uploads/production/data_set_asset/4/asset/License.txt)

Moana Island Scene Copyright 2017-2022 Disney Enterprises, Inc. All rights reserved.

The `shotCam` run kept off-camera geometry, original nested prototypes, curves, VDB volumes and Ptex. The instance partition held 39,446,121 records. It used adaptive subdivision at 0.25 pixel error, automatic offscreen subdivision and displacement. The fixed VT and acceleration cache budgets were 1,024 and 1,536 MiB. The XYZ3 path tracer used a depth limit of 16 with up to eight volume bounces.

A local USD layer enabled `en_SUN_refract` at intensity 1 as a photon-only light. `sun_quad_llc` remained in ordinary lighting. The caustic pass used 2,097,152 photons, a surface radius of 0.065 and a volume radius of 0.25. The two caustic passes are already in Combined. This is a rendering test with a light override.

## Jungle Ruins

[Original scene and Blender package](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Cristiano Siqueira created Jungle Ruins 1.0b with artistic support from Charlene Teets. The run used the evaluated Blender scene from `JungleRuins_Main.blend`, a custom 50 mm aerial camera focused at 240 scene units and an exaggerated 3.2-unit pupil for depth of field. The variant changed the procedural sky and solar direction. VT was 1,152 MiB and the disk-backed acceleration cache was 1,280 MiB.

The supplied citation is Cristiano Siqueira, Charlene Teets, Sebastian Herholz, Anton Sochenov and Anton Kaplanyan, [Intel Sample Library](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html), 2024.

## OpenPBR Shader Playground

[Original scene](https://dpel.aswf.io/openpbr-shader-playground/) · [Asset terms](https://dpel.aswf.io/openpbr-shader-playground/openpbr-shader-playground-license/)

OpenPBR Shader Playground Copyright 2024 Adobe. All rights reserved.

The USD stage uses the `/renderCams/renderCam_mainCU` camera at frame 0, 35 mm and f/2.8. The experimental composition removes the inner connected shell of the bottle and keeps the outer two-sided thin sheet. It sets `/World/Looks/stars.inputs:emission_luminance` to 0.5. Both edits live in USD overrides. The material model is unchanged. This build used the Psycles MaterialX reader for the referenced networks. USD emitted file-format warnings for the external MaterialX references. The star probe confirmed that the OpenPBR terminal received the 0.5 override. The remaining networks have only partial validation. This run used 24 bounces, BC textures, 2,048 MiB VT and 1,536 MiB OOC.

## Netflix Animation Studios ALab

[Original scene](https://dpel.aswf.io/alab/) · [Asset terms](https://dpel.aswf.io/alab/alab-license/)

Netflix Animation Studios ALab Copyright 2025 Netflix, Inc. All rights reserved.

The `camera01` view uses frame 1004 of the v2.3.0 scene with 4K maps and the supplied baked procedurals. It loads full material bindings, displacement, Ptex and 4,192,130 stored curves. Untagged EXR color textures are interpreted as ACEScg. The output is linear Rec.709. The run used 16 bounces, BC textures, 3,584 MiB VT and 1,536 MiB OOC.

## da Vinci’s Workshop

[Original scene and documentation](https://docs.omniverse.nvidia.com/usd/latest/usd_content_samples/davinci_workshop.html) · NVIDIA · [License for this image](images/licenses/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf)

This rendering of [da Vinci’s Workshop](images/davinci-workshop.jpg) is for noncommercial research and evaluation only. The [NVIDIA License](images/licenses/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf) from the original dataset applies to this image. The repository contains no NVIDIA scene assets.

A separate camera layer over `rt_010_base.usda` supplies `/Maker`, a 34 mm f/4 view at time code 14,000. The run used the render materials through the USD/MDL frontend with eight bounces, BC textures, 1,024 MiB VT and 1,536 MiB OOC. Psycles translates a subset of MDL. The loader reported two unsupported `lambert1MDL` terminals on pigment shells and seven incomplete material partitions on the armor. Unassigned faces use their parent material. The effect of those warnings on this view is unmeasured.

## Watercolor

The 4096 × 3072 image uses four serial 2048 × 1536 windows of the same camera with uncompressed VT. Each process ran the full 1,024 samples per pixel. Sampling is summed over the four windows. Total time runs from the first launch through the merged linear EXR and includes the intervening checks. Peak VRAM is the largest device reading across those runs. The assembled EXR matches the 18 channels of every source window exactly.

[Original camera and scene](https://github.com/mmp/pbrt-v4-scenes/blob/30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572/watercolor/camera-1.pbrt) · [Source and attribution](https://github.com/mmp/pbrt-v4-scenes#watercolor) · [CC BY-ND 2.0](https://creativecommons.org/licenses/by-nd/2.0/)

[Angelo Ferretti](https://www.lucydreams.it) created *Watercolor*. Psycles rendered the original, unmodified scene with the authored camera at 4096 × 3072 instead of 1920 × 1440. The JPEG uses the same 4:3 aspect ratio and the AgX display transform at 0 EV. The full `camera-1` view uses the authored depth of 15 and requests GBuffer output. Only the beauty image is shown. Psycles writes position, geometric and shading normals, and albedo. UVs, depth gradients and variance are absent from this GBuffer. The renderer triangulates bilinear patches, uses the native displacement resolution and samples the equal-area portal source directly. The displacement and portal resampling can differ from PBRT. The image shows the complete camera frame, with no crop, scene edits or retouching.

The [PBRT scene revision](https://github.com/mmp/pbrt-v4-scenes/tree/30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572) is pinned. Psycles used XYZ3, Gaussian filtering, seed 17, `--multi-ggx`, automatic VT, 4,096 MiB OOC and `--frame-capacity 262144 --adaptive-capacity`. Psycles substituted tabulated Sobol for the requested Halton sampler. This image is a Psycles render. No official reference pixels are included.

## Camera at Dusk

[LuisaRenderScenes Camera](https://github.com/LuisaGroup/LuisaRenderScenes#camera) · [Poly Haven asset terms (CC0)](https://polyhaven.com/license) · [Camera setup](using-psycles.md#camera-models)

The rangefinder, wood and sky come from Poly Haven’s [Camera 01](https://polyhaven.com/a/Camera_01), [Weathered Brown Planks](https://polyhaven.com/a/weathered_brown_planks) and [Kiara 1 Dawn](https://polyhaven.com/a/kiara_1_dawn). This USD adaptation adds [Lantern 01](https://polyhaven.com/a/Lantern_01), [Fisherman’s Hat](https://polyhaven.com/a/fishermans_hat), a red shutter button, longer boards and a string of lights. The flame mesh emits light. A separate point source lights the frame of the lantern and excludes the glass from its light and shadow links. The glass has solid walls, white transmission, gold-tinted reflection and an Abbe number of 60.

**Optics.** The camera focuses on the lens lettering at 0.931 m. It uses a 24 × 16 mm sensor and a 50 mm f/1.2 design based on [example 3 of US4364643A](https://patents.google.com/patent/US4364643A/en) and the [optical bench reconstruction](https://www.photonstophotos.net/GeneralTopics/Lenses/OpticalBench/Data/US004364643_Example03P.txt). Rays pass through 13 refracting surfaces and a 26.827 mm physical stop. The spectral camera samples a single hero wavelength for dispersion and keeps the sensor fixed. Aperture clipping shapes the off-axis highlights. This run uses no internal lens reflections, radiance clamp or denoiser. The AgX display multiplier of 2.10837 compensates for the measured central throughput.

**Run.** The measured frame comes from the camera development build. The USD renderer used the full material bindings, Hero4, PMJ02BN, seed 17, a Gaussian filter (radius 1 px, σ = 1/3 px), 14 bounces and a separate limit of 16 transparent bounces. It kept full-resolution uncompressed texture pages and used a disk-backed geometry cache. The film covered 12 windows of 1280 × 640 pixels in a single process. Every pixel received 65,536 samples, for a total of 644,245,094,400 camera samples. The fixed atlas was smaller than the 9,794 MiB needed for every texture page. The reported reloads are included in sampling time.

The source assets and licenses remain with their respective owners. The repository’s source license does not grant rights to the scene assets or images. Credits do not imply endorsement.
