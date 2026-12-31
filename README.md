# Psycles

**A spectral renderer for scenes larger than VRAM.** Psycles combines virtual texturing (VT), out-of-core geometry (OOC) and end-to-end adaptive subdivision on a single GPU. Built on [LuisaCompute](https://github.com/LuisaGroup/LuisaCompute), it reads Blender, OpenUSD, PBRT-v4 and [Smaray scenes](docs/smaray.md).

[Get started](docs/using-psycles.md) · [Build](BUILD.md) · [Gallery](#render-gallery) · [Benchmarks](docs/vt-benchmark.md)

[![Moana Island Scene](docs/images/moana-island-scene-preview.jpg)](docs/images/moana-island-scene.jpg)

**Moana Island Scene** · [Original scene](https://www.disneyanimation.com/resources/moana-island-scene/) · 4096 × 1716 · 1,024 spp · USD / Ptex · Adaptive subdiv (0.25 px) + displacement<br>
**33m 56s render · 37m 03s total · 11.53 GiB VRAM** · One Radeon RX 9070 XT (16 GiB)

- **Full-scene detail.** The island keeps 39.4 million partitioned instances, 6.94 million curves and off-camera geometry. [Adaptive Catmull–Clark subdivision](docs/render-gallery.md#subdivision) takes USD control cages through limit-surface evaluation and Ptex displacement.
- **Automatic residency.** On [Bistro at 2K and 64 spp](docs/vt-benchmark.md), automatic VT sizing eliminated 32 million page reloads and cut sampling from 88.59 s to 12.60 s versus a 1 GiB cap. [Film tiling](docs/using-psycles.md#rendering-in-one-process) reuses one compiled scene, path queue and texture cache across windows.
- **Physical cameras.** Choose a thin lens, Classic 3DE distortion or a [compound lens](docs/using-psycles.md#camera-models). Trace wavelengths through individual glass surfaces and the aperture stop to capture dispersion, vignetting and out-of-focus highlights.
- **Materials and light transport.** An extended Cycles SVM evaluates Principled, OpenPBR and PBRT materials. Combine Sobol sampling, light trees and multiple importance sampling. Resolve caustics with manifold sampling or [progressive photon mapping on surfaces and in volumes](docs/sppm.md).

Moana Island Scene Copyright 2017-2022 Disney Enterprises, Inc. All rights reserved. [Scene terms](https://media.disneyanimation.com/uploads/production/data_set_asset/4/asset/License.txt)

## Render gallery

**4K · AgX · Vulkan · One RX 9070 XT**<br>
Total time includes initialization and image output. VRAM shows the renderer’s peak local memory. [Settings, scene edits and credits](docs/render-gallery.md)

| | |
| :---: | :---: |
| [![da Vinci’s Workshop](docs/images/davinci-workshop.jpg)](docs/images/davinci-workshop.jpg) | [![Jungle Ruins](docs/images/jungle-ruins.jpg)](docs/images/jungle-ruins.jpg) |
| **da Vinci’s Workshop** · [Original scene](https://docs.omniverse.nvidia.com/usd/latest/usd_content_samples/davinci_workshop.html)<br>3840 × 2160 · 1,024 spp · USD / MDL · Auto subdiv<br>38m 38s render · 40m 41s total · 12.33 GiB VRAM<br>NVIDIA · [Research and evaluation only](docs/images/licenses/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf) | **Jungle Ruins** · [Original scene](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html)<br>4096 × 2304 · 1,024 spp · Blender · Subdiv as exported<br>22m 19s render · 23m 35s total · 9.32 GiB VRAM<br>Cristiano Siqueira, with artistic support from Charlene Teets · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [![Netflix Animation Studios ALab](docs/images/alab.jpg)](docs/images/alab.jpg) | [![OpenPBR Shader Playground](docs/images/openpbr-shader-playground.jpg)](docs/images/openpbr-shader-playground.jpg) |
| **Netflix Animation Studios ALab** · [Original scene](https://dpel.aswf.io/alab/)<br>4096 × 2731 · 1,024 spp · USD · Adaptive subdiv (0.25 px) + displacement<br>7m 10s render · 7m 55s total · 10.27 GiB VRAM<br>Netflix Animation Studios ALab Copyright 2025 Netflix, Inc. All rights reserved. | **OpenPBR Shader Playground** · [Original scene](https://dpel.aswf.io/openpbr-shader-playground/)<br>3840 × 2160 · 1,024 spp · USD / MaterialX · Auto subdiv<br>5m 01s render · 6m 53s total · 10.15 GiB VRAM<br>OpenPBR Shader Playground Copyright 2024 Adobe. All rights reserved. |
| [![Watercolor](docs/images/watercolor.jpg)](docs/images/watercolor.jpg) | [![Camera at Dusk](docs/images/camera-at-dusk.jpg)](docs/images/camera-at-dusk.jpg) |
| **Watercolor** · [Original scene](https://github.com/mmp/pbrt-v4-scenes/blob/30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572/watercolor/camera-1.pbrt)<br>4096 × 3072 · 1,024 spp · PBRT-v4 · Edge subdivision + displacement<br>9m 49s render · 12m 58s total · 8.35 GiB VRAM<br>Angelo Ferretti · [CC BY-ND 2.0](https://creativecommons.org/licenses/by-nd/2.0/) | **Camera at Dusk** · [Original scene](https://github.com/LuisaGroup/LuisaRenderScenes#camera)<br>3840 × 2560 · 65,536 spp · USD / MaterialX · Auto subdiv<br>2h 13m 25s render · 2h 13m 34s total · 9.77 GiB VRAM<br>[50 mm f/1.2 · Spectral dispersion](docs/render-gallery.md#camera-at-dusk) · [Poly Haven CC0 assets](https://polyhaven.com/license) |

### Procedural scenes

Self-contained Blender 5.3 scene generators included in this repository. [Generator scripts and render notes](tests/scenes/README.md)

| | |
| :---: | :---: |
| [![Harmonia](docs/images/harmonia.jpg)](tests/scenes/harmonia.png) | [![Assam](docs/images/assam.jpg)](tests/scenes/assam.png) |
| **Harmonia** · [Generator](tests/scenes/generate_harmonia_scene.py)<br>3000 × 2000 · 128 spp · Blender (procedural)<br>Stained-glass vault · MNEE caustics · Scattering haze · Alabaster<br>AgX High Contrast · Denoised · [MIT license](LICENSE) | **Assam** · [Generator](tests/scenes/generate_assam_scene.py)<br>3000 × 2000 · 2,048 spp · Blender + C++20 citrus packer<br>[Orchard50](tools/optics/lenses/Orchard50.lensx) 50 mm compound lens · Volumetric tea · [Teacup close-up](tests/scenes/assam_tea.png)<br>AgX Medium High Contrast · OIDN 3 · [MIT license](LICENSE) |

[Architecture](docs/architecture.md) · [Cycles compatibility](docs/cycles-compatibility.md) · [Contributing](DEVELOP.md) · [MIT source license](LICENSE)

Third-party scene images have [separate terms](docs/render-gallery.md). No endorsement is implied.
