# Procedural Blender scenes

Run the generators from the repository root with Blender 5.3. Each command
writes a self-contained `scene.blend` in its output directory. The scripts
build all meshes and materials locally, including the glass and the lights.

```sh
blender -b --factory-startup --python-exit-code 1 -P tests/scenes/generate_harmonia_scene.py -- outputs/harmonia
blender -b --factory-startup --python-exit-code 1 -P tests/scenes/generate_assam_scene.py -- outputs/assam
blender -b --factory-startup --python-exit-code 1 -P tests/scenes/generate_assam_scene.py -- outputs/tea --camera 08
```

Assam needs CMake 3.20 or later and a C++20 compiler on the build machine.
The generator builds [the citrus packer](assam/pack.cpp) in a temporary
directory. It packs whole segments before cutting a 6.93 mm slice.
Hidden collections retain both stages for inspection. The saved scene
opens without the compiler or the temporary files.

Both scripts default to camera `01`. Use `--camera` to select another
view at generation time. Harmonia provides four cameras and Assam eight.
To export the active camera and scene for Psycles, run

```sh
blender -b outputs/assam/scene.blend --python-exit-code 1 -P tools/export_psycles_scene.py -- outputs/assam/bundle
```

## Psycles previews

| Scene | Camera | Image | Samples per pixel |
| --- | --- | --- | ---: |
| [Harmonia](generate_harmonia_scene.py) | 01 · Central aisle | [3000 × 2000](harmonia.png) | 128 |
| [Assam](generate_assam_scene.py) | 01 · Still life | [3000 × 2000](assam.png) | 2048 |
| Assam | 08 · Glass teacup | [2160 × 1440](assam_tea.png) | 3072 |

Harmonia uses a curved stained-glass vault, MNEE caustics on the steps,
scattering haze and translucent alabaster. Its preview uses seed 37,
denoising, AgX High Contrast at −1.435 EV and a subtle bloom.

Assam has two emissive bulbs and a black world. The glass and tea share
one wet interface. The tea has RGB scattering coefficients of
(12, 13.5, 16.25) m⁻¹ and absorption coefficients of (7, 37, 103) m⁻¹.
The cup and saucer in the close-up are the same objects as in the wide shot.

The Assam PNGs use seed 313, OIDN 3 spatial denoising and AgX Medium High
Contrast. For the previews, Psycles traced a 50 mm compound lens derived
from [Orchard50](../../tools/optics/lenses/Orchard50.lensx) at 587.5618 nm.
The Blender cameras use perspective projection, so their framing and depth
of field differ slightly.

| Camera | Focus distance | Stop diameter | Sensor diagonal | Exposure |
| --- | ---: | ---: | ---: | ---: |
| 01 | 562 mm | 4.81 mm | 33.52 mm | +5.17 EV |
| 08 | 316 mm | 3.35 mm | 40.4 mm | +6.56 EV |
