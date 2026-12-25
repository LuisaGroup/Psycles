"""Exercise Blender's actual OIDN library and keep raw Psycles AOVs intact."""

from __future__ import annotations

import dataclasses
import pathlib
import sys

import bpy
import numpy as np


def main() -> None:
    sys.path.insert(0, str(pathlib.Path(sys.argv[sys.argv.index("--") + 1]).resolve()))
    from psycles import bridge, denoise

    scene = bpy.context.scene
    layer = bpy.context.view_layer
    scene.cycles.use_denoising = False
    assert denoise.settings(scene, layer) is None
    scene.cycles.use_denoising = True
    layer.cycles.use_denoising = False
    assert denoise.settings(scene, layer) is None
    layer.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.denoising_prefilter = "ACCURATE"
    scene.cycles.denoising_use_gpu = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    settings = denoise.settings(scene, layer)
    assert settings is not None and not settings.use_gpu and settings.threads == 2
    passes = [(bridge.PASS_KIND_COMBINED, 4, "Combined", ""),
              (bridge.PASS_KIND_DENOISING_NORMAL, 3, "Denoising Normal", "")]
    for _ in range(2):
        assert denoise.request_guides(settings, passes) == {"normal": 1, "albedo": 2}
        assert len(passes) == 3

    # Non-square odd crop, a high dynamic range step, and non-constant alpha.
    rng = np.random.default_rng(20261225)
    reference = np.full((71, 109, 3), 0.25, dtype=np.float32)
    reference[:, 55:] = (2.0, 1.5, 1.0)
    source = np.empty((71, 109, 4), dtype=np.float32)
    source[:, :, :3] = reference * rng.uniform(0.4, 1.6, reference.shape)
    source[:, :, 3] = np.linspace(0, 1, 109)
    normal = np.zeros_like(reference)
    normal[:, :, 2] = 1
    albedo = np.minimum(reference, 1)
    originals = [a.copy() for a in (source, normal, albedo)]
    for inputs, prefilter, quality in (("RGB_ALBEDO_NORMAL", "ACCURATE", "HIGH"),
                                       ("RGB_ALBEDO", "FAST", "BALANCED"),
                                       ("RGB", "NONE", "FAST")):
        options = dataclasses.replace(settings, inputs=inputs, prefilter=prefilter, quality=quality)
        requests = denoise.request_guides(options, passes)
        assert len(requests) == {"RGB": 0, "RGB_ALBEDO": 1, "RGB_ALBEDO_NORMAL": 2}[inputs]
        guides = {name: [source, normal, albedo][index] for name, index in requests.items()}
        filtered = denoise.denoise(options, source, guides)
        assert np.isfinite(filtered).all() and not np.shares_memory(filtered, source)
        assert filtered[:, 72:, 0].mean() > 1.5, "scene-linear highlights were clipped"
        np.testing.assert_array_equal(filtered[:, :, 3], source[:, :, 3])
        for actual, expected in zip((source, normal, albedo), originals):
            np.testing.assert_array_equal(actual, expected)
        noise = np.abs(source[:, :, :3] - reference).mean()
        residual = np.abs(filtered[:, :, :3] - reference).mean()
        print(inputs, prefilter, quality, "raw", float(noise), "filtered", float(residual))
        assert residual < noise * 0.5
    print("Blender denoising passed")


if __name__ == "__main__":
    main()
