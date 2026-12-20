"""Test both legs of a diffuse light path in an absorbing medium via the USD CLI."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio

SCENE = """#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Camera "Eye" {
    token projection = "orthographic"
    float horizontalAperture = 40
    float verticalAperture = 20
    double3 xformOp:translate = (0,0,5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def Material "Card" {
    token outputs:surface.connect = </Card/Light.outputs:surface>
    def Shader "Light" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (1,1,1)
        float inputs:ior = 1
        float inputs:roughness = 1
        token outputs:surface
    }
}
def Material "Mist" {
    token outputs:ri:volume.connect = </Mist/Medium.outputs:bxdf_out>
    def Shader "Medium" {
        uniform token info:id = "PxrVolume"
        color3f inputs:diffuseColor = (0,0,0)
        float inputs:densityFloat = 0.5
        token outputs:bxdf_out
    }
}
def Mesh "Panel" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Card>
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-3,-2,-1),(3,-2,-1),(3,0,-1),(-3,0,-1),
                        (-3,0,0.5),(3,0,0.5),(3,2,0.5),(-3,2,0.5)]
    int[] faceVertexCounts = [4,4]
    int[] faceVertexIndices = [0,1,2,3,4,5,6,7]
}
def Mesh "Cell" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Mist>
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-3,-2,0),(0,-2,0),(0,2,0),(-3,2,0),
                        (-3,-2,1),(0,-2,1),(0,2,1),(-3,2,1)]
    int[] faceVertexCounts = [4,4,4,4,4,4]
    int[] faceVertexIndices = [0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7]
}
def DistantLight "Source" {
    float inputs:angle = 0.5
    float inputs:intensity = 62000
}
"""


def run(args):
    out = (args.out or Path(tempfile.mkdtemp(prefix="psycles-usd-volume-shadow-"))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = out / "slab.usda"
    source.write_text(SCENE)
    exe = args.renderer.resolve(strict=True)

    def render(name, *options):
        cwd = out / name
        cwd.mkdir()
        path = cwd / "combined.exr"
        cmd = [str(exe), "--usd", str(source), "--camera", "/Eye",
               "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", args.scheduler, "--width", "64", "--height", "32",
               "--spp", "128", "--seed", "1", "--volume-bounces", "2", "--include-volumes",
               "--vt-budget-mb", "0", "--out-exr", str(path), *options]
        with (cwd / "log.txt").open("wb") as log:
            result = subprocess.run(cmd, cwd=cwd, env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"),
                                    stdout=log, stderr=subprocess.STDOUT)
        text = (cwd / "log.txt").read_text(errors="replace")
        result.check_returncode()
        assert "expected=128 pixels=2048 mismatched=0 missing=0 extra=0" in text
        image = oiio.ImageInput.open(str(path))
        assert image
        try:
            names = list(image.spec().channelnames)
            rgb = image.read_image()[..., [names.index("ViewLayer.Combined." + ch) for ch in "RGB"]]
        finally:
            image.close()
        assert np.isfinite(rgb).all()
        # The right half is unobstructed. On the left, the top panel is
        # inside the cell (0.5 units) and the bottom panel is behind it
        # (1 unit). The shadow and camera rays are nearly collinear.
        clear_means = []
        for rows, depth in ((slice(3, 13), 0.5), (slice(19, 29), 1.0)):
            clear = rgb[rows, 36:60].mean(axis=(0, 1))
            medium = rgb[rows, 4:28].mean(axis=(0, 1))
            assert np.all(clear > 0.1)
            clear_means.append(clear)
            ratio = medium / clear
            expected = np.exp(-2 * 0.5 * depth)
            print(name, "depth", depth, "T", ratio, "expected", expected, flush=True)
            np.testing.assert_allclose(ratio, expected, atol=0.012, rtol=0.015)

        return np.stack(clear_means)

    # A wrong source object can turn the receiver into its own occluder.
    # Check absolute energy on the clear side too. All three estimators
    # see the same spectrally neutral card and white distant light.
    reference = render("none", "--spectral-mode", "none")
    for mode in ("xyz3", "hero4"):
        clear = render(mode, "--spectral-mode", mode)
        np.testing.assert_allclose(clear, reference, rtol=0.02, atol=0.002)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
