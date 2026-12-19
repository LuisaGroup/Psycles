"""Exercise spectrum selection through the USD CLI on an emissive card and a colored medium."""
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
        color3f inputs:diffuseColor = (0,0,0)
        color3f inputs:emissiveColor = (1,0.72,0.5)
        token outputs:surface
    }
}
def Material "Mist" {
    token outputs:ri:volume.connect = </Mist/Medium.outputs:bxdf_out>
    def Shader "Medium" {
        uniform token info:id = "PxrVolume"
        color3f inputs:diffuseColor = (0.1,0.75,0.85)
        float inputs:densityFloat = 1.25
        token outputs:bxdf_out
    }
}
def Mesh "Panel" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Card>
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-3,-2,-1),(3,-2,-1),(3,2,-1),(-3,2,-1)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
}
def Mesh "Cell" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Mist>
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-3,-2,0),(0,-2,0),(0,2,0),(-3,2,0),
                        (-3,-2,1),(0,-2,1),(0,2,1),(-3,2,1)]
    int[] faceVertexCounts = [4,4,4,4,4,4]
    int[] faceVertexIndices = [0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7]
}
"""


def run(args):
    out = (args.out or Path(tempfile.mkdtemp(prefix="psycles-usd-spectrum-"))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = out / "color.usda"
    source.write_text(SCENE)
    exe = args.renderer.resolve(strict=True)

    def render(name, *options):
        cwd = out / name
        cwd.mkdir()
        path = cwd / "combined.exr"
        cmd = [str(exe), "--usd", str(source), "--camera", "/Eye",
               "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", args.scheduler, "--width", "64", "--height", "32",
               "--spp", "32", "--seed", "1", "--volume-bounces", "2", "--include-volumes",
               "--vt-budget-mb", "0", "--out-exr", str(path), *options]
        with (cwd / "log.txt").open("wb") as log:
            result = subprocess.run(cmd, cwd=cwd, env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"),
                                    stdout=log, stderr=subprocess.STDOUT)
        text = (cwd / "log.txt").read_text(errors="replace")
        if name == "bad":
            assert result.returncode and "--spectral-mode must be" in text
            return None
        result.check_returncode()
        assert "USD spectral_mode=" + ("none" if name == "default" else name) in text
        assert "expected=32 pixels=2048 mismatched=0 missing=0 extra=0" in text
        image = oiio.ImageInput.open(str(path))
        assert image
        try:
            names = list(image.spec().channelnames)
            rgb = image.read_image()[..., [names.index("ViewLayer.Combined." + ch) for ch in "RGB"]]
        finally:
            image.close()
        assert np.isfinite(rgb).all()
        clear = rgb[4:-4, 36:60].mean(axis=(0, 1))
        medium = rgb[4:-4, 4:28].mean(axis=(0, 1))
        print(name, "clear", clear, "through medium", medium, flush=True)
        assert np.all(clear > 0.15) and clear[0] > clear[2]
        assert 0.05 < medium[0] / clear[0] < 0.7
        return rgb

    render("bad", "--spectral-mode", "not-a-mode")
    default = render("default")
    rgb = render("none", "--spectral-mode=none")
    np.testing.assert_allclose(rgb, default, atol=1.e-5, rtol=1.e-5)
    xyz = render("xyz3", "--spectral-mode", "xyz3")
    hero = render("hero4", "--spectral-mode=hero4")
    for a, b in ((rgb, xyz), (rgb, hero), (xyz, hero)):
        # A parsed but discarded option must not silently reproduce the same estimator.
        assert np.mean(np.abs(a - b)) > 1.e-5
    print("USD spectrum selection passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
