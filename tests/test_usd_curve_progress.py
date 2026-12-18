"""Verify unbound curve display colors, bound shader priority and cumulative USD passes."""
import argparse
import json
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
def Camera "Camera" {
    float focalLength = 50
    float horizontalAperture = 40
    float verticalAperture = 20
    float fStop = 0
    double3 xformOp:translate = (0,0,5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def Material "Surface" {
    token outputs:surface.connect = </Surface/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.09,0.23,0.79)
        float inputs:roughness = 0.75
        token outputs:surface
    }
}
def DistantLight "White" {
    float inputs:angle = 2
    float inputs:intensity = 1045
}
def BasisCurves "NoBinding" {
    uniform token basis = "bspline"
    point3f[] points = [(-1,-2.1,0),(-1,-0.7,0),(-1,0.7,0),(-1,2.1,0)]
    int[] curveVertexCounts = [4]
    float[] widths = [0.52] (interpolation = "constant")
    color3f[] primvars:displayColor = [(1,0,1),(0.6,0.3,0.12)] (interpolation = "vertex")
    int[] primvars:displayColor:indices = [1,1,1,1]
}
def BasisCurves "Binding" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding:full = </Surface>
    uniform token basis = "bspline"
    point3f[] points = [(1,-2.1,0),(1,-0.7,0),(1,0.7,0),(1,2.1,0)]
    int[] curveVertexCounts = [4]
    float[] widths = [0.52] (interpolation = "constant")
    normal3f[] primvars:normals = [(1,0,0),(0,0,1)] (interpolation = "vertex")
    int[] primvars:normals:indices = [1,1,1,1]
    color3f[] primvars:displayColor = [(1,0,1)] (interpolation = "constant")
}
"""


def read(path, layer):
    f = oiio.ImageInput.open(str(path))
    assert f, path
    try:
        spec = f.spec()
        assert (spec.width, spec.height) == (96, 48)
        start = spec.channelnames.index("ViewLayer." + layer + ".R")
        rgb = f.read_image(0, 0, start, start + 3, oiio.FLOAT)
        assert np.isfinite(rgb).all()
        return rgb
    finally:
        f.close()


def run(args):
    root = args.out or Path(tempfile.mkdtemp(prefix="usd-curve-progress-"))
    root.mkdir(parents=True, exist_ok=True)
    src = root / "entry.usda"
    src.write_text(SCENE)
    for batch in (False, True):
        dst = root / ("multi" if batch else "single")
        dst.mkdir()
        cmd = [str(args.renderer.resolve()), "--usd", str(src.resolve()), "--camera", "/Camera",
               "--include-curves", "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", "wavefront-staged", "--width", "96", "--height", "48",
               "--spp", "7", "--seed", "1", "--material-purpose", "full", "--max-bounces", "2",
               "--save-light-aovs", "--wavefront-frame-capacity", "4096", "--out-exr", "film.exr"]
        if batch:
            cmd.extend(["--progress-spp", "3", "--checkpoint"])
        (dst / "argv.json").write_text(json.dumps(cmd))
        with (dst / "run.log").open("xb") as log:
            subprocess.run(cmd, cwd=dst, env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1", PSYCLES_VRAM_TRACE="1"),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        log = (dst / "run.log").read_text(errors="replace")
        assert "strands ribbon=0 oriented=1 thick=1 thick_linear=0" in log
        for n in ([3, 6, 7] if batch else [7]):
            assert f"expected={n} pixels=4608 mismatched=0 missing=0 extra=0" in log
            path = dst / ("spp" + str(n) if n < 7 else "") / "film.exr"
            albedo = read(path, "Albedo")
            print(dst.name, n, albedo[24, 24], albedo[24, 72], flush=True)
            # The diffuse albedo of the default dielectric excludes the
            # specular layer. Test the chromaticity and the remaining energy.
            fallback = albedo[24, 24]
            assert 0.56 < fallback[0] < 0.6
            np.testing.assert_allclose(fallback / fallback[0], [1.0, 0.5, 0.2], atol=2e-5)
            np.testing.assert_allclose(albedo[24, 72], [0.09, 0.23, 0.79], atol=2e-5)
    for layer in ("Albedo", "Combined"):
        a, b = (read(root / suffix / "film.exr", layer) for suffix in ("multi", "single"))
        print(layer, "maximum diff", np.max(np.abs(a - b)), flush=True)
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=2e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
