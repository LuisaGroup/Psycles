"""End-to-end, analytic camera Z test for both path schedulers.

Use a translated camera, a clipped foreground plane, a fully transparent
pane, and two opaque steps. The far plane has a silhouette against world.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio

W, H = 80, 48


def layer(name, left, right, z, material="Solid"):
    return f"""
def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [({left},-4,{z}), ({right},-4,{z}), ({right},4,{z}), ({left},4,{z})]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    rel material:binding:full = </{material}>
}}
"""


def scene(ortho):
    projection = "orthographic" if ortho else "perspective"
    aperture = 80 if ortho else 51.2
    return f"""#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Eye" {{
    token projection = "{projection}"
    float focalLength = 32
    float horizontalAperture = {aperture}
    float verticalAperture = {aperture*.6}
    float2 clippingRange = (1, 20)
    double3 xformOp:translate = (0, 0, 2)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}
def Material "Solid" {{
    token outputs:surface.connect = </Solid/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0,0,0)
        color3f inputs:emissiveColor = (0.125,0.25,0.5)
        token outputs:surface
    }}
}}
def Material "Clear" {{
    token outputs:surface.connect = </Clear/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        float inputs:opacity = 0
        token inputs:opacityMode = "presence"
        token outputs:surface
    }}
}}
{layer("Clipped", -6, 6, 1.5)}
{layer("Pane", -6, 6, 0, "Clear")}
{layer("Left", -1.7, -0.04, -1)}
{layer("Back", -3.2, 3.2, -3)}
"""


def run(args):
    out = (args.out or Path(tempfile.mkdtemp(prefix="psycles-depth-"))).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def render(name, ortho, spp, depth=True, crop=None, glass=False):
        p = out / name
        p.mkdir()
        source = p / "scene.usda"
        data = scene(ortho)
        # A refractive pane has coverage. Only a presence cutout is skipped.
        source.write_text(data.replace('token inputs:opacityMode = "presence"', '') if glass else data)
        exr = p / "result.exr"
        cmd = [str(args.renderer.resolve(strict=True)), "--usd", str(source),
               "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", args.scheduler, "--width", str(W), "--height", str(H),
               "--spp", str(spp), "--seed", "3", "--camera", "/Eye", "--pixel-filter", "center",
               "--material-purpose", "full", "--exposure", "2", "--max-bounces", "1",
               "--vt-budget-mb", "0", "--out-exr", str(exr)]
        if depth:
            cmd.append("--depth-pass")
        if crop:
            cmd.extend(["--crop", ",".join(map(str, crop))])
        log = p / "run.log"
        with log.open("wb") as stream:
            subprocess.run(cmd, cwd=p, stdout=stream, stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1",
                                    PSYCLES_OPTIONAL_LIGHT_PASSES="1"))
        w, h = crop[-2:] if crop else (W, H)
        assert f"expected={spp} pixels={w*h} mismatched=0 missing=0 extra=0" in log.read_text(errors="replace")
        f = oiio.ImageInput.open(str(exr))
        assert f
        try:
            spec = f.spec()
            assert (spec.width, spec.height) == (w, h)
            names = spec.channelnames
            key = "ViewLayer.Depth.Z"
            assert (key in names) == depth, names
            a = f.read_image(0, 0, 0, spec.nchannels, oiio.FLOAT)
            rgb = a[..., [names.index("ViewLayer.Combined." + ch) for ch in "RGB"]]
            assert np.isfinite(a).all()
            return rgb, a[..., names.index(key)] if depth else None
        finally:
            f.close()

    rgb, z = render("perspective", False, 8)
    beauty, _ = render("beauty", False, 8, depth=False)
    np.testing.assert_allclose(beauty, rgb, atol=1.e-6, rtol=1.e-5)
    _, single = render("single", False, 1)
    _, ortho = render("ortho", True, 8)
    _, glass = render("glass", False, 8, glass=True)
    np.testing.assert_allclose(glass, 2., rtol=0, atol=2.e-5)
    for a in (single, z, ortho):
        np.testing.assert_allclose(a[:, 26:35], 3., rtol=0, atol=2.e-5)
        np.testing.assert_allclose(a[:, 45:69], 5., rtol=0, atol=2.e-5)
        np.testing.assert_array_equal(a[:, 74:], np.float32(1.e10))
        # At an edge Z must be one hit, never a filtered foreground/background mix.
        assert np.all((abs(a-3) < 2.e-5) | (abs(a-5) < 2.e-5) | (a == np.float32(1.e10)))
    _, sub = render("crop", False, 8, crop=(19, 10, 58, 18))
    np.testing.assert_allclose(sub, z[10:28, 19:77], rtol=0, atol=2.e-5)
    print("Camera Z, alpha, near clip, world, sample count, crop and Combined parity passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
