"""Render a calibrated emissive film grid through the shipped USD frontend.

Red and green encode sensor X and Y on a plane. Blue tests throughput.
This fixture does not depend on production assets or external lens libraries.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio

from test_usd_opaque_reflection import read_rgb


W, H, SPP = 96, 64, 16
STAGE = """#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Eye" {
    float focalLength = 24
    float horizontalAperture = 36
    float verticalAperture = 24
    float fStop = 0
    custom bool al_distort_enabled = true
    custom token al_distort_model = "AL_3DE_Classic_LD_Model"
    custom float al_distort_distortion = 0.047466766
    custom float al_distort_curvature_x = -0.01
    custom float al_distort_curvature_y = 0.02
    custom float al_distort_quartic_distortion = 0.005
    custom float al_distort_anamorphic_squeeze = 1.25
}
def Mesh "Chart" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-5,-5,-5), (5,-5,-5), (5,5,-5), (-5,5,-5)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    texCoord2f[] primvars:st = [(0,0),(1,0),(1,1),(0,1)] (interpolation = "vertex")
    rel material:binding:full = </Film>
}
def Material "Film" {
    token outputs:surface.connect = </Film/Surface.outputs:surface>
    def Shader "UV" {
        uniform token info:id = "UsdPrimvarReader_float2"
        token inputs:varname = "st"
        float2 outputs:result
    }
    def Shader "Map" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @./grid.exr@
        token inputs:sourceColorSpace = "raw"
        float2 inputs:st.connect = </Film/UV.outputs:result>
        float3 outputs:rgb
    }
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0,0,0)
        color3f inputs:emissiveColor.connect = </Film/Map.outputs:rgb>
        token outputs:surface
    }
}
def DomeLight "Black" {
    float inputs:intensity = 0
}
"""


def run(args):
    root = (args.out or Path(tempfile.mkdtemp(prefix="psycles-camera-"))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(root, flush=True)
    chart = root / "chart.usda"
    identity = root / "identity.usda"
    chart.write_text(STAGE)
    identity.write_text("".join(line for line in STAGE.splitlines(True)
                                if "custom float al_distort_" not in line))
    y, x = (np.indices((512, 512)) + .5) / 512.
    rgb = np.stack([x, 1.-y, np.full_like(x, .25)], -1).astype(np.float32)
    image = oiio.ImageOutput.create(str(root / "grid.exr"))
    assert image.open(str(root / "grid.exr"), oiio.ImageSpec(512, 512, 3, oiio.FLOAT))
    assert image.write_image(rgb)
    image.close()
    env = dict(os.environ, PSYCLES_SAMPLE_AUDIT="1")

    def render(name, source, model=None, crop=None):
        target = root / name
        target.mkdir()
        exr = target / "combined.exr"
        command = [str(args.renderer.resolve(strict=True)), "--usd", str(source),
                   "--backend", args.backend, "--device-index", str(args.device),
                   "--scheduler", args.scheduler, "--width", str(W), "--height", str(H),
                   "--spp", str(SPP), "--seed", "1", "--camera", "/Eye",
                   "--pixel-filter", "center", "--max-bounces", "1", "--texture-limit", "0",
                   "--mip-mode", "mip0", "--vt-budget-mb", "0",
                   "--material-purpose", "full", "--out-exr", str(exr)]
        if model:
            command += ["--camera-model", model]
        if crop:
            command += ["--crop", ",".join(map(str, crop))]
        w, h = crop[-2:] if crop else (W, H)
        (target / "command.json").write_text(json.dumps(command))
        log = target / "render.log"
        with log.open("wb") as stream:
            subprocess.run(command, cwd=target, stdout=stream, stderr=subprocess.STDOUT,
                           env=env, check=True)
        assert f"expected={SPP} pixels={w*h} mismatched=0 missing=0 extra=0" in log.read_text(errors="replace")
        return read_rgb(exr, (h, w))

    plain = render("default", chart)
    zero = render("identity", identity, "authored")
    warped = render("warped", chart, "authored")
    crop = render("crop", chart, "authored", (7, 3, 24, 16))
    np.testing.assert_allclose(zero, plain, rtol=0, atol=1.e-6)
    np.testing.assert_allclose(crop, warped[3:19, 7:31], rtol=0, atol=1.e-6)
    np.testing.assert_allclose(warped[..., 2], .25, atol=1.e-6)
    # Project onto film in units of its physical half diagonal. Use the
    # sampled pinhole image as the input grid to remove subpixel jitter.
    u, v = (plain[..., :2].astype(float) - .5).transpose(2, 0, 1)
    assert .36 < u[:, -1].mean() < .38 and .24 < v[0].mean() < .26
    x2, y2 = (np.stack([u, v]) * 48. / np.hypot(18., 12.)) ** 2
    r2 = x2 + y2
    radial = .047466766*r2 + .005*r2**2
    target = .5 + np.stack([u*(1. + (radial - .01*y2)/1.25),
                            v*(1. + radial + .02*x2)], -1)
    # The polynomial of a sample mean differs slightly from the mean
    # polynomial. The tolerance is below 0.004 of an output pixel.
    err = np.max(np.abs(warped[..., :2] - target)) * W/.75
    assert err < .004, err
    print(f"Camera model, identity, crop, throughput and analytic grid passed ({err:.6f} px)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
