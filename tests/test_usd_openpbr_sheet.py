"""Check the three OpenPBR thin-sheet scattering options through the USD CLI.

The direct-light fixture uses an orthographic camera, unit distant light and
a black environment. It needs NumPy and OpenImageIO. See docs/usd_openpbr.md.
"""

import argparse
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from test_usd_opaque_reflection import read_rgb
from test_usd_sppm import plane


def fixture(angle):
    # All four cards have the same scalar interface. Transmission depth and
    # volume scattering must not affect a geometrically thin dielectric.
    text = f'''#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Eye" {{
    token projection = "orthographic"
    float horizontalAperture = 40
    float verticalAperture = 10
    double3 xformOp:translate = (0,0,12)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}
def DomeLight "Dark" {{
    color3f inputs:color = (0,0,0)
    float inputs:intensity = 1
}}
def DistantLight "Sun" {{
    float inputs:angle = 0
    float inputs:intensity = 1
    float xformOp:rotateY = {angle}
    uniform token[] xformOpOrder = ["xformOp:rotateY"]
}}
'''
    for i, depth in enumerate((0, 0, .25, 250)):
        tint = (1, 1, 1) if i == 0 else (.5, 1, .05)
        scatter = (.2, .9, .1) if i == 3 else (0, 0, 0)
        text += f'''def Material "Sheet{i}" {{
    token outputs:mtlx:surface.connect = </Sheet{i}/S.outputs:out>
    def Shader "S" {{
        uniform token info:id = "ND_open_pbr_surface_surfaceshader"
        bool inputs:geometry_thin_walled = true
        color3f inputs:base_color = (0,0,0)
        float inputs:specular_ior = 1.5
        float inputs:specular_weight = 1
        float inputs:specular_roughness = .95
        float inputs:transmission_weight = 1
        color3f inputs:transmission_color = {tint}
        float inputs:transmission_depth = {depth}
        color3f inputs:transmission_scatter = {scatter}
        token outputs:out
    }}
}}
'''
        text += plane(f"Card{i}", f"Sheet{i}", 0, i - 2, i - 1)
    return text


def measure(args, folder, angle, mode):
    stem = folder / f"angle{angle}_{mode or 'default'}"
    stage = folder / f"angle{angle}.usda"
    if not stage.exists():
        stage.write_text(fixture(angle), encoding="utf8")
    cmd = [str(args.renderer.resolve()), "--usd", str(stage), "--camera", "/Eye",
           "--backend", args.backend, "--device-index", str(args.device),
           "--width", "64", "--height", "16", "--spp", "64", "--seed", "17",
           "--max-bounces", "3", "--pixel-filter", "center", "--material-purpose", "full",
           "--scheduler", args.scheduler, "--out-exr", str(stem.with_suffix(".exr")),
           "--out-png", str(stem.with_suffix(".png")), "--strict"]
    if mode:
        cmd += ["--openpbr-thin-scatter", mode]
    log = stem.with_suffix(".log")
    with log.open("wb") as fp:
        subprocess.run(cmd, cwd=folder, stdout=fp, stderr=subprocess.STDOUT,
                       env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"), check=True)
    assert "expected=64 pixels=1024 mismatched=0 missing=0 extra=0" in log.read_text(
        encoding="utf8", errors="replace"), log
    image = read_rgb(stem.with_suffix(".exr"), shape=(16, 64))
    return np.stack([image[2:14, x+4:x+12].mean((0, 1), dtype=np.float64)
                     for x in range(0, 64, 16)])


def run(args):
    folder = Path(tempfile.mkdtemp(prefix="openpbr-sheet-", dir=args.out)).resolve()
    print(f"Results in {folder}", flush=True)
    # At normal view G2 = G1(light). The projected GGX kernel is D * G2 / 4
    # on both sides. Two untinted interfaces yield R = 2F/(1+F) and T = 1-R.
    c = math.cos(math.radians(17.))
    a2 = .95 ** 4
    d = a2 / (math.pi * (1. + (a2 - 1.) * (1. + c) / 2.) ** 2)
    g = 2. * c / (c + math.sqrt(c * c * (1. - a2) + a2))
    f = ((1.5 - 1.) / (1.5 + 1.)) ** 2
    r = 2. * f / (1. + f)
    for angle, factor in ((17, r), (163, 1. - r)):
        values = {mode: measure(args, folder, angle, mode)
                  for mode in ("single", "cycles", "multi", None)}
        for mode, rows in values.items():
            print(angle, mode or "default", rows[0], flush=True)
            np.testing.assert_allclose(rows[2:], rows[[1, 1]], rtol=.001, atol=1.e-5)
            expected = rows[0] if angle == 17 else rows[0] * [.5, 1., .05]
            np.testing.assert_allclose(rows[1], expected, rtol=.001, atol=1.e-5)
        np.testing.assert_allclose(values["single"][0], factor * d * g / 4., rtol=.001)
        np.testing.assert_allclose(values[None], values["multi"], atol=1.e-5)
        assert np.all(values["single"][0] < values["multi"][0])
        assert np.all(values["multi"][0] < values["cycles"][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--out", type=Path, help="parent for a new temporary output folder")
    run(parser.parse_args())
