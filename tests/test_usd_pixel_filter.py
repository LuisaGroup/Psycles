"""Check the USD CLI filter against the projected coverage of a straight edge."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from test_usd_opaque_reflection import read_rgb


W, H, SPP = 32, 16, 512
# The camera projects one scene unit per pixel at z=-16. The right edge
# covers a quarter of column 16 and misses its center.
STAGE = """#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Eye" {
    float focalLength = 16
    float horizontalAperture = 32
    float verticalAperture = 16
    float fStop = 0
}
def Mesh "Plate" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-30,-20,-16),(.25,-20,-16),(.25,20,-16),(-30,20,-16)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    rel material:binding:full = </Emitter>
}
def Material "Emitter" {
    token outputs:surface.connect = </Emitter/Surface.outputs:surface>
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0,0,0)
        color3f inputs:emissiveColor = (1,1,1)
        token outputs:surface
    }
}
def DomeLight "Black" {
    float inputs:intensity = 0
}
"""


def run(args):
    root = (args.out or Path(tempfile.mkdtemp(prefix="psycles-filter-"))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    scene = root / "edge.usda"
    scene.write_text(STAGE)
    renderer = args.renderer.resolve(strict=True)
    env = dict(os.environ, PSYCLES_SAMPLE_AUDIT="1")

    def render(name, *extra):
        folder = root / name
        folder.mkdir()
        target = folder / "linear.exr"
        cmd = [str(renderer), "--usd", str(scene), "--camera", "/Eye",
               "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", args.scheduler, "--width", str(W), "--height", str(H),
               "--max-bounces", "1", "--spp", str(SPP), "--seed", "1",
               "--vt-budget-mb", "0", "--material-purpose", "full",
               "--out-exr", str(target), *extra]
        (folder / "command.json").write_text(json.dumps(cmd))
        with (folder / "log.txt").open("wb") as log:
            subprocess.run(cmd, env=env, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
        audit = f"expected={SPP} pixels={W*H} mismatched=0 missing=0 extra=0"
        assert audit in (folder / "log.txt").read_text(errors="replace")
        return read_rgb(target, (H, W))

    bad = subprocess.run([str(renderer), "--usd", str(scene), "--pixel-filter", "invalid"],
                         env=env, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert bad.returncode != 0 and b"for --pixel-filter" in bad.stdout
    center = render("center", "--pixel-filter", "center")
    np.testing.assert_array_equal(center, render("repeat", "--pixel-filter", "center"))
    np.testing.assert_allclose(center[:, :16], 1., rtol=0., atol=1.e-6)
    # Cycles' even-sized inverse CDF ends at zero. The last interval can
    # contribute a rare edge hit even when the nominal width is near zero.
    assert center[:, 16].mean() < .002
    np.testing.assert_allclose(center[:, 17:], 0., rtol=0., atol=1.e-6)
    box = render("box", "--pixel-filter", "box")
    np.testing.assert_array_equal(center[:, :16], box[:, :16])
    np.testing.assert_array_equal(center[:, 17:], box[:, 17:])
    coverage = float(box[:, 16].mean())
    assert abs(coverage - .25) < .025, coverage
    default = render("default")
    np.testing.assert_array_equal(default, render("explicit", "--pixel-filter", "blackman-harris"))
    assert np.any(default[:, 15] < .999)  # Wider than one pixel.
    print(f"USD box coverage {coverage:.5f}, center and default filters verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
