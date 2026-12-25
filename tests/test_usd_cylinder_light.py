"""Check side-only CylinderLight emission, area normalization and receiver lighting."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from test_usd_opaque_reflection import read_rgb


STAGE = """#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "World" {
    def Camera "Cam" {
        float focalLength = 45
        float horizontalAperture = 36
        float verticalAperture = 24
        double3 xformOp:translate = (0,0,5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def DomeLight "Black" {
        float inputs:intensity = 0
    }
    def Material "White" {
        token outputs:surface.connect = </World/White/BSDF.outputs:surface>
        def Shader "BSDF" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.6,0.6,0.6)
            float inputs:roughness = 1
            float inputs:ior = 1.0
            token outputs:surface
        }
    }
    def Mesh "Card" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0,1,2,3]
        point3f[] points = [(-4,-3,-2),(-1.35,-3,-2),(-1.35,3,-2),(-4,3,-2)]
        uniform token subdivisionScheme = "none"
        rel material:binding:full = </World/White>
    }
    def CylinderLight "Top" {
        float inputs:length = .75
        float inputs:radius = .4
        color3f inputs:color = (.75,.5,.25)
        float inputs:intensity = 2
        bool inputs:normalize = false
        double3 xformOp:translate = (0,.65,0)
        float3 xformOp:scale = (2,1,.5)
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:scale"]
    }
    def CylinderLight "Bottom" {
        float inputs:length = .75
        float inputs:radius = .4
        color3f inputs:color = (.75,.5,.25)
        float inputs:intensity = 2
        bool inputs:normalize = true
        double3 xformOp:translate = (0,-.65,0)
        float3 xformOp:scale = (2,1,-.5)
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:scale"]
    }
    def CylinderLight "Axial" {
        float inputs:length = .75
        float inputs:radius = .3
        color3f inputs:color = (0,0,1)
        float inputs:intensity = 2
        bool inputs:normalize = false
        double3 xformOp:translate = (0,0,0)
        float xformOp:rotateY = 90
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:rotateY"]
    }
}
"""


def run(args):
    root = (args.out or Path(tempfile.mkdtemp(prefix="psycles-cylinder-"))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = root / "fixture.usda"
    source.write_text(STAGE, encoding="utf-8")

    # Integrate the transformed lateral area without using the renderer PDF.
    angle = np.arange(65536) * (math.tau / 65536.)
    area = math.tau * 1.5 * np.mean(np.hypot(.4 * np.sin(angle), .2 * np.cos(angle)))
    expected = np.array([1.5, 1., .5])
    receiver = None
    for mode in ("tree", "flat"):
        d = root / mode
        d.mkdir()
        cmd = [str(args.renderer.resolve(strict=True)), "--usd", str(source), "--camera", "/World/Cam",
               "--material-purpose", "full", "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", args.scheduler, "--spp", "128", "--seed", "1", "--width", "192", "--height", "128",
               "--pixel-filter", "center", "--no-merge", "--wavefront-frame-capacity", "16384",
               "--out-exr", str(d / "combined.exr")]
        if mode == "flat":
            cmd.append("--no-light-tree")
        (d / "command.json").write_text(json.dumps(cmd))
        env = dict(os.environ, PSYCLES_SAMPLE_AUDIT="1", PSYCLES_SVM_BACKEND="bytecode_vm")
        with (d / "run.log").open("wb") as log:
            subprocess.run(cmd, cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        assert "expected=128 pixels=24576 mismatched=0" in (d / "run.log").read_text(errors="replace")
        image = read_rgb(d / "combined.exr", (128, 192))
        assert np.max(np.abs(image[25:40, 75:117] - expected)) < 2e-4
        assert np.max(np.abs(image[88:103, 75:117] - expected / area)) < 2e-4
        # The third cylinder is end-on and must have no illuminated cap.
        assert np.max(np.abs(image[60:68, 92:100])) < 2e-4
        card = image[4:-4, 4:42].mean(axis=(0, 1))
        assert np.min(card) > 1e-4
        if receiver is not None:
            assert np.max(np.abs(card / receiver - 1)) < .06, (receiver, card)
        receiver = card
        print(mode, "card", card, "area", area, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
