"""Check round and oriented USD curve primvars with a scene-linear UDIM ramp."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


W, H = 160, 80
COORDS = [
    [(0.88, 0.18), (0.16, 0.81), (0.16, 0.81), (0.88, 0.18)],
    [(1.17, 0.18), (1.26, 0.24), (1.76, 0.79), (1.82, 0.67)],
    [(0.22, 0.82), (0.76, 0.17)],
    [(1.3, 0.42)],
    [(0.88, 0.18), (0.16, 0.81), (0.16, 0.81), (0.88, 0.18)],
    [(0.2, 0.22), (0.7, 0.37), (0.3, 0.8), (0.45, 0.55),
     (0.8, 0.25), (0.7, 0.74), (0.18, 0.82)],
    [(1.14, 0.85), (1.71, 0.23), (1.2, 0.4)],
]
COLUMNS = [16, 48, 80, 112, 144, 32, 128]
HEADER = """#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Camera" {
    float focalLength = 50
    float horizontalAperture = 40
    float verticalAperture = 20
    float fStop = 0
    double3 xformOp:translate = (0,0,5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def Material "Material" {
    token outputs:surface.connect = </Material/Surface.outputs:surface>
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0,0,0)
        color3f inputs:emissiveColor.connect = </Material/Ramp.outputs:rgb>
        token outputs:surface
    }
    def Shader "Ramp" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @./ramp.<UDIM>.exr@
        token inputs:sourceColorSpace = "raw"
        float2 inputs:st.connect = </Material/Read.outputs:result>
        float3 outputs:rgb
    }
    def Shader "Read" {
        uniform token info:id = "UsdPrimvarReader_float2"
        token inputs:varname = "st"
        float2 outputs:result
    }
}
def DomeLight "Black" {
    color3f inputs:color = (0,0,0)
    float inputs:intensity = 0
}
"""


def fixture(root):
    root.mkdir(parents=True, exist_ok=True)
    stage = HEADER
    split_stage = HEADER
    for start, count, domain in [(0, 2, "vertex"), (2, 1, "varying"),
                                  (3, 1, "uniform"), (4, 1, "vertex"),
                                  (5, 1, "vertex"), (6, 1, "varying")]:
        points, uv = [], []
        bezier = start >= 5
        basis = "bezier" if bezier else "catmullRom" if start == 4 else "bspline"
        ys = (-1, -2/3, -1/3, 0, 1/3, 2/3, 1) if bezier else (-3, -1, 1, 3)
        for i in range(start, start + count):
            x = 4 * ((COLUMNS[i] + 0.5) / W - 0.5)
            points.extend((x, y, 0) for y in ys)
            uv.extend(COORDS[i])
        # Reuse vertices in a different order to exercise ComputeFlattened.
        unique = sorted(set(uv))
        indices = [unique.index(v) for v in uv]
        geometry = f"""
def BasisCurves "Strand{start}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    rel material:binding:full = </Material>
    uniform token type = "cubic"
    uniform token basis = "{basis}"
    uniform token wrap = "nonperiodic"
    int[] curveVertexCounts = {[len(ys)] * count}
    point3f[] points = {points}
    float[] widths = [0.32] (interpolation = "constant")
"""
        if start == 0:
            geometry += '    normal3f[] primvars:normals = [(0,0,1)] (interpolation = "constant")\n'
        if start == 5:
            geometry += '    normal3f[] normals = [(0,0,1),(0,0,1),(0,0,1)] (interpolation = "varying")\n'
        authored = f"""
    texCoord2f[] primvars:st = {unique} (interpolation = "{domain}")
    int[] primvars:st:indices = {indices}
"""
        stage += geometry + authored + "}\n"
        if start == 4:
            # The split pair conflicts with an authored st on this strand.
            # st must keep precedence even when the mapping is enabled.
            split_stage += geometry + authored + """
    float primvars:left = 1.25 (interpolation = "constant")
    float primvars:up = 0.75 (interpolation = "constant")
}
"""
        else:
            split_stage += geometry
            for component, name in enumerate(("left", "up")):
                values = sorted({v[component] for v in uv}, reverse=bool(component))
                idx = [values.index(v[component]) for v in uv]
                split_stage += f'    float[] primvars:{name} = {values} (interpolation = "{domain}")\n'
                split_stage += f'    int[] primvars:{name}:indices = {idx}\n'
            split_stage += "}\n"
    (root / "strands.usda").write_text(stage)
    (root / "pair.usda").write_text(split_stage)
    y, x = np.indices((128, 128), dtype=np.float32)
    for tile in range(2):
        data = np.stack([(x + 0.5) / 128, 1 - (y + 0.5) / 128,
                         np.full_like(x, 0.25 + tile / 2)], axis=2)
        path = root / f"ramp.{1001 + tile}.exr"
        image = oiio.ImageOutput.create(str(path))
        assert image.open(str(path), oiio.ImageSpec(128, 128, 3, oiio.FLOAT))
        assert image.write_image(data)
        image.close()


def expected_rgb():
    # A straight uniform span runs from y=-1 to y=1. The first sample is
    # centered. Compute the analytic value independently of the renderer.
    y = 0.5 - (np.arange(H) + 0.5) / H
    u = y + 0.5
    b = np.stack([(1-u)**3, 4-6*u*u+3*u**3, 1+3*u+3*u*u-3*u**3, u**3], axis=1) / 6
    # The first two flat strips lie at z=0. A center ray to an unoriented
    # strand meets the near side of its cylinder before reaching that plane.
    def round_u(column):
        x = 4 * ((column + 0.5) / W - 0.5)
        return 0.5 + y * (1 - 0.16 / np.hypot(x, 5.0))

    u = round_u(COLUMNS[4])
    c = np.stack([-u*(1-u)**2, 2-5*u*u+3*u**3, u+4*u*u-3*u**3, -u*u+u**3], axis=1) / 2
    u = round_u(COLUMNS[2])
    linear = np.stack([1-u, u], axis=1)
    # Two authored Bezier spans share the middle control. Vertex UVs use
    # Bernstein weights, varying UVs have one value at each of three knots.
    def two_spans(t, degree):
        span = (t >= 0.5).astype(int)
        f = 2*t - span
        weights = np.zeros((H, 2*degree+1))
        weights[np.arange(H)[:, None], degree*span[:, None] + np.arange(degree+1)] = (
            np.stack([(1-f)**3, 3*f*(1-f)**2, 3*f*f*(1-f), f**3], axis=1)
            if degree == 3 else np.stack([1-f, f], axis=1))
        return weights

    weights = [b, b, linear, np.ones((H, 1)), c,
               two_spans(y + 0.5, 3), two_spans(round_u(COLUMNS[6]), 1)]
    coords = np.stack([w @ uv for w, uv in zip(weights, COORDS)], axis=1)
    address = np.floor(coords[:, :, 0])
    return np.stack([coords[:, :, 0]-address, coords[:, :, 1], .25+.5*address], axis=2)


def emitted_rgb(path):
    # The Preview Surface reflects the other strands even with zero diffuse
    # color. Cycles stores glossy lighting divided by the glossy color.
    image = oiio.ImageInput.open(str(path))
    assert image, path
    try:
        names = image.spec().channelnames
        pixels = image.read_image(format=oiio.FLOAT)
    finally:
        image.close()
    assert pixels.shape[:2] == (H, W) and np.isfinite(pixels).all()

    def rgb(layer):
        return pixels[..., [names.index(f"ViewLayer.{layer}.{c}") for c in "RGB"]]

    for layer in ("DiffDir", "DiffInd", "TransDir", "TransInd"):
        np.testing.assert_array_equal(rgb(layer), 0.0)
    glossy = rgb("GlossyColor") * (rgb("GlossDir") + rgb("GlossInd"))
    return rgb("Combined") - glossy


def run(args):
    root = (args.out or Path(tempfile.mkdtemp(prefix="psycles-curve-uv-"))).resolve()
    fixture(root)
    expected = expected_rgb()
    outputs = []
    for vt, split in ((False, False), (True, False), (False, True), (True, True)):
        if vt and args.scheduler != "wavefront-staged":
            continue
        dst = root / (("pair-" if split else "") + ("vt" if vt else "direct"))
        dst.mkdir()
        scene = root / ("pair.usda" if split else "strands.usda")
        cmd = [str(args.renderer.resolve(strict=True)), "--usd", str(scene),
               "--camera", "/Camera", "--include-curves", "--backend", args.backend,
               "--device-index", str(args.device), "--scheduler", args.scheduler,
               "--width", str(W), "--height", str(H), "--spp", "1", "--seed", "1",
               "--max-bounces", "2", "--pixel-filter", "center", "--material-purpose", "full",
               "--texture-limit", "0", "--mip-mode", "mip0", "--vt-compression", "off",
               "--vt-budget-mb", "8" if vt else "0", "--wavefront-frame-capacity", "4096",
               "--save-light-aovs", "--out-exr", str(dst / "ramp.exr")]
        if split:
            cmd += ["--curve-uv-pair", "left", "up"]
        (dst / "argv.json").write_text(json.dumps(cmd))
        with (dst / "run.log").open("wb") as stream:
            subprocess.run(cmd, cwd=dst, env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"),
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        log = (dst / "run.log").read_text(errors="replace")
        assert log.count("mapped missing curve st from") == (5 if split else 0)
        assert f"expected=1 pixels={W*H} mismatched=0 missing=0 extra=0" in log
        rgb = emitted_rgb(dst / "ramp.exr")
        sample = rgb[4:-4, COLUMNS]
        err = np.max(np.abs(sample - expected[4:-4]), axis=(0, 2))
        print(dst.name, "max absolute errors per strand", err, flush=True)
        np.testing.assert_allclose(sample, expected[4:-4], rtol=0, atol=0.0001)
        outputs.append(sample)
    for result in outputs[1:]:
        np.testing.assert_allclose(outputs[0], result, rtol=0, atol=0.0001)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
