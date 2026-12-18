"""Verify packed triangle access across camera, direct lighting, and shadow shaders."""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


def material(name, color, emission=(0, 0, 0), opacity=1.0, textured=False):
    normal = f'normal3f inputs:normal.connect = </{name}/Normal.outputs:rgb>' if textured else ""
    nodes = f'''
    def Shader "Normal" {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @normal.exr@
        token inputs:sourceColorSpace = "raw"
        float4 inputs:scale = (2,2,2,1)
        float4 inputs:bias = (-1,-1,-1,0)
        float2 inputs:st.connect = </{name}/UV.outputs:result>
        float3 outputs:rgb
    }}
    def Shader "UV" {{
        uniform token info:id = "UsdPrimvarReader_float2"
        string inputs:varname = "st"
        float2 outputs:result
    }}''' if textured else ""
    return f'''
def Material "{name}" {{
    token outputs:surface.connect = </{name}/S.outputs:surface>
    {nodes}
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = {color}
        color3f inputs:emissiveColor = {emission}
        float inputs:roughness = 0.58
        float inputs:opacity = {opacity}
        {normal}
        token outputs:surface
    }}
}}
'''


def plate(name, binding, points):
    return f'''
def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    rel material:binding:full = </{binding}>
    uniform token subdivisionScheme = "none"
    point3f[] points = {points}
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
}}
'''


def scene():
    # Include an index wider than 16 bits without a large rendered fixture.
    n = 16
    points = [(x / 4 - 2, y / 8 - 1, 0) for y in range(n + 1) for x in range(n + 1)]
    # Exceed the per-block span even after subtracting the first local vertex.
    wide = 65536 + len(points)
    points.extend([(0, 0, 0)] * (wide - len(points)))
    points.append(points[8 * (n + 1) + 8])
    indices, uv = [], []
    for y in range(n):
        for x in range(n):
            k = y * (n + 1) + x
            indices.extend([k, k + 1, k + n + 2, k + n + 1])
            # Mirrored orientation and a discontinuous UV seam at the two materials.
            for i, j in [(x, y), (x+1, y), (x+1, y+1), (x, y+1)]:
                uv.append((i/n if x < n//2 else 1.5-i/n, j/n))
    indices = [wide if i == 8 * (n + 1) + 8 else i for i in indices]
    text = '''#usda 1.0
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
'''
    text += material("Red", (0.75, 0.15, 0.09), textured=True)
    text += material("Blue", (0.08, 0.17, 0.86), textured=True)
    text += material("Filter", (0.2, 0.55, 0.15), opacity=0.4)
    text += material("Emitter", (0, 0, 0), emission=(10, 9, 8))
    text += f'''
def Mesh "Receiver" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    rel material:binding:full = </Red>
    uniform token subdivisionScheme = "none"
    point3f[] points = {points}
    int[] faceVertexCounts = {[4] * (n * n)}
    int[] faceVertexIndices = {indices}
    texCoord2f[] primvars:st = {uv} (interpolation = "faceVarying")
    def GeomSubset "Stripe" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        uniform token elementType = "face"
        uniform token familyName = "materialBind"
        int[] indices = {[i for i in range(n * n) if i % n >= n // 2]}
        rel material:binding:full = </Blue>
    }}
}}
'''
    # The only light is off the edge of the film, facing the receiver.
    text += plate("Panel", "Emitter", [(-0.7, 1.15, 2), (-0.7, 2.15, 2),
                                        (0.7, 2.15, 2), (0.7, 1.15, 2)])
    text += plate("Glass", "Filter", [(-0.5, 0.45, 0.85), (0.5, 0.45, 0.85),
                                      (0.5, 0.95, 0.85), (-0.5, 0.95, 0.85)])
    return text


def read(path):
    f = oiio.ImageInput.open(str(path))
    assert f
    try:
        names = list(f.spec().channelnames)
        data = f.read_image(format=oiio.FLOAT)
        assert np.isfinite(data).all()
        return {key: data[:, :, i] for i, key in enumerate(names)}
    finally:
        f.close()


def run(args):
    root = args.out or Path(tempfile.mkdtemp(prefix="psycles-triangle-pairs-"))
    root.mkdir(parents=True, exist_ok=True)
    src = root / "entry.usda"
    src.write_text(scene())
    pixels = np.empty((8, 8, 3), dtype=np.float32)
    pixels[:, :, 0] = np.linspace(.54, .67, 8)
    pixels[:, :, 1] = np.linspace(.37, .61, 8)[:, None]
    pixels[:, :, 2] = .97
    path = str(root / "normal.exr")
    out = oiio.ImageOutput.create(path)
    assert out and out.open(path, oiio.ImageSpec(8, 8, 3, oiio.FLOAT))
    assert out.write_image(pixels)
    out.close()
    films = []
    for mode in ("0", "1", "2", "3"):
        triangles, attributes = (int(mode) & 1), (int(mode) >> 1)
        dest = root / mode
        dest.mkdir()
        cmd = [str(args.renderer.resolve()), "--usd", str(src.resolve()), "--camera", "/Camera",
               "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", "wavefront-staged", "--width", "96", "--height", "48",
               "--spp", "8", "--seed", "1", "--material-purpose", "full", "--max-bounces", "2",
               "--save-light-aovs", "--save-aovs-dir", "aovs", "--wavefront-frame-capacity", "65536",
               "--out-exr", "film.exr"]
        (dest / "argv.json").write_text(json.dumps(cmd))
        with (dest / "run.log").open("xb") as log:
            subprocess.run(cmd, cwd=dest, env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1",
                           PSYCLES_TRIANGLE_PACKING=str(triangles), PSYCLES_SVM_ATTRIBUTE_PACKING=str(attributes)),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        log = (dest / "run.log").read_text(errors="replace")
        assert "expected=8 pixels=4608 mismatched=0 missing=0 extra=0" in log
        assert ("SVM triangle packing: enabled=true" in log) == bool(triangles)
        if triangles:
            assert re.search(r"SVM triangle packing: .*wide=[1-9]\d* .*mixed=[1-9]", log)
        for stride in (4, 8, 12):
            assert (f"SVM attribute packing: stride={stride} enabled=true" in log) == bool(attributes)
        film = read(dest / "film.exr")
        assert film["ViewLayer.DiffDir.R"].mean() > 0.01
        red, blue = film["ViewLayer.Albedo.R"], film["ViewLayer.Albedo.B"]
        assert red[26, 23] > 4 * blue[26, 23] and blue[26, 72] > 4 * red[26, 72]
        assert np.ptp(film["ViewLayer.Normal.X"][26, 10:86]) > .10
        films.append(film)
    raw = films[0]
    for mode, packed in enumerate(films[1:], 1):
        assert raw.keys() == packed.keys()
        for name in raw:
            np.testing.assert_allclose(raw[name], packed[name], atol=1e-5, rtol=1e-5, err_msg=name)
        print(mode, len(raw), "channels, maximum", max(np.max(np.abs(raw[k] - packed[k])) for k in raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="fallback")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
