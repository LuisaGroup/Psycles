"""Check textured emission, light samples and hits with no competing sampler.

The reference for the diffuse receiver is the integral over the two actual
rectangles. There is no dependence on PT or a checked-in reference image.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio

from test_usd_opaque_reflection import read_rgb

WIDTH, HEIGHT = 64, 32
BLUE = (.125, .25, .5)
RED = (.625, .125, .0625)
HEADER = '''#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Camera" {
    float focalLength = 52
    float horizontalAperture = 36
    float verticalAperture = 18
    float fStop = 0
    float2 clippingRange = (0.005, 1000)
    double3 xformOp:translate = (0,0,5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def DomeLight "Black" {
    float inputs:intensity = 0
    color3f inputs:color = (0,0,0)
}
'''


def material(name, emit, albedo=0, opacity=None):
    texture = '''
    def Shader "Coord" {
        uniform token info:id = "UsdPrimvarReader_float2"
        token inputs:varname = "st"
        float2 outputs:result
    }
    def Shader "Texture" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @panel.exr@
        token inputs:sourceColorSpace = "raw"
        float2 inputs:st.connect = </Panel/Coord.outputs:result>
        float3 outputs:rgb
    }''' if emit == 'tex' else ''
    glow = ("color3f inputs:emissiveColor.connect = </Panel/Texture.outputs:rgb>" if texture
            else f"color3f inputs:emissiveColor = {emit}")
    if opacity is not None:
        glow += f"\n        float inputs:opacity = {opacity}"
    return f'''def Material "{name}" {{
    token outputs:surface.connect = </{name}/S.outputs:surface>
    {texture}
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = ({albedo},{albedo},{albedo})
        {glow}
        float inputs:metallic = 0
        float inputs:roughness = 1
        float inputs:ior = 1
        token outputs:surface
    }}
}}
'''


def quad(name, surface, z, x0, x1, y0, y1, flip=False):
    return f'''def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [({x0},{y0},{z}),({x1},{y0},{z}),({x1},{y1},{z}),({x0},{y1},{z})]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = {[3,2,1,0] if flip else [0,1,2,3]}
    texCoord2f[] primvars:st = [(0,0),(1,0),(1,1),(0,1)] (interpolation = "vertex")
    rel material:binding:full = </{surface}>
    rel material:binding = </{surface}>
}}
'''


def make_scene(directory, fixture):
    directory.mkdir(parents=True, exist_ok=True)
    if fixture.endswith("constant"):
        emission = BLUE
    else:
        emission = "tex"
        data = np.full((16, 32, 3), BLUE, np.float32)
        if fixture == "visible-uv":
            data[:, 16:] = RED
        if fixture == "indirect-half":
            # Half of the emission samples are black. Rejecting one of them
            # must not cull the separately sampled direct light strategy.
            data[:, 16:] = 0
        file = str(directory / "panel.exr")
        tex = oiio.ImageOutput.create(file)
        assert tex.open(file, oiio.ImageSpec(32, 16, 3, oiio.FLOAT))
        assert tex.write_image(data)
        tex.close()
    text = HEADER + material("Panel", emission)
    if fixture.startswith("visible"):
        text += quad("Glow", "Panel", 0, -2, 2, -1, 1)
    else:
        text += (quad("Glow", "Panel", 2, -.6, .6, .85, 2, flip=True)
                 + material("Diffuse", (0, 0, 0), .75)
                 + quad("Receiver", "Diffuse", 0, -4, 4, -4, 4))
    if fixture in ("blocked", "translucent", "two-layers"):
        # Separate meshes reuse local triangle indices 0 and 1. The blocker
        # spans every light-to-receiver segment while staying outside the gate.
        opacity = 1. if fixture == "blocked" else .5
        text += material("Mask", (0, 0, 0), opacity=opacity)
        text += quad("Occluder", "Mask", 1.85, -1, 1, .62, 2.2)
        if fixture == "two-layers":
            text += quad("Layer2", "Mask", 1.8, -1, 1, .62, 2.2)
    usd = directory / "scene.usda"
    usd.write_text(text, encoding="utf-8")
    return usd


def reflected_rgb():
    # Integrate albedo * Le * cos(theta_i) * cos(theta_o) / (pi * r^2)
    # over the 1.2 x 1.15 light at z=2, averaging over the pinhole gate.
    u, w = np.polynomial.legendre.leggauss(16)
    x = u[:, None, None, None] * 5 * 18 / 52 - u[None, None, :, None] * .6
    y = u[None, :, None, None] * 5 * 9 / 52 - 1.425 - u[None, None, None, :] * .575
    kernel = 4 / (np.pi * (x * x + y * y + 4) ** 2)
    mean = np.einsum("ijkl,i,j,k,l->", kernel, w, w, w, w) / 16
    return np.array(BLUE) * .75 * 1.2 * 1.15 * mean


def render(args, usd, kind, seed, spp):
    directory = usd.parent / f"{kind}-{seed}"
    directory.mkdir()
    exr = directory / "combined.exr"
    cmd = [str(args.renderer), "--usd", str(usd), "--camera", "/Camera",
           "--backend", args.backend, "--device-index", str(args.device),
           "--scheduler", args.scheduler, "--material-purpose", "full",
           "--width", str(WIDTH), "--height", str(HEIGHT), "--seed", str(seed),
           "--spp", str(spp), "--wavefront-frame-capacity", "32768",
           "--max-bounces", "2", "--out-exr", str(exr), "--spectral-mode", "none",
           "--no-light-tree", "--integrator", kind]
    logfile = directory / "render.log"
    with logfile.open("wb") as log:
        p = subprocess.run(cmd, env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"),
                           cwd=directory, stdout=log, stderr=subprocess.STDOUT, timeout=360)
    report = logfile.read_text(errors="replace")
    assert not p.returncode, (cmd, report[-1800:])
    audit = f"expected={spp} pixels={WIDTH * HEIGHT} mismatched=0 missing=0 extra=0"
    assert audit in report, (logfile, report[-1800:])
    if usd.parent.name.startswith("indirect"):
        # The dim constant emitter is visible to BSDF hits but excluded
        # from light sampling. Using a texture enables the competing strategy.
        count = 0 if usd.parent.name.endswith("constant") else 2
        assert f"emissive_triangles={count}," in report, logfile
    return read_rgb(exr, (HEIGHT, WIDTH)).astype(np.float64)


def check(actual, expected, label):
    # Variance changes intensity, but a neutral receiver cannot shift hue.
    print(label, "linear RGB", actual, "expected", expected, flush=True)
    np.testing.assert_allclose(actual / actual.sum(), expected / np.sum(expected),
                               rtol=2.e-4, atol=1.e-6, err_msg=label)
    np.testing.assert_allclose(actual, expected, rtol=.06, atol=0, err_msg=label)


def run(args):
    args.renderer = args.renderer.resolve(strict=True)
    out = (args.out or Path(tempfile.mkdtemp(prefix="psycles-bidir-"))).resolve()
    print(out, flush=True)
    failures = []
    for fixture in ("visible-uv", "visible-constant", "indirect-constant", "indirect-tex",
                    "indirect-half", "blocked", "translucent", "two-layers"):
        usd = make_scene(out / fixture, fixture)
        for kind in ("path", "bdpt", "pssmlt", "mmlt"):
            label = f"{fixture} {kind}"
            try:
                if fixture == "blocked":
                    image = render(args, usd, kind, 42, 96)
                    np.testing.assert_allclose(image, 0., rtol=0, atol=1.e-7, err_msg=label)
                elif fixture.startswith("visible"):
                    # Sample the two interiors, far from the bilinear texture seam.
                    image = render(args, usd, kind, 42, 96)
                    check(image[6:26, 6:23].mean((0, 1)), BLUE, label + " left")
                    check(image[6:26, 41:58].mean((0, 1)),
                          RED if fixture == "visible-uv" else BLUE, label + " right")
                else:
                    samples = [render(args, usd, kind, seed, 192) for seed in (42, 137)]
                    # Symmetry about x=0 divides the receiver integral equally.
                    # Each separate 50% visibility layer multiplies throughput once.
                    scale = {"indirect-half": .5, "translucent": .5, "two-layers": .25}.get(fixture, 1.)
                    check(np.mean(samples, axis=(0, 1, 2)), reflected_rgb() * scale, label)
            except AssertionError as error:
                failures.append((label, error))
                print(label, error, flush=True)
    if failures:
        labels = ", ".join(label for label, _ in failures)
        raise AssertionError(f"Failed emission checks for {labels}") from failures[0][1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
