"""Offline linear EXR regression for the USD Preview Surface base reflection.

Run with the full path to psycles_render_usd_scene. Test scenes are generated
in a new output directory. Requires OpenImageIO and NumPy, no DCC or assets.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


W, H = 769, 33


def plane(folder, *, roughness=.25, base=0., metallic=0., ior=1.42,
          linked=False, extra=None, attrs="", focal=11., roughness_map=False):
    # A distant cone delivers unit irradiance to the normal-facing plate.
    intensity = 1. / (math.pi * math.sin(math.radians(.25)) ** 2)
    ior_input = f"float inputs:ior = {ior}"
    roughness_input = f"float inputs:roughness = {roughness}"
    texture = ""
    if linked:
        image = oiio.ImageOutput.create(str(folder / "white.exr"))
        spec = oiio.ImageSpec(16, 16, 3, oiio.FLOAT)
        assert image.open(str(folder / "white.exr"), spec)
        assert image.write_image(np.ones((16, 16, 3), dtype=np.float32))
        image.close()
        ior_input = "float inputs:ior.connect = </Surface/Ior.outputs:r>"
        texture = f"""
    def Shader "Ior" {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @white.exr@
        token inputs:sourceColorSpace = "raw"
        float2 inputs:st.connect = </Surface/UV.outputs:result>
        float4 inputs:scale = ({ior}, {ior}, {ior}, 1)
        float outputs:r
    }}
    def Shader "UV" {{
        uniform token info:id = "UsdPrimvarReader_float2"
        token inputs:varname = "st"
        float2 outputs:result
    }}
"""
    if roughness_map:
        # R = 0.0625, then scale and bias produce the same 0.25 as the
        # constant plate. The other two channels cannot accidentally pass.
        path = folder / "control.1001.exr"
        image = oiio.ImageOutput.create(str(path))
        spec = oiio.ImageSpec(16, 16, 3, oiio.FLOAT)
        spec.channelnames = ["rgb.R", "rgb.G", "rgb.B"]
        assert image.open(str(path), spec)
        pixels = np.full((16, 16, 3), [.0625, .5, .875], dtype=np.float32)
        assert image.write_image(pixels)
        image.close()
        texture += """
    def Shader "Rough" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @control.%3CUDIM%3E.exr@
        token inputs:sourceColorSpace = "raw"
        float4 inputs:scale = (2, 1, 1, 1)
        float4 inputs:bias = (0.125, 0, 0, 0)
        float2 inputs:st.connect = </Surface/ST.outputs:result>
        float outputs:r
    }
    def Shader "ST" {
        uniform token info:id = "UsdPrimvarReader_float2"
        token inputs:varname = "st"
        float2 outputs:result
    }
"""
        roughness_input = "float inputs:roughness.connect = </Surface/Rough.outputs:r>"
    auxiliary = ""
    if extra is not None:
        auxiliary = f"""
def Mesh "Outside" (
    prepend apiSchemas = ["MaterialBindingAPI"]
) {{
    uniform token subdivisionScheme = "none"
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    point3f[] points = [(40,-1,0),(41,-1,0),(41,1,0),(40,1,0)]
    rel material:binding:full = </OtherMaterial>
    rel material:binding = </OtherMaterial>
}}
def Material "OtherMaterial" {{
    token outputs:surface.connect = </OtherMaterial/Shader.outputs:surface>
    def Shader "Shader" {{
        uniform token info:id = "UsdPreviewSurface"
        float inputs:metallic = {extra}
        float inputs:ior = 1.58
        token outputs:surface
    }}
}}
"""
    return f'''#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Camera" {{
    float focalLength = {focal}
    float horizontalAperture = 36
    float verticalAperture = {36 * H / W}
    float fStop = 0
    float2 clippingRange = (0.01, 100)
    double3 xformOp:translate = (0,0,5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}
def Mesh "Plane" (
    prepend apiSchemas = ["MaterialBindingAPI"]
) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-20,-20,0),(20,-20,0),(20,20,0),(-20,20,0)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    texCoord2f[] primvars:st = [(0,0),(1,0),(1,1),(0,1)] (
        interpolation = "faceVarying"
    )
    rel material:binding:full = </Surface>
    rel material:binding = </Surface>
}}
def Material "Surface" {{
    token outputs:surface.connect = </Surface/P.outputs:surface>
    {texture}
    def Shader "P" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = ({base},{base},{base})
        float inputs:metallic = {metallic}
        {roughness_input}
        {ior_input}
        {attrs}
        token outputs:surface
    }}
}}
def DistantLight "White" {{
    float inputs:angle = 0.5
    float inputs:intensity = {intensity}
    bool inputs:normalize = false
    color3f inputs:color = (1,1,1)
}}
def DomeLight "Black" {{
    color3f inputs:color = (0,0,0)
    float inputs:intensity = 0
}}
{auxiliary}'''


def read_rgb(path, shape=(H, W)):
    image = oiio.ImageInput.open(str(path))
    if not image:
        raise RuntimeError(oiio.geterror())
    channels = list(image.spec().channelnames)
    data = image.read_image(format=oiio.FLOAT)
    image.close()
    for prefix in ("Combined.", "ViewLayer.Combined.", ""):
        if all(prefix + c in channels for c in "RGB"):
            rgb = data[..., [channels.index(prefix + c) for c in "RGB"]]
            assert rgb.shape == (*shape, 3) and np.isfinite(rgb).all()
            return rgb
    raise AssertionError(channels)


def run(args):
    root = (args.out or Path(tempfile.mkdtemp(prefix="psycles-preview-"))).resolve()
    print(root, flush=True)
    results = {}
    env = os.environ.copy()
    env["PSYCLES_SAMPLE_AUDIT"] = "1"
    env["PSYCLES_SVM_BACKEND"] = "bytecode_vm"

    def check(tag, center, *, width=None, tol=.012, **params):
        folder = root / tag
        folder.mkdir(parents=True)
        usd, exr = folder / "scene.usda", folder / "combined.exr"
        usd.write_text(plane(folder, **params), encoding="utf-8")
        cmd = [str(args.renderer.resolve(strict=True)), "--usd", str(usd),
               "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", args.scheduler, "--camera",
               "/Camera", "--width", str(W), "--height", str(H), "--seed",
               "1", "--spp", "64", "--max-bounces", "2", "--out-exr",
               str(exr), "--save-aovs-dir", str(folder / "aovs")]
        (folder / "command.json").write_text(json.dumps(cmd))
        log = folder / "render.log"
        with log.open("wb") as output:
            subprocess.run(cmd, cwd=folder, env=env, stdout=output,
                           stderr=subprocess.STDOUT, check=True)
        assert f"expected=64 pixels={W * H} mismatched=0 missing=0 extra=0" in log.read_text(errors="replace")
        rgb = read_rgb(exr)
        value = np.median(rgb[12:21, 380:389], axis=(0, 1))
        y = np.median(rgb[13:20] @ [.212639, .715169, .072192], axis=0)
        fwhm = int(np.count_nonzero(y >= .5 * np.max(y)))
        results[tag] = {"center_rgb": value.tolist(), "fwhm_pixels": fwhm}
        (root / "checks.json").write_text(json.dumps(results, indent=2))
        print(tag, value, fwhm, flush=True)
        np.testing.assert_allclose(value, center, rtol=tol, atol=2.e-6, err_msg=tag)
        if width is not None:
            assert abs(fwhm - width) <= 2, (tag, fwhm, width)
        return value

    # Original hdEmbree 1170b8b390d3effadd7ae6761298f2039fd877a8, 64 spp.
    # Reference values are central 9x9 medians. The broad FWHM distinguishes
    # linear GGX alpha from the generic Principled perceptual square.
    dielectric = check("dielectric", .038464, width=173)
    check("roughness_texture", dielectric, width=173, roughness_map=True, tol=.001)
    check("metal", 1.0958, base=.8, metallic=1., width=173)
    white = check("white", 1.394, base=1., metallic=1., width=173)
    check("overbright", white, base=1.25, metallic=1., width=173, tol=.001)
    check("mixed", .719224, base=.85, metallic=.5)
    # A nonzero metal fraction selects the same base reflection even when
    # opacity is below one. A purely dielectric interface still squares r.
    partially_clear = "float inputs:opacity = 0.95"
    check("metal_opacity", 1.393870, base=1.25, metallic=1., ior=3.4,
          width=173, attrs=partially_clear)
    check("mixed_opacity", 1.309158, base=1.25, metallic=.875, ior=3.4,
          width=179, attrs=partially_clear)
    check("dielectric_interface", 5.911807, ior=3.4, width=39,
          attrs=partially_clear)
    check("diffuse", .309524, base=.85)
    check("bright_diffuse", .437082, base=1.25)
    check("tinted", (.0511, .1542, .3386),
          attrs="int inputs:useSpecularWorkflow = 1\n"
                "        color3f inputs:specularColor = (0.04,0.12,0.26)")
    minimum = check("minimum", 420.494, roughness=.001, focal=2400., tol=.04)
    check("zero", minimum, roughness=0., focal=2400., tol=.002)
    check("negative", minimum, roughness=-.1, focal=2400., tol=.002)
    maximum = check("maximum", .002565, roughness=1.)
    check("above", maximum, roughness=1.35, tol=.002)
    linked = check("linked", .309524, base=.85, linked=True)
    for extra in (0, 1):
        check("outside" + str(extra), linked, base=.85, linked=True,
              extra=extra, tol=.001)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
