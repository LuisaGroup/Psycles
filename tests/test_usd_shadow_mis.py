"""Check shadow-only transparency and linear light addition through the USD renderer."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


def scene(texture, sun, layers=1, thin=True, offset=0):
    # A pure red source must not darken a blue sky. A narrow field of view
    # and a large neutral card isolate transmission from edge effects.
    text = f"""#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Cam" {{
    float focalLength = 1000
    float horizontalAperture = 36
    float verticalAperture = 18
    float fStop = 0
    float2 clippingRange = (0.001, 1000)
    double3 xformOp:translate = (0,0,5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}
def DomeLight "Sky" {{
    color3f inputs:color = (0,0,1)
    float inputs:intensity = 1
    asset inputs:texture:file = @{texture.as_posix()}@
    token inputs:texture:format = "latlong"
}}
def Material "Floor" {{
    token outputs:surface.connect = </Floor/B.outputs:surface>
    def Shader "B" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (1,1,1)
        float inputs:ior = 1
        float inputs:roughness = 1
        token outputs:surface
    }}
}}
def Mesh "Receiver" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    rel material:binding = </Floor>
    point3f[] points = [(-20,-20,-1),(20,-20,-1),(20,20,-1),(-20,20,-1)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    uniform token subdivisionScheme = "none"
}}
"""
    if sun:
        text += """def DistantLight "Sun" {
    float inputs:intensity = 62000
    color3f inputs:color = (1,0,0)
    float inputs:angle = 0.5
}
"""
    text += f"""def Material "InterfaceGlass" {{
    token outputs:ri:surface.connect = </InterfaceGlass/B.outputs:bxdf_out>
    def Shader "B" {{
        uniform token info:id = "PxrSurface"
        float inputs:refractionGain = 1
        float inputs:reflectionGain = 1
        float inputs:diffuseGain = 0
        float inputs:glassRoughness = 0.001
        float inputs:glassIor = 1.33
        float inputs:thinShadow = {int(thin)}
        token outputs:bxdf_out
    }}
}}
"""
    for i in range(layers):
        text += f"""def Mesh "Interface{i}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    rel material:binding = </InterfaceGlass>
    point3f[] points = [(-100,-100,0),(100,-100,0),(100,100,0),(-100,100,0)]
    double3 xformOp:translate = ({offset}, 0, {0.25*i})
    uniform token[] xformOpOrder = ["xformOp:translate"]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    uniform token subdivisionScheme = "none"
}}
"""
    return text


def run(args):
    out = (args.out or Path(tempfile.mkdtemp(prefix="psycles-shadow-mis-"))).resolve()
    out.mkdir(exist_ok=True, parents=True)
    exe = args.renderer.resolve(strict=True)
    texture = out / "white.exr"
    image = oiio.ImageOutput.create(str(texture))
    if not image.open(str(texture), oiio.ImageSpec(64, 32, 3, oiio.FLOAT)):
        raise RuntimeError(image.geterror())
    try:
        if not image.write_image(np.ones((32, 64, 3), dtype=np.float32)):
            raise RuntimeError(image.geterror())
    finally:
        image.close()

    def render(name, sun, *, layers=1, thin=True, offset=0, flat=False):
        folder = out / name
        folder.mkdir()
        src = folder / "test.usda"
        src.write_text(scene(texture, sun, layers, thin, offset), encoding="utf8")
        exr = folder / "combined.exr"
        cmd = [str(exe), "--usd", str(src), "--camera", "/Cam", "--material-purpose", "full",
               "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", args.scheduler, "--wavefront-frame-capacity", "8192",
               "--width", "48", "--height", "24", "--spp", "256", "--seed", "1",
               "--max-bounces", "20", "--transmission-bounces", "16",
               "--transparent-bounces", "16", "--no-refractive-caustics",
               "--no-reflective-caustics", "--vt-budget-mb", "0", "--out-exr", str(exr)]
        if flat:
            cmd.append("--no-light-tree")
        with (folder / "render.log").open("wb") as log:
            subprocess.run(cmd, cwd=folder, env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        audit = (folder / "render.log").read_text(errors="replace")
        assert "expected=256 pixels=1152 mismatched=0 missing=0 extra=0" in audit
        im = oiio.ImageInput.open(str(exr))
        try:
            names = list(im.spec().channelnames)
            rgb = im.read_image()[..., [names.index("ViewLayer.Combined." + c) for c in "RGB"]]
        finally:
            im.close()
        assert np.isfinite(rgb).all()
        mean = np.mean(rgb, axis=(0, 1), dtype=np.float64)
        print(name, mean, flush=True)
        return mean

    sky = render("sky", False)
    both = render("both", True)
    flat = render("flat", True, flat=True)
    # A shadow-only skip has no competing path through a dielectric.
    # The sky is spatially constant, including the Fresnel reflection.
    np.testing.assert_allclose(sky, [0., 0., 1.], atol=0.02)
    np.testing.assert_allclose(both[2], sky[2], atol=0.025)
    np.testing.assert_allclose(flat, both, atol=0.025)
    assert both[0] > 1.0
    # Five crossings force the four-hit traversal to continue. A switched
    # shader outside the rays must leave ordinary MIS intact.
    stack = render("stack", True, layers=5)
    miss = render("miss", True, offset=2000)
    physical = render("physical", True, thin=False)
    np.testing.assert_allclose(stack[2], sky[2], atol=0.04)
    np.testing.assert_allclose(miss[2], 1., atol=0.015)
    # With the straight skip disabled and PT caustics off only reflection
    # survives here. Its normal-incidence energy is the dielectric F0.
    expected = ((1.33 - 1.) / (1.33 + 1.)) ** 2
    np.testing.assert_allclose(physical, [0., 0., expected], atol=0.004)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
