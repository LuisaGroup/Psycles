"""USD entry point tests for one-interface progressive refractive caustics.

Requires NumPy and OpenImageIO. All geometry and lighting are local.
"""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio

from test_usd_opaque_reflection import read_rgb


def plane(name, material, height, xmin, xmax, *, wave=False, hidden=False):
    strips = 192 if wave else 1
    vertices, indices = [], []
    for i in range(strips + 1):
        x = xmin + (xmax - xmin) * i / strips
        z = height + (0.066 * math.sin(5 * x) if wave else 0)
        vertices.extend([(x, -10, z), (x, 10, z)])
        if i < strips:
            j = 2 * i
            indices.extend([j, j + 2, j + 3, j + 1])
    hide = "int primvars:ri:attributes:visibility:camera = 0" if hidden else ""
    return f'''def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    {hide}
    uniform token subdivisionScheme = "none"
    point3f[] points = {vertices}
    int[] faceVertexCounts = {[4] * strips}
    int[] faceVertexIndices = {indices}
    rel material:binding:full = </{material}>
    rel material:binding = </{material}>
}}
'''


def fixture(*, wave=False, blocked=False, reject=False, intensity=50000,
            frontal=False, unlinked=False, exempt=False,
            rect_width=None, normalized=False, medium_z=None):
    collection = "" if unlinked else f"""uniform bool collection:lightLink:includeRoot = 0
    prepend rel collection:lightLink:includes = </{'Bed' if reject else 'Interface'}>"""
    shadow = "prepend rel collection:shadowLink:excludes = </Block>" if exempt else ""
    stage = f'''#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Camera" {{
    float focalLength = 52
    float horizontalAperture = 36
    float verticalAperture = 18
    float fStop = 0
    float2 clippingRange = (0.005, 1000)
    double3 xformOp:translate = (0,0,5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}
def DomeLight "Black" {{
    float inputs:intensity = 0
    color3f inputs:color = (0,0,0)
}}
def Material "Sand" {{
    token outputs:surface.connect = </Sand/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.65,0.65,0.65)
        float inputs:metallic = 0
        float inputs:roughness = 1
        float inputs:ior = 1
        token outputs:surface
    }}
}}
def Material "Glass" {{
    token outputs:ri:surface.connect = </Glass/S.outputs:bxdf_out>
    def Shader "S" {{
        uniform token info:id = "PxrSurface"
        float inputs:glassIor = 1.33
        float inputs:glassRoughness = 0.001
        float inputs:reflectionGain = 1
        float inputs:refractionGain = 1
        float inputs:diffuseGain = 0
        token outputs:bxdf_out
    }}
}}
'''
    if rect_width is None:
        stage += f'''def DistantLight "Sun" {{
    {collection}
    {shadow}
    float inputs:angle = 0.53
    float inputs:intensity = {intensity}
    custom int primvars:ri:attributes:visibility:camera = 0
    float3 xformOp:rotateXYZ = (0,{0 if frontal else 25},0)
    uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
}}
'''
    else:
        stage += f'''def RectLight "Sun" {{
    {collection}
    {shadow}
    float inputs:width = {rect_width}
    float inputs:height = 4
    bool inputs:normalize = {int(normalized)}
    float inputs:intensity = {intensity}
    custom int primvars:ri:attributes:visibility:camera = 0
    double3 xformOp:translate = (0,0,101.2)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}
'''
    stage += plane("Bed", "Sand", 0, -10, 10)
    stage += plane("Interface", "Glass", 1.2, -4, 4, wave=wave)
    if blocked:
        stage += plane("Block", "Sand", 3, -8, 0, hidden=True)
    if medium_z is not None:
        stage += '''def Material "Mist" {
    token outputs:ri:volume.connect = </Mist/Medium.outputs:bxdf_out>
    def Shader "Medium" {
        uniform token info:id = "PxrVolume"
        color3f inputs:diffuseColor = (0,0,0)
        float inputs:densityFloat = 0.5
        token outputs:bxdf_out
    }
}
def Mesh "Cell" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Mist>
    double3 xformOp:translate = (0,0,SHIFT)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-8,-8,0),(8,-8,0),(8,8,0),(-8,8,0),
                        (-8,-8,1),(8,-8,1),(8,8,1),(-8,8,1)]
    int[] faceVertexCounts = [4,4,4,4,4,4]
    int[] faceVertexIndices = [0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7]
}
'''.replace("SHIFT", str(medium_z))
    return stage


def run(args):
    root = (args.out or Path(tempfile.mkdtemp(prefix="psycles-sppm-"))).resolve()
    renderer = args.renderer.resolve(strict=True)
    w, h, spp = 128, 64, 8

    def check(name, *, photons=65539, active=True, light="/Sun",
              mode="none", regular=False, batch=0, statistics=True, **kwargs):
        folder = root / name
        folder.mkdir(parents=True)
        usd, exr = folder / "scene.usda", folder / "combined.exr"
        usd.write_text(fixture(**kwargs), encoding="utf-8")
        cmd = [str(renderer), "--usd", str(usd), "--camera", "/Camera",
               "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", args.scheduler, "--material-purpose", "full",
               "--width", str(w), "--height", str(h), "--seed", "1", "--spp", str(spp),
               "--wavefront-frame-capacity", "32768", "--max-bounces", "8",
               "--no-refractive-caustics", "--no-reflective-caustics",
               "--out-exr", str(exr), "--spectral-mode", mode]
        if kwargs.get("medium_z") is not None:
            cmd += ["--include-volumes", "--volume-bounces", "2"]
        if batch:
            cmd += ["--progress-spp", str(batch)]
        if not regular:
            cmd += ["--photon-only-lights", light]
        if active:
            cmd += ["--caustics-method", "sppm", "--caustics-casters", "Interface",
                    "--caustics-receivers", "Bed", "--sppm-photons", str(photons),
                    "--sppm-radius", "0.08"]
            if statistics:
                cmd.append("--sppm-stats")
            if name != "plane":
                cmd.append("--sppm-pass")
            if regular:
                cmd += ["--caustics-lights", "Sun"]
        path = folder / "render.log"
        with path.open("wb") as log:
            subprocess.run(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"), check=True)
        log = path.read_text(errors="replace")
        assert f"expected={spp} pixels={w*h} mismatched=0 missing=0 extra=0" in log, name
        rows = re.findall(r"SPPM iteration=(\d+) emitted=(\d+) through=(\d+) "
                          r"receiver_hits=(\d+) photons=(\d+) visible_points=(\d+) "
                          r"nonempty=(\d+) merged=(\d+)", log)
        assert len(rows) == (spp if active and statistics else 0), name
        for i, row in enumerate(rows):
            step, sent, through, hits, stored, points, nonempty, merged = map(int, row)
            assert step == i and sent == photons, row
            assert stored <= hits <= through <= sent and 0 < points <= w * h, row
            assert nonempty <= points and merged >= nonempty, row
            if kwargs.get("reject"):
                assert through == merged == 0
            else:
                assert stored and merged
        rgb = read_rgb(exr, (h, w)).astype(np.float64)
        if "--sppm-pass" in cmd:
            img = oiio.ImageInput.open(str(exr))
            channels = list(img.spec().channelnames)
            data = img.read_image(format=oiio.FLOAT)
            img.close()
            contribution = data[..., [channels.index("ViewLayer.SPPM." + c) for c in "RGB"]]
            assert np.isfinite(contribution).all()
            if not regular:
                # No background or competing emitters. The caustic is
                # exactly the beauty, including the spectral sensor response.
                np.testing.assert_allclose(contribution, rgb, atol=1.e-5, rtol=1.e-5)
            else:
                assert 0.5 < contribution.mean() < 0.75
                # The camera can see isolated specular reflections of the
                # source. Do not include those in the diffuse estimate.
                assert np.median(np.abs(rgb - contribution)) < 0.005
        print(name, rgb.mean((0, 1)), flush=True)
        return rgb

    # A photon-only source cannot leak to regular light sampling.
    np.testing.assert_array_equal(check("disabled", active=False), 0)
    np.testing.assert_array_equal(check("unlinked_caster", reject=True), 0)
    flat = check("plane")
    assert 0.50 < flat.mean() < 0.75
    # Different dispatch boundaries must preserve progressive state.
    np.testing.assert_allclose(check("striped", light="Sun", batch=3), flat,
                               atol=1.e-4, rtol=1.e-4)
    shadow = check("occluded", blocked=True)
    assert shadow[:, :32].mean() < 0.7 * flat[:, :32].mean()
    np.testing.assert_allclose(shadow[:, -32:].mean(), flat[:, -32:].mean(), atol=0.005)
    exempt = check("exempt", blocked=True, exempt=True)
    np.testing.assert_allclose(exempt.mean(), flat.mean(), atol=0.01)
    # A finite radiance disc illuminates a flat Lambertian receiver. At normal
    # incidence the two crossings each carry approximately 1 - F0.
    front = check("normal", frontal=True)
    f0 = ((1.33 - 1.) / (1.33 + 1.)) ** 2
    target = 0.65 * 50000 * math.sin(math.radians(0.53 / 2)) ** 2 * (1. - f0) ** 2
    np.testing.assert_allclose(front.mean(), target, rtol=0.055)
    weak = check("weak", intensity=5000, frontal=True)
    np.testing.assert_allclose(10. * weak, front, atol=1.e-4, rtol=1.e-4)
    # Changing the photon count changes noise and the radius, not flux.
    half = check("half", photons=32771, frontal=True)
    np.testing.assert_allclose(half.mean(), front.mean(), rtol=0.035)
    wave = check("ripples", wave=True)
    assert wave.mean((0, 2)).std() > 4.0 * flat.mean((0, 2)).std()
    # Overlapping ordinary emitters must not add straight-through NEE to
    # the refracted photon estimate. Indirect reflections can still differ.
    ordinary = check("ordinary", regular=True, unlinked=True)
    np.testing.assert_allclose(ordinary.mean(), flat.mean(), rtol=0.08)
    # For a distant frontal rectangle, irradiance tends to radiance * A / d^2.
    # The small-angle estimate also checks both area and normalization factors.
    area = check("area", rect_width=4, intensity=2000)
    expected = 0.65 * 2000 * 16 / (math.pi * 100**2) * (1. - f0) ** 2
    np.testing.assert_allclose(area.mean(), expected, rtol=0.05)
    narrow = check("narrow", rect_width=2, intensity=2000)
    np.testing.assert_allclose(2 * narrow.mean(), area.mean(), rtol=0.02)
    unit = check("normalized", rect_width=4, normalized=True, intensity=32000)
    np.testing.assert_allclose(unit, area, atol=1.e-4, rtol=1.e-4)
    check("area_main", rect_width=4, intensity=2000, regular=True, unlinked=True)
    # For a distant light normal to the interface, an absorbing slab
    # beyond the camera attenuates just the incident photon. Below the
    # interface the same slab also attenuates the camera path. Allow for
    # the small off-axis length increase of oblique camera segments.
    for mode in ("none", "xyz3", "hero4"):
        clear = front if mode == "none" else check("clear_" + mode, frontal=True, mode=mode)
        for z, legs in ((6., 1), (0.1, 2)):
            fog = check(f"slab_{mode}_{legs}", frontal=True, mode=mode, medium_z=z)
            ratio = fog.mean((0, 1)) / clear.mean((0, 1))
            np.testing.assert_allclose(ratio, math.exp(-0.5 * legs), rtol=0.02)
            if mode == "xyz3" and legs == 1:
                # Counting visible points must not change which paths gather.
                # The slab is behind the camera, so every pixel sees the bed.
                quiet = check("slab_xyz3_quiet", frontal=True, mode=mode,
                              medium_z=z, statistics=False)
                assert np.all(fog.sum(axis=-1) > 0) and np.all(quiet.sum(axis=-1) > 0)
                np.testing.assert_allclose(fog, quiet, atol=1.e-4, rtol=1.e-4)
    xyz = check("spectral", mode="xyz3")
    np.testing.assert_allclose((xyz @ [0.2126, 0.7152, 0.0722]).mean(),
                               flat.mean(), rtol=0.08)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
