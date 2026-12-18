"""Run the USD CLI on overlapping analytic lights and a reflective/diffuse plate.

Requires OpenImageIO and NumPy. No DCC or source assets are required.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from test_usd_opaque_reflection import H, W, read_rgb


def fixture(*, flags="", rear=False, plate=None, invisible=False, rig="", blocker=False,
            second=False, sensor_scale=1.0):
    # The two red/blue lamps subtend different angles. An opaque foreground
    # source must stop the primary ray without hiding the blue border.
    # Face both the camera and the left half of the diffuse plate. The
    # center sees the emitter, a separate strip sees only its illumination.
    angle = 105 if plate == "oblique" else (0 if rear else 180)
    parent = 'token visibility = "invisible"' if invisible else rig
    points = ("(-20,-20,0),(20,-20,0),(20,20,0),(-20,20,0)" if plate else
              "(20,-20,0),(40,-20,0),(40,20,0),(20,20,0)")
    blue = "" if plate else """
def RectLight "Blue" {
    double3 xformOp:translate = (0,0,1)
    float xformOp:rotateY = 180
    uniform token[] xformOpOrder = ["xformOp:translate","xformOp:rotateY"]
    float inputs:width = 6
    float inputs:height = 2
    float inputs:intensity = 3
    color3f inputs:color = (0,0,1)
    custom bool visibleInPrimaryRay = true
}
"""
    # A camera-hidden black card occludes the central plate from both
    # lights. Give the blue lamp a distinct plane to avoid tied intersections.
    card = "" if not blocker else """
def Mesh "Blocker" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    int primvars:ri:attributes:visibility:camera = 0
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    rel material:binding:full = </BlackCard>
}
def Material "BlackCard" {
    token outputs:surface.connect = </BlackCard/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0,0,0)
        float inputs:metallic = 1
        token outputs:surface
    }
}
"""
    if second:
        blue = """
def RectLight "OtherLamp" {
    double3 xformOp:translate = (0,0,3.1)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    float inputs:width = 1
    float inputs:height = 2
    float inputs:intensity = 2
    color3f inputs:color = (0,0,1)
    custom bool visibleInPrimaryRay = false
}
"""
    return f'''#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Camera" {{
    float focalLength = 11
    float horizontalAperture = 36
    float verticalAperture = {36 * H * sensor_scale / W}
    float fStop = 0
    float2 clippingRange = (0.01, 100)
    double3 xformOp:translate = (0,0,5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}}
def Mesh "Plate" (
    prepend apiSchemas = ["MaterialBindingAPI"]
) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [{points}]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    rel material:binding:full = </Full>
    rel material:binding = </Other>
}}
def Material "Full" {{
    token outputs:surface.connect = </Full/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.85,0.85,0.85)
        float inputs:metallic = {1 if plate == "mirror" else 0}
        float inputs:roughness = {0.001 if plate == "mirror" else 0.5}
        float inputs:ior = 1
        token outputs:surface
    }}
}}
def Material "Other" {{
    token outputs:surface.connect = </Other/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:emissiveColor = (0,1,0)
        token outputs:surface
    }}
}}
def DomeLight "Black" {{
    float inputs:intensity = 0
    color3f inputs:color = (0,0,0)
}}
{card}
{blue}
def Xform "Rig" {{
    {parent}
    def RectLight "Red" {{
        double3 xformOp:translate = (0,0,3)
        float xformOp:rotateY = {angle}
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:rotateY"]
        float inputs:width = 1
        float inputs:height = 2
        float inputs:intensity = 2
        color3f inputs:color = (1,0,0)
        {flags}
    }}
}}
'''


def run(args):
    root = (args.out or Path(tempfile.mkdtemp(prefix="psycles-lights-"))).resolve()
    print(root, flush=True)
    results = {}

    def test(tag, expected=None, *, default="hidden", purpose="full",
             fit=None, crop=None, **params):
        folder = root / tag
        folder.mkdir(parents=True)
        usd, exr = folder / "scene.usda", folder / "combined.exr"
        usd.write_text(fixture(**params), encoding="utf-8")
        cmd = [str(args.renderer.resolve(strict=True)), "--usd", str(usd),
               "--backend", args.backend, "--device-index", str(args.device),
               "--scheduler", args.scheduler, "--camera", "/Camera",
               "--material-purpose", purpose, "--width", str(W), "--height", str(H),
               "--seed", "1", "--spp", "32", "--max-bounces", "3",
               "--out-exr", str(exr), "--save-aovs-dir", str(folder / "aovs")]
        if default is not None:
            cmd += ["--light-camera-default", default]
        if fit:
            cmd += ["--camera-fit", fit]
        if crop:
            cmd += ["--crop", ",".join(map(str, crop))]
        (folder / "command.json").write_text(json.dumps(cmd))
        log = folder / "render.log"
        with log.open("wb") as output:
            subprocess.run(cmd, cwd=folder, env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"),
                           stdout=output, stderr=subprocess.STDOUT, check=True)
        width, height = crop[2:] if crop else (W, H)
        assert f"expected=32 pixels={width * height} mismatched=0 missing=0 extra=0" in log.read_text(errors="replace")
        rgb = read_rgb(exr, (height, width))
        if fit:
            # A rect of width one at distance two. Doubling vertical
            # aperture doubles the effective horizontal gate only in fit mode.
            assert rgb.shape[:2] == (height, width)
            red = rgb[height // 2, :, 0]
            count = int(np.count_nonzero(red > 1.0))
            size = W * 11 / (2 * 36 * (2 if fit == "fit" else 1))
            assert abs(count - size) < 2, (tag, count, size)
            print(tag, "red width", count, flush=True)
            results[tag] = count
            return count
        center = np.median(rgb[12:21, 380:389], axis=(0, 1))
        oblique = params.get("plate") == "oblique"
        if oblique:
            receiver = np.median(rgb[12:21, 192:230], axis=(0, 1))
            results[tag] = dict(emitter=center.tolist(), receiver=receiver.tolist())
        else:
            results[tag] = center.tolist()
        (root / "checks.json").write_text(json.dumps(results, indent=2))
        print(tag, center, flush=True)
        if not params.get("plate"):
            border = np.median(rgb[12:21, 490:511], axis=(0, 1))
            np.testing.assert_allclose(border, [0, 0, 3], atol=1.e-4, err_msg=tag)
        if expected is not None:
            np.testing.assert_allclose(center, expected, atol=1.e-4, err_msg=tag)
        if oblique:
            print(tag, "receiver", receiver, flush=True)
            return receiver
        return center

    show = "custom bool visibleInPrimaryRay = true"
    hide = "custom bool visibleInPrimaryRay = false"
    ri = "int primvars:ri:attributes:visibility:camera = 0"
    # Direct-hit controls measured with stock hdEmbree 1170b8b39.
    test("front", [2, 0, 0], flags=show)
    test("horizontal", flags=show, fit="horizontal", sensor_scale=2)
    full_width = test("fit", flags=show, fit="fit", sensor_scale=2)
    tile_width = test("fit_crop", flags=show, fit="fit", sensor_scale=2,
                      crop=(W // 2 - 80, H // 2 - 8, 161, 17))
    assert full_width == tile_width, "crop changed the full-frame projection"
    test("backface", [0, 0, 0], flags=show, rear=True)
    test("hidden", [0, 0, 3], flags=hide, default="visible")
    test("unmarked", [0, 0, 3])
    test("wrong_namespace", [0, 0, 3], flags="custom bool inputs:visibleInPrimaryRay = true")
    test("ri_override", [0, 0, 3], flags=show + "\n        " + ri)
    test("inherited", [0, 0, 3], flags=show, invisible=True)
    # Preserve legacy additive analytic hits and the legacy unmarked default.
    test("legacy", [2, 0, 3], default=None)
    # A Glimpse primary mask affects camera hits only. Keep the built-in
    # default visible here so that a missing or ignored primvar fails.
    primary = "bool primvars:glimpse:visibility:primary = "
    def oblique(tag, value, flags="", **options):
        return test(tag, [value, 0, 0], plate="oblique", default=None,
                    flags=flags, **options)

    unmarked = oblique("oblique_default", 2)
    assert unmarked[0] > .001 and np.all(unmarked[1:] == 0), unmarked
    for name, expected, attrs in (
            ("glimpse_on", 2, primary + "1"),
            ("glimpse_off", 0, primary + "0"),
            ("ri_wins_off", 0, primary + "1\n        " + ri),
            ("ri_wins_on", 2, primary + "0\n        " + ri[:-1] + "1")):
        np.testing.assert_allclose(oblique(name, expected, attrs), unmarked, atol=1.e-5)
    np.testing.assert_allclose(
        oblique("glimpse_parent", 0, rig=primary + '0 (interpolation = "constant")'),
        unmarked, atol=1.e-5)
    np.testing.assert_allclose(
        oblique("fully_hidden", 0, primary + "1", invisible=True), 0, atol=1.e-6)
    # A hidden but active emitter still lights the plate and its reflection.
    for plate in ("matte", "mirror"):
        lit = test(plate, flags=hide, rear=True, plate=plate)
        reflected = test(plate + "_glimpse_hidden", flags=primary + "0", default=None,
                         rear=True, plate=plate)
        np.testing.assert_allclose(reflected, lit, atol=1.e-5)
        test(plate + "_invisible", [0, 0, 0], flags=show, rear=True, plate=plate,
             invisible=True)
        assert lit[0] > (1.0 if plate == "mirror" else 0.02), (plate, lit)
        np.testing.assert_allclose(lit[1:], [0, 0], atol=1.e-4)
    test("all_purpose", [0, 1, 0], plate="matte", invisible=True, purpose="all")

    # Constant primvars inherit, but local authorship can override them.
    parent = ri + ' (interpolation = "constant")'
    test("parent_hidden", [0, 0, 3], flags=show, rig=parent)
    test("child_visible", [2, 0, 3], flags="int primvars:ri:attributes:visibility:camera = 1",
         rig=parent)
    test("not_inherited", [2, 0, 0], flags=show, rig=ri + ' (interpolation = "vertex")')
    exclude = "rel collection:lightLink:excludes = </Plate>"
    shadow = "rel collection:shadowLink:excludes = </Blocker>"
    for plate, weight in (("matte", 0.25), ("mirror", 0.5)):
        def lamp(name, attrs="", **kwargs):
            return test(plate + "_" + name, flags=hide + "\n        " + attrs,
                        rear=True, plate=plate, **kwargs)

        plain = np.array(results[plate])
        scaled = lamp("scaled", "float inputs:diffuse = 0.25\n        float inputs:specular = 0.5")
        np.testing.assert_allclose(scaled, weight * plain, atol=0.001)
        np.testing.assert_allclose(lamp("excluded", exclude), 0, atol=1.e-4)
        clear = lamp("both", second=True)
        assert clear[0] > 0.02 and clear[2] > 0.02, (plate, clear)
        np.testing.assert_allclose(lamp("blocked", blocker=True, second=True), 0, atol=1.e-4)
        linked = lamp("linked", shadow, blocker=True, second=True)
        np.testing.assert_allclose(linked[1:], 0, atol=1.e-4)
        np.testing.assert_allclose(linked[0], clear[0], rtol=0.12)
        disabled = lamp("disabled", "bool inputs:shadow:enable = false",
                        blocker=True, second=True)
        np.testing.assert_allclose(disabled, linked, atol=0.003)
        # Exempting one occluder must never override the receiving set.
        both = lamp("neither", shadow + "\n        " + exclude, blocker=True, second=True)
        np.testing.assert_allclose(both, 0, atol=1.e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
