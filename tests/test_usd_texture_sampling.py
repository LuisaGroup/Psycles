"""Check USD tiled texture addressing and primary-ray mip footprints.

Run with the full path to psycles_render_usd_scene, OpenImageIO and NumPy.
The entire source scene and the EXR tiles are generated in a fresh folder.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio

from test_usd_opaque_reflection import read_rgb


W, H = 96, 64
MISSING = np.array([.125, .25, .125])
PLATE = """#usda 1.0
def Camera "Camera" {
    float focalLength = 40
    float horizontalAperture = 36
    float verticalAperture = 24
    float fStop = 0
    double3 xformOp:translate = (0,0,5)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
def Mesh "Plane" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-2.25,-1.5,0),(2.25,-1.5,0),(2.25,1.5,0),(-2.25,1.5,0)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    texCoord2f[] primvars:st = [(0,0),(3,0),(3,2),(0,2)] (interpolation = "faceVarying")
    rel material:binding:full = </Display>
}
def Material "Display" {
    token outputs:surface.connect = </Display/Surface.outputs:surface>
    def Shader "Reader" {
        uniform token info:id = "UsdPrimvarReader_float2"
        token inputs:varname = "st"
        float2 outputs:result
    }
    def Shader "Tex" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @./images/control.%3CUDIM%3E.exr@
        token inputs:sourceColorSpace = "raw"
        float4 inputs:fallback = (0.0625,0.125,0.25,1)
        float4 inputs:scale = (2,1,0.5,1)
        float4 inputs:bias = (0,0.125,0,0)
        float2 inputs:st.connect = </Display/Reader.outputs:result>
        float3 outputs:rgb
    }
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0,0,0)
        color3f inputs:emissiveColor.connect = </Display/Tex.outputs:rgb>
        token outputs:surface
    }
}
def DomeLight "Black" {
    color3f inputs:color = (0,0,0)
    float inputs:intensity = 0
}
"""


def fixture(root, checker, *, color_space="raw"):
    tiles = root / "layer" / "images"
    tiles.mkdir(parents=True)
    (root / "entry.usda").write_text(
        '#usda 1.0\n(\n    metersPerUnit = 1\n    upAxis = "Y"\n'
        '    subLayers = [@./layer/geom.usda@]\n)\n')
    authored = 'token inputs:sourceColorSpace = "raw"'
    replacement = (f'token inputs:sourceColorSpace = "{color_space}"'
                   if color_space is not None else "")
    (tiles.parent / "geom.usda").write_text(PLATE.replace(authored, replacement))
    for number in (1001, 1002, 1011, 1012, 1013):
        v, u = divmod(number - 1001, 10)
        pixels = np.empty((128, 128, 3), dtype=np.float32)
        if checker:
            pixels[:] = (np.indices(pixels.shape[:2]).sum(axis=0) % 2)[..., None]
        else:
            pixels[:64] = [(u + 1) / 8., (v + 1) / 4., 1.25]
            pixels[64:] = [(u + 1) / 8., (v + 1) / 4., .25]
        path = tiles / f"control.{number}.exr"
        image = oiio.ImageOutput.create(str(path))
        spec = oiio.ImageSpec(128, 128, 3, oiio.FLOAT)
        spec.channelnames = ["rgb.R", "rgb.G", "rgb.B"]
        assert image.open(str(path), spec)
        assert image.write_image(pixels)
        image.close()


def secondary_fixture(root, *, emissive=False):
    # The camera looks down at a diffuse floor. Only scattered rays can
    # reach the back wall above the camera. A point lamp lights both faces.
    fixture(root, False)
    body = PLATE
    if not emissive:
        body = body.replace("emissiveColor.connect", "diffuseColor.connect")
        body = body.replace("        color3f inputs:diffuseColor = (0,0,0)\n", "")
    body = body.replace("(-2.25,-1.5,0),(2.25,-1.5,0),(2.25,1.5,0),(-2.25,1.5,0)",
                        "(-18,-12,6),(-18,12,6),(18,12,6),(18,-12,6)")
    body = body.replace("[(0,0),(3,0),(3,2),(0,2)]", "[(0,0),(0,2),(3,2),(3,0)]")
    body += """
def Mesh "Floor" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-3,-2,0),(3,-2,0),(3,2,0),(-3,2,0)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    rel material:binding:full = </FloorMat>
}
def Material "FloorMat" {
    token outputs:surface.connect = </FloorMat/Surface.outputs:surface>
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (.8,.8,.8)
        float inputs:ior = 1
        float inputs:roughness = 1
        token outputs:surface
    }
}
def SphereLight "Lamp" {
    float inputs:intensity = 32
    float inputs:radius = .1
    double3 xformOp:translate = (0,0,4)
    uniform token[] xformOpOrder = ["xformOp:translate"]
}
"""
    (root / "layer" / "geom.usda").write_text(body)


def run(args):
    root = (args.out or Path(tempfile.mkdtemp(prefix="psycles-udim-"))).resolve()
    print(root, flush=True)
    env = os.environ.copy()
    env["PSYCLES_SAMPLE_AUDIT"] = "1"
    env["PSYCLES_SVM_BACKEND"] = "bytecode_vm"
    fixture(root / "colors", False)
    fixture(root / "checker", True)
    stats = {}

    def render(scene, label, spp, footprint, vt, mip="anisotropic", *,
               fallback_space=None, secondary=None):
        dst = root / label
        dst.mkdir()
        exr = dst / "combined.exr"
        cmd = [str(args.renderer.resolve(strict=True)), "--usd",
               str(root / scene / "entry.usda"), "--backend", args.backend,
               "--device-index", str(args.device), "--scheduler",
               "wavefront-staged" if vt else args.scheduler, "--camera", "/Camera",
               "--width", str(W), "--height", str(H), "--spp", str(spp),
               "--seed", "1", "--max-bounces", "2", "--material-purpose", "full",
               "--mip-mode", mip, "--texture-footprint",
               # 45 base pages of 64 KiB fit in 3 MiB. Give both modes
               # the same physical atlas to avoid testing changes in
               # normalized-coordinate bilinear rounding between layouts.
               footprint, "--vt-budget-mb", "3" if vt else "0",
               "--vt-compression", "off", "--wavefront-frame-capacity", "4096",
               "--out-exr", str(exr), "--save-aovs-dir", str(dst / "aovs")]
        # Probe pixel centers for seam ownership. A reconstruction filter
        # spanning both sides of a tile boundary legitimately mixes colors.
        if scene != "checker":
            cmd.extend(["--pixel-filter", "center"])
        if secondary is not None:
            cmd += ["--secondary-footprint", secondary]
        if fallback_space is not None:
            cmd += ["--exr-color-space", fallback_space]
        (dst / "command.json").write_text(json.dumps(cmd))
        log = dst / "render.log"
        with log.open("wb") as stream:
            subprocess.run(cmd, env=env, cwd=dst, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        output = log.read_text(errors="replace")
        assert f"expected={spp} pixels={W*H} mismatched=0 missing=0 extra=0" in output
        if vt:
            summary = output.split("PSYCLES_VT_CACHE_STATS_JSON=")[1].splitlines()[0]
            stats[label] = json.loads(summary)
            assert stats[label]["virtual_images"] == 5
            # With preflight off, the pool lifetimes and the render interval
            # cover exactly the same set of uploads, including reloaded pages.
            totals = stats[label]
            assert totals["preflight_tiles_loaded"] == 0
            pools = totals["pool_lifetime"]
            assert pools and totals["tiles_loaded"] > 0
            for pool in pools:
                assert 0 <= pool["unique"] <= pool["virtual_pages"]
                assert pool["unique"] + pool["reloads"] == pool["loads"]
                assert 0 <= pool["loads"] - pool["evictions"] <= pool["capacity"]
            for field, total in [("loads", "tiles_loaded"), ("unique", "unique_pages_loaded"),
                                 ("reloads", "tiles_reloaded"), ("evictions", "tiles_evicted")]:
                assert sum(p[field] for p in pools) == totals[total]
            assert sum(p["loads"] * p["tile_bytes"] for p in pools) == totals["bytes_loaded_total"]
        return read_rgb(exr, (H, W))

    direct = render("colors", "direct", 4, "pixel", False)
    virtual = render("colors", "paged", 4, "pixel", True)
    np.testing.assert_allclose(virtual, direct, atol=5.e-5)
    # Include the inner seam on both sides. Exclude only the outer film
    # border, where the plane ends, and the discontinuity within each tile.
    for v in range(2):
        for u in range(3):
            for top, offset in ((True, 4), (False, 20)):
                y = 32 * (1 - v) + offset
                x0, x1 = max(1, 32 * u), min(W - 1, 32 * (u + 1))
                actual = direct[y:y+8, x0:x1]
                expected = [(u+1)/4., (v+1)/4.+.125, .625 if top else .125]
                if u == 2 and v == 0:
                    expected = MISSING
                np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape),
                                           rtol=0., atol=5.e-5)
    # AP1 primaries affect source colors before UsdUVTexture scale and bias.
    # A missing tile uses the shader's fallback, never the source conversion.
    fixture(root / "untagged", False, color_space=None)
    fixture(root / "tagged", False, color_space="lin_ap1_scene")
    raw = render("colors", "raw", 4, "pixel", True, fallback_space="acescg")
    np.testing.assert_allclose(raw, virtual, rtol=0., atol=5.e-5)
    inferred = render("untagged", "ap1", 4, "pixel", True, fallback_space="acescg")
    tagged = render("tagged", "explicit", 4, "pixel", False, fallback_space="linear")
    np.testing.assert_allclose(tagged, inferred, rtol=0., atol=5.e-5)
    # Tile 1012 contains (0.25, 0.5, 0.25) below the horizontal discontinuity.
    # Use an independent rounded expected value for AP1 to Rec.709.
    np.testing.assert_allclose(inferred[23, 48], [.189104, .660201, .108879],
                               rtol=0., atol=5.e-5)
    np.testing.assert_allclose(inferred[55, 80], MISSING, rtol=0., atol=5.e-5)
    # Four texels fit in one pixel. At 16 spp the sample footprint spans
    # one texel, while a full pixel still averages the checker to gray.
    a = render("checker", "pixel1", 1, "pixel", True)
    b = render("checker", "sample1", 1, "sample", True)
    np.testing.assert_allclose(a, b, atol=1.e-6)
    gray = render("checker", "pixel16", 16, "pixel", True)
    fine = render("checker", "sample16", 16, "sample", True)
    full = render("checker", "base16", 16, "pixel", True, "mip0")
    assert (stats["sample16"]["gpu_allocated_atlas_bytes"] ==
            stats["base16"]["gpu_allocated_atlas_bytes"])
    fine_pages = stats["sample16"]["unique_pages_per_mip"]
    assert fine_pages[0] == stats["base16"]["unique_pages_per_mip"][0] > 0
    assert not any(fine_pages[1:])
    coarse_pages = stats["pixel16"]["unique_pages_per_mip"]
    assert coarse_pages[0] == 0 and any(coarse_pages[1:])
    interior = np.s_[4:28, 4:28, 0]
    np.testing.assert_allclose(gray[interior], 1., atol=1.e-5)
    assert fine[interior].std() > .01
    np.testing.assert_allclose(fine[interior], full[interior], atol=1.e-4)
    # Changing the secondary policy must preserve the primary footprint.
    primary = render("colors", "primary_projected", 4, "pixel", True, secondary="projected")
    np.testing.assert_allclose(primary, virtual, rtol=0., atol=5.e-5)
    secondary_fixture(root / "secondary")
    cone = render("secondary", "cone", 4, "pixel", True)
    projected = render("secondary", "projected", 4, "pixel", True, secondary="projected")
    finest = render("secondary", "forced", 4, "pixel", True, "mip0")
    for key in ("cone", "projected", "forced"):
        print(key, stats[key]["unique_pages_per_mip"])
    assert stats["projected"]["unique_pages_per_mip"][0] > 0
    assert stats["forced"]["unique_pages_per_mip"][0] > 0
    assert sum(stats["cone"]["unique_pages_per_mip"][4:]) > 0
    print("secondary error", np.mean(np.abs(projected-finest)), np.mean(np.abs(cone-finest)))
    print("USD UDIM addressing, missing tile, color transform and mip footprint passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
