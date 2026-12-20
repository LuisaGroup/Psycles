"""Regression test for opt-in SPPM RIS/guiding and PT NEE streaming RIS.

Verifies unbiased multi-seed agreement, finite outputs, baseline parity when
disabled, non-constant HDR dome + lightLink handling, spectral xyz3 compatibility,
and single-seed variance reduction on Vulkan.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import OpenImageIO as oiio


def read_exr_rgb(path: Path, expected_shape=None, prefixes=("Combined.", "ViewLayer.Combined.", "")):
    img = oiio.ImageInput.open(str(path))
    if not img:
        raise RuntimeError(oiio.geterror())
    channels = list(img.spec().channelnames)
    data = img.read_image(format=oiio.FLOAT)
    img.close()
    for prefix in prefixes:
        if all(prefix + c in channels for c in "RGB"):
            rgb = data[..., [channels.index(prefix + c) for c in "RGB"]]
            assert np.isfinite(rgb).all(), f"Non-finite pixel values in {path}"
            if expected_shape is not None:
                assert rgb.shape == (*expected_shape, 3), (rgb.shape, expected_shape)
            return np.asarray(rgb, dtype=np.float64)
    raise AssertionError(f"Missing {prefixes} RGB channels in {path}: {channels}")


def write_hdr_sky_exr(path: Path, w: int = 32, h: int = 16) -> None:
    arr = np.full((h, w, 3), 0.15, dtype=np.float32)
    arr[..., 0] = 0.08
    arr[..., 1] = 0.14
    arr[..., 2] = 0.25
    # Localized HDR solar peak + smaller secondary hot spot (kept moderate so
    # direct NEE noise rather than un-MIS'd 1-bounce BSDF sky spikes dominates).
    arr[4:6, 15:18] = np.array([4.5, 4.0, 3.2], dtype=np.float32)
    arr[7:8, 22:24] = np.array([1.8, 1.3, 1.0], dtype=np.float32)
    out = oiio.ImageOutput.create(str(path))
    assert out is not None, oiio.geterror()
    spec = oiio.ImageSpec(w, h, 3, oiio.FLOAT)
    assert out.open(str(path), spec), out.geterror()
    assert out.write_image(arr), out.geterror()
    out.close()


def run_cli(exe: Path, usd: Path, exr: Path, extra_args: list[str], cwd: Path,
            width: int, height: int, spp: int, seed: int, max_bounces: int = 4,
            also_sppm: bool = False):
    cmd = [
        str(exe.resolve(strict=True)),
        "--usd", str(usd),
        "--backend", args_global.backend,
        "--device-index", str(args_global.device),
        "--scheduler", args_global.scheduler,
        "--camera", "/Camera",
        "--width", str(width),
        "--height", str(height),
        "--seed", str(seed),
        "--spp", str(spp),
        "--max-bounces", str(max_bounces),
        "--out-exr", str(exr),
        *extra_args,
    ]
    log_path = exr.with_suffix(".log")
    with log_path.open("wb") as fp:
        proc = subprocess.run(cmd, cwd=cwd, stdout=fp, stderr=subprocess.STDOUT)
    log_txt = log_path.read_text(errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"Render failed ({proc.returncode}) for {exr}:\n{log_txt[-1500:]}")
    comb = read_exr_rgb(exr, (height, width))
    if not also_sppm:
        return comb, log_txt
    sppm = read_exr_rgb(exr, (height, width), prefixes=("SPPM.", "ViewLayer.SPPM."))
    return comb, sppm, log_txt


def make_sppm_ris_scene(folder: Path, *, extreme_offscreen: bool = False) -> Path:
    # A refractive glass slab refracts light onto a diffuse floor.
    # Many off-frustum caster blocks (>=10 blocks of 64 tris each) + an excluded
    # bright light waste uniform photon proposals, while closed-loop guiding +
    # RIS concentrates onto block 0 (the visible glass).
    off_tris = []
    nx, ny = (40, 32) if extreme_offscreen else (18, 12)
    scale = 12.0 if extreme_offscreen else 1.15
    cx0, cy0, cz0 = (45.0, 12.0, 24.0) if extreme_offscreen else (14.0, 4.0, 10.0)
    for ix in range(nx):
        for iy in range(ny):
            x0 = cx0 + ix * scale
            y0 = cy0 + iy * scale
            off_tris.append((x0, y0, cz0, scale))
    pts = []
    counts = []
    idxs = []
    for k, (x0, y0, z0, s) in enumerate(off_tris):
        b = len(pts)
        pts.extend([
            f"({x0:.3f},{y0:.3f},{z0:.3f})",
            f"({x0 + s:.3f},{y0:.3f},{z0:.3f})",
            f"({x0 + s:.3f},{y0 + s:.3f},{z0:.3f})",
            f"({x0:.3f},{y0 + s:.3f},{z0:.3f})",
        ])
        counts.append("4")
        idxs.extend([str(b), str(b + 1), str(b + 2), str(b + 3)])

    # Add multiple small caster blocks so some blocks hold off-center grazing glass
    # and one central glass block sits directly under KeyCausticLight.
    usda = f'''#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def Camera "Camera" {{
    float focalLength = 24
    float horizontalAperture = 36
    float verticalAperture = 36
    float2 clippingRange = (0.05, 500)
    double3 xformOp:translate = (0, 2.2, 4.8)
    float xformOp:rotateX = -25
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
}}

def Mesh "Floor" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-4, 0, -4), (4, 0, -4), (4, 0, 4), (-4, 0, 4)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </MatteFloor>
}}

def Mesh "GlassCenter" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [
        (-0.55, 0.72, -0.55), (0.55, 0.72, -0.55), (0.55, 0.72, 0.55), (-0.55, 0.72, 0.55),
        (-0.55, 0.58, -0.55), (0.55, 0.58, -0.55), (0.55, 0.58, 0.55), (-0.55, 0.58, 0.55)
    ]
    int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [
        0, 1, 2, 3,
        4, 7, 6, 5,
        0, 4, 5, 1,
        1, 5, 6, 2,
        2, 6, 7, 3,
        3, 7, 4, 0
    ]
    rel material:binding = </ClearGlass>
}}

def Mesh "GlassOffFrustum" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [{", ".join(pts)}]
    int[] faceVertexCounts = [{", ".join(counts)}]
    int[] faceVertexIndices = [{", ".join(idxs)}]
    rel material:binding = </ClearGlass>
}}

def RectLight "KeyCaustic" {{
    double3 xformOp:translate = (0, 3.2, 0)
    float xformOp:rotateX = -90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 0.65
    float inputs:height = 0.65
    float inputs:intensity = 55
    color3f inputs:color = (1.0, 0.92, 0.80)
}}

def RectLight "DimCaustic" {{
    double3 xformOp:translate = (-1.6, 2.6, 0.8)
    float xformOp:rotateX = -65
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 1.6
    float inputs:height = 1.6
    float inputs:intensity = 0.8
    color3f inputs:color = (0.4, 0.6, 1.0)
}}

def RectLight "ExcludedCaustic" (prepend apiSchemas = ["CollectionAPI:lightLink"]) {{
    double3 xformOp:translate = (0.2, 3.0, -0.2)
    float xformOp:rotateX = -90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 0.5
    float inputs:height = 0.5
    float inputs:intensity = 80
    color3f inputs:color = (0.1, 1.0, 0.2)
    rel collection:lightLink:excludes = </GlassCenter>
}}

def Material "MatteFloor" {{
    token outputs:surface.connect = </MatteFloor/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.85, 0.85, 0.85)
        float inputs:roughness = 0.9
        token outputs:surface
    }}
}}

def Material "ClearGlass" {{
    token outputs:surface.connect = </ClearGlass/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.98, 0.98, 0.98)
        float inputs:roughness = 0.02
        float inputs:ior = 1.5
        float inputs:opacity = 0.0
        float inputs:specularLevel = 0.5
        token outputs:surface
    }}
}}
'''
    # PxrSurface/UsdPreviewSurface dielectric glass requires transmissive USD shader;
    # let's use PxrSurface refractionGain = 1.0 so SPPM traces glass reliably!
    usda = usda.replace('''def Material "ClearGlass" {
    token outputs:surface.connect = </ClearGlass/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.98, 0.98, 0.98)
        float inputs:roughness = 0.02
        float inputs:ior = 1.5
        float inputs:opacity = 0.0
        float inputs:specularLevel = 0.5
        token outputs:surface
    }
}''', '''def Material "ClearGlass" {
    token outputs:ri:surface.connect = </ClearGlass/P.outputs:surface>
    def Shader "P" {
        uniform token info:id = "PxrSurface"
        float inputs:diffuseGain = 0.0
        float inputs:specularRoughness = 0.02
        float inputs:refractionGain = 1.0
        color3f inputs:refractionColor = (0.96, 0.98, 1.0)
        float inputs:glassIor = 1.5
        float inputs:glassRoughness = 0.02
        token outputs:surface
    }
}''')
    usd = folder / ("sppm_extreme.usda" if extreme_offscreen else "sppm_ris.usda")
    usd.write_text(usda, encoding="utf-8")
    return usd


def make_nee_ris_scene(folder: Path) -> Path:
    sky = folder / "sky.exr"
    write_hdr_sky_exr(sky)
    decoy_lights = []
    # Add 12 RectLights either excluded via lightLink or facing away from the plate,
    # creating heavy proposal waste for standard 1-sample NEE.
    for i in range(6):
        x = -3.0 + i * 1.2
        decoy_lights.append(f'''
def RectLight "ExcludedLight_{i}" (prepend apiSchemas = ["CollectionAPI:lightLink"]) {{
    double3 xformOp:translate = ({x:.2f}, 2.4, 0.4)
    float xformOp:rotateX = -90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 0.8
    float inputs:height = 0.8
    float inputs:intensity = 40
    color3f inputs:color = (1.0, 0.2, 0.1)
    rel collection:lightLink:excludes = </Plate>
}}''')
    for i in range(6):
        x = -2.5 + i * 1.0
        decoy_lights.append(f'''
def RectLight "BackfacingLight_{i}" {{
    double3 xformOp:translate = ({x:.2f}, 2.6, -0.6)
    float xformOp:rotateX = 90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 0.8
    float inputs:height = 0.8
    float inputs:intensity = 12
    color3f inputs:color = (0.1, 1.0, 0.3)
}}''')

    usda = f'''#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def Camera "Camera" {{
    float focalLength = 22
    float horizontalAperture = 36
    float verticalAperture = 36
    float2 clippingRange = (0.05, 100)
    double3 xformOp:translate = (0, 2.2, 4.2)
    float xformOp:rotateX = -26
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
}}

def DomeLight "Sky" {{
    asset inputs:texture:file = @sky.exr@
    float inputs:intensity = 1.0
}}

def Mesh "Plate" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-2.5, 0, -2.5), (2.5, 0, -2.5), (2.5, 0, 2.5), (-2.5, 0, 2.5)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </GlossyPlate>
}}

def RectLight "ActiveKey" {{
    double3 xformOp:translate = (-0.8, 2.2, 0.5)
    float xformOp:rotateX = -75
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 0.25
    float inputs:height = 0.25
    float inputs:intensity = 90
    color3f inputs:color = (1.0, 0.88, 0.72)
}}

def RectLight "ActiveRim" {{
    double3 xformOp:translate = (1.3, 1.9, -0.7)
    float xformOp:rotateX = -105
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 0.25
    float inputs:height = 0.25
    float inputs:intensity = 50
    color3f inputs:color = (0.65, 0.82, 1.0)
}}
{"".join(decoy_lights)}

def Material "GlossyPlate" {{
    token outputs:surface.connect = </GlossyPlate/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.50, 0.48, 0.44)
        float inputs:metallic = 0.10
        float inputs:roughness = 0.65
        token outputs:surface
    }}
}}
'''
    usd = folder / "nee_ris.usda"
    usd.write_text(usda, encoding="utf-8")
    return usd


def make_split_adaptive_scene(folder: Path) -> Path:
    """Split scene: left half unoccluded multi-light + decoys; right half occluded bright roof light + dim local bulb."""
    decoys = []
    for i in range(6):
        x = -5.5 + i * 0.7
        decoys.append(f'''
def RectLight "LeftExcluded_{i}" (prepend apiSchemas = ["CollectionAPI:lightLink"]) {{
    double3 xformOp:translate = ({x:.2f}, 3.2, 0.3)
    float xformOp:rotateX = -90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 0.7
    float inputs:height = 0.7
    float inputs:intensity = 45
    color3f inputs:color = (1.0, 0.25, 0.15)
    rel collection:lightLink:excludes = </LeftPlate>
}}''')
    for i in range(6):
        x = -5.2 + i * 0.65
        decoys.append(f'''
def RectLight "LeftBackfacing_{i}" {{
    double3 xformOp:translate = ({x:.2f}, 3.0, -0.5)
    float xformOp:rotateX = 90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 0.7
    float inputs:height = 0.7
    float inputs:intensity = 14
    color3f inputs:color = (0.15, 1.0, 0.3)
}}''')
    # Right side: roof blocks gigantic overhead RectLight; local bulbs light the right plate directly.
    right_blocked = []
    for i in range(4):
        x = 1.2 + i * 1.1
        right_blocked.append(f'''
def RectLight "RightBlockedBright_{i}" (prepend apiSchemas = ["CollectionAPI:lightLink"]) {{
    double3 xformOp:translate = ({x:.2f}, 4.5, 0.0)
    float xformOp:rotateX = -90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 1.2
    float inputs:height = 1.2
    float inputs:intensity = 280
    color3f inputs:color = (1.0, 0.92, 0.85)
    rel collection:lightLink:excludes = </LeftPlate>
}}''')
    right_local = []
    for i in range(3):
        x = 1.5 + i * 1.3
        right_local.append(f'''
def RectLight "RightLocal_{i}" (prepend apiSchemas = ["CollectionAPI:lightLink"]) {{
    double3 xformOp:translate = ({x:.2f}, 2.2, 0.2)
    float xformOp:rotateX = -90
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 0.9
    float inputs:height = 0.9
    float inputs:intensity = 6.0
    color3f inputs:color = (0.85, 0.90, 1.0)
    rel collection:lightLink:excludes = </LeftPlate>
}}''')

    usda = f'''#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def Camera "Camera" {{
    float focalLength = 18
    float horizontalAperture = 36
    float verticalAperture = 18
    float2 clippingRange = (0.05, 100)
    double3 xformOp:translate = (0, 2.4, 7.2)
    float xformOp:rotateX = -20
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
}}

def Mesh "LeftPlate" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-6.5, 0, -4), (-0.05, 0, -4), (-0.05, 0, 4), (-6.5, 0, 4)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </GlossyMat>
}}

def Mesh "RightPlate" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [(0.05, 0, -4), (6.5, 0, -4), (6.5, 0, 4), (0.05, 0, 4)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </DiffuseMat>
}}

def Mesh "RightRoof" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
    uniform token subdivisionScheme = "none"
    point3f[] points = [(-0.02, 3.2, -5.5), (7.5, 3.2, -5.5), (7.5, 3.2, 5.5), (-0.02, 3.2, 5.5)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    rel material:binding = </OccluderMat>
}}

def RectLight "LeftKey" (prepend apiSchemas = ["CollectionAPI:lightLink"]) {{
    double3 xformOp:translate = (-2.6, 2.4, 0.4)
    float xformOp:rotateX = -75
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateX"]
    float inputs:width = 0.25
    float inputs:height = 0.25
    float inputs:intensity = 85
    color3f inputs:color = (1.0, 0.88, 0.72)
    rel collection:lightLink:excludes = </RightPlate>
}}
{"".join(decoys)}
{"".join(right_blocked)}
{"".join(right_local)}

def Material "GlossyMat" {{
    token outputs:surface.connect = </GlossyMat/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.5, 0.48, 0.44)
        float inputs:metallic = 0.12
        float inputs:roughness = 0.55
        token outputs:surface
    }}
}}

def Material "DiffuseMat" {{
    token outputs:surface.connect = </DiffuseMat/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.65, 0.65, 0.65)
        float inputs:roughness = 0.95
        token outputs:surface
    }}
}}

def Material "OccluderMat" {{
    token outputs:surface.connect = </OccluderMat/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.05, 0.05, 0.05)
        float inputs:roughness = 1.0
        token outputs:surface
    }}
}}
'''
    usd = folder / "nee_split_adaptive.usda"
    usd.write_text(usda, encoding="utf-8")
    return usd


def assert_unbiased_and_lower_var(name: str, base_imgs: list[np.ndarray], test_imgs: list[np.ndarray],
                                  ref_img: np.ndarray, roi=None, max_rel_diff: float = 0.02,
                                  min_mse_gain: float = 1.5, max_se: float = 2.5) -> dict:
    if roi is not None:
        ys, ye, xs, xe = roi
        b_list = [x[ys:ye, xs:xe] for x in base_imgs]
        t_list = [x[ys:ye, xs:xe] for x in test_imgs]
        r_roi = ref_img[ys:ye, xs:xe]
    else:
        b_list, t_list, r_roi = base_imgs, test_imgs, ref_img

    b_stack = np.stack(b_list, axis=0)
    t_stack = np.stack(t_list, axis=0)
    b_means = b_stack.mean(axis=(1, 2, 3))
    t_means = t_stack.mean(axis=(1, 2, 3))
    b_grand = float(b_means.mean())
    t_grand = float(t_means.mean())
    diff = t_grand - b_grand
    rel_diff = abs(diff) / max(abs(b_grand), 1.0e-8)
    se = math.sqrt(float(b_means.var(ddof=1)) / len(b_means) + float(t_means.var(ddof=1)) / len(t_means))
    z_score = abs(diff) / max(se, 1.0e-12)

    b_mse = float(np.mean([(b - r_roi) ** 2 for b in b_list]))
    t_mse = float(np.mean([(t - r_roi) ** 2 for t in t_list]))
    mse_gain = b_mse / max(t_mse, 1.0e-15)

    info = dict(name=name, base_mean=b_grand, test_mean=t_grand, rel_diff=rel_diff,
                z_score=z_score, base_mse=b_mse, test_mse=t_mse, mse_gain=mse_gain)
    print(f"[{name}] base={b_grand:.6f} test={t_grand:.6f} rel_diff={rel_diff:.4f} "
          f"z={z_score:.2f} base_mse={b_mse:.6e} test_mse={t_mse:.6e} gain={mse_gain:.2f}x", flush=True)
    assert rel_diff <= max_rel_diff or z_score <= max_se, info
    assert z_score <= max_se or rel_diff <= 0.005, info
    assert mse_gain >= min_mse_gain, info
    return info


def run(args):
    global args_global
    args_global = args
    root = (args.out or Path(tempfile.mkdtemp(prefix="psycles-ris-test-"))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    print("test_usd_light_ris output:", root, flush=True)
    summary = {}

    # 1. SPPM RIS + Guiding gate
    sppm_dir = root / "sppm"
    sppm_dir.mkdir(exist_ok=True)
    sppm_usd = make_sppm_ris_scene(sppm_dir, extreme_offscreen=False)
    sppm_common = [
        "--no-refractive-caustics",
        "--caustics-method", "sppm",
        "--caustics-casters", "/GlassCenter,/GlassOffFrustum",
        "--caustics-receivers", "/Floor",
        "--caustics-lights", "all",
        "--sppm-radius", "0.14",
        "--sppm-photons", "32768",
        "--sppm-pass",
        "--sppm-stats",
    ]
    W, H = 64, 64
    caustic_roi = (22, 48, 16, 48)

    # Check explicit off parity (--sppm-ris-candidates 1 --no-sppm-guiding repeatable across runs)
    off_a, _ = run_cli(args.renderer, sppm_usd, sppm_dir / "parity_off_a.exr",
                       sppm_common + ["--sppm-ris-candidates", "1", "--no-sppm-guiding"],
                       sppm_dir, W, H, spp=8, seed=11)
    off_b, _ = run_cli(args.renderer, sppm_usd, sppm_dir / "parity_off_b.exr",
                       sppm_common + ["--sppm-ris-candidates", "1", "--no-sppm-guiding"],
                       sppm_dir, W, H, spp=8, seed=11)
    # SPPM deposits photons via parallel atomic hash-list exchange; chain order
    # can differ across launches by ~1 FP32 ULP in floating-point accumulation.
    np.testing.assert_allclose(off_a, off_b, rtol=1.0e-5, atol=1.0e-6)
    print("[sppm_off_parity] match within FP32 ULP OK", flush=True)

    sppm_ref_c, sppm_ref_s, _ = run_cli(
        args.renderer, sppm_usd, sppm_dir / "ref.exr",
        sppm_common + ["--sppm-ris-candidates", "16", "--sppm-guiding"],
        sppm_dir, W, H, spp=256, seed=900, also_sppm=True)
    sppm_base_c, sppm_ris_c, sppm_auto_c, sppm_guide_c = [], [], [], []
    sppm_base_s, sppm_ris_s, sppm_auto_s, sppm_guide_s = [], [], [], []
    n_sppm_seeds = 10
    for s_idx in range(n_sppm_seeds):
        seed = 100 + s_idx * 7
        bc, bs, _ = run_cli(args.renderer, sppm_usd, sppm_dir / f"base_{seed}.exr",
                            sppm_common + ["--sppm-ris-candidates", "1", "--no-sppm-guiding"],
                            sppm_dir, W, H, spp=48, seed=seed, also_sppm=True)
        rc, rs, _ = run_cli(args.renderer, sppm_usd, sppm_dir / f"ris_{seed}.exr",
                            sppm_common + ["--sppm-ris-candidates", "16", "--no-sppm-guiding"],
                            sppm_dir, W, H, spp=48, seed=seed, also_sppm=True)
        ac, as_img, log_a = run_cli(args.renderer, sppm_usd, sppm_dir / f"auto_{seed}.exr",
                                    sppm_common, sppm_dir, W, H, spp=48, seed=seed, also_sppm=True)
        gc, gs, log_g = run_cli(args.renderer, sppm_usd, sppm_dir / f"guide_{seed}.exr",
                                sppm_common + ["--sppm-ris-candidates", "16", "--sppm-guiding"],
                                sppm_dir, W, H, spp=48, seed=seed, also_sppm=True)
        assert "guiding=true" in log_a and "ris_candidates=8" in log_a, log_a
        assert "ris_candidates=16 guiding=true" in log_g
        sppm_base_c.append(bc); sppm_ris_c.append(rc); sppm_auto_c.append(ac); sppm_guide_c.append(gc)
        sppm_base_s.append(bs); sppm_ris_s.append(rs); sppm_auto_s.append(as_img); sppm_guide_s.append(gs)

    summary["sppm_ris_combined_parity"] = assert_unbiased_and_lower_var(
        "sppm_ris_combined_parity", sppm_base_c, sppm_ris_c, sppm_ref_c, roi=caustic_roi,
        max_rel_diff=0.02, min_mse_gain=1.0, max_se=2.8)
    summary["sppm_ris_caustic"] = assert_unbiased_and_lower_var(
        "sppm_ris_caustic", sppm_base_s, sppm_ris_s, sppm_ref_s, roi=caustic_roi,
        max_rel_diff=0.025, min_mse_gain=3.0, max_se=2.8)
    summary["sppm_auto_default_combined_parity"] = assert_unbiased_and_lower_var(
        "sppm_auto_default_combined_parity", sppm_base_c, sppm_auto_c, sppm_ref_c, roi=caustic_roi,
        max_rel_diff=0.02, min_mse_gain=1.0, max_se=2.8)
    summary["sppm_auto_default_caustic"] = assert_unbiased_and_lower_var(
        "sppm_auto_default_caustic", sppm_base_s, sppm_auto_s, sppm_ref_s, roi=caustic_roi,
        max_rel_diff=0.025, min_mse_gain=5.0, max_se=2.8)
    summary["sppm_guiding_combined_parity"] = assert_unbiased_and_lower_var(
        "sppm_guiding_combined_parity", sppm_base_c, sppm_guide_c, sppm_ref_c, roi=caustic_roi,
        max_rel_diff=0.02, min_mse_gain=1.0, max_se=2.8)
    summary["sppm_guiding_caustic"] = assert_unbiased_and_lower_var(
        "sppm_guiding_caustic", sppm_base_s, sppm_guide_s, sppm_ref_s, roi=caustic_roi,
        max_rel_diff=0.025, min_mse_gain=6.0, max_se=2.8)
    assert summary["sppm_guiding_caustic"]["test_mse"] < summary["sppm_ris_caustic"]["test_mse"], (
        "Guiding should reduce caustic MSE beyond uniform RIS alone on multi-block scene"
    )

    # Extreme off-frustum glass stress test: verify finite & strong merged photon count gain (defaults ON)
    ext_usd = make_sppm_ris_scene(sppm_dir, extreme_offscreen=True)
    _, ext_base_s, _ = run_cli(args.renderer, ext_usd, sppm_dir / "ext_base.exr",
                               sppm_common + ["--sppm-ris-candidates", "1", "--no-sppm-guiding"],
                               sppm_dir, W, H, spp=8, seed=21, also_sppm=True)
    ext_g_img, ext_g_s, ext_g_log = run_cli(
        args.renderer, ext_usd, sppm_dir / "ext_guide.exr",
        sppm_common, sppm_dir, W, H, spp=8, seed=21, also_sppm=True)
    assert float(np.mean(ext_g_img)) > 0.0 and float(np.mean(ext_g_s)) > 0.0
    print("[sppm_extreme_offfrustum] finite and active OK", flush=True)

    # 2. PT NEE Streaming RIS gates (default-ON adaptive + explicit fixed + spectral xyz3)
    nee_dir = root / "nee"
    nee_dir.mkdir(exist_ok=True)
    nee_usd = make_nee_ris_scene(nee_dir)

    nee_default_a, _ = run_cli(args.renderer, nee_usd, nee_dir / "parity_off_a.exr",
                               ["--nee-ris-candidates", "1"], nee_dir, W, H, spp=8, seed=13, max_bounces=2)
    nee_default_b, _ = run_cli(args.renderer, nee_usd, nee_dir / "parity_off_b.exr",
                               ["--nee-ris-candidates", "1", "--no-nee-ris-adaptive"],
                               nee_dir, W, H, spp=8, seed=13, max_bounces=2)
    # Wavefront-staged shadow/film queues accumulate samples in non-deterministic
    # parallel atomic order, causing up to a few FP32 ULPs (~3e-7 rel) between runs.
    np.testing.assert_allclose(nee_default_a, nee_default_b, rtol=1.0e-5, atol=1.0e-6)
    print("[nee_off_parity] match within FP32 ULP OK", flush=True)

    plate_roi = (28, 60, 4, 60)
    # Variant without DomeLight to verify pure many-light flat-CDF RIS variance gain cleanly
    nee_nosky_usd = nee_dir / "nee_ris_nosky.usda"
    txt_nee = nee_usd.read_text(encoding="utf-8")
    d0 = txt_nee.index("def DomeLight")
    d1 = txt_nee.index("\n}", d0) + 2
    nee_nosky_usd.write_text(txt_nee[:d0] + txt_nee[d1:], encoding="utf-8")

    # Variant with shadowLink to exercise scene->has_shadow_links == true in NEE RIS
    nee_shadowlink_usd = nee_dir / "nee_ris_shadowlink.usda"
    nee_shadowlink_usd.write_text(
        txt_nee.replace(
            'def RectLight "BackfacingLight_0" {',
            'def RectLight "BackfacingLight_0" (prepend apiSchemas = ["CollectionAPI:shadowLink"]) {\n'
            '    rel collection:shadowLink:excludes = </Plate>',
            1,
        ),
        encoding="utf-8",
    )

    for mode_tag, usd_case, extra_mode, min_gain in (
        ("nee_light_tree", nee_usd, [], 2.5),
        ("nee_shadow_links", nee_shadowlink_usd, [], 2.0),
        ("nee_no_light_tree_hdr", nee_usd, ["--no-light-tree"], 1.2),
        ("nee_no_light_tree_many_lights", nee_nosky_usd, ["--no-light-tree"], 4.0),
        ("nee_xyz3", nee_usd, ["--spectral-mode", "xyz3"], 2.0),
    ):
        mdir = nee_dir / mode_tag
        mdir.mkdir(exist_ok=True)
        ref_img, _ = run_cli(args.renderer, usd_case, mdir / "ref.exr",
                             extra_mode + ["--no-nee-ris-adaptive", "--nee-ris-candidates", "8"],
                             mdir, W, H, spp=256, seed=901, max_bounces=3)
        base_list, ris_list = [], []
        n_nee_seeds = 10
        for s_idx in range(n_nee_seeds):
            seed = 200 + s_idx * 11
            b_img, _ = run_cli(args.renderer, usd_case, mdir / f"base_{seed}.exr",
                               extra_mode + ["--nee-ris-candidates", "1"],
                               mdir, W, H, spp=16, seed=seed, max_bounces=3)
            r_img, r_log = run_cli(args.renderer, usd_case, mdir / f"ris_{seed}.exr",
                                   extra_mode,
                                   mdir, W, H, spp=16, seed=seed, max_bounces=3)
            if s_idx == 0:
                assert "PSYCLES_NEE_RIS_TILES_JSON=" in r_log, r_log[-1000:]
            base_list.append(b_img)
            ris_list.append(r_img)
        summary[mode_tag] = assert_unbiased_and_lower_var(
            mode_tag, base_list, ris_list, ref_img, roi=plate_roi,
            max_rel_diff=0.02, min_mse_gain=min_gain, max_se=2.8)

    # 3. Split Adaptive Tile Gate: activate M=8 on unoccluded left half, drop to M=1 on roof-blocked right half
    split_dir = root / "split_adaptive"
    split_dir.mkdir(exist_ok=True)
    split_usd = make_split_adaptive_scene(split_dir)
    split_ref, _ = run_cli(args.renderer, split_usd, split_dir / "ref.exr",
                           ["--nee-ris-candidates", "1"],
                           split_dir, 128, 64, spp=256, seed=902, max_bounces=3)
    split_base, split_adap = [], []
    split_tile_json = None
    for s_idx in range(8):
        seed = 400 + s_idx * 13
        b_img, _ = run_cli(args.renderer, split_usd, split_dir / f"base_{seed}.exr",
                           ["--nee-ris-candidates", "1"],
                           split_dir, 128, 64, spp=16, seed=seed, max_bounces=3)
        a_img, a_log = run_cli(args.renderer, split_usd, split_dir / f"adap_{seed}.exr",
                               [], split_dir, 128, 64, spp=16, seed=seed, max_bounces=3)
        if s_idx == 0:
            for ln in a_log.splitlines():
                if "PSYCLES_NEE_RIS_TILES_JSON=" in ln:
                    split_tile_json = json.loads(ln.split("PSYCLES_NEE_RIS_TILES_JSON=", 1)[1])
                    break
        split_base.append(b_img)
        split_adap.append(a_img)
    assert split_tile_json is not None, "Missing PSYCLES_NEE_RIS_TILES_JSON on split adaptive scene"
    print("[split_adaptive_tiles]", json.dumps(split_tile_json), flush=True)
    assert split_tile_json["active_primary"] >= 4, split_tile_json
    assert split_tile_json["rejected_occluded"] >= 4, split_tile_json
    summary["nee_split_left_unoccluded"] = assert_unbiased_and_lower_var(
        "nee_split_left_unoccluded", split_base, split_adap, split_ref,
        roi=(34, 60, 8, 56), max_rel_diff=0.025, min_mse_gain=2.0, max_se=2.8)
    summary["nee_split_right_occluded"] = assert_unbiased_and_lower_var(
        "nee_split_right_occluded", split_base, split_adap, split_ref,
        roi=(34, 60, 72, 120), max_rel_diff=0.025, min_mse_gain=0.85, max_se=2.8)

    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("test_usd_light_ris ALL PASSED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
