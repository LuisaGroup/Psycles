#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PBRT-v4 sampling-only emitter regression, CPU XYZ3 versus PBRT and analytic radiance.

Run from a build with both CPU executables available:
  python tests/reference/check_pbrt_hidden_area.py --pbrt .../pbrt \
    --psycles .../psycles_render_pbrt_scene --out new-directory
The 0.5 diffuse receiver lies one unit behind the quad. At fixed x/y
camera rays, the world-space first hit distinguishes light visibility
from direct lighting. The two quad traces use *the same receiver pixel*.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pbrt"))
from pbrt_corpus import run_guarded, save, available_mib
from pbrt_compare import read_rgb
from pbrt_gbuffer import channels, vector
from run_material_pairs import digest, runtime_hashes

HEADER = '''Film "gbuffer" "integer xresolution" 96 "integer yresolution" 48 "bool savefp16" false "string coordinatesystem" "world"
PixelFilter "box"
Sampler "independent" "integer pixelsamples" 128
Integrator "volpath" "integer maxdepth" 4
LookAt 0 0 -5  0 0 0  0 1 0
Camera "orthographic"
WorldBegin
AttributeBegin
    Material "diffuse" "rgb reflectance" [.5 .5 .5]
    Shape "trianglemesh" "point3 P" [-3 -2 0 3 -2 0 3 2 0 -3 2 0]
        "integer indices" [0 2 1 0 3 2]
AttributeEnd
'''
SPHERE = '''AttributeBegin
    Translate 0 0 -1.05
    Material "diffuse" "rgb reflectance" [0 0 0]
    AreaLightSource "diffuse" "rgb L" [1 1 1]
    Shape "sphere" "float radius" 1 "float alpha" '''
PLANE = '''AttributeBegin
    Material "diffuse" "rgb reflectance" [0 0 0]
    AreaLightSource "diffuse" "rgb L" [1 1 1] "bool twosided" true
    Shape "trianglemesh" "point3 P" [-1 -1 -1   1 -1 -1   1 1 -1   -1 1 -1]
        "integer indices" [0 1 2 0 2 3] "float alpha" '''


def fixture(case):
    if case == "off":
        return HEADER
    panel = case.startswith("plane")
    alpha = '0' if case in {"hidden", "plane"} else '1'
    scene = HEADER + (PLANE if panel else SPHERE) + alpha + "\nAttributeEnd\n"
    if case == "planeNamed":
        scene = scene.replace('AreaLightSource', 'Texture "a" "float" "constant" "float value" 0\n    AreaLightSource')
        scene = scene.replace('"float alpha" 1', '"texture alpha" "a"')
    if case in {"planeFolded", "planeSpatial"}:
        texture = ('"checkerboard" "float uscale" 2 "float vscale" 2 "float tex1" 0 "float tex2" 1'
                   if case == "planeSpatial" else '"mix" "float tex1" 0 "float tex2" 0 "float amount" .5')
        scene = scene.replace('AreaLightSource', 'Texture "a" "float" ' + texture + '\n    AreaLightSource')
        scene = scene.replace('"float alpha" 1', '"point2 uv" [0 0 1 0 1 1 0 1] "texture alpha" "a"')
    return scene


def expected(case):
    """Projected solid angles of a centered spherical or rectangular emitter."""
    if case in {"off", "planeFolded"}:
        return 0.
    if case == "planeSpatial":
        return None
    if case in {"visible", "planeControl"}:
        return 1.
    q = (np.arange(12) + .5 - 6) / 24
    x, y = np.meshgrid(q, q)
    if case == "hidden":
        return float(np.mean(.5 * 1.05 / (x*x + y*y + 1.05**2)**1.5))
    e = np.zeros_like(x)
    for sx in (-1, 1):
        for sy in (-1, 1):
            u, v = x + sx, y + sy
            a, b = np.sqrt(1 + u*u), np.sqrt(1 + v*v)
            e += .5 * sx * sy * (u/a*np.arctan(v/a) + v/b*np.arctan(u/b)) / (2*np.pi)
    return float(e.mean())


def check(ok, why):
    if not ok:
        raise AssertionError(why)


def render(args, case, program, candidate):
    scene = args.out / (case + ".pbrt")
    work = args.out / case / ("candidate" if candidate else "reference")
    work.mkdir(parents=True)
    exr = work / "linear.exr"
    report, trace = work / "report.json", work / "trace.json"
    spp = 2048 if case == "hidden" else 128
    cmd = [program, "--seed", str(args.seed), "--spp", str(spp)]
    if candidate:
        cmd += [scene, "--backend", "fallback", "--spectrum", "xyz3", "--multi-ggx",
                "--gbuffer", "--exr", exr, "--report", report]
        if case in {"plane", "planeNamed", "planeControl"}:
            cmd += ["--trace", "75", "24", "0", trace]
    else:
        cmd += ["--nthreads", "1", "--outfile", exr, scene]
    argv = [str(x) for x in cmd]
    save(work / "argv.json", argv)
    if args.reserve_mib and min(available_mib()) < args.reserve_mib + 2048:
        raise RuntimeError("Insufficient headroom before " + case)
    start = time.monotonic()
    with (work / "run.log").open("xb") as log:
        rc, _, _, rss, commit = run_guarded(argv, log, work, dict(os.environ), args)
    row = dict(wall_s=time.monotonic()-start, peak_rss_mib=rss, peak_commit_mib=commit)
    check(rc == 0, f"{case} {program} exited with {rc}")
    image = read_rgb(exr)
    check(image.shape == (48, 96, 3) and np.isfinite(image).all(), str(exr))
    ch = channels(exr)[2]
    if candidate:
        r = json.loads(report.read_text())
        check(r["finite"] and r["complete"] and r["built"] and r["multi_ggx"] and
              r["min_spp"] == r["max_spp"] == spp and r["spectrum"] == "xyz3" and
              r["seed"] == args.seed and r["max_depth"] == 4 and
              np.all(ch["ViewLayer.SampleCount.X"] == spp), str(report))
    region = np.s_[18:30, 42:54]
    z = vector(ch, ("ViewLayer." if candidate else "") + "P")[region][..., 2]
    row.update(mean=float(image[region].mean()), z=float(z.mean()), expected=expected(case))
    if case == "planeSpatial":
        # Probe interiors only. PBRT filters across parity discontinuities.
        a = float(image[9:15, 33:39].mean())
        b = float(image[9:15, 57:63].mean())
        row.update(opaque=a, hole=b)
        check(a > .97 and b < .45, f"Checker alpha did not cut out a cell: {row}")
        return row
    if case in {"off", "planeFolded"}:
        check(not image.any(), "Receiver with no lights must be black")
    if case == "planeFolded":
        return row
    if case == "visible":
        check(-2.06 < row["z"] < -1.95, "Visible sphere did not intercept the camera")
    else:
        check(abs(row["z"] + (case == "planeControl")) < 1e-4, f"Wrong first hit in {case}")
    # The sphere uses a polygonal mesh and area sampling. Its variance is
    # greater than that of the two-triangle solid-angle sampler.
    check(abs(row["mean"] - row["expected"]) < (.035 if case == "hidden" else .013),
          f"{case} deviates from projected solid angle: {row}")
    if candidate and case.startswith("plane"):
        payload = json.loads(trace.read_text())
        slots = payload["slots"]
        check(payload["version"] == 3 and payload["pixel"] == [75, 24], str(trace))
        light = slots[8 + 19][0]
        bsdf, weight = slots[8 + 23][1:3]
        check(light > 0, "Missing direct-light proposal")
        if case == "planeControl":
            check(bsdf > 0 and 0 < weight < 1 and
                  abs(weight - light**2 / (light**2 + bsdf**2)) < 1e-5, "Visible MIS")
        else:
            check(bsdf == 0 and weight == 1, "Inaccessible emitter must have no competitor")
        row.update(light_pdf=light, competing_pdf=bsdf, weight=weight)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pbrt", type=Path, required=True)
    p.add_argument("--psycles", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=47)
    p.add_argument("--reserve-mib", type=int, default=0)
    p.add_argument("--timeout", type=float, default=120)
    args = p.parse_args()
    args.deadline = None
    args.out = args.out.resolve()
    args.pbrt = args.pbrt.resolve(strict=True)
    args.psycles = args.psycles.resolve(strict=True)
    args.out.mkdir(parents=True)
    save(args.out / "runtime.json", dict(pbrt=digest(args.pbrt), psycles=digest(args.psycles),
                                        libraries=runtime_hashes(args.psycles)))
    rows = {}
    for case in ("plane", "planeNamed", "planeControl", "planeFolded", "planeSpatial",
                 "visible", "off", "hidden"):
        (args.out / (case + ".pbrt")).write_text(fixture(case), encoding="utf-8")
        ref = render(args, case, args.pbrt, False)
        test = render(args, case, args.psycles, True)
        rows[case] = {"reference": ref, "candidate": test}
        print(case, ref["mean"], test["mean"], test["expected"], flush=True)
        save(args.out / "results.json", rows)
    for key in ("mean", "z", "light_pdf", "competing_pdf", "weight"):
        check(abs(rows["plane"]["candidate"][key] - rows["planeNamed"]["candidate"][key]) < 1e-5,
              "Inconsistent named constant alpha: " + key)
    print("hidden area lights verified")


if __name__ == "__main__":
    main()
