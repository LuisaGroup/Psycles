#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PBRT Lambertian support, light sampling, projected area and media.

Runs only the CPU backend. Use a fresh --output directory. Requires Python
NumPy and OpenImageIO, the Psycles PBRT entry and the PBRT-v4 reference.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import numpy as np

from generate_material_charts import CARD, png
from run_material_pairs import digest, fixture_hashes, run, runtime_hashes, save

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pbrt"))
from pbrt_compare import read_rgb
from pbrt_gbuffer import channels, vector


RHO, SIGMA, THICKNESS = .635, .75, .2
DIRECTIONS = {"lower": .2, "upper": -.2, "dome": 0., "pass": 0., "blocked": .2}
HEAD = """Film "gbuffer" "integer xresolution" 128 "integer yresolution" 32 "bool savefp16" false "string coordinatesystem" "world"
PixelFilter "box"
Sampler "independent" "integer pixelsamples" 256
Integrator "volpath" "integer maxdepth" 5
LookAt 0 0 -8  0 0 0  0 1 0
Camera "orthographic"
WorldBegin
"""


def cards(out):
    body, normals = "", []
    for k, angle in enumerate((0, 60, 78, 84)):
        s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
        material = f'Material "diffuse" "rgb reflectance" [{RHO} {RHO} {RHO}]'
        n = np.array([0., 0., -1.])
        if k:
            values = [round(127.5 * (1+x)) for x in (s, 0., c)]
            png(out/f"n{k}.png", values, values)
            n = (np.array(values) / 127.5 - 1) * [1, -1, -1]
            n /= np.linalg.norm(n)
            material += f' "string normalmap" "n{k}.png"'
        normals.append(n)
        body += f"AttributeBegin\nTranslate {2*k-3} 0 0\n{material}\n{CARD}\nAttributeEnd\n"
    return body, normals


def make_scene(out, case, body):
    z = DIRECTIONS[case]
    x = math.sqrt(1-z*z)
    light = 'LightSource "infinite" "rgb L" [1 1 1]\n'
    if z:
        light = f'LightSource "distant" "point3 from" [{x:.10g} 0 {z}] "point3 to" [0 0 0] "rgb L" [1 1 1]\n'
    # Normal points to the camera. Crossing Ng from any card enters "ink".
    # A null boundary passes shadow rays. A true, index-matched dielectric
    # blocks a direct shadow connection but transmits the BSDF continuation.
    exit_material = 'Material "dielectric" "float eta" 1' if case in ("pass", "blocked") else 'Material "interface"'
    slab = f"""
AttributeBegin
{exit_material}
Shape "trianglemesh"
    "point3 P" [-64 -64 {THICKNESS}   64 -64 {THICKNESS}   64 64 {THICKNESS}   -64 64 {THICKNESS}]
    "integer indices" [0 1 2 0 2 3]
AttributeEnd
"""
    ink = f'MakeNamedMedium "ink" "string type" "homogeneous" "rgb sigma_a" [{SIGMA} {SIGMA} {SIGMA}] "rgb sigma_s" [0 0 0]\n'
    scene = out/f"{case}.pbrt"
    scene.write_text(HEAD+ink+'MediumInterface "ink" ""\n'+light+body+slab, encoding="utf-8")
    return scene


def expected(n, case):
    if case == "blocked":
        return 0.
    z = DIRECTIONS[case]
    if z:
        cosine = max(float(n @ [math.sqrt(1-z*z), 0, z]), 0.)
        light = math.exp(-SIGMA*THICKNESS/z) if z > 0 else 1.
        return RHO * cosine * light / math.pi
    # Integrate lost dome light on the far side, z = cos(theta) > 0.
    # At fixed z, dot(Ns, w) = h*cos(phi) - a. Integrate the positive
    # part over phi analytically, then integrate z by the midpoint rule.
    s = math.sqrt(max(0., 1.-n[2]**2))
    if not s:
        return RHO
    mu = (np.arange(32768)+.5) * s / 32768
    h, a = np.sqrt(1.-mu**2)*s, -n[2]*mu
    arc = np.arccos(np.clip(a/h, 0, 1))
    weight = (2/math.pi) * (h*np.sin(arc) - a*arc)
    if abs((1+n[2])*.5 - s*weight.mean()) > 2.e-7:
        raise ValueError("Projected hemisphere quadrature failed")
    return float(RHO * (1 + s * (weight * np.expm1(-SIGMA*THICKNESS/mu)).mean()))


def measure(path, case, normals, candidate):
    rgb = read_rgb(path)
    if rgb.shape != (32, 128, 3):
        raise ValueError(f"Wrong chart dimensions for {path}")
    ns = vector(channels(path)[2], "ViewLayer.Ns" if candidate else "Ns")
    rows = []
    for j, n in enumerate(normals):
        block = np.s_[8:24, 8+32*j:24+32*j]
        ref = expected(n, case)
        values = rgb[block].mean(2)
        actual = float(values.mean())
        se = float(values.std(ddof=1)/math.sqrt(values.size))
        error_n = float(np.linalg.norm(ns[block].mean((0, 1))-n))
        # This scalar neutral-light oracle deliberately averages RGB. It
        # does not validate channel-wise spectral reconstruction.
        ok = error_n < 1.e-4 and abs(actual-ref) < .001 + 6*se
        if ref == 0.:
            ok &= bool(np.all(rgb[block] == 0.))
        rows.append(dict(expected=ref, observed=actual, se=se, normal_residual=error_n, passed=bool(ok)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pbrt", type=Path, required=True)
    p.add_argument("--psycles", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    oracle, app, out = [path.resolve() for path in (args.pbrt, args.psycles, args.output)]
    out.mkdir(parents=True)
    body, normals = cards(out)
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    results = {"runtime": runtime_hashes(app), "cases": {}}
    ok = True
    for case in DIRECTIONS:
        scene = make_scene(out, case, body)
        details = {"inputs": fixture_hashes(scene)}
        for tag, exe in (("reference", oracle), ("candidate", app)):
            stem = out/f"{case}-{tag}"
            destination = stem.with_suffix(".exr")
            report = stem.with_suffix(".json")
            cmd = [exe, "--seed", args.seed, "--spp", 256]
            if tag == "candidate":
                cmd += [scene, "--backend", "fallback", "--spectrum", "xyz3", "--multi-ggx",
                        "--gbuffer", "--exr", destination, "--report", report]
            else:
                cmd += ["--nthreads", 1, "--outfile", destination, scene]
            entry = run(cmd, stem, env)
            if tag == "candidate":
                audit = json.loads(report.read_text(encoding="utf-8"))
                for k, value in {"parsed": True, "built": True, "assets_ok": True, "complete": True,
                                 "finite": True, "missing": [], "min_spp": 256, "max_spp": 256,
                                 "seed": args.seed, "max_depth": 5, "multi_ggx": True, "spectrum": "xyz3"}.items():
                    if audit.get(k) != value:
                        raise RuntimeError(f"{case}: incorrect {k}={audit.get(k)}")
            rows = measure(destination, case, normals, tag == "candidate")
            ok &= all(r["passed"] for r in rows)
            print(case, tag, [round(r["observed"], 6) for r in rows])
            details[tag] = {**entry, "sha256": digest(destination), "cards": rows}
        if fixture_hashes(scene) != details["inputs"] or runtime_hashes(app) != results["runtime"]:
            raise RuntimeError("Inputs changed during the check")
        results["cases"][case] = details
        save(out/"summary.json", results)
    if not ok:
        raise SystemExit("One or more frame or medium checks failed")


if __name__ == "__main__":
    main()
