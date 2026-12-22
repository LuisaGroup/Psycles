#!/usr/bin/env python3
"""Compare scalar and dispersive boundaries through a single unit emissive panel.

The zero-density medium isolates eta orientation from volume attenuation.
The three nontrivial controls are IOR inversion by winding, invariance to
the clear medium side, and the eta-squared factor in radiance transport.
Requires Python bindings for OpenImageIO and NumPy.
"""
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
from pathlib import Path
import os

import numpy as np
import OpenImageIO as oi

from run_material_pairs import FIXTURES, run, fixture_hashes, save, runtime_hashes


def read(path, reference):
    image = oi.ImageInput.open(str(path))
    if not image:
        raise RuntimeError(oi.geterror())
    names = image.spec().channelnames
    pixels = image.read_image(format=oi.FLOAT)
    image.close()
    keys = [names.index(c if reference else "ViewLayer.Combined."+c) for c in "RGB"]
    if pixels.shape[:2] != (64, 160) or not np.isfinite(pixels[..., keys]).all():
        raise RuntimeError(f"Invalid dimensions or nonfinite values in {path}")
    return pixels[..., keys].astype(np.float64)


def values(pixels):
    result = {}
    for r, row in enumerate(("scalar", "spectral")):
        for col, name in enumerate(("inside", "outside", "inside_reversed", "outside_reversed", "light")):
            x, y = 16+32*col, 16+32*r
            result[row+"_"+name] = pixels[y-13:y+13, x-13:x+13].mean(axis=(0, 1)).tolist()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--psycles", required=True, type=Path)
    p.add_argument("--pbrt", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    scene = FIXTURES/"boundary.pbrt"
    env = dict(os.environ, LUISA_FALLBACK_THREADS="1", OMP_NUM_THREADS="1")
    info = {"fixture_sha256": fixture_hashes(scene)}
    flags = ["--spp", "256", "--seed", "17"]
    results = {}
    if args.pbrt:
        path = args.out/"reference.exr"
        info["reference"] = run([args.pbrt.resolve(), "--nthreads", 1, *flags,
                                 "--outfile", path, scene], args.out/"reference", env)
        results["reference"] = values(read(path, True))
    path, report = args.out/"candidate.exr", args.out/"report.json"
    engine = args.psycles.resolve()
    info["runtime"] = runtime_hashes(engine)
    info["candidate"] = run([engine, scene, "--backend", "fallback", *flags, "--spectrum", "xyz3",
                             "--exr", path, "--report", report], args.out/"candidate", env)
    row = json.loads(report.read_text(encoding="utf-8"))
    if not (row["complete"] and row["finite"] and row["min_spp"] == row["max_spp"] == 256 and
            row["spectrum"] == "xyz3" and not row["missing"]):
        raise RuntimeError("Incomplete scene or sample audit")
    results["candidate"] = values(read(path, False))
    save(args.out/"commands.json", info)
    save(args.out/"metrics.json", results)
    failures = []
    for arm, samples in results.items():
        for key, rgb in samples.items():
            print(f"{arm:10s} {key:28s}", *(f"{v:8.5f}" for v in rgb))
            if key.startswith("scalar_"):
                # F(3, 1) = 1/4, transmission has projected mass 3/4.
                expected = 1. if key.endswith("light") else (6.75 if key.endswith("reversed") else 1/12)
                if max(abs(v/expected-1) for v in rgb) > .03:
                    failures.append(f"{arm} {key} vs analytic {expected}")
            if key.startswith("spectral_") and "outside" in key:
                other = samples[key.replace("outside", "inside")]
                if max(abs(v/w-1) for v, w in zip(rgb, other)) > .04:
                    failures.append(f"{arm} {key} vs corresponding interior")
            if arm == "candidate" and "reference" in results:
                if max(abs(v/w-1) for v, w in zip(rgb, results["reference"][key])) > .05:
                    failures.append(f"{arm} {key} vs PBRT")
    if failures:
        raise RuntimeError(failures)


if __name__ == "__main__":
    main()
