#!/usr/bin/env python3
"""XYZ3 check of peak-normalized thermal volume emission against PBRT.

Run from any directory with --psycles, --pbrt and a fresh --out directory.
The optional --baseline executable is diagnostic only. It uses the same XYZ3
inputs and cannot serve as the reference. Requires OpenImageIO and NumPy.
"""
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import OpenImageIO as oi

from run_material_pairs import FIXTURES, digest, fixture_hashes, run, runtime_hashes, save


def measure(path, reference):
    f = oi.ImageInput.open(str(path))
    if not f:
        raise RuntimeError(oi.geterror())
    channels = f.spec().channelnames
    data = f.read_image(format=oi.FLOAT)
    f.close()
    indices = [channels.index(c if reference else "ViewLayer.Combined."+c) for c in "RGB"]
    image = data[..., indices].astype(np.float64)
    if image.shape != (64, 192, 3) or not np.isfinite(image).all():
        raise RuntimeError(f"Invalid output: {path}")
    # One trilinear plateau spans 16 pixels. Keep 12 of those for the audit.
    values = np.array([image[8:56, x-6:x+6].mean(axis=(0, 1)) for x in range(16, 192, 32)])
    return values


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--psycles", required=True, type=Path)
    cli.add_argument("--pbrt", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--reuse-reference", type=Path,
                     help="verified previous run directory for the exact PBRT controls")
    cli.add_argument("--spp", type=int, default=256)
    opts = cli.parse_args()
    out = opts.out.resolve()
    out.mkdir(parents=True)
    scene = FIXTURES / "thermal.pbrt"
    env = dict(os.environ, LUISA_FALLBACK_THREADS="1", OMP_NUM_THREADS="1")
    args = ["--spp", str(opts.spp), "--seed", "17"]
    manifest = {"fixture": fixture_hashes(scene)}
    rows = {}
    for label, exe in (("reference", opts.pbrt), ("baseline", opts.baseline),
                       ("candidate", opts.psycles)):
        if exe is None:
            continue
        exe = exe.resolve(strict=True)
        exr = out / (label+".exr")
        reference = label == "reference"
        if reference:
            cmd = [exe, "--nthreads", 1, *args, "--outfile", exr, scene]
        else:
            report = out / (label+".json")
            cmd = [exe, scene, "--backend", "fallback", "--spectrum", "xyz3", *args,
                   "--exr", exr, "--report", report]
        if reference and opts.reuse_reference:
            root = opts.reuse_reference.resolve(strict=True)
            previous = json.loads((root / "commands.json").read_text(encoding="utf-8"))
            key = previous["reference"]
            exr = root / "reference.exr"
            if (previous["fixture"] != manifest["fixture"] or key["returncode"] or
                    key["program_sha256"] != digest(exe) or key["output_sha256"] != digest(exr) or
                    key["argv"] != list(map(str, [exe, "--nthreads", 1, *args, "--outfile", exr, scene]))):
                raise RuntimeError("PBRT reference settings, binary or data changed")
            manifest[label] = dict(key, reused=True)
        else:
            manifest[label] = run(cmd, out / label, env)
            manifest[label].update(runtime=runtime_hashes(exe), output_sha256=digest(exr))
        save(out / "commands.json", manifest)
        if not reference:
            r = json.loads(report.read_text(encoding="utf-8"))
            if not (r["finite"] and r["complete"] and r["spectrum"] == "xyz3"
                    and r["min_spp"] == r["max_spp"] == opts.spp and not r["missing"]):
                raise RuntimeError(f"Invalid renderer audit: {label}")
        rows[label] = measure(exr, reference)
        save(out / "metrics.json", {k: v.tolist() for k, v in rows.items()})
        for key, rgb in zip(["100", "1000", "2000", "3000", "6500", "3000_thin"], rows[label]):
            print(f"{label:10s} {key:12s}", *(f"{v:.7g}" for v in rgb), flush=True)
    if manifest["fixture"] != fixture_hashes(scene):
        raise RuntimeError("Inputs changed during the comparison")
    expected = math.expm1(-.25) / math.expm1(-1.)
    for name in ("reference", "candidate"):
        v = rows[name]
        if abs(v[0]).max() > 1.e-7 or not 0 < v[1, 0] < v[2, 0] < v[3, 0]:
            raise RuntimeError(f"Temperature cutoff or ramp failed: {name}")
        if abs(v[5, 0] / v[3, 0] - expected) > .03:
            raise RuntimeError(f"Incorrect optical depth response: {name}")
    # The two tracers draw wavelengths and null events independently.
    if not np.allclose(rows["reference"], rows["candidate"], rtol=.06, atol=.006):
        raise RuntimeError("Thermal slab reference comparison failed")


if __name__ == "__main__":
    main()
