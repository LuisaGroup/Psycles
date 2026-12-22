#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare a single layer-control case to the PBRT reference.

The two renderers use the same light proposals and different stochastic
walks. Individual directions can have different realized densities. Test
integrals with an explicit uncertainty budget. Never renormalize either
directional PDF or hide the raw sample/eval discrepancy in the output.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def read(path: Path, source: str) -> dict[str, dict[str, float]]:
    records = {}
    with path.open(encoding="utf-8", newline="") as source_file:
        for row in csv.DictReader(source_file):
            if row.pop("source") != source:
                continue
            key = row.pop("set")
            if key in records:
                raise ValueError(f"Duplicate angular test {key} in {path}")
            values = {name: float(value) for name, value in row.items()}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"Nonfinite quantity in {key} from {path}")
            if values["n"] < 8192 or any(value < 0 for field, value in values.items()
                                         if field.endswith("_se")):
                raise ValueError(f"Insufficient sample count or invalid standard error in {key}")
            records[key] = values
    if not records:
        raise ValueError(f"Missing {source} results in {path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--shader", type=Path, required=True)
    parser.add_argument("--tilted", action="store_true")
    parser.add_argument("--glass", action="store_true")
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    a = read(opt.reference / "direct.csv", "pbrt")
    b = read(opt.shader / "direct.csv", "device")
    if set(a) != set(b) or len(a) != (40 if opt.glass else 13):
        raise ValueError("Incomplete directional coverage")
    results = []
    problems = []

    def compare(tag, k, x, y):
        # For stochastic layered estimates, use a conservative combined
        # standard error. A 0.2% relative allowance covers the small known
        # differences in RGB upsampling and exp vs FastExp. Bare glass has
        # an analytic continuous density for this fixture.
        diff = abs(x[k] - y[k])
        err = math.hypot(x[k + "_se"], y[k + "_se"])
        slack = (1e-4 if opt.glass else 2e-3) * max(abs(x[k]), abs(y[k])) + 1e-7
        tolerance = slack + 6 * err
        results.append(dict(case=tag, field=k, shader=x[k], pbrt=y[k],
                            absolute=diff, se=err, tolerance=tolerance, ratio=diff/tolerance))
        if diff > tolerance:
            problems.append(f"{tag} {k}")

    for tag in a:
        if a[tag]["n"] != b[tag]["n"] or a[tag]["q"] != b[tag]["q"]:
            raise ValueError(f"Unpaired light proposals in {tag}")
        for field in ("f", "projected", "pdf", "mis", "raw", "nee", "lam0", "lam1", "lam2"):
            compare(tag, field, b[tag], a[tag])
    paired = (opt.reference / "combined.csv").is_file()
    if paired != (opt.shader / "combined.csv").is_file():
        raise ValueError("A combined control is required on both sides")
    if paired:
        u = read(opt.reference / "combined.csv", "pbrt")
        v = read(opt.shader / "combined.csv", "tilted" if opt.tilted else "identity")
        if set(u) != set(a) or set(v) != set(a):
            raise ValueError("Incomplete combined controls")
        for tag in a:
            if u[tag]["n"] != a[tag]["n"] or v[tag]["n"] != b[tag]["n"]:
                raise ValueError(f"Inconsistent number of paths in {tag}")
            for field in ("bsdf_raw", "bsdf", "total", "total_balance"):
                compare(tag, field, v[tag], u[tag])
            if not opt.tilted and not opt.glass and v[tag]["pdf_disagree"] != 0:
                problems.append(f"{tag} identity frame re-evaluation")
            if opt.glass and v[tag]["pdf_relative_rms"] > 2e-4:
                problems.append(f"{tag} glass PDF")
            for name in ("delta", "delta_balance"):
                if abs(v[tag][name]) > 6 * v[tag][name + "_se"] + 1e-7:
                    problems.append(f"{tag} frame effect {name}")
    results.sort(key=lambda item: item["ratio"], reverse=True)
    report = dict(reference=str(opt.reference), shader=str(opt.shader),
                  combined=paired, tilted=opt.tilted, glass=opt.glass,
                  failed=problems, rows=results)
    if opt.out:
        with opt.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print(f"{len(results)} comparisons, {len(problems)} failures, worst {results[0]}")
    if problems:
        raise SystemExit(", ".join(problems))


if __name__ == "__main__":
    main()
