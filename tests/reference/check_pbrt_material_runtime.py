#!/usr/bin/env python3
"""Production entry point regressions for compact diffusion and measured storage."""
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent


def render(engine, scene, output, spectrum):
    exr = output / f"{scene.stem}-{spectrum}.exr"
    report = exr.with_suffix(".json")
    args = [engine, scene, "--backend", "fallback", "--width", "64", "--height", "32",
            "--spectrum", spectrum, "--seed", "47", "--spp", "2",
            "--exr", exr, "--report", report]
    subprocess.run(args, check=True, cwd=engine.parent)
    row = json.loads(report.read_text(encoding="utf-8"))
    expected = {"backend": "fallback", "assets_ok": True, "parsed": True, "built": True,
                "complete": True, "finite": True, "width": 64, "height": 32,
                "spp": 2, "min_spp": 2, "max_spp": 2, "spectrum": spectrum, "missing": []}
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"{scene.name} expected {key}={value}, received {row.get(key)}")
    if not (row["mean_rgb"] > 0 and row["peak_rgb"] > row["mean_rgb"] and exr.stat().st_size > 0):
        raise ValueError(f"Missing or constant output for {scene.name}")


def main(engine):
    with TemporaryDirectory(prefix="psycles-materials-") as temp:
        root = Path(temp).resolve()
        # Beam-only scenes retain the 64-byte slot layout. The compiler must
        # omit reads from the wider classic BSSRDF even behind type checks.
        diffusion = HERE.parent / "fixtures/pbrt/materials/diffusion.pbrt"
        render(engine, diffusion, root, "xyz3")
        for flag, args in (("--input", ["--input", diffusion]),
                           ("--samples", [diffusion, "--samples", "2"])):
            result = subprocess.run([engine, "--inspect", *args], cwd=root, capture_output=True)
            if not result.returncode or f"unexpected argument {flag}".encode() not in result.stderr:
                raise ValueError(f"Expected an unknown flag error for {flag}, got {result.stderr!r}")
        # Force the full graph-to-SVM-to-DirectJit translation, including the
        # byte-packed optional measured tangent. This requires only stdlib.
        subprocess.run([sys.executable, "-B", HERE / "generate_measured_tensor.py",
                        root / "tensors"], check=True, cwd=root)
        for spectrum in ("srgb", "xyz3", "hero_4"):
            render(engine, root / "tensors/angular.pbrt", root, spectrum)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
