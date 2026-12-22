#!/usr/bin/env python3
"""Compare 256 x 128 material chart EXRs in linear RGB, without exposure fitting.
Run once per chart, optionally with a Psycles image to compare to the PBRT reference.
Uses OpenImageIO (Python bindings) and NumPy. No scene parser dependency.
"""
import argparse
import json
from pathlib import Path

import OpenImageIO as oiio
import numpy as np


CELLS = {
    "layer_frame": [f"{axis}_{i}" for axis in ("isotropic", "explicit") for i in range(4)],
    "uniform": ["diffuse", "diffuse_transmission", "thin_dielectric", "eta_one",
                "conductor_R", "mix", "coated_diffuse", "coated_conductor_R"],
    "mixture": ["black", "p125", "p500", "white", "tex250", "tex875", "nested_a", "nested_b"],
    "spectra": ["Cu", "Au_U", "Au_S", "Ag_BK7", "BK7", "F11", "thin_inline", "diffuse"],
    "diffusion": ["default", "marble", "isotropic_rgb_g06", "mfp", "diffuse",
                  "skin", "anisotropic_rgb", "interface"],
    "normalmaps": ["control", "lateral", "vertical", "split", "authored_S", "mirror_U",
                   "roughness_texture", "albedo_texture"],
    "angular": ["dir_0", "dir_90", "dir_back_0", "dir_back_90",
                "relative_0", "relative_back_90", "sigma_0", "sigma_back_90"],
    "measured": ["white", "satin", "blue_agat", "ibiza", "felt", "metallic", "ceiling", "silk"],
    "fiber": [f"{shape}_{source}" for shape in ("flat", "cylinder")
              for source in ("absorption", "reflectance", "pigments", "default")],
}


def load(path):
    reader = oiio.ImageInput.open(str(path))
    if reader is None:
        raise ValueError(f"Cannot read {path}: {oiio.geterror()}")
    try:
        spec = reader.spec()
        if (spec.width, spec.height, spec.x, spec.y) != (256, 128, 0, 0):
            raise ValueError(f"Unexpected film extent for {path}")
        names = list(spec.channelnames)
        for prefix in ("Combined.", "ViewLayer.Combined.", ""):
            if all(prefix + c in names for c in "RGB"):
                break
        else:
            raise ValueError(f"Missing RGB channels {names} in {path}")
        data = reader.read_image(format=oiio.FLOAT)
        rgb = data[:, :, [names.index(prefix + c) for c in "RGB"]].astype(np.float64)
    finally:
        reader.close()
    if not np.all(np.isfinite(rgb)):
        raise ValueError(f"Nonfinite RGB in {path}")
    return rgb


def metrics(ref, test):
    def sample(pixels):
        return {
            "mean": pixels.mean(axis=(0, 1)).tolist(),
            "p99": np.quantile(pixels, 0.99, axis=(0, 1)).tolist(),
            "peak": pixels.max(axis=(0, 1)).tolist(),
        }
    row = {"reference": sample(ref)}
    if test is not None:
        error = test - ref
        row.update(test=sample(test), bias=error.mean(axis=(0, 1)).tolist(),
                   rmse=float(np.sqrt(np.mean(error**2))),
                   mean_absolute_error=float(np.mean(np.abs(error))))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("test", nargs="?", type=Path)
    parser.add_argument("--chart", choices=CELLS)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--assert-mixture", action="store_true", help="require unit-dome mixture means within 0.02")
    parser.add_argument("--assert-single-mixture", action="store_true", help="verify binary coverage at 1 spp")
    args = parser.parse_args()
    chart = args.chart or args.reference.stem
    oiio.attribute("threads", 1)
    ref = load(args.reference)
    test = load(args.test) if args.test else None
    summary = {"chart": chart, "reference_path": str(args.reference),
               "test_path": str(args.test) if args.test else None,
               "full_frame": metrics(ref, test), "cells": {}}
    # Interior, 28 x 28, common to flat cards, boxes and straight curves.
    for i, name in enumerate(CELLS[chart]):
        x, y = (41, 99, 157, 215)[i % 4], (35, 93)[i // 4]
        if chart == "layer_frame":
            x, y = 32 + 64 * (i % 4), 32 + 64 * (i // 4)
        roi = np.s_[y-14:y+14, x-14:x+14, :]
        row = metrics(ref[roi], test[roi] if test is not None else None)
        row.update(xyxy_exclusive=[x-14, y-14, x+14, y+14])
        if chart == "normalmaps" and i in (3, 6, 7):
            for key, dy in (("top", -12), ("bottom", 12)):
                part = np.s_[y+dy-5:y+dy+5, x-14:x+14, :]
                row[key] = metrics(ref[part], test[part] if test is not None else None)
        if chart == "layer_frame":
            # Compare means on opposite sides of the diagonal. Exclude
            # boundary pixels where a pixel footprint crosses that diagonal.
            yy, xx = np.mgrid[-24:24, -24:24]
            side = xx + yy + 1 if i % 4 < 2 else xx - yy
            for key, image in (("reference", ref), ("test", test)):
                if image is None:
                    continue
                pixels = image[y-24:y+24, x-24:x+24]
                a, b = pixels[side < -2].mean(), pixels[side > 2].mean()
                row[key]["triangle_means"] = [float(a), float(b)]
                row[key]["triangle_gap"] = float(abs(a-b))
        summary["cells"][name] = row
        reference = np.mean(row["reference"]["mean"])
        log = f"{name:26s} ref {reference:.6f}"
        if test is not None:
            result = np.mean(row["test"]["mean"])
            log += f" candidate {result:.6f} RMSE {row['rmse']:.6f}"
        print(log)
    if test is not None:
        print("Full linear RGB RMSE", summary["full_frame"]["rmse"])
    if (args.assert_mixture or args.assert_single_mixture) and chart != "mixture":
        parser.error("mixture checks require the mixture chart")
    failures = []
    if chart == "mixture":
        expected = (0, .125, .5, 1, .25, .875, .625, .625)
        for name, probability in zip(CELLS[chart], expected):
            row = summary["cells"][name]
            row["expected"] = probability
            for source in ("reference", "test"):
                if source not in row:
                    continue
                mean = np.mean(row[source]["mean"])
                row[source]["bias_from_expected"] = float(mean - probability)
                if args.assert_mixture and abs(mean - probability) > .02:
                    failures.append(f"{name} {source}: expected {probability}, observed {mean}")
                if args.assert_single_mixture:
                    x0, y0, x1, y1 = row["xyxy_exclusive"]
                    pixels = (ref if source == "reference" else test)[y0:y1, x0:x1]
                    bright = np.max(np.abs(pixels), axis=2) > 1.e-5
                    fraction = bright.mean()
                    limit = 6 * np.sqrt(probability * (1 - probability) / bright.size)
                    row[source]["coverage"] = {"selected": int(bright.sum()), "total": int(bright.size),
                                               "fraction": float(fraction), "tolerance": float(limit)}
                    print(f"{name:26s} {source} selected {bright.sum()}/{bright.size} expected {probability}")
                    if abs(fraction - probability) > limit:
                        failures.append(f"{name} {source}: fraction {fraction} outside six standard errors")
    summary["failures"] = failures
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    if failures:
        raise ValueError("\n".join(failures))


if __name__ == "__main__":
    main()
