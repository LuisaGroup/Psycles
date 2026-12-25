"""Find an optional focus setting for a point on a finite-distance target.

The renderer locates the principal planes at the d line. This tool measures
the full aperture, including vignetting, in the opposite direction. The
objective is RMS geometric radius in the sensor plane under D65, weighted by
the CIE 1931 Y response. The result is a distance to specify on the camera,
never an edit to the lens or a replacement for physical focus.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from calibration import Probe
from diffraction import illuminant


def spots(probe, settings, point_mm, *, samples, step, phase=0.0):
    """Compare focus settings with shared object-side pupil samples."""
    x, y, z = point_mm
    distance = np.array(settings, dtype=float)
    if not 0 < len(distance) <= 48 or not np.all(np.isfinite(distance) & (distance > 0)):
        raise ValueError("Expected 1 to 48 positive finite distances")
    if samples < 128 or samples > (1 << 18):
        raise ValueError("Check pupil sample count")
    nm, rgb = illuminant(step)
    luminous = rgb @ np.array([0.21263900587151036, 0.715168678767756, 0.07219231536073371])
    k = np.arange(samples) + 0.5
    a = np.sqrt(k / samples) * np.exp(2j * math.pi * (k * 0.6180339887498949 + phase))
    # Bound the query file so a fine validation grid fits on a laptop.
    n = max(1, (1 << 17) // (len(distance) * len(nm)))
    total = np.zeros(len(settings))
    moment = np.zeros((len(settings), 2))
    power = np.zeros(len(settings))
    for start in range(0, samples, n):
        q = a[start : start + n]
        ray = probe.from_source(distance[:, None, None], nm[None, :, None], z, x, y, q.real, q.imag)
        weight = ray[..., 0] * ray[..., 7] * ray[..., 16] * luminous[None, :, None]
        xy = ray[..., 1:3]
        total += np.sum(weight, axis=(1, 2))
        moment += np.sum(weight[..., None] * xy, axis=(1, 2))
        power += np.sum(weight * np.sum(xy * xy, axis=-1), axis=(1, 2))
    if not np.all(np.isfinite(total) & (total > 0)):
        raise ValueError("Test point is obscured at a candidate distance")
    center = moment / total[:, None]
    radius = 1000.0 * np.sqrt(np.maximum(0.0, power / total - np.sum(center * center, axis=1)))
    return [
        dict(setting_m=d, rms_um=r, centroid_mm=c.tolist(), solid_angle_sr=p / samples)
        for d, r, c, p in zip(distance, radius, center, total)
    ]


def calibrate(probe, point_mm, minimum, maximum, samples=1024):
    if not (0 < minimum < maximum and math.isfinite(maximum)):
        raise ValueError("Invalid focus interval")
    # Diopters provide a useful common scale out to near-infinity.
    lo, hi = 1.0 / maximum, 1.0 / minimum
    depth = float(point_mm[2])
    if not minimum <= 0.001 * depth <= maximum:
        raise ValueError("Focus range must also cover the nominal subject distance")
    history = []
    for m in (13, 9, 9):
        grid = np.linspace(lo, hi, m)
        results = spots(probe, 1.0 / grid, point_mm, samples=samples, step=20)
        winner = int(np.argmin([row["rms_um"] for row in results]))
        history.append(results)
        lo, hi = grid[max(0, winner - 1)], grid[min(m - 1, winner + 1)]
    best = results[winner]["setting_m"]
    nominal, held = spots(
        probe, [0.001 * depth, best], point_mm, samples=samples * 4, step=5, phase=0.319
    )
    return dict(
        lens=probe.lens.name,
        target_mm=point_mm,
        objective="D65 CIE 1931 Y geometric RMS radius",
        bracket_m=[minimum, maximum],
        clipped=bool(winner in (0, m - 1)),
        nominal=nominal,
        selected=held,
        history=history,
        search_samples=samples,
        validation_samples=4 * samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("lens", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target-mm", type=float, nargs=3, default=[0.0, 0.0, 2300.0])
    parser.add_argument("--range-m", type=float, nargs=2, default=(1.0, 10.0))
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--diagonal", type=float, default=math.hypot(24.0, 16.0))
    parser.add_argument("--diameter", type=float, default=1.0e9)
    args = parser.parse_args()
    probe = Probe(args.probe, args.lens, args.diagonal, args.diameter)
    report = calibrate(probe, args.target_mm, *args.range_m, args.samples)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["nominal"], report["selected"], "at limit" if report["clipped"] else "interior")
