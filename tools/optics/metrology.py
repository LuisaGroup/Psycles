"""Optical validation in the camera frame. Requires NumPy and the FP64 probe.

Use an independently sampled, full-support rear envelope for paired energy
estimates. The fitted model samples its own aperture in production. Metrics
express differences from the reference prescription, not camera measurements.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from calibration import Probe
import fit
import psf


def envelope(probe):
    """Bound the whole rear cap for centered, circular, single-stop lenses."""
    for line in fit.rows(probe.lens):
        a = line.split()
        if a[0] in ("stop", "plane"):
            return float(a[2]) * 0.5, 0.0
        if a[0] not in ("asphere", "sphere"):
            continue
        r = abs(float(a[2]))
        h = float(a[3]) * 0.5
        k, extra = 0.0, 0.0
        if a[0] == "asphere":
            k = float(a[6])
            extra = sum(abs(float(b)) * h ** (4 + 2 * i) for i, b in enumerate(a[7:]))
        dz = h * h / (r * (1.0 + math.sqrt(1.0 - (1.0 + k) * (h / r) ** 2))) if r else 0.0
        return h, dz + extra
    raise ValueError("Missing rear element")


def paired(probe, model, seed=87173, per_stratum=4096):
    """Independent runs, each stratified in three unseen focus intervals."""
    records = []
    chief = []
    spots = []
    errors = []
    radius, dz = envelope(probe)
    states = np.random.SeedSequence(seed).spawn(12)
    for state in states:
        rng = np.random.default_rng(state)
        actual = estimate = 0.0
        n = per_stratum
        for j in range(3):
            frac = (j + rng.random()) / 3.0
            d = model.low + (model.high - model.low) * frac
            # Uniform disk in normalized field. Include extreme corners.
            h = np.sqrt(rng.random(n))
            nm = rng.uniform(360.0, 830.0, n)
            args = fit.coordinates(probe, d, h, nm)
            center = probe.trace(*args, 0.0, 0.0)
            if not np.all(center[:, 0]):
                raise ValueError("Obscured chief ray")
            start, R = center[0, 18:20]
            z = center[0, 15]
            shift = probe.diagonal * h * 0.5
            limit = radius * z / (z - dz) + shift * dz / (z - dz)
            params = model.at(d, h, nm)
            limit = np.maximum(limit, np.abs(shift * start) + R * params[:, 3 : fit.X].max(1))
            limit += 0.001
            x, y = rng.uniform(-1.0, 1.0, (2, n)) * limit
            trace = probe.trace(*args, x, y, units="mm")
            L = 1000.0 / d - center[:, 3]
            ok, xy, rd, tr, W = model.evaluate(params, (x - shift * start) / R, y / R, L)
            true = trace[:, 0] > 0.0
            both = ok & true
            measure = trace[:, 16] * 4.0 * limit**2
            actual += float(measure @ trace[:, 7])
            estimate += float(measure @ tr)

            def spot(a, b, c, e, mask):
                def film(o, dr):
                    return o[mask] + L[mask, None] * dr[mask, :2] / dr[mask, 2, None]

                diff = film(a, b) - film(c, e)
                # Millimetres on the tangent image of the focal plane, for
                # a nominal 2048 px wide, 3:2 gate. Not pixel reprojection.
                slope = trace[0, 17] * 2048.0 / (model.diagonal * 3.0 / math.sqrt(13.0) * 1000.0 / d)
                return np.linalg.norm(diff, axis=1) * slope

            spots.extend(spot(trace[:, 1:3], trace[:, 4:7], xy, rd, both))
            x0 = np.zeros(n)
            _, a, b, _, _ = model.evaluate(params, x0, x0, L)
            chief.extend(spot(center[:, 1:3], center[:, 4:7], a, b, h < 0.85))
            ex = trace[:, 1] - center[:, 1]
            ey = trace[:, 2]
            off = center[:, 4] / center[:, 6] * L
            delta = (ex**2 + ey**2 - 2.0 * ex * off) / (
                np.hypot(np.hypot(off - ex, ey), L) + np.hypot(off, L)
            )
            diff = trace[:, 8] - center[:, 8] + delta - W
            errors.extend(diff[both] * 1.0e6)
        records.append([actual / (3 * n), estimate / (3 * n)])
    pairs = np.asarray(records)
    # Student t interval on the delta-method linearization of the ratio of
    # paired means. Estimated standard error excludes model-systematic errors.
    exact, approx = pairs.mean(0)
    ratio = approx / exact
    influence = (pairs[:, 1] - ratio * pairs[:, 0]) / exact
    t = 2.20098516  # 97.5th percentile, 11 df
    uncertainty = t * influence.std(ddof=1) / math.sqrt(len(pairs))
    return dict(
        count=len(records) * per_stratum * 3,
        seed=seed,
        paired_fluxes=records,
        relative_flux=ratio - 1.0,
        interval95=[ratio - 1.0 - uncertainty, ratio - 1.0 + uncertainty],
        chief_px_2k=fit.error(chief),
        spot_px_2k=fit.error(spots),
        opd_nm=fit.error(errors),
    )


def mtf(h, pitch_um, frequencies=(10.0, 20.0, 40.0, 80.0)):
    """OTF evaluated at physical spatial frequencies along both image axes."""
    if max(frequencies) >= 500.0 / pitch_um:
        raise ValueError("Detector sampling would alias")
    coord = (np.arange(len(h)) - len(h) // 2) * pitch_um * 0.001
    response = np.exp(-2j * np.pi * np.outer(frequencies, coord))
    return dict(
        lpmm=frequencies,
        x=np.abs(response @ h.sum(axis=0) / h.sum()).tolist(),
        y=np.abs(response @ h.sum(axis=1) / h.sum()).tolist(),
    )


def curves(probe, model, field, focus=2.3, wavelength=550.0, res=192):
    while True:
        a, u = psf.point(probe, focus, field, wavelength, res=res, pad=3)
        b, v = psf.point(probe, focus, field, wavelength, res=res, pad=3, model=model)
        step = max(u["opd_step_cycles"], v["opd_step_cycles"])
        if step < 0.45:
            break
        if res >= 1248:
            raise ValueError(f"Wavefront pupil undersampled at {field}, {step} cycles")
        res = min(1248, math.ceil(res * max(1.2, step / 0.42) / 16) * 16)
    u["MTF"] = mtf(a, u["pitch_um"])
    v["MTF"] = mtf(b, v["pitch_um"])
    return dict(
        res=res,
        field=field,
        exact=u,
        fitted=v,
        TV=0.5 * np.abs(a - b).sum(),
        energy_ratio=v["energy"] / u["energy"],
    )


def chromatic(probe, focus=2.3):
    # Intercepts of paraxial and finite-pupil rays. The longitudinal
    # coordinate and RMS spot are measured in object space, in mm.
    k = np.arange(1, 1501)
    q = np.sqrt(k / 1501.0) * np.exp(2j * math.pi * 0.61803398875 * k)
    report = []
    for nm in [435.835, 486.1327, 546.074, 587.5618, 656.2725, 706.519]:
        a = probe.trace(focus, nm, 0.0, 0.0, q.real, q.imag)
        a = a[a[:, 0] > 0]
        slope = a[:, 4:6] / a[:, 6, None]
        w = a[:, 7] * a[:, 16]
        e = a[:, 1:3] - slope * a[:, 3, None]
        z = -np.sum((w[:, None] * e) * slope) / np.sum(w[:, None] * slope**2)

        def rms(depth):
            return float(np.sqrt(np.sum(w[:, None] * (e + slope * depth) ** 2) / w.sum()))

        chief = probe.trace(focus, nm, 0.35 * probe.diagonal, 0.0, 0.0, 0.0)
        x = chief[1] + chief[4] / chief[6] * (1000.0 * focus - chief[3])
        report.append(
            dict(
                nm=nm,
                best_z_mm=z,
                min_spot_mm=rms(z),
                nominal_spot_mm=rms(1000.0 * focus),
                chief_x_at_70_percent_mm=x,
            )
        )
    return report


def measure(probe, model):
    if model.identity != fit.fingerprint(fit.rows(probe.lens)):
        raise ValueError("Unexpected physical lens")
    return dict(
        lens=probe.lens.name,
        energy=paired(probe, model),
        curves=[curves(probe, model, f) for f in (0.0, 0.57, 0.83)],
        chromatic=chromatic(probe),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("probe", type=Path)
    cli.add_argument("physical", type=Path)
    cli.add_argument("fitted", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    cal = fit.Model.load(args.fitted)
    probe = Probe(args.probe, args.physical, cal.diagonal, cal.diameter)
    data = measure(probe, cal)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
