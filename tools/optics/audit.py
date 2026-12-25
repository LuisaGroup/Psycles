"""Compare production raygen and its differentials with the independent
polynomial implementation and a double precision physical prescription.
The benchmark uses a 3:2 sensor. The default image width is 4096.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fit import BOUNDARY, Model, Probe, error, fingerprint, rows


def audit(data, probe, model, focus, width=4096):
    """Evaluate a sample.f32 file emitted by psycles_optical_ray_bench."""
    if model.identity != fingerprint(rows(probe.lens)):
        raise ValueError("The physical lens differs from the calibrated prescription")
    raw = np.fromfile(data, "<f4").reshape(-1, 28).astype(float)
    if len(raw) == 0 or not np.isfinite(raw).all():
        raise ValueError("Invalid ray data")
    scale = model.diagonal
    film = raw[:, 0] + 1j * raw[:, 1]
    wavelength = raw[:, 2]
    u, v = raw[:, 4:6].T
    reference = probe.trace(focus, 550.0, 0.0, 0.0, 0.0, 0.0)
    front, rear, center, radius = reference[[3, 15, 18, 19]]
    if width <= 0:
        raise ValueError("Invalid sensor width")
    pitch = scale * (3.0 / np.sqrt(13.0)) / width
    length = 1000.0 * focus - front

    def patch(s):
        h = 2.0 * np.abs(s) / scale
        e = np.exp(1j * np.angle(s))
        return model.at(1.0 / focus, h, wavelength), e

    primary, axis = patch(film)
    jv = 2.0 * np.minimum(v, 1.0 - v) * (BOUNDARY - 1)
    base = np.minimum(jv.astype(int), BOUNDARY - 2)
    arc = primary[np.arange(len(raw)), base + 3]
    tail = primary[np.arange(len(raw)), base + 4]
    edge = arc + (tail - arc) * (jv - base)
    q = film * center + axis * radius * edge * np.sqrt(u) * np.exp(2j * np.pi * v)
    area = np.pi * (radius * edge) ** 2

    def project(s):
        fit, e = patch(s)
        uv = (q - s * center) * np.conj(e) / radius
        _, p, d, t, _ = model.evaluate(fit, uv.real, uv.imag, length)
        p_xy = e * (p[:, 0] + 1j * p[:, 1])
        d_xy = e * (d[:, 0] + 1j * d[:, 1])
        return (
            np.column_stack((p_xy.real, p_xy.imag, np.full(len(s), front))),
            np.column_stack((d_xy.real, d_xy.imag, d[:, 2])),
            t,
        )

    p, d, t = project(film)
    x, dx, _ = project(film - pitch)
    y, dy, _ = project(film - 1j * pitch)
    transmission = t * area * rear**2 / (rear**2 + np.abs(q - film) ** 2) ** 2

    def norm(a):
        return np.linalg.norm(a, axis=-1)

    diff = np.column_stack((norm(x - p), norm(dx - d), norm(y - p), norm(dy - d)))
    sampled = probe.trace(focus, wavelength, film.real, film.imag, q.real, q.imag, units="mm")
    live = sampled[:, 0] > 0
    weight = sampled[:, 7] * area * sampled[:, 16]
    report = dict(
        n=len(d),
        jit_position_mm=error(norm(p - raw[:, 8:11])),
        jit_direction=error(norm(d - raw[:, 12:15])),
        jit_power_relative=error(raw[:, 11] / transmission - 1),
        jit_delta_position_mm=error(diff[:, ::2] - raw[:, 16:20:2]),
        jit_delta_direction=error(diff[:, 1::2] - raw[:, 17:20:2]),
        clipped_by_reference=int((~live).sum()),
        exact_exit_um=error(1000 * norm((p - sampled[:, 1:4])[live])),
        exact_direction_urad=error(1.0e6 * norm((d - sampled[:, 4:7])[live])),
        exact_power_relative=float(raw[:, 11].sum() / weight.sum() - 1),
    )
    # The last metric conditions both methods on the fitted support. The
    # independent square-domain holdout in fit.py also tests omitted regions.
    return report


def main():
    app = argparse.ArgumentParser(description=__doc__)
    app.add_argument("probe", type=Path)
    app.add_argument("source", type=Path)
    app.add_argument("calibration", type=Path)
    app.add_argument("dump", type=Path)
    app.add_argument("--focus", type=float, default=2.3)
    app.add_argument("--width", type=int, default=4096)
    args = app.parse_args()
    m = Model.load(args.calibration)
    test = Probe(args.probe, args.source, m.diagonal, m.diameter)
    report = audit(args.dump, test, m, args.focus, args.width)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
