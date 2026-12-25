"""Fit sparse, editable double Zernike modes on arbitrary pupil samples.

Each row has an OPD in nm and/or a derivative of optical path length with
respect to physical pupil x or y (dimensionless). All wavefronts must share
a reference, a handedness and a physical pupil radius. The input NPZ is
data only. The lens template declares the supported modes and conjugates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from calibration import basis, modes


def solve(A, b, *, method="svd", cutoff=1.0e-10, penalty=0.0, passes=5, partial=False):
    """Column equilibrated FP64 solve with Huber reweighting and optional ridge."""
    if A.ndim != 2 or b.shape != (len(A),) or A.shape[1] == 0:
        raise ValueError("Invalid linear system")
    if not (
        np.all(np.isfinite(A))
        and np.all(np.isfinite(b))
        and 0.0 < cutoff < 1.0
        and np.isfinite(penalty)
        and penalty >= 0
        and passes > 0
    ):
        raise ValueError("Invalid data, rank cutoff, or penalty")
    weight = np.ones_like(b, dtype=float)
    for step in range(passes):
        L = A * weight[:, None]
        y = b * weight
        scale = np.linalg.norm(L, axis=0)
        if np.any(scale == 0.0):
            raise ValueError("Unsupported mode or insufficient observations")
        M = L / scale
        if method == "svd":
            u, d, vt = np.linalg.svd(M, full_matrices=False)
            usable = d > cutoff * d[0]
            rank = int(usable.sum())
            inv = np.zeros_like(d)
            inv[usable] = d[usable] / (d[usable] ** 2 + penalty**2)
            x = vt.T @ (inv * (u.T @ y))
        elif method == "qr":
            # Column-pivoted Householder QR. Recompute active norms for
            # these small systems to avoid downdate cancellation. Determine
            # rank before regularizing the independent triangular problem.
            order = np.arange(M.shape[1])
            rank = 0
            for i in range(min(M.shape)):
                j = i + np.argmax(np.linalg.norm(M[i:, i:], axis=0))
                if np.linalg.norm(M[i:, j]) <= cutoff:
                    break
                order[[i, j]] = order[[j, i]]
                M[:, [i, j]] = M[:, [j, i]]
                v = M[i:, i].copy()
                v[0] += np.copysign(np.linalg.norm(v), v[0])
                v /= np.linalg.norm(v)
                M[i:, i:] -= np.outer(v, 2.0 * (v @ M[i:, i:]))
                y[i:] -= v * (2.0 * (v @ y[i:]))
                rank += 1
            if not rank:
                raise ValueError("Zero rank")
            # Rank deficient CPQR would select arbitrary columns. Only
            # the SVD option supports explicit reduced rank.
            if rank < order.size:
                raise ValueError("Unobservable QR columns")
            r = M[:rank, :rank]
            rhs = y[:rank]
            if penalty > 0.0:
                q, r = np.linalg.qr(np.vstack([r, np.eye(rank) * penalty]), mode="reduced")
                rhs = q[:rank].T @ rhs
            x = np.empty(rank)
            x[order] = np.linalg.solve(r, rhs)
        else:
            raise ValueError(method)
        if rank < M.shape[1] and not partial:
            raise ValueError("Incomplete calibration rank")
        x /= scale
        err = np.abs(A @ x - b)
        if step + 1 < passes:
            sigma = max(1.0e-10, 1.4826 * np.median(err))
            weight = np.sqrt(np.minimum(1.0, 2.4 * sigma / np.maximum(err, 1.0e-14)))
    return x, dict(
        columns=A.shape[1],
        rows=len(A),
        rank=rank,
        method=method,
        penalty=penalty,
        downgraded=int((weight < 0.99).sum()),
        p50_sigma=float(np.median(err)),
        rms_sigma=float(np.sqrt(np.mean(err**2))),
    )


def matrices(info, terms, coefficients, radius, ref_nm):
    valid = np.asarray(info["valid"], bool)
    if valid.ndim != 1 or not np.any(valid):
        raise ValueError("Invalid pupil mask")

    def column(key):
        x = np.asarray(info[key], dtype=float)
        if x.shape != valid.shape:
            raise ValueError(f"Wrong shape for {key}")
        return x[valid]

    x, y = column("x_mm") / radius, column("y_mm") / radius
    u, v = column("field_x"), column("field_y")
    nm, D = column("nm"), column("focus_m")
    if (
        np.any(x * x + y * y > 1.0 + 1.0e-9)
        or np.any(u * u + v * v > 1.0 + 1.0e-9)
        or np.any(nm < 360.0)
        or np.any(nm > 830.0)
        or np.any(D <= 0.0)
    ):
        raise ValueError("Sample outside basis domain")
    spectral = (ref_nm / nm) ** 2 - 1.0
    bands = np.column_stack((np.ones_like(D), spectral, spectral**2, 1.0 / D))[:, coefficients]
    n = max(t[0] for t in terms)
    k = max(t[2] for t in terms)
    if not (0 <= n <= 12 and 0 <= k <= 12):
        raise ValueError("Degree out of range")
    i = [modes(n).index(t[:2]) for t in terms]
    j = [modes(k).index(t[2:]) for t in terms]
    p = basis(x, y, n)
    field = basis(u, v, k)[0][:, j]
    design = {}
    for key, mat, unit in zip(
        ("opd_nm", "slope_x", "slope_y"), p, [1.0, 1.0e-6 / radius, 1.0e-6 / radius]
    ):
        a = mat[:, i] * field * unit
        design[key] = (a[:, :, None] * bands[:, None, :]).reshape(len(x), -1)
    return design


def calibrate(template, info, channels=(0, 1, 2, 3), **options):
    rows = [v.split("#")[0].strip().split() for v in template.splitlines()]
    rows = [v for v in rows if v]
    if rows[0] != ["psycles-optics", "1", "wavefront"]:
        raise ValueError("Use a wavefront template")
    if not channels or len(set(channels)) != len(channels) or not set(channels) <= set(range(4)):
        raise ValueError("Invalid coefficient list")
    r = 0.5 * float(next(v[3] for v in rows if v[0] == "thin"))
    wave = float(next((v[1] for v in rows if v[0] == "wavelength"), 587.5618))
    terms = [tuple(map(int, v[1:5])) for v in rows if v[0] == "mode"]
    if not terms or len(terms) != len(set(terms)):
        raise ValueError("Use unique mode declarations")
    design = matrices(info, terms, channels, r, wave)
    valid = np.asarray(info["valid"], bool)
    lhs, rhs = [], []
    for key, a in design.items():
        if key not in info:
            continue
        y = np.asarray(info[key], float)[valid]
        std = np.asarray(info["sigma_" + key], float)
        s = np.broadcast_to(std, valid.shape)[valid]
        active = np.isfinite(y)
        if np.any(s[active] <= 0.0) or not np.isfinite(s[active]).all():
            raise ValueError("Invalid uncertainty")
        lhs.append(a[active] / s[active, None])
        rhs.append(y[active] / s[active])
    if not lhs:
        raise ValueError("No measurements")
    b, report = solve(np.vstack(lhs), np.concatenate(rhs), **options)
    c = np.zeros((len(terms), 4))
    c[:, channels] = b.reshape(len(terms), -1)
    text = [" ".join(v) for v in rows if v[0] != "mode"]
    for term, row in zip(terms, c):
        text.append("mode " + " ".join(map(str, term)) + " " + " ".join("%.14g" % v for v in row))
    return "\n".join(text) + "\n", report


def test():
    # True coefficients generated in the laboratory coordinates, without
    # calling the basis evaluator. A missing half pupil and oblique masks
    # must not cause piston to leak into tilt or chromatic modes.
    rng = np.random.default_rng(84810)
    n = 1680
    X, Y, H, J = rng.uniform(-1.0, 1.0, (4, n))
    nm = rng.uniform(410.0, 770.0, n)
    D = rng.uniform(0.9, 5.0, n)
    valid = (X >= 0.0) & (X**2 + Y**2 <= 1.0) & (H**2 + J**2 < 1.0) & (Y + 0.2 * X < 0.8)
    q = (550.0 / nm) ** 2 - 1.0
    c = np.array([[319.0, 0.0, 0.0, 0.0], [0.0, 11.0, 0.0, 2.0], [80.0, -24.0, 8.0, -6.0]])
    a = 11.0 * q + 2.0 / D
    b = 80.0 - 24.0 * q + 8.0 * q**2 - 6.0 / D
    y = 319.0 + 2.0 * X * a + 2.0 * H * np.sqrt(3.0) * (2.0 * (X**2 + Y**2) - 1.0) * b
    px = 2.0 * a + 8.0 * H * np.sqrt(3.0) * X * b
    py = 8.0 * H * np.sqrt(3.0) * Y * b
    valid[3:9] = False
    y[~valid] = np.nan
    y[::57] += 375.0
    data = dict(
        valid=valid,
        x_mm=X * 10.0,
        y_mm=Y * 10.0,
        field_x=H,
        field_y=J,
        nm=nm,
        focus_m=D,
        opd_nm=y,
        slope_x=px * 1.0e-7,
        slope_y=py * 1.0e-7,
        sigma_opd_nm=1.0,
        sigma_slope_x=1.0e-7,
        sigma_slope_y=1.0e-7,
    )
    spec = "psycles-optics 1 wavefront\nthin 50 20 20\nwavelength 550\n"
    spec += "mode 0 0 0 0 0 0 0 0\nmode 1 1 0 0 0 0 0 0\nmode 2 0 1 1 0 0 0 0\n"
    for method in ("qr", "svd"):
        txt, r = calibrate(spec, data, method=method, passes=9, penalty=1.0e-9)
        result = [
            list(map(float, line.split()[5:])) for line in txt.splitlines() if line.startswith("mode ")
        ]
        assert r["rank"] == 12 and r["downgraded"] > 0
        np.testing.assert_allclose(result, c, atol=1.0e-7, rtol=1.0e-9)
    a, b = solve(np.ones((6, 2)), np.ones(6), partial=True)
    np.testing.assert_allclose(a, 0.5)
    assert b["rank"] == 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--terms", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--method", choices=["svd", "qr"], default="svd")
    parser.add_argument("--penalty", type=float, default=0.0)
    parser.add_argument("--cutoff", type=float, default=1.0e-10)
    parser.add_argument("--passes", type=int, default=5)
    a = parser.parse_args()
    with np.load(a.measurements, allow_pickle=False) as archive:
        result, report = calibrate(
            a.template.read_text(encoding="utf8"),
            archive,
            tuple(a.terms),
            method=a.method,
            penalty=a.penalty,
            cutoff=a.cutoff,
            passes=a.passes,
        )
    with a.result.open("x", encoding="utf8") as f:
        f.write(result)
    print(json.dumps(report))
