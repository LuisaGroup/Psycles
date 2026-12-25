"""Disk polynomials, robust regression and a batched double precision ray oracle.
Only NumPy and the local psycles_optical_ray_probe program are needed.
"""

from __future__ import annotations
import functools
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np


class Probe:
    """Rows of the returned array are defined by ray_probe.cpp::sample."""

    def __init__(self, executable, lens, diagonal, diameter=1.0e9):
        self.exe = Path(executable).resolve()
        self.lens = Path(lens).resolve()
        self.diagonal = diagonal
        self.diameter = diameter

    def trace(self, focus, nm, sx, sy, x, y, *, units="paraxial", turns=()):
        pts = np.stack(np.broadcast_arrays(focus, nm, sx, sy, x, y), axis=-1)
        if not np.isfinite(pts).all() or turns and len(turns) not in (2, 4):
            raise ValueError("Invalid optical query")
        with tempfile.TemporaryDirectory() as temp:
            q = Path(temp) / "query.f64"
            p = Path(temp) / "rays.f64"
            pts.astype("<f8", copy=False).tofile(q)
            subprocess.run(
                [
                    self.exe,
                    self.lens,
                    str(self.diagonal),
                    str(self.diameter),
                    units,
                    q,
                    p,
                    *map(str, turns),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            out = np.fromfile(p, "<f8")
            return out.reshape(*pts.shape[:-1], 24)

    def from_source(self, focus, nm, depth_mm, sx, sy, u, v, *, turns=()):
        """Trace from an object-space point onto the z=0 sensor.

        The path indices use the same order as trace(). The lens selection
        disk (u,v) covers a conservative projection of the front element.
        Slot 16 is cos(theta)^4 * area / distance_z^2.
        """
        if not math.isfinite(depth_mm) or depth_mm <= 0:
            raise ValueError("Invalid object depth")
        return self.trace(focus, nm, sx, sy, u, v, units=f"front:{depth_mm:.16g}", turns=turns)

    def connect(self, focus, nm, point, center, u, v):
        """Direct branch from one emitter to the angular sensor pupil.

        center is the common phase reference in the sensor plane (mm).
        u,v are transverse direction cosines measured into the lens.
        """
        if len(point) != 3 or not np.all(np.isfinite(point)) or point[2] <= 0 or len(center) != 2:
            raise ValueError("Expected reference xy and a finite object-space point")
        units = "point:" + ",".join(format(a, ".17g") for a in point)
        return self.trace(focus, nm, *center, u, v, units=units)

    def scan(self, points):
        """Group focus changes. The probe reloads a lens only on refocus."""
        order = np.argsort(points[:, 0], kind="stable")
        return self.trace(*points[order].T)[np.argsort(order)]


def powers(n, parity=None):
    return [(i - j, j) for i in range(n + 1) for j in range(i + 1) if parity is None or j % 2 == parity]


def modes(degree, parity=None):
    return [
        (n, m)
        for n in range(degree + 1)
        for m in range(-n, n + 1, 2)
        if parity is None or (m < 0) == parity
    ]


@functools.lru_cache(maxsize=None)
def conversion(n, parity):
    """Columns are disk RMS Zernikes, rows are Cartesian powers."""
    p = powers(n, parity)
    z = modes(n, parity)
    M = np.zeros((len(p), len(z)), float)
    fact = math.factorial
    for k, (order, m) in enumerate(z):
        a = abs(m)
        h = (order - a) // 2
        norm = math.sqrt((order + 1) * (1 if a == 0 else 2))
        for s in range(h + 1):
            scale = (-1) ** s * fact(order - s) / (fact(s) * fact(h + a - s) * fact(h - s))
            for j in range(int(m < 0), a + 1, 2):
                trig = (-1) ** (j // 2) * math.comb(a, j)
                for term_y in range(h - s + 1):
                    term = (a - j + 2 * (h - s - term_y), j + 2 * term_y)
                    M[p.index(term), k] += norm * scale * trig * math.comb(h - s, term_y)
    return M


def basis(x, y, degree, parity=None, cartesian=False, anchored=False):
    """Return the values and the two analytic gradients for all samples."""
    x, y = np.broadcast_arrays(x, y)
    x, y = x.reshape(-1), y.reshape(-1)
    xp = np.vander(x, degree + 1, increasing=True)
    yp = np.vander(y, degree + 1, increasing=True)
    i, j = np.array(powers(degree, parity)).T
    z = xp[:, i] * yp[:, j]
    dx = xp[:, np.maximum(i - 1, 0)] * yp[:, j] * i
    dy = xp[:, i] * yp[:, np.maximum(j - 1, 0)] * j
    if anchored:
        # Chief position and slope have dedicated fields. Remove the affine
        # jet of *every* basis vector, not just its named piston/tilt modes.
        z[:, i + j <= 1] = dx[:, i + j <= 1] = dy[:, i + j <= 1] = 0
    if cartesian:
        return z, dx, dy
    M = conversion(degree, parity)
    return z @ M, dx @ M, dy @ M


def fit(A, y, weights=None, huber=2.4, passes=2):
    """Column-scaled weighted SVD with Huber reweighting; no normal equations."""
    if not np.isfinite(A).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite calibration input")
    b = y.reshape(A.shape[0], -1)
    w0 = np.ones(len(A)) if weights is None else np.asarray(weights)
    if w0.shape != (len(A),) or (w0 < 0.0).any() or not np.any(w0 > 0.0):
        raise ValueError("Invalid fit weights")
    w = w0
    for i in range(passes):
        root = np.sqrt(w[:, None])
        mat = A * root
        scale = np.linalg.norm(mat, axis=0)
        if not np.all(scale > 0):
            raise ValueError("Unobservable calibration degree of freedom")
        x, _, rank, sv = np.linalg.lstsq(mat / scale, b * root, rcond=1.0e-10)
        if rank < mat.shape[1]:
            raise ValueError(f"Underdetermined pupil fit {rank}/{mat.shape[1]}, last SV {sv[-1]}")
        x /= scale[:, None]
        if i + 1 == passes:
            break
        residual = np.linalg.norm(b - A @ x, axis=1)
        sigma = max(1.0e-14, np.median(residual) * 1.4826)
        w = w0 * np.minimum(1.0, huber * sigma / np.maximum(residual, 1.0e-15))
    return x.reshape((A.shape[1],) + y.shape[1:])


def test_basis():
    # Area quadrature over a right half disk. Independent projections onto
    # full-pupil modes leak piston; a simultaneous weighted fit must not.
    g, w = np.polynomial.legendre.leggauss(24)
    r = (g[:, None] + 1.0) / 2
    t = g[None, :] * math.pi / 2
    weight = (r * w[:, None] * w[None, :]).ravel()
    x, y = (r * np.cos(t)).ravel(), (r * np.sin(t)).ravel()
    A, dx, dy = basis(x, y, 4)
    assert abs(np.average(2 * x, weights=weight) - 8 / (3 * math.pi)) < 1.0e-12
    c = fit(A, np.full(len(x), 1.0), weight)
    assert abs(c[0] - 1) < 1.0e-12 and np.linalg.norm(c[1:]) < 1.0e-12
    assert (
        np.max(np.abs(A[:, -3] - math.sqrt(5.0) * (6 * (x * x + y * y) ** 2 - 6 * (x * x + y * y) + 1)))
        < 1.0e-12
    )
    h = 1.0e-6
    for ax, ay, exact in [(h, 0, dx), (0, h, dy)]:
        numeric = (basis(x + ax, y + ay, 4)[0] - basis(x - ax, y - ay, 4)[0]) / (2 * h)
        assert np.max(np.abs(numeric - exact)) < 1.0e-7
    clean = A @ np.linspace(-1.0, 1.0, A.shape[1])
    noisy = clean.copy()
    noisy[::50] += 35.0
    robust = fit(A, noisy, weight, passes=8)
    assert np.max(np.abs(A @ robust - clean)) < 1.0e-5


if __name__ == "__main__":
    test_basis()
    print("Disk gradients, masked piston and robust fit passed")
