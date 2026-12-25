"""Train a rotationally symmetric, direct-path Bi-Zernike optical model.

Coordinates: u is the physical rear reference plane normalized by the
paraxial stop image. e is the front reference plane (chief-ray centered).
We fit the map u -> e and a scalar optical path residual on e. The ray is
computed from its gradient, not a second fit to the outgoing direction.
"""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
from calibration import Probe, basis, conversion, fit, modes, powers, test_basis

FOCUS, FIELDS, COLORS, BOUNDARY = 4, 65, 49, 49
POSITION, ENERGY, OPD = 8, 6, 10
X = 3 + BOUNDARY
Y = X + len(powers(POSITION, 0))
T = Y + len(powers(POSITION, 1))
W = T + len(powers(ENERGY, 0))
STRIDE = W + len(powers(OPD, 0))
assert (X, Y, T, W, STRIDE) == (52, 77, 97, 113, 149)
FORMAT = "<8sQ4d"
MAGIC = b"PSYFIT02"


def rows(lens):
    lines = [
        line.partition("#")[0].strip() for line in Path(lens).read_text(encoding="utf8").splitlines()
    ]
    body = [x for x in lines if x]
    if body[0] not in ("psycles-optics 1 physical", "psycles-optics 1 fitted"):
        raise ValueError("Requires a physical source")
    return [x for x in body[1:] if x.split()[0] not in ("fit", "proposal", "traversal")]


def fingerprint(body):
    # This is a cache identity, not authentication. Ignore comments and CRLF.
    key = 14695981039346656037
    for byte in ("\n".join(body) + "\n").encode("utf8"):
        key = ((key ^ byte) * 1099511628211) % (1 << 64)
    return key


def wave(t):
    return (830.0**-2 + t * (360.0**-2 - 830.0**-2)) ** -0.5


def spectral(nm):
    return (nm**-2 - 830.0**-2) / (360.0**-2 - 830.0**-2)


def coordinates(probe, diopters, h, nm):
    return (1.0 / diopters, nm, h * probe.diagonal * 0.5, 0.0)


def envelope(probe, params):
    """Find the first blockage along each spoke about the paraxial chief.
    Check for disconnected support independently; never fill an annulus.
    """
    h = np.linspace(0, np.pi, BOUNDARY)[None, :]
    x, y = np.cos(h), np.sin(h)

    def accepted(r):
        return probe.trace(*params, r * x, r * y)[..., 0] > 0

    lo = np.zeros((len(params[1]), BOUNDARY))
    hi = np.full_like(lo, 2.25)
    if not np.all(accepted(lo)) or np.any(accepted(hi)):
        raise ValueError("Pupil is blocked on-axis or larger than the calibration domain")
    prev = np.ones_like(lo, bool)
    for r in np.linspace(0.25, 2.125, 11):
        current = accepted(lo + r)
        if (current & ~prev).any():
            raise ValueError("Disconnected pupil; use the physical camera")
        prev = current
    for _ in range(15):
        r = (lo + hi) / 2
        ok = accepted(r)
        lo, hi = np.where(ok, r, lo), np.where(ok, hi, r)
    return (lo + hi) / 2


def fit_pupil(uv, data, center, weights, z):
    """Weighted geometric and phase observations at a single field node."""
    u, v = uv.T
    scale = center[19]
    x = (data[:, 1] - center[1]) / scale
    y = data[:, 2] / scale
    slope = center[4] / center[6]
    L = z - center[3]
    a, b = slope * L - x * scale, -y * scale
    dist = np.sqrt(a * a + b * b + L * L)
    # Stable difference of reference-sphere distances even at long focus.
    delta = (scale * (x * x + y * y) - 2 * x * slope * L) / (dist + L * math.hypot(1.0, slope))
    residual = (data[:, 8] - center[8]) / scale + delta
    px = data[:, 4] - a / dist
    py = data[:, 5] - b / dist
    phi, dx, dy = basis(x, y, OPD, 0, anchored=True)
    # Fit OPD and slope observations together. The coefficient unit is
    # OPD/scale. Only the non-affine jet is present in the phase model.
    valid = np.array([n > 1 for n, _ in modes(OPD, 0)])
    regular = 0.185
    M = np.vstack([phi, dx * regular, dy * regular])[:, valid]
    phase = fit(M, np.r_[residual, px * regular, py * regular], np.tile(weights, 3))
    coeff = np.zeros(phi.shape[1])
    coeff[valid] = phase
    ex = fit(basis(u, v, POSITION, 0)[0], x, weights)
    ey = fit(basis(u, v, POSITION, 1)[0], y, weights)
    transmit = fit(basis(u, v, ENERGY, 0)[0], data[:, 7], weights)
    return np.r_[center[1], slope, scale, ex, ey, transmit, coeff]


def develop(probe, d, wavelengths, fields):
    wave_grid, field = np.meshgrid(wavelengths, fields, indexing="ij")
    q = coordinates(probe, d, field.ravel()[:, None], wave_grid.ravel()[:, None])
    mask = envelope(probe, q)
    center = probe.trace(*q, 0.0, 0.0)[:, 0]
    # Equal area cells in normalized radius, with quadrature weights for
    # the true boundary. Half-pupil samples suffice by reflection symmetry.
    radius = np.sqrt((np.arange(15) + 0.5) / 15.0)
    theta = (np.arange(32) + 0.5) * np.pi / 32
    edge = np.stack([np.interp(theta, np.linspace(0, math.pi, len(b)), b) for b in mask])
    uv = (edge[:, :, None] * radius[None, None, :] * np.exp(1j * theta[None, :, None])).reshape(
        len(mask), -1
    )
    all_hits = probe.trace(*q, uv.real, uv.imag)
    w = np.repeat(edge**2, len(radius), axis=1)
    results = []
    for v, data, c, area in zip(uv, all_hits, center, w):
        live = data[:, 0] == 1
        if live.mean() < 0.95:
            raise ValueError("Excessive discontinuity in pupil support")
        points = np.stack([v.real, v.imag], axis=1)
        results.append(fit_pupil(points[live], data[live], c, area[live], 1000.0 / d))
    return (np.array(results).reshape(*field.shape, -1), mask.reshape(*field.shape, -1))


def fields_to_cartesian(measured, fields, samples):
    """Fit real Bi-Zernike in the radial frame. For an axial system the
    field azimuth rotates both axes; the angular orders are constrained by
    covariance. A vector map has spin one, so |m-1| is its minimum degree.
    Collapse the field modes only after fitting, preserving editable modes.
    """
    angular = [1, 1, 0]
    for degree, parity, spin in ((POSITION, 0, 1), (POSITION, 1, 1), (ENERGY, 0, 0), (OPD, 0, 0)):
        angular.extend(abs(abs(m) - spin) for _, m in modes(degree, parity))
    nz = np.asarray(angular)
    dense = np.empty((len(samples), len(angular)))
    modes_saved = np.zeros((len(angular), 13))
    for m in np.unique(nz):
        nmax = max(int(m) + 4, 10)
        nums = [i for i, (n, k) in enumerate(modes(nmax, 0)) if k == m]
        radial = basis(fields, 0.0, nmax, 0)[0][:, nums]
        positive = basis(samples, 0.0, nmax, 0)[0][:, nums]
        # Use the same row weights for coupled vector components.
        c = fit(radial, measured[:, nz == m], np.maximum(0.1, fields), passes=1)
        dense[:, nz == m] = positive @ c
        modes_saved[nz == m, : len(nums)] = c.T
    start = 3
    for degree, parity in ((POSITION, 0), (POSITION, 1), (ENERGY, 0), (OPD, 0)):
        M = conversion(degree, parity)
        end = start + len(M)
        dense[:, start:end] = dense[:, start:end] @ M.T
        if degree == OPD:
            dense[:, start : start + 2] = 0.0
        start = end
    return dense, modes_saved


def build(probe, dmin=0.01, dmax=1.0, nlambda=17, nfield=21):
    if not 0 < dmin < dmax or nlambda < 4 or nfield < 16:
        raise ValueError("Insufficient spectral, field or focus support")
    body = rows(probe.lens)
    if any(
        line.split()[0] in ("group", "pose", "blades", "fixed", "residual", "mode")
        or (line.startswith("transport ") and line != "transport direct")
        for line in body
    ):
        raise ValueError("Training needs an unposed, axial, direct lens with a circular iris")
    stops = [float(line.split()[2]) for line in body if line.startswith("stop ")]
    if len(stops) != 1:
        raise ValueError("Training requires a single aperture stop")
    iris = min(probe.diameter, stops[0])
    fields = np.linspace(0.0, 1.0, nfield)
    dense_fields = np.linspace(0.0, 1.0, FIELDS)
    colors = np.linspace(0.0, 1.0, nlambda)
    dense_colors = np.linspace(0.0, 1.0, COLORS)
    wave_degree = min(11, nlambda - 1)
    pencil = np.polynomial.chebyshev.chebvander(2 * colors - 1, wave_degree)
    dense = np.polynomial.chebyshev.chebvander(2 * dense_colors - 1, wave_degree)
    spectral_fit = dense @ np.linalg.pinv(pencil)
    rows_out = []
    bank = []
    for d in np.linspace(dmin, dmax, FOCUS):
        start = time.monotonic()
        samples, mask = develop(probe, d, np.clip(wave(colors), 360, 830), fields)
        results = []
        saved = []
        for c, boundary in zip(samples, mask):
            data, original = fields_to_cartesian(c, fields, dense_fields)
            saved.append(original)
            # Visibility is tabulated distinctly. Ringing at a cut edge must
            # never be smoothed into an OPD or throughput coefficient.
            envelope = np.stack([np.interp(dense_fields, fields, arc) for arc in boundary.T], axis=1)
            results.append(np.column_stack([data[:, :3], envelope, data[:, 3:]]))
        raw = np.array(results)
        z = np.einsum("kf,fij->kij", spectral_fit, raw)
        for j in range(FIELDS):
            for k in range(3, X):
                z[:, j, k] = np.interp(dense_colors, colors, raw[:, j, k])
        rows_out.append(z)
        bank.append(saved)
        print(f"trained {d:.5f} D in {time.monotonic() - start:.2f}s", flush=True)
    a = np.ascontiguousarray(rows_out, dtype="<f4")
    if a.shape != (FOCUS, COLORS, FIELDS, STRIDE) or not np.isfinite(a).all():
        raise ValueError("Invalid coefficient pack")
    return Model(a, probe.diagonal, iris, dmin, dmax, fingerprint(body)), np.asarray(bank)


class Model:
    def __init__(self, words, diagonal, diameter, near, far, identity):
        self.words = words
        self.diagonal = diagonal
        self.diameter = diameter
        self.low, self.high = near, far
        self.identity = identity

    def save(self, source, name, bank):
        body = rows(source)
        if fingerprint(body) != self.identity:
            raise ValueError("Prescription changed while fitting")
        path = Path(name)
        if path.suffix != ".lensx" or any(c.isspace() or c == "#" for c in path.name):
            raise ValueError("Supply an output .lensx without whitespace or # in its name")
        data = path.with_suffix(".pfit")
        with data.open("xb") as f:
            f.write(
                struct.pack(
                    FORMAT, MAGIC, self.identity, self.diagonal, self.diameter, self.low, self.high
                )
            )
            self.words.astype("<f4").tofile(f)
        with path.with_suffix(".npz").open("xb") as out:
            np.savez_compressed(out, radial_modes=bank)
        with path.open("x", encoding="utf8") as f:
            f.write("psycles-optics 1 fitted\nfit " + data.name + "\n" + "\n".join(body) + "\n")

    @staticmethod
    def load(name):
        with Path(name).with_suffix(".pfit").open("rb") as f:
            magic, key, diagonal, diameter, dmin, dmax = struct.unpack(
                FORMAT, f.read(struct.calcsize(FORMAT))
            )
            if magic != MAGIC or fingerprint(rows(name)) != key:
                raise ValueError("Invalid model or prescription mismatch")
            data = np.fromfile(f, dtype="<f4").reshape(FOCUS, COLORS, FIELDS, STRIDE)
            return Model(data, diagonal, diameter, dmin, dmax, key)

    def at(self, d, h, nm):
        f = (d - self.low) * (FOCUS - 1) / (self.high - self.low)
        if not -0.0001 <= f <= FOCUS - 1 + 0.0001:
            raise ValueError("Focus outside fitted interval")
        t = np.zeros(self.words.shape[1:])
        for i, s in enumerate(self.words):
            weight = math.prod((f - j) / (i - j) for j in range(FOCUS) if j != i)
            t += s.astype(float) * weight

        def coord(v, n):
            a = np.clip(v, 0.0, 1.0) * (n - 1)
            i = np.minimum(n - 2, a.astype(int))
            return i, (a - i)[..., None]

        k, q = coord(spectral(np.asarray(nm, float)), COLORS)
        i, u = coord(np.asarray(h, float), FIELDS)

        def lerp(j):
            return t[j, i] * (1 - u) + t[j, i + 1] * u

        return lerp(k) * (1 - q) + lerp(k + 1) * q

    def evaluate(self, t, x, y, L):
        """Evaluate at a sampled film radius in the meridional frame."""

        def scalar(vals, a, b, n, parity=0, gradient=False):
            # A monochromatic PSF uses a single row for millions of points.
            # Keep only one detector grid per accumulator, never an N x modes
            # array for each derivative. The held-out ray audit is batched
            # across fields and wavelengths and uses the full basis below.
            if vals.ndim == 1:
                c = np.zeros((n + 1, n + 1))
                i, j = np.asarray(powers(n, parity)).T
                c[i, j] = vals

                def horner(poly):
                    value = np.zeros_like(a, dtype=float)
                    for row in reversed(poly):
                        value = value * a
                        nz = np.flatnonzero(row)
                        if len(nz):
                            value += np.polynomial.polynomial.polyval(b, row[: nz[-1] + 1])
                    return value

                if gradient:
                    return (
                        horner(c),
                        horner(np.polynomial.polynomial.polyder(c, axis=0)),
                        horner(np.polynomial.polynomial.polyder(c, axis=1)),
                    )
                return horner(c)
            z = basis(a, b, n, parity, cartesian=True)
            if not gradient:
                return np.sum(z[0] * vals, axis=-1)
            return tuple(np.sum(c * vals, axis=-1) for c in z)

        theta = np.abs(np.arctan2(y, x)) * (BOUNDARY - 1) / math.pi
        j = np.minimum(BOUNDARY - 2, theta.astype(int))
        arc = np.broadcast_to(t[..., 3:X], (len(x), BOUNDARY))
        edge = arc[np.arange(len(x)), j] * (j + 1 - theta) + arc[np.arange(len(x)), j + 1] * (theta - j)
        ok = x * x + y * y <= edge * edge
        ax = scalar(t[..., X:Y], x, y, POSITION)
        ay = scalar(t[..., Y:T], x, y, POSITION, 1)
        power = np.clip(scalar(t[..., T:W], x, y, ENERGY), 0.0, 1.0)
        w, gx, gy = scalar(t[..., W:], ax, ay, OPD, gradient=True)
        center, slope, scale = t[..., 0], t[..., 1], t[..., 2]
        ex, ey = scale * ax, scale * ay
        tx, ty = slope * L - ex, -ey
        size = np.sqrt(tx * tx + ty * ty + L * L)
        dx, dy = tx / size + gx, ty / size + gy
        z = 1 - dx * dx - dy * dy
        ok &= z > 0
        return (
            ok,
            np.column_stack([ex + center, ey]),
            np.column_stack([dx, dy, np.sqrt(np.maximum(0, z))]),
            power * ok,
            w * scale,
        )


def error(v):
    y = np.abs(v)
    return dict(
        rms=float(np.sqrt(np.mean(y * y))),
        p50=float(np.median(y)),
        p95=float(np.quantile(y, 0.95)),
        p99=float(np.quantile(y, 0.99)),
        maximum=float(np.max(y)),
    )


def validate(model, probe, seed=11059, count=8192):
    rng = np.random.default_rng(seed)
    scores = []
    for f in [0.137, 0.428, 0.824]:
        d = model.low + f * (model.high - model.low)
        h = np.sqrt(rng.random(count))
        nm = rng.uniform(360, 830, count)
        params = coordinates(probe, d, h, nm)
        x, y = rng.uniform(-1.55, 1.55, (2, count))
        a = probe.trace(*params, x, y)
        center = probe.trace(*params, 0.0, 0.0)
        if not center[:, 0].all():
            raise ValueError("Occluded chief in validation")
        L = 1000.0 / d - center[:, 3]
        t = model.at(d, h, nm)
        ok, xy, dr, tr, Wmm = model.evaluate(t, x, y, L)
        true = a[:, 0] > 0
        both = ok & true
        if both.sum() < count * 0.05:
            raise ValueError("Too few hold-out rays")
        area = a[:, 16]
        actual = a[:, 7] * area
        predicted = tr * area

        def spot(origin, dirs):
            # Invalid directions have no paraxial intercept. Never divide
            # rejected samples by their placeholder longitudinal component.
            return origin + L[:, None] * (dirs[:, :2] / np.where(both, dirs[:, 2], 1.0)[:, None])

        ex = a[:, 1] - center[:, 1]
        ey = a[:, 2]
        slope = center[:, 4] / center[:, 6]
        dist = np.sqrt((slope * L - ex) ** 2 + ey**2 + L * L)
        path = (
            a[:, 8]
            - center[:, 8]
            + (ex * ex + ey * ey - 2 * ex * slope * L) / (dist + L * np.hypot(1.0, slope))
        )

        def norm(v):
            return np.linalg.norm(v[both], axis=-1)

        record = dict(
            diopters=d,
            attempted=count,
            accepted=int(true.sum()),
            joint=int(both.sum()),
            mask_disagreement=float((true != ok).mean()),
            relative_flux=float(predicted.sum() / actual.sum() - 1.0),
            direction_urad=error(norm(a[:, 4:7] - dr) * 1.0e6),
            exit_um=error(norm(a[:, 1:3] - xy) * 1000),
            opd_nm=error((path - Wmm)[both] * 1.0e6),
            transmission=error((a[:, 7] - tr)[both]),
            focus_px_2k=error(
                norm(spot(xy, dr) - spot(a[:, 1:3], a[:, 4:7]))
                * a[0, 17]
                * 2048
                / (model.diagonal * 3 / math.sqrt(13) * 1000 / d)
            ),
        )
        scores.append(record)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagonal", type=float, default=math.hypot(24, 16))
    parser.add_argument("--diameter", type=float, default=1.0e9)
    parser.add_argument("--dmin", type=float, default=0.01)
    parser.add_argument("--dmax", type=float, default=1.0)
    args = parser.parse_args()
    test_basis()
    probe = Probe(args.probe, args.source, args.diagonal, args.diameter)
    start = time.monotonic()
    model, bank = build(probe, args.dmin, args.dmax)
    model.save(args.source, args.output, bank)
    elapsed = time.monotonic() - start
    scores = validate(Model.load(args.output), probe)
    summary = dict(source=args.source.name, seconds=elapsed, holdout_seed=11059, validation=scores)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
