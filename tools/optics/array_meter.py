"""Measure the suite's 45 interior light spots on a 24 x 16 mm sensor.

Use the full, linear EXR. The angular pitch and object positions come
from targets.points. The optional independent object-side integral is
specific to WaveBase (50 mm, 2.3 m, f/2.5, zero aberrations).
"""

import argparse
import json
from pathlib import Path

import numpy as np

FOCUS = 2300.0
FOCAL = 50.0
GAP = FOCUS * FOCAL / (FOCUS - FOCAL)
DEPTH = FOCUS * np.array([0.55, 0.82, 0.96, 1.0, 1.05, 1.5, 6.0])


def read(path):
    import OpenImageIO as oi

    image = oi.ImageInput.open(str(path))
    if not image:
        raise OSError(f"Cannot open {path}")
    try:
        names = list(image.spec().channelnames)
        prefix = "ViewLayer.Combined." if "ViewLayer.Combined.R" in names else ""
        rgb = image.read_image("float")[:, :, [names.index(prefix + c) for c in "RGB"]]
    finally:
        image.close()
    if not np.isfinite(rgb).all():
        raise ValueError("Non-finite Combined colour")
    return rgb @ np.array([0.212639, 0.715169, 0.072192])


def nominal(i, j, width):
    # Initial window in raster coordinates. Follow the local spot even
    # when camera or element tilt moves it far from the nominal centre.
    distance = DEPTH[j]
    factor = width / 24 * GAP * distance / (FOCAL * (distance - GAP))
    return width / 2 + factor * i * 2.57, width / 3 - factor * (3 - j) * 3.19


def window(pixels, u, v, r):
    y0, x0 = np.rint([v, u]).astype(int)
    h, w = pixels.shape
    # Do not let a negative NumPy slice wrap to the opposite edge.
    sl = np.s_[max(0, y0 - r) : min(h, y0 + r), max(0, x0 - r) : min(w, x0 + r)]
    y, x = np.mgrid[sl]
    return x + 0.5, y + 0.5, pixels[sl]


def measure(pixels, i, j):
    h, w = pixels.shape
    u, v = nominal(i, j, w)
    scale = w / 2112.0
    for radius in (110, 80, 64):
        x, y, value = window(pixels, u, v, round(radius * scale))
        if not value.size or not np.isfinite(value).all() or value.max() <= 0:
            raise ValueError(f"Unobservable cell {i},{j}")
        weights = np.where(value > 0.02 * value.max(), value, 0.0)
        u = (x * weights).sum() / weights.sum()
        v = (y * weights).sum() / weights.sum()

    x, y, value = window(pixels, u, v, round(80 * scale))
    r2 = ((x - u) ** 2 + (y - v) ** 2) / scale**2
    bg = (r2 >= 70**2) & (r2 <= 79**2)
    inside = r2 < 65**2
    # The location pass above uses a threshold. The actual moments retain
    # every signed sample after subtracting a planar local background.
    basis = np.stack([np.ones_like(x), x - u, y - v], axis=-1)
    coeff, _, rank, _ = np.linalg.lstsq(basis[bg], value[bg], rcond=None)
    signal = value - basis @ coeff
    weight = signal[inside]
    mass = weight.sum()
    if rank != 3 or mass <= 0 or signal.max() < 1.0e-9 * value.max():
        raise ValueError(f"No isolated positive signal in cell {i},{j}")
    xy = np.stack([x[inside], y[inside]], axis=-1)
    center = weight @ xy / mass
    variance = weight @ ((xy - center) ** 2) / mass
    if not np.isfinite(variance).all() or np.any(variance < 0):
        raise ValueError(f"Invalid second moment at cell {i},{j}")
    edge = min(u, v, w - u, h - v)
    return dict(
        i=i,
        j=j,
        depth_m=DEPTH[j] / 1000.0,
        x=center[0],
        y=center[1],
        sx=np.sqrt(variance[0]),
        sy=np.sqrt(variance[1]),
        rms=np.sqrt(variance.sum()),
        flux=mass,
        offset=(center - nominal(i, j, w)).tolist(),
        edge_distance_px=edge,
        partial_window=bool(edge < 65 * scale),
        background_peak_fraction=float(signal[bg].max() / signal.max()),
    )


def measure_array(pixels):
    h, w = pixels.shape
    if w < 384 or 2 * w != 3 * h:
        raise ValueError("Use a full 3:2 frame with at least 384 columns")
    spots = [measure(pixels, i, j) for i in range(-4, 5) for j in range(1, 6)]
    for axis, dimension, lo in (("x", 0, 140.0), ("y", 1, 170.0)):
        centers = np.array([s[axis] for s in spots]).reshape(9, 5)
        step = np.diff(centers, axis=dimension)
        if np.any(step <= lo * w / 2112):
            raise ValueError(f"Two cells did not resolve along {axis}")
    return spots


def radical(n, b):
    j = np.arange(1, n + 1)
    x = np.zeros(n)
    s = 1.0 / b
    while np.any(j):
        j, r = np.divmod(j, b)
        x += r * s
        s /= b
    return x


def points(n):
    z = radical(n, 2) * 36.0
    phi = np.floor(z) * (2 * np.pi / 36.0)
    t = z - np.floor(z)
    r = np.sqrt(radical(n, 3))
    dx = r * ((1 - t) * np.cos(phi) + t * np.cos(phi + 2 * np.pi / 36.0))
    dy = r * ((1 - t) * np.sin(phi) + t * np.sin(phi + 2 * np.pi / 36.0))
    a = radical(n, 5) * 2 * np.pi
    r = 10.0 * np.sqrt(radical(n, 7))
    return r * np.cos(a), r * np.sin(a), dx, dy


def filt(x):
    # Match the 32 constant bins of the radius-one edge-subtracted Gaussian.
    h = (np.clip(np.floor((x + 1.0) * 16.0), 0.0, 31.0) + 0.5) / 16.0 - 1.0
    return np.where(abs(x) < 1.0, np.exp(-4.5 * h * h) - np.exp(-4.5), 0.0)


def oracle(i, j, sample, width):
    # Integrate a constant-radiance 36-gon and the physical pupil in
    # object space. The ideal image is at the thin lens vertex + 2300mm.
    # For pupil Q and object T the conjugate at the sensor is
    # s=GAP*(1/z-1/FOCUS)Q-GAP/z*T with z measured from the lens.
    D = DEPTH[j]
    X, Y = (D / FOCAL) * 2.57 * i, (D / FOCAL) * 3.19 * (3 - j)
    z = D - GAP
    qx, qy, dx, dy = sample
    T = 0.036 * D / FOCAL
    a = GAP * (1 / z - 1 / FOCUS)
    sx = qx * a - GAP / z * (X + dx * T)
    sy = qy * a - GAP / z * (Y + dy * T)
    u = width * 0.5 - (width / 24.0) * sx
    w = width / 3.0 + (width / 24.0) * sy
    cos4 = GAP**4 / (GAP**2 + (qx - sx) ** 2 + (qy - sy) ** 2) ** 2
    # The area Jacobian GAP²/z² is constant for this point. It cancels
    # from normalized moments. Keep the actual pixel filter response.
    x = np.floor(u - 0.5) + 0.5
    y = np.floor(w - 0.5) + 0.5
    history = np.zeros(5)
    for ax, ay in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        px = x + ax
        py = y + ay
        f = cos4 * filt(px - u) * filt(py - w)
        hx = px - u[0]
        hy = py - w[0]
        history += np.array(
            [f.sum(), (hx * f).sum(), (hy * f).sum(), (hx * hx * f).sum(), (hy * hy * f).sum()]
        )
    mx, my, vx, vy = history[1:] / history[0]
    a = np.sqrt(vx - mx**2)
    b = np.sqrt(vy - my**2)
    return dict(x=mx + u[0], y=my + w[0], sx=a, sy=b, rms=np.hypot(a, b))


def compare(data, truth):
    diff = np.array([[a[k] - b[k] for k in ("x", "y", "rms")] for a, b in zip(data, truth, strict=True)])
    return dict(
        centroid_rms=np.sqrt(np.mean(np.sum(diff[:, :2] ** 2, axis=1))),
        width_rms=np.sqrt(np.mean(diff[:, 2] ** 2)),
        max=np.max(abs(diff), axis=0).tolist(),
        values=diff.tolist(),
    )


def verify(spots, width, n=131072):
    if n < 4096 or n % 4:
        raise ValueError("Use at least 4096 samples in a multiple of four")

    def run(count):
        samples = points(count)
        return [oracle(s["i"], s["j"], samples, width) for s in spots]

    reference = run(n)
    return dict(
        samples=n,
        ideal=reference,
        measured=compare(spots, reference),
        quadrature=compare(run(n // 4), reference),
    )


def main():
    app = argparse.ArgumentParser(description=__doc__)
    app.add_argument("exr", type=Path)
    app.add_argument("report", type=Path)
    app.add_argument(
        "--reference",
        action="store_true",
        help="For points50-WaveBase with Gaussian radius 1 and sigma 1/3 only",
    )
    app.add_argument("--samples", type=int, default=131072)
    args = app.parse_args()
    pixels = read(args.exr)
    spots = measure_array(pixels)
    clipped = [(s["i"], s["j"]) for s in spots if s["partial_window"]]
    output = dict(width=pixels.shape[1], height=pixels.shape[0], spots=spots, partial_windows=clipped)
    if args.reference:
        output["reference"] = verify(spots, pixels.shape[1], args.samples)
    with args.report.open("x", encoding="utf8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
    print(f"{len(spots)} cells, {len(clipped)} measurement windows touch the frame")


if __name__ == "__main__":
    main()
