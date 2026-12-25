"""Local, scalar point-source PSFs. No convolution of a rendered film.

The sensor is z=0 facing +Z. Each sample is a direction cosine pair at
the detector. For a Lambertian point we transport its projected directional
area using the Jacobian of the exit-to-source direction map. This is a
local tangent-plane approximation around one detector point, in air.
"""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import numpy as np
from calibration import Probe, basis, conversion, modes, powers
from fit import Model, fingerprint, rows


def transform(channels, spacing, nm, pad):
    """Positive accumulated phase, derivative w.r.t. sensor shift = -u."""
    if nm <= 0 or pad < 1 or spacing <= 0:
        raise ValueError("Invalid PSF sampling")
    count = len(channels)
    size = len(channels[0]) * pad
    total = np.zeros((size, size), float)
    flux = 0.0
    for c in channels:
        flux += float(np.sum(np.abs(c) ** 2)) * spacing**2 / count
        out = np.fft.fft2(c, s=(size, size), norm="ortho")
        total += np.abs(out) ** 2 * spacing**2 / count
    if not flux > 0 or abs(total.sum() / flux - 1.0) > 1.0e-9:
        raise ValueError("Invalid or unnormalized complex pupil")
    return np.fft.fftshift(total / flux), flux, nm * 0.001 / (size * spacing)


def jacobian(v, valid, step):
    """Area density in the two transverse direction cosines.
    Use one-sided differences at a boundary, never outside values.
    """

    def derivative(axis):
        after = np.roll(valid, -1, axis=axis)
        before = np.roll(valid, 1, axis=axis)
        one = np.where(after[..., None], np.roll(v, -1, axis=axis), v)
        two = np.where(before[..., None], np.roll(v, 1, axis=axis), v)
        return (one - two) / (step * (1.0 + (after & before)))[..., None]

    dx, dy = derivative(1), derivative(0)
    return np.abs(dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0])


def separation(p, e):
    v = p - e
    length = np.linalg.norm(v, axis=-1)
    return length, v / length[..., None]


def coordinates(center, radius, res):
    if res < 32 or res > 4096 or radius <= 0:
        raise ValueError("Unusable pupil grid")
    du = 2 * radius / res
    u = (np.arange(res) - res / 2 + 0.5) * du
    x, y = np.meshgrid(u + center[0], u + center[1])
    z = np.sqrt(np.maximum(1.0e-24, 1.0 - x * x - y * y))
    if z.min() < 1.0e-8:
        raise ValueError("Grid exceeds the sensor hemisphere")
    return np.stack([x, y, z], axis=-1), du


def integrate(pupil, phasor, weight, opd, valid, du, wavelength, pad):
    if not valid.any() or valid[[0, -1], :].any() or valid[:, [0, -1]].any():
        raise ValueError("Empty or truncated pupil")
    gradient = []
    for i in (0, 1):
        interior = valid & np.roll(valid, 1, axis=i)
        # Coating phase can also wind near a resonant quarter-wave stack.
        # Check the local phase step for each nonzero polarization channel.
        diff = opd - np.roll(opd, 1, axis=i)
        for channel in pupil:
            if np.isscalar(channel) or not np.iscomplexobj(channel):
                gradient.append(np.abs(diff[interior]))
            else:
                previous = np.roll(channel, 1, axis=i)
                active = interior & (np.abs(channel) > 1.0e-12) & (np.abs(previous) > 1.0e-12)
                retardation = np.angle(channel[active] * np.conj(previous[active]))
                gradient.append(np.abs(diff[active] + wavelength / (2.0 * np.pi) * retardation))
    peak = float(np.max(np.concatenate(gradient)) / wavelength)
    h, energy, dx = transform(
        [np.where(valid, c * phasor * np.sqrt(weight), 0.0) for c in pupil], du, wavelength, pad
    )
    mid = len(h) // 2
    axis = (np.arange(len(h)) - mid) * dx
    y, x = np.unravel_index(np.argmax(h), h.shape)
    # Encircled energy about the maximum; axes in the physical sensor plane.
    r = np.hypot(axis[:, None] - axis[y], axis[None, :] - axis[x])
    hist = np.bincount(np.floor(r.ravel() / dx + 0.5).astype(int), weights=h.ravel())
    e = np.cumsum(hist)
    return h, dict(
        pitch_um=dx,
        peak_x_um=float(axis[x]),
        peak_y_um=float(axis[y]),
        energy=energy,
        sum=float(h.sum()),
        peak=float(h.max()),
        opd_step_cycles=peak,
        ee50_um=float(np.searchsorted(e, 0.50) * dx),
        ee80_um=float(np.searchsorted(e, 0.80) * dx),
        valid=int(valid.sum()),
        count=int(valid.size),
    )


def point(
    probe,
    focus,
    field,
    wavelength,
    *,
    depth=None,
    reference_nm=550.0,
    model=None,
    res=256,
    pad=4,
    film_phase=False,
    overscan=1.32,
    target=None,
    azimuth=0.0,
    connect=False,
):
    """Use the same physical emitter for all wavelengths and both arms.
    A separate target can be supplied as object-space x,y,z in mm.
    For a direct point-light PSF use connect=True to solve the boundary
    conditions in the physical lens. The common local expansion is retained
    for side-by-side prescription and fitted-pupil comparisons.
    """
    if depth is None:
        depth = focus
    if depth <= 0 or not 0 <= field <= 1 or not 360 <= wavelength <= 830:
        raise ValueError("Invalid source / field or wavelength")
    if model is not None:
        body = rows(probe.lens)
        diameter = min(probe.diameter, next(float(s.split()[2]) for s in body if s.startswith("stop ")))
        if (
            model.identity != fingerprint(body)
            or abs(model.diagonal - probe.diagonal) > 2.0e-5
            or abs(diameter - model.diameter) > 1.0e-5
        ):
            raise ValueError("Physical source and fitted lens do not match")
    h = probe.diagonal * field * 0.5
    x, y0 = h * math.cos(azimuth), h * math.sin(azimuth)
    rotation = np.array([[math.cos(azimuth), -math.sin(azimuth)], [math.sin(azimuth), math.cos(azimuth)]])
    axis = probe.trace(focus, reference_nm, x, y0, 0, 0)
    if not axis[0]:
        raise ValueError("Occluded reference ray")
    pupil = np.array([axis[13] - x, axis[14] - y0, axis[15]])
    ref = pupil / np.linalg.norm(pupil)
    if target is None:
        target = axis[1:4] + axis[4:7] * ((1000 * depth - axis[3]) / axis[6])
    target = np.asarray(target, dtype=float)
    if target[2] <= axis[3]:
        raise ValueError("Object lies inside lens")
    rays, du = coordinates(ref, axis[19] * overscan / axis[15], res)
    sx = x + axis[15] * rays[..., 0] / rays[..., 2]
    sy = y0 + axis[15] * rays[..., 1] / rays[..., 2]
    if model is None:
        if connect:
            data = probe.connect(focus, wavelength, target, (x, y0), rays[..., 0], rays[..., 1])
            valid = data[..., 0] > 0
            if not np.any(valid):
                raise ValueError("No rays reached the requested source")
            determinant = data[..., 13][valid]
            if np.sign(determinant).min() != np.sign(determinant).max():
                raise ValueError("Sensor-to-source map changes orientation")
            direction = data[..., 4:7]
            path = data[..., 8]
        else:
            data = probe.trace(focus, wavelength, x, y0, sx, sy, units="mm")
            valid = data[..., 0] > 0
            length, direction = separation(target, data[..., 1:4])
            path = data[..., 8] + length
        if film_phase:
            field_channels = [data[..., 9] + 1j * data[..., 10], data[..., 11] + 1j * data[..., 12]]
        else:
            field_channels = [np.sqrt(data[..., 7])]
    else:
        if connect:
            raise ValueError("Fitted pupils do not encode absolute phase between field points")
        if film_phase:
            raise ValueError("The geometric fit does not store complex coating amplitudes")
        r = axis[19]
        t = model.at(1 / focus, field, wavelength)
        local = (np.column_stack((sx.ravel(), sy.ravel())) - np.array([x, y0]) * axis[18]) @ rotation / r
        ok, y, _, tr, delta = model.evaluate(t, *local.T, focus * 1000 - axis[3])
        y = y @ rotation.T
        valid = ok.reshape(sx.shape)
        e = np.column_stack([y, np.full(len(y), axis[3])]).reshape(*sx.shape, 3)
        chief = (t[0] + t[1] * (focus * 1000 - axis[3])) * rotation[:, 0]
        center = np.array([*chief, focus * 1000])
        length, direction = separation(target, e)
        # W already includes the conjugate sphere. Replace its distance
        # with this source's, exactly once. Piston is immaterial here.
        path = delta.reshape(sx.shape) + length - separation(center, e)[0]
        field_channels = [np.sqrt(tr.reshape(sx.shape))]
    if not np.any(valid):
        raise ValueError("No transmitted rays at this field point")
    if connect:
        # The canonical transfer matrix is symplectic. With source position
        # held fixed, dp_object / dp_sensor = A^(-T) where
        # A = dq_object / dq_sensor at fixed sensor momentum in air.
        # Differencing the angular map across a pupil edge would lose flux.
        density = np.zeros_like(valid, dtype=float)
        density[valid] = 1.0 / np.abs(determinant)
    else:
        density = jacobian(direction[..., :2], valid, du)
    opd = (path - np.mean(path[valid])) * 1.0e6
    phase = np.exp(2j * np.pi * opd / wavelength)
    h, stats = integrate(field_channels, phase, density, opd, valid, du, wavelength, pad)
    stats.update(
        sensor_x_mm=x,
        sensor_y_mm=y0,
        focus_m=focus,
        depth_m=depth,
        nm=wavelength,
        target_mm=target.tolist(),
        kind="fitted" if model else "transfer" if film_phase else "geometric OPL",
        pupil_map="point" if connect else "local",
    )
    if connect:
        stats["residual_mm"] = float(data[..., 3][valid].max())
        stats["shift_um"] = 1000.0 * float(np.linalg.norm(data[..., 1:3][valid], axis=-1).max())
    return h, stats


def artistic(lens, focus, field, nm, *, depth=None, res=256, pad=4, azimuth=0.0, diameter=np.inf):
    """Scalar artistic pupil about the ideal local image. As in wavefront()
    both conjugates are measured from the thin lens principal plane in m.
    Positive field and azimuth describe the sensor, opposite raster space.
    Decenter and projection warp are outside this local model.
    """
    settings = []
    for line in Path(lens).read_text(encoding="utf8").splitlines():
        items = line.partition("#")[0].split()
        if items:
            settings.append(items)
    if settings[0] != ["psycles-optics", "1", "wavefront"]:
        raise ValueError("Expected a wavefront model")
    k = {s[0]: list(map(float, s[1:])) for s in settings[1:]}
    if set(k) - {"thin", "wavelength", "blades", "mode"}:
        raise ValueError("Local wavefront PSF expects an unposed, unwarped lens")
    focal, width, reference = k["thin"]
    radius = min(width, diameter) * 0.5
    if not (0 < 2 * radius <= reference and 0 < focal < 1000 * focus and 360 <= nm <= 830):
        raise ValueError("Invalid thin lens calibration")
    back = 1000 * focus * focal / (1000 * focus - focal)
    if depth is None:
        depth = focus
    if depth <= 0 or not 0 <= field <= 1:
        raise ValueError("Invalid object conjugate")
    # A paraxial planar pupil. Source curvature changes by the difference
    # of reciprocal conjugates in lens coordinates.
    du = 2.2 * radius / res
    a = (np.arange(res) - res / 2 + 0.5) * du
    x, y = np.meshgrid(a, a)
    r = np.hypot(x, y)
    valid = r <= radius
    if "blades" in k:
        blades, angle = k["blades"]
        sector = 2 * math.pi / blades
        phi = (np.arctan2(y, x) - math.radians(angle) + sector * 0.5) % sector - sector * 0.5
        valid = r * np.cos(phi) <= radius * math.cos(sector * 0.5)
    W = 0.5e6 * r * r * (1.0 / (1000 * depth) - 1.0 / (1000 * focus))
    q = (k.get("wavelength", [587.5618])[0] / nm) ** 2 - 1
    u = x / (reference * 0.5)
    v = y / (reference * 0.5)
    for s in settings:
        if s[0] != "mode":
            continue
        n, m, a, b = map(int, s[1:5])
        d, c, e, f = map(float, s[5:])
        coefficient = d + q * (c + q * e) + f / focus
        field_values = basis(-field * np.cos(azimuth), -field * np.sin(azimuth), a)[0]
        z = field_values[0, modes(a).index((a, b))]
        # Only the requested mode value is needed on the fine FFT grid.
        # Avoid materializing all derivatives and unused modes.
        coeffs = conversion(n, None)[:, modes(n).index((n, m))]
        polynomial = np.zeros((n + 1, n + 1))
        for (i, j), value in zip(powers(n), coeffs):
            polynomial[i, j] = value
        W += coefficient * z * np.polynomial.polynomial.polyval2d(u, v, polynomial)
    # Detector direction samples d(p/back) cover (back/object_distance)^2
    # times as much projected solid angle at the source in paraxial air.
    density = (back / (depth * 1000)) ** 2
    h, stats = integrate([1.0], np.exp(2j * np.pi * W / nm), density, W, valid, du / back, nm, pad)
    stats.update(focus_m=focus, depth_m=depth, field=field, nm=nm, kind="artistic")
    return h, stats


def test_diffraction():
    # Ideal monochromatic pupil, angular units. No scene or lens fit.
    res, nm = 256, 550.0
    u, du = coordinates([0, 0], 0.07, res)
    r = 0.05
    aperture = (np.linalg.norm(u[..., :2], axis=-1) < r).astype(float)
    h, e, pitch = transform([aperture], du, nm, 8)
    mid = len(h) // 2
    airy = 0.609834946 * nm * 0.001 / r
    row = h[mid, mid:] / h.max()
    first = int(np.flatnonzero(np.diff(row) > 0)[0])
    if abs(airy - first * pitch) > pitch or abs(e / (np.pi * r * r) - 1.0) > 0.001:
        raise AssertionError((airy, first * pitch, e))
    # The discrete minimum above is quantized to the FFT grid. Cross-check
    # that grid against the signed projected Fourier amplitude, then locate
    # its first zero on the continuous detector coordinate. This refines the
    # detector spacing only. Pupil quadrature error remains.
    axis = u[0, :, 0]
    column = aperture.sum(0) / aperture.sum()

    def amplitude(x_um):
        return np.cos(2.0 * np.pi * x_um * axis / (nm * 0.001)) @ column

    for i in range(first * 2):
        np.testing.assert_allclose(row[i], amplitude(i * pitch) ** 2, atol=1.0e-14)
    a, b = (first - 1) * pitch, (first + 1) * pitch
    assert amplitude(a) > 0.0 and amplitude(b) < 0.0
    for _ in range(36):
        mid_x = (a + b) * 0.5
        if amplitude(mid_x) > 0.0:
            a = mid_x
        else:
            b = mid_x
    zero = (a + b) * 0.5
    assert abs(zero / airy - 1.0) < 0.001
    # Incoherent circular MTF is the area of overlap of two unit discs
    # divided by pi. Check from DC through and beyond the cutoff.
    mtf = abs(np.fft.rfft(np.fft.ifftshift(h.sum(0))))[:res]
    rho = np.clip(np.arange(res) * du / (2.0 * r), 0.0, 1.0)
    ideal = 2.0 / np.pi * (np.arccos(rho) - rho * np.sqrt(1.0 - rho**2))
    peak_error = float(np.max(np.abs(ideal - mtf)))
    assert peak_error < 0.002, peak_error
    piston = transform([aperture * np.exp(0.78j)], du, nm, 8)[0]
    np.testing.assert_allclose(piston, h, atol=1.0e-14)
    # A phase tilt must translate exactly in our declared sensor sign.
    tilted = transform([aperture * np.exp(2j * np.pi * 7 * u[..., 0] / (du * len(h)))], du, nm, 8)[0]
    np.testing.assert_allclose(tilted, np.roll(h, 7, axis=1), atol=1.0e-14)
    # Opposite halves cancel in a coherent field; incoherent addition does
    # not. Normalization alone would not catch a lost phase term.
    flip = aperture * np.sign(u[..., 0])
    anti = transform([flip], du, nm, 2)[0]
    assert anti[res, res] < 1.0e-20
    incoherent = transform([aperture * (u[..., 0] < 0), aperture * (u[..., 0] >= 0)], du, nm, 2)[0]
    assert incoherent[res, res] > 0.01
    return dict(
        analytic_first_zero_um=airy,
        sampled_first_zero_um=first * pitch,
        interpolated_first_zero_um=zero,
        mtf_max_abs_error=peak_error,
        pitch_um=pitch,
        area=e,
        area_expected=np.pi * r * r,
        integral=float(h.sum()),
        phase_step_center=float(anti[res, res]),
        incoherent_center=float(incoherent[res, res]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lens", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", type=Path, help="Omit only for an artistic wavefront")
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--diameter", type=float, default=1.0e9)
    parser.add_argument("--diagonal", type=float, default=math.hypot(24, 16))
    parser.add_argument("--nm", type=float, default=550.0)
    parser.add_argument("--field", type=float, default=0.0)
    parser.add_argument("--azimuth", type=float, default=0.0, help="Sensor field azimuth in degrees")
    parser.add_argument("--focus", type=float, default=2.3)
    parser.add_argument("--depth", type=float)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--pad", type=int, default=4)
    parser.add_argument("--phase", action="store_true")
    parser.add_argument(
        "--point", action="store_true", help="Solve sensor intercepts for a fixed object point"
    )
    args = parser.parse_args()
    test_diffraction()
    if args.probe:
        probe = Probe(args.probe, args.lens, args.diagonal, args.diameter)
        model = Model.load(args.fit) if args.fit else None
        h, meta = point(
            probe,
            args.focus,
            args.field,
            args.nm,
            depth=args.depth,
            azimuth=math.radians(args.azimuth),
            model=model,
            res=args.samples,
            pad=args.pad,
            film_phase=args.phase,
            connect=args.point,
        )
    else:
        if args.phase or args.fit or args.point:
            raise ValueError("Specify the reference ray probe")
        h, meta = artistic(
            args.lens,
            args.focus,
            args.field,
            args.nm,
            depth=args.depth,
            res=args.samples,
            pad=args.pad,
            azimuth=math.radians(args.azimuth),
            diameter=args.diameter,
        )
    if meta["opd_step_cycles"] > 0.49:
        raise ValueError("Undersampled pupil phase. Increase --samples, not --pad.")
    with args.output.open("xb") as f:
        np.savez_compressed(f, weights=h, metadata=json.dumps(meta))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
