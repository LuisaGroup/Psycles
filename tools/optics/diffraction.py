"""Spectral point-source exposures on the detector from complex pupils.

This is an offline scalar diagnostic. It computes an incoherent sum of
monochromatic *intensities*, with independent phase evaluation per wavelength.
It never consumes the output of the geometric integrator.
"""

from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from psf import Probe, Model, artistic, point


def illuminant(step, *, temperature=None):
    # Read the same checked-in CIE observer and daylight data as Psycles.
    # Only the interval around the nonzero portion of the observer is needed.
    cpp = Path(__file__).resolve().parents[2] / "src/render/spectra/lut.cpp"
    text = cpp.read_text(encoding="utf8")

    def numbers(start):
        data = text.split(start + "{{", 1)[1].split("}};", 1)[0]
        data = re.sub(r"//[^\n]*", "", data).replace("{", "").replace("}", "")
        return np.array([float(a.strip()) for a in data.split(",") if a.strip()])

    observer = numbers("cie_1931_5nm").reshape(95, 3)
    daylight = numbers("cie_d65_10nm").reshape(48)
    if step not in (1, 2, 5, 10, 20, 40):
        raise ValueError("Expected wavelength increment 1, 2, 5, 10, 20 or 40 nm")
    wavelengths = np.unique(np.r_[np.arange(360.0, 830.0, step), 830.0])
    curves = np.column_stack(
        [np.interp(wavelengths, np.arange(360.0, 831.0, 5.0), axis) for axis in observer.T]
    )
    weights = np.gradient(wavelengths)
    weights[[0, -1]] *= 0.5
    illuminant = np.interp(wavelengths, np.arange(360.0, 831.0, 10.0), daylight)
    if temperature is not None:
        if not (500.0 <= temperature <= 40000.0):
            raise ValueError("Invalid Planckian source")
        # Planck radiant power per unit wavelength, normalized to unit Y.
        illuminant = 1.0 / (wavelengths**5 * np.expm1(1.438776877e7 / (wavelengths * temperature)))
    tristimulus = curves * (illuminant * weights)[:, None]
    # D65 XYZ to scene-linear Rec.709, preserving negative out-of-gamut lobes.
    rgb = np.array(
        [
            [3.24096994, -1.53738318, -0.49861076],
            [-0.96924364, 1.87596750, 0.04155506],
            [0.05563008, -0.20397696, 1.05697151],
        ]
    )
    return wavelengths, tristimulus @ rgb.T / tristimulus[:, 1].sum()


def rebin(h, dx, pitch, extent, offset=(0.0, 0.0)):
    """Integrate cell masses, keeping the on-axis bin centered at x=y=0.
    Fractional source cells are split by geometric overlap, without wrapping
    flux back into the detector or scaling up the retained fraction.
    """
    if not (np.isfinite(h).all() and min(dx, pitch) > 0 and extent > 1):
        raise ValueError("Invalid sensor or PSF")

    def axis(a, shift):
        # shift in destination pixels, along the coordinate of the array.
        at = (np.arange(extent + 1) - extent // 2 - 0.5 - shift) * (pitch / dx) + len(a) // 2 + 0.5
        cdf = np.empty((len(a) + 1, a.shape[1]), float)
        cdf[0, :] = 0.0
        np.cumsum(a, axis=0, out=cdf[1:])
        x = at.clip(0, len(a))
        i = np.minimum(x.astype(int), len(a) - 1)
        q = (x - i)[:, None]
        partial = cdf[i] * (1.0 - q) + cdf[i + 1] * q
        return np.diff(partial, axis=0)

    result = axis(axis(h, offset[1]).T, offset[0]).T
    if result.min() < -1.0e-13 or result.sum() > h.sum() + 1.0e-9:
        raise ArithmeticError("Invalid integrated energy")
    return result


def exposure(
    lens,
    focus,
    field,
    *,
    depth=None,
    probe=None,
    model=None,
    step=10,
    stop=1.0e9,
    phase=False,
    extent=401,
    pitch=1.0,
    res=384,
    pad=3,
):
    """A D65 unit emitter. Radiometric output includes projected pupil
    energy. Changing the aperture changes brightness and diffraction.
    """
    if extent % 2 != 1:
        raise ValueError("The central detector cell must be at the optical origin")
    if probe is None and (phase or model is not None):
        raise ValueError("Film phase / calibrated fits require a physical source")
    result = np.zeros((extent, extent, 3))
    data = []
    nm, rgb = illuminant(step)
    for wavelength, weight in zip(nm, rgb):
        opts = dict(depth=depth, res=res, pad=pad)
        if probe is not None:
            psf, info = point(probe, focus, field, wavelength, model=model, film_phase=phase, **opts)
        else:
            psf, info = artistic(lens, focus, field, wavelength, diameter=stop, **opts)
        if info["opd_step_cycles"] > 0.49:
            raise ValueError(
                f"{wavelength:g} nm pupil undersampled at {info['opd_step_cycles']:.3f}"
                " cycles per step. Increase samples, not FFT padding."
            )
        cell = rebin(psf, info["pitch_um"], pitch, extent)
        info["contained"] = float(cell.sum())
        data.append(info)
        # Array y runs down on disk; the optical y axis points up.
        result += cell[::-1, :, None] * (info["energy"] * weight)
    return result, dict(
        pitch_um=pitch,
        size=extent,
        observer="CIE 1931 2 deg",
        illuminant="D65",
        step_nm=step,
        minimum_contained=min(v["contained"] for v in data),
        integrated_rgb=result.sum((0, 1)).tolist(),
        wavelengths=data,
    )


def save(dest, image, stats):
    """Write a linear OpenEXR. No view transform, clipping or normalization."""
    import OpenImageIO as oi

    if not np.isfinite(image).all():
        raise ArithmeticError("Non-finite image")
    dest = Path(dest)
    if dest.exists() or dest.with_suffix(".json").exists():
        raise FileExistsError(dest)
    spec = oi.ImageSpec(image.shape[1], image.shape[0], 3, oi.FLOAT)
    spec.attribute("oiio:ColorSpace", "Linear Rec.709")
    spec.attribute("psycles:sensorPitchUm", float(stats["pitch_um"]))
    out = oi.ImageOutput.create(str(dest))
    if not out or not out.open(str(dest), spec):
        raise OSError(dest)
    try:
        # Fancy channel indexing in an EXR can return a planar view.
        pixels = np.ascontiguousarray(image, dtype=np.float32)
        if not np.isfinite(pixels).all() or not out.write_image(pixels):
            raise OSError(out.geterror() or "Image cannot be represented by a finite float EXR")
    finally:
        if not out.close():
            raise OSError(out.geterror())
    dest.with_suffix(".json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")


def test():
    nm, weights = illuminant(5)
    np.testing.assert_allclose(weights.sum(0), 1.0, atol=0.002)
    assert nm[0] == 360 and nm[-1] == 830
    for size in (31, 32):
        a = np.random.default_rng(700).random((size, size))
        a /= a.sum()
        np.testing.assert_allclose(rebin(a, 1.0, 1.0, size), a, atol=2.0e-15)
        assert abs(rebin(a, 1.0, 1.3, 51).sum() - 1.0) < 1.0e-12
        assert 0.0 < rebin(a, 1.0, 0.49, 21).sum() < 1.0
    a = np.zeros((32, 32))
    a[16, 16] = 1.0
    np.testing.assert_allclose(rebin(a, 1.0, 1.0 / 3, 3), np.full((3, 3), 1.0 / 9), atol=1.0e-13)
    shifted = rebin(a, 1.0, 1.0, 3, (0.25, -0.75))
    np.testing.assert_allclose(shifted, np.outer([0.75, 0.25, 0.0], [0.0, 0.75, 0.25]), atol=1.0e-14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lens", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--fitted", type=Path)
    parser.add_argument("--diagonal", type=float, default=math.hypot(24, 16))
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--stop", type=float, default=1.0e9)
    parser.add_argument("--focus", type=float, default=2.3)
    parser.add_argument("--depth", type=float)
    parser.add_argument("--field", type=float, default=0.0)
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--pitch", type=float, default=1.0)
    parser.add_argument("--size", type=int, default=401)
    parser.add_argument("--phase", action="store_true")
    a = parser.parse_args()
    test()
    probe = Probe(a.probe, a.lens, a.diagonal, a.stop) if a.probe else None
    model = Model.load(a.fitted) if a.fitted else None
    image, stats = exposure(
        a.lens,
        a.focus,
        a.field,
        depth=a.depth,
        probe=probe,
        model=model,
        step=a.step,
        stop=a.stop,
        phase=a.phase,
        extent=a.size,
        pitch=a.pitch,
        res=a.samples,
    )
    save(a.output, image, stats)
    print("Minimum contained energy", stats["minimum_contained"])


if __name__ == "__main__":
    main()
