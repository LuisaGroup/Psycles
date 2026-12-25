"""Additive wave-optics channel for two *separate* calibration sources.

This is a detector-space experiment with small directional ports aimed
only at the lens. The USD scene contains their unlit hardware and all
other radiance. The measured quantity is incident spectral radiance times
the effective emitting area (mm²) projected onto the sensor-parallel plane.
No geometric image is convolved. No geometric ray sees the additional
sources, and this solver does not illuminate or reflect from the room.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from calibration import Probe
from diffraction import illuminant, rebin, save
from psf import point
import studio


def check_clear(g, origin, frame, source, radius):
    """Conservative convex pyramid from point to lens, all mesh triangles.

    Camera frame in mm. Each candidate triangle is clipped against all
    pyramid planes. A single possible obstruction rejects the experiment.
    """
    x, y, z = source
    planes = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, z],
            [-1.0, 0.0, (x - radius) / z, radius],
            [1.0, 0.0, (-x - radius) / z, radius],
            [0.0, -1.0, (y - radius) / z, radius],
            [0.0, 1.0, (-y - radius) / z, radius],
        ]
    )
    count = 0
    for name, (vertices, _, indices, n) in g.groups.items():
        if not n:
            continue
        v = ((np.concatenate(vertices) - origin) @ frame) * 1000.0
        faces = np.concatenate(indices).reshape(-1, 3)
        values = v @ planes[:, :3].T + planes[:, 3] + 0.0005
        maybe = np.all(np.max(values[faces], axis=1) >= 0.0, axis=1)
        count += len(faces)
        for face in faces[maybe]:
            # The half-spaces evaluate linearly on the polygon, so
            # clipping their value vectors also interpolates all planes.
            poly = list(values[face])
            for j in range(len(planes)):
                if not poly:
                    break
                clipped = []
                a = poly[-1]
                for b in poly:
                    if (b[j] < 0.0) != (a[j] < 0.0):
                        clipped.append(a + (b - a) * (a[j] / (a[j] - b[j])))
                    if b[j] >= 0.0:
                        clipped.append(b)
                    a = b
                poly = clipped
            if poly:
                raise ValueError("Possible port occlusion by " + name)
    return count


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def emit(folder):
    folder.mkdir(parents=True)
    g = studio.Studio()
    eye, aim, _ = studio.night(g)
    focus = 1.831
    stop = 3.6
    u, v, w = studio.basis(np.subtract(eye, aim))
    frame = np.column_stack([u, v, -w])
    sources = []
    for k, (x, y, z, r, _) in enumerate(studio.LAMPS):
        center = np.array([x, y, z])
        axis = studio.unit(eye - center)
        g.look[f"Arc{k}"] = ((0.031, 0.036, 0.043), 0.26, 0.63, (0.0, 0.0, 0.0))
        g.ring("Bright", center + 0.012 * axis, axis, 0.36 * r, 0.00083, 60)
        g.rod("Ebony", center + 0.011 * axis, center + 0.014 * axis, 0.24 * r, 40)
        pt = center + axis * 0.0141
        target = (pt - eye) @ frame * 1000.0
        sources.append(
            dict(
                target_mm=target.tolist(),
                temperature_K=[2900.0, 8200.0][k],
                radiant_area=[240.0, 160.0][k],
            )
        )
    for src in sources:
        src["verified_triangles"] = check_clear(g, eye, frame, src["target_mm"], 45.0)
    body = folder / "receiver.usda"
    g.save(body)
    original = Path(__file__).resolve().parent / "lenses/Orchard50.lensx"
    hashes = {body.name: digest(body)}
    for label, blades in [("round", ""), ("seven", "blades 7 12\n")]:
        lens = folder / (label + ".lensx")
        lens.write_text(original.read_text(encoding="utf8") + "\n" + blades, encoding="utf8")
        stage = folder / (label + ".usda")
        studio.camera(stage, body, lens, eye, aim, 50.0, focus, stop)
        stage.write_text(
            stage.read_text(encoding="utf8").replace(lens.resolve().as_posix(), "./" + lens.name),
            encoding="utf8",
        )
        hashes.update({f.name: digest(f) for f in (stage, lens)})
    meta = dict(focus_m=focus, gate_mm=[24.0, 16.0], stop_mm=stop, sources=sources, hashes=hashes)
    (folder / "ports.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return meta


def sensor(probe, focus, source):
    """Solve the two chief-ray intercept conditions at a fixed design wavelength."""

    def residual(p):
        a = probe.trace(focus, 550.0, p[..., 0], p[..., 1], 0.0, 0.0)
        if not np.all(a[..., 0]):
            raise ValueError("Chief misses the open aperture")
        d = (source[2] - a[..., 3]) / a[..., 6]
        return a[..., 1:3] + a[..., 4:6] * d[..., None] - source[:2]

    f = probe.trace(focus, 550.0, 0.0, 0.0, 0.0, 0.0)[17]
    x = -f * source[:2] / (source[2] - f)
    for _ in range(8):
        val = residual(x)
        if np.linalg.norm(val) < 1.0e-7:
            return x
        h = 1.0e-4
        J = (residual(x + h * np.eye(2)) - residual(x - h * np.eye(2))).T / (2.0 * h)
        x = x - np.linalg.solve(J, val)
    raise ArithmeticError("Chief failed to converge")


def source_check(probe, focus, target, wavelength, *, samples=384, batches=8, seed=5581):
    """Check local PSF normalization and signs against geometric reverse transport.

    Only direct light from a small isolated emitter is considered. The scalar
    diffraction model predicts pupil-integrated power and the centroid. It
    need not match the geometric width, especially with a closed-down iris.
    """
    if batches < 2 or samples < 64:
        raise ValueError("Need at least two stratified batches and a resolved pupil")
    p = np.asarray(target, dtype=float)
    xy = sensor(probe, focus, p)
    field = 2.0 * np.linalg.norm(xy) / probe.diagonal
    angle = math.atan2(xy[1], xy[0])
    image, meta = point(
        probe,
        focus,
        field,
        wavelength,
        res=samples,
        pad=3,
        azimuth=angle,
        target=p,
        depth=p[2] * 0.001,
        film_phase=False,
        connect=True,
    )
    if meta["opd_step_cycles"] > 0.49:
        raise ValueError("Undersampled pupil")
    axis = (np.arange(len(image)) - len(image) // 2) * meta["pitch_um"]
    scalar = np.array([axis @ image.sum(0), axis @ image.sum(1)])

    rng = np.random.default_rng(seed)
    records = []
    for i in range(batches):
        # Equal area strata and independent offsets. Use bounded batches to
        # avoid a multi-gigabyte query file for a stopped-down lens.
        side = samples
        r = np.sqrt((np.arange(side)[:, None] + rng.random((side, side))) / side)
        theta = 2.0 * math.pi * (np.arange(side)[None, :] + rng.random((side, side))) / side
        rays = probe.from_source(
            focus, wavelength, p[2], p[0], p[1], (r * np.cos(theta)).ravel(), (r * np.sin(theta)).ravel()
        )
        hit = rays[:, 0] > 0
        flux = rays[hit, 16] * rays[hit, 7]
        if not len(flux) or flux.sum() <= 0.0:
            raise ValueError("No geometric hits")
        center = np.average(1000.0 * (rays[hit, 1:3] - xy), axis=0, weights=flux)
        records.append([flux.sum() / len(rays), *center, len(flux)])
    values = np.asarray(records)
    mean = values.mean(0)
    errors = values.std(axis=0, ddof=1) / math.sqrt(batches)
    return dict(
        nm=wavelength,
        samples=samples,
        batches=batches,
        seed=seed,
        residual_mm=meta["residual_mm"],
        field=field,
        chief_mm=xy.tolist(),
        geometric_energy=float(mean[0]),
        geometric_se=float(errors[0]),
        scalar_energy=meta["energy"],
        relative_energy=meta["energy"] / float(mean[0]) - 1.0,
        geometric_center_um=mean[1:3].tolist(),
        scalar_center_um=scalar.tolist(),
        offset_um=float(np.linalg.norm(scalar - mean[1:3])),
        peak_phase_cycles=meta["opd_step_cycles"],
        geometric_samples=int(values[:, 3].sum()),
    )


def deposition(probe, focus, target, kelvin, res, step, width, height, half, film=True):
    """Point intensity on the physical detector. Map to raster only once."""
    xy = sensor(probe, focus, np.array(target))
    pitch = 1000.0 * probe.diagonal / math.hypot(width, height)
    pixel = [width / 2.0, height / 2.0] + xy * [-1.0, 1.0] * (1000.0 / pitch)
    at = np.floor(pixel).astype(int)
    sub = pixel - (at + 0.5)
    azimuth = math.atan2(xy[1], xy[0])
    field = 2.0 * np.linalg.norm(xy) / probe.diagonal
    nm, rgb = illuminant(step, temperature=kelvin)
    size = 2 * half + 1
    data = np.zeros((size, size, 3))
    records = []
    for wl, weight in zip(nm, rgb):
        h, info = point(
            probe,
            focus,
            field,
            wl,
            res=res,
            pad=3,
            azimuth=azimuth,
            target=np.array(target),
            depth=target[2] * 0.001,
            film_phase=film,
            connect=True,
        )
        if info["opd_step_cycles"] > 0.49:
            raise ValueError(f"Increase pupil resolution ({wl} nm, step {info['opd_step_cycles']})")
        # Physical detector x increases toward decreasing raster x.
        # Flip in detector coordinates about the chosen central bin.
        spot = rebin(h, info["pitch_um"], pitch, size, (-sub[0], sub[1]))[:, ::-1]
        info["contained"] = float(spot.sum())
        data += spot[:, :, None] * (weight * info["energy"]) / (pitch * 0.001) ** 2
        records.append(info)
    return data, dict(
        pitch_um=pitch,
        sensor_xy_mm=xy.tolist(),
        field=field,
        temperature_K=kelvin,
        pixel=pixel.tolist(),
        at=at.tolist(),
        res=res,
        nm_step=step,
        film_phase=film,
        minimum_contained=min(x["contained"] for x in records),
        max_cycles=max(x["opd_step_cycles"] for x in records),
        wavelengths=records,
    )


def collect(folder, probe_exe, label, dst, width, *, res=384, step=10, half=99, film=True):
    if width <= 0 or width % 3 != 0 or half < 1:
        raise ValueError("Use a positive 3:2 gate and crop radius")
    height = width * 2 // 3
    cal = json.loads((folder / "ports.json").read_text(encoding="utf8"))
    if label not in ("round", "seven") or any(digest(folder / k) != h for k, h in cal["hashes"].items()):
        raise ValueError("Calibration mismatch")
    probe = Probe(probe_exe, folder / (label + ".lensx"), math.hypot(*cal["gate_mm"]), cal["stop_mm"])
    pixels = np.zeros((height, width, 3))
    details = []
    for src in cal["sources"]:
        signal, meta = deposition(
            probe,
            cal["focus_m"],
            src["target_mm"],
            src["temperature_K"],
            res,
            step,
            width,
            height,
            half,
            film,
        )
        x, y = meta["at"]
        left, right = max(0, x - half), min(width, x + half + 1)
        top, bottom = max(0, y - half), min(height, y + half + 1)
        if left >= right or top >= bottom:
            raise ValueError("Off detector")
        region = (
            signal[top - y + half : bottom - y + half, left - x + half : right - x + half]
            * src["radiant_area"]
        )
        pixels[top:bottom, left:right] += region
        meta["captured_rgb"] = region.sum((0, 1)).tolist()
        details.append(meta)
    info = dict(
        pitch_um=details[0]["pitch_um"],
        calibration=cal,
        label=label,
        source_only=True,
        pupil_map="point",
        points=details,
        integrated_rgb=pixels.sum((0, 1)).tolist(),
    )
    save(dst, pixels, info)
    return info


def match_frame(meta, stage, width, height, launch=None):
    """A same-sized plate may still belong to a different lens or camera."""
    if not meta.get("source_only") or meta.get("label") not in ("round", "seven"):
        raise ValueError("Expected the source-only film")
    label = meta["label"]
    if stage.name != label + ".usda" or width * 2 != height * 3 or width <= 0:
        raise ValueError("Mismatched camera, aperture or raster")
    hashes = meta["calibration"]["hashes"]
    for key in [stage.name, "receiver.usda", label + ".lensx"]:
        if digest(stage.parent / key) != hashes[key]:
            raise ValueError("Changed port calibration for " + key)
    expected_um = 1000.0 * meta["calibration"]["gate_mm"][0] / width
    if not math.isclose(expected_um, meta["pitch_um"], rel_tol=1.0e-7):
        raise ValueError("Mismatched sensor pitch")
    if launch is not None:
        args = launch["argv"]
        for name, value in (
            ("--camera", "/Bench/Eye"),
            ("--camera-model", "authored"),
            ("--width", str(width)),
            ("--height", str(height)),
            ("--spectral-mode", "hero4"),
        ):
            if args.count(name) != 1 or str(args[args.index(name) + 1]) != value:
                raise ValueError("Mismatched launch setting " + name)
        if "--enable-depth-of-field" not in args or args.count("--usd") != 1:
            raise ValueError("Expected the original USD camera and gate")
        actual = Path(args[args.index("--usd") + 1])
        if actual.name != stage.name or digest(actual) != hashes[stage.name]:
            raise ValueError("A different USD entry point was rendered")
        if launch.get("row", {}).get("input_sha256", hashes[stage.name]) != hashes[stage.name]:
            raise ValueError("The recorded scene checksum differs")


def resolve(path, base, dest, *, stage=None):
    """Combine two disjoint estimates in linear units with no normalization."""
    import OpenImageIO as oi

    def load(p):
        f = oi.ImageInput.open(str(p))
        if not f:
            raise OSError(p)
        try:
            names = list(f.spec().channelnames)
            channels = [names.index(("ViewLayer.Combined." if len(names) > 3 else "") + k) for k in "RGB"]
            return f.read_image("float")[:, :, channels]
        finally:
            f.close()

    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    a, b = load(path), load(base)
    if a.shape != b.shape:
        raise ValueError("Mismatched raster")
    record = base.with_name("launch.json")
    launch = json.loads(record.read_text(encoding="utf8")) if record.is_file() else None
    if stage is None:
        if launch is None:
            raise ValueError("Supply the rendered receiver with --stage")
        args = launch["argv"]
        stage = Path(args[args.index("--usd") + 1])
    match_frame(meta, stage, a.shape[1], a.shape[0], launch)
    if not np.allclose(a.sum((0, 1), dtype=float), meta["integrated_rgb"], rtol=1.0e-6, atol=1.0e-9):
        raise ValueError("Signal and source metadata do not agree")
    info = dict(
        meta,
        source_only=False,
        recorded_launch=launch is not None,
        signal_sha256=digest(path),
        base_sha256=digest(base),
    )
    save(dest, a.astype(float) + b, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    e = sub.add_parser("emit")
    e.add_argument("folder", type=Path)
    f = sub.add_parser("collect")
    f.add_argument("folder", type=Path)
    f.add_argument("probe", type=Path)
    f.add_argument("label", choices=("round", "seven"))
    f.add_argument("source_exr", type=Path)
    f.add_argument("width", type=int)
    f.add_argument("--samples", type=int, default=384)
    f.add_argument("--step", type=int, default=10)
    r = sub.add_parser("resolve")
    r.add_argument("source_exr", type=Path)
    r.add_argument("base_exr", type=Path)
    r.add_argument("output", type=Path)
    r.add_argument("--stage", type=Path, help="The exact receiver USD used for the base EXR")
    args = parser.parse_args()
    if args.task == "emit":
        emit(args.folder)
    elif args.task == "collect":
        collect(
            args.folder,
            args.probe,
            args.label,
            args.source_exr,
            args.width,
            res=args.samples,
            step=args.step,
        )
    else:
        resolve(args.source_exr, args.base_exr, args.output, stage=args.stage)
