"""Independent light-side reference for a D65 disk seen through a real lens.

Every two-reflection path is integrated separately, without camera-side MIS.
The only scene is a finite disk in air. Box pixels integrate flux, not
luminance-normalized splats. This is a diagnostic, not a full scene integrator.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import time

import numpy as np

from calibration import Probe
from diffraction import illuminant, save
from fit import rows
import targets


def emit(folder, lens, source, radiance, focus, gate):
    """Write the matching USD disk for a production-camera comparison."""
    x, y, z, r = source
    board = targets.Board()
    board.disk((radiance,) * 3, x * 0.001, y * 0.001, z * 0.001, r * 0.001, 512)
    # Absorb any ray that would see the renderer's default environment.
    # The source-side experiment is only the disk.
    board.rect((0.0,) * 3, 0.0, 0.0, z * 0.001 + 0.01, 30.0 * z * 0.001, 30.0 * z * 0.001)
    body = folder / "disk.usda"
    board.save(body)
    targets.eye(folder / "scene.usda", body, lens, 50.0, focus, gate=gate)


def pairs(lens):
    faces = []
    i = 0
    for line in rows(lens):
        kind = line.split()[0]
        if kind in ("plane", "asphere", "sphere"):
            faces.append(i)
            i += 1
        elif kind == "stop":
            i += 1
    return [(a, b) for a in faces for b in faces if a > b]


def integrate(
    probe,
    output,
    source=(-356.0, 187.0, 2300.0, 29.0),
    radiance=10000.0,
    focus=2.3,
    width=576,
    attempts=2**16,
    seed=31,
    workers=4,
    pilot=0,
    gate=(24.0, 16.0),
):
    x, y, z, r = source
    w, h = width, round(width * gate[1] / gate[0])
    if not (
        w > 0
        and h > 0
        and min(z, r, radiance, workers, attempts) > 0
        and math.isclose(math.hypot(*gate), probe.diagonal)
        and math.isclose(w / h, gate[0] / gate[1])
    ):
        raise ValueError("Invalid source, sample count, or gate")
    output.mkdir(parents=True)
    emit(output, probe.lens, source, radiance, focus, gate)
    # Importance sample a 1 nm tabulation, with exactly the same source
    # draws for different coatings. All terms have their own independent
    # (order, path) stream. The projected aperture is integrated by Probe.
    nm, rgb = illuminant(1)
    masses = np.linalg.norm(rgb, axis=1)
    masses /= masses.sum()
    pixel_area = gate[0] * gate[1] / (w * h)
    area = math.pi * r * r
    luminance = np.array([0.212639, 0.715169, 0.072192])
    count = w * h

    # Optional importance proposal. Fit a separate histogram in equal-area
    # polar coordinates for each path. The pilot is independent of all
    # contributions and at least 1/16 of the base density remains everywhere.
    nr, nt = 16, 48
    cells = nr * nt
    uniform = np.full(cells, 1.0 / cells)
    if pilot < 0 or (pilot and (attempts < 32 or pilot < cells)):
        raise ValueError("Guidance needs at least one sample per pilot bin and 32 production rays")

    def batch(path, rng, i, j, pdf):
        size = len(i)
        angle = 2 * math.pi * rng.random(size)
        radial = r * np.sqrt(rng.random(size))
        k = rng.choice(len(nm), size=size, p=masses)
        angle_p = 2 * math.pi * (j + rng.random(size)) / nt
        radius_p = np.sqrt((i + rng.random(size)) / nr)
        t = probe.from_source(
            focus,
            nm[k],
            z,
            x + radial * np.cos(angle),
            y + radial * np.sin(angle),
            radius_p * np.cos(angle_p),
            radius_p * np.sin(angle_p),
            turns=path,
        )
        col = np.floor(w * (0.5 - t[:, 1] / gate[0])).astype(int)
        row = np.floor(h * (0.5 + t[:, 2] / gate[1])).astype(int)
        passed = t[:, 0] > 0
        ok = passed & (col >= 0) & (col < w) & (row >= 0) & (row < h)
        idx = col[ok] + w * row[ok]
        weight = t[ok, 7] * t[ok, 16] / (masses[k[ok]] * pdf[ok])
        spectral = rgb[k[ok]] * weight[:, None]
        return idx, spectral, ok, int(passed.sum())

    def proposal(path):
        rng = np.random.default_rng([seed, 901, len(path), *path])
        ticks = np.arange(pilot) % cells
        _, c, ok, _ = batch(path, rng, ticks // nt, ticks % nt, np.ones(pilot))
        m2 = np.bincount(ticks[ok], weights=np.sum(c**2, axis=1), minlength=cells)
        # An entirely occluded path can give an integer array here.
        m2 = m2 / np.bincount(ticks, minlength=cells)
        root = np.sqrt(m2)
        p = (0.9375 * root / root.sum() + 0.0625 * uniform) if root.sum() > 0 else uniform
        return p, math.sqrt((m2 / p).sum()) / cells

    assigned = {}

    def path_image(path):
        p, n = assigned.get(path, (uniform, attempts))
        total = np.zeros((count, 3))
        rng = np.random.default_rng([seed, len(path), *path])
        passed = kept = 0
        y2 = 0.0
        for start in range(0, n, 65536):
            ticks = rng.choice(cells, size=min(65536, n - start), p=p)
            idx, c, ok, through = batch(path, rng, ticks // nt, ticks % nt, cells * p[ticks])
            c *= radiance * area / (n * pixel_area)
            passed += through
            kept += int(ok.sum())
            y2 += float(np.sum((c @ luminance / count) ** 2))
            for channel, band in enumerate(c.T):
                total[:, channel] += np.bincount(idx, weights=band, minlength=count)
        mean = float(total.mean(axis=0) @ luminance)
        stats = dict(
            path=path,
            passed=passed,
            on_film=kept,
            mean=mean,
            attempts=n,
            variance=max(0.0, (n * y2 - mean * mean) / (n - 1)) if n > 1 else None,
        )
        return total, stats

    def write(name, data, logs):
        stats = dict(
            pitch_um=1.0e3 * math.sqrt(pixel_area),
            width=w,
            height=h,
            seed=seed,
            lens=probe.lens.name,
            focus=focus,
            source_mm=source,
            radiance=radiance,
            paths=logs,
            per_path=None if pilot else attempts,
            total_attempts=sum(entry["attempts"] for entry in logs),
            pilot_attempts=sum(pilot for entry in logs if entry["path"]),
            stderr_Y=math.sqrt(sum(e["variance"] for e in logs)) if attempts > 1 else None,
            Y=float(data.mean(axis=0) @ luminance),
            rgb=data.mean(axis=0).tolist(),
        )
        save(output / (name + ".exr"), data.reshape(h, w, 3), stats)
        print(name, stats["Y"], stats["rgb"], flush=True)

    start = time.perf_counter()
    direct, log = path_image(())
    write("direct", direct, [log])
    stray = np.zeros_like(direct)
    logs = []
    paths = pairs(probe.lens)
    if not paths:
        raise ValueError("Expected at least two interfaces")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if pilot:
            proposals, scores = zip(*pool.map(proposal, paths))
            # Stratify by path. Each stratum is independently averaged,
            # so the integer sample split does not enter the optical flux.
            scores = np.asarray(scores)
            ratio = scores / scores.sum() if scores.sum() > 0 else np.full(len(paths), 1.0 / len(paths))
            base = max(2, attempts // 32)
            bins = np.rint(np.cumsum(ratio) * len(paths) * (attempts - base)).astype(np.int64)
            counts = base + np.diff(bins, prepend=0)
            assert counts.min() >= 2 and counts.sum() == len(paths) * attempts
            assigned.update({k: (p, int(n)) for k, p, n in zip(paths, proposals, counts)})
        # Avoid retaining a film per optical path. Keep summation order fixed.
        for i in range(0, len(paths), workers):
            for data, record in pool.map(path_image, paths[i : i + workers]):
                stray += data
                logs.append(record)
    write("ghosts", stray, logs)
    write("combined", direct + stray, [log] + logs)
    print(f"{len(paths)} pairs in {time.perf_counter() - start:.2f} seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("lens", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--attempts", type=int, default=65536, help="Per optical path")
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--pilot", type=int, default=0, help="Optional separate pilot attempts per reflection pair"
    )
    args = parser.parse_args()
    integrate(
        Probe(args.probe, args.lens, math.hypot(24.0, 16.0)),
        args.output,
        width=args.width,
        attempts=args.attempts,
        seed=args.seed,
        workers=args.workers,
        pilot=args.pilot,
    )
