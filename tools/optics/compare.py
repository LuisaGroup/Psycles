"""Measure the optical cost of a family of matched Psycles USD views.

Launch once, in an appropriate serial device allocation. No changes to
exposure, focus or the source stage are made. Results are linear, unclipped.
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_color(path, width, height):
    import OpenImageIO as oi

    f = oi.ImageInput.open(str(path))
    if not f:
        raise OSError(path)
    try:
        channels = list(f.spec().channelnames)
        ids = [channels.index("ViewLayer.Combined." + c) for c in "RGB"]
        im = f.read_image("float")[..., ids]
    finally:
        f.close()
    if im.shape != (height, width, 3) or not np.isfinite(im).all():
        raise ValueError(f"Invalid linear Combined image at {path}")
    return im.astype(float)


def ledger(log, w, h, n):
    count = re.findall(
        r"Film audit: expected=(\d+) pixels=(\d+) mismatched=(\d+) missing=(\d+) extra=(\d+)", log
    )
    if not count or list(map(int, count[-1])) != [n, w * h, 0, 0, 0]:
        raise RuntimeError("Incomplete sample audit")
    models = re.findall(r"PSYCLES_CAMERA_MODEL compound_lens (.*)", log)
    status = re.findall(r"Render Complete: (.*)", log)
    if not models or not status:
        raise RuntimeError("Missing lens or film record")
    fields = dict(re.findall(r"(\w+)=([^ ]+)", status[-1]))
    if int(fields["non_finite"]) or int(fields["spp"]) != n or fields["full_extent"] != f"{w}x{h}":
        raise RuntimeError("Inconsistent film record")
    q = {
        k: float(fields[k]) for k in ["compile_ms", "shader_compile_ms", "peak_rss_mib", "peak_vram_mib"]
    }
    return dict(
        render_s=float(fields["render_ms"]) * 0.001, model=models[-1], backend=fields["backend"], **q
    )


def collect_stages(stage, arms):
    """All the generated examples share their scene and vary just the lens asset."""
    canonical = None
    cases = {}
    for mode in arms:
        variant = stage.with_name(stage.stem + ("" if mode == "Loop" else mode) + ".usda")
        text = variant.read_text(encoding="utf8")
        key = r"psycles:lens:file\s*=\s*@([^@]+)@"
        clean, n = re.subn(key, "<lens>", text)
        if n != 1 or canonical is not None and clean != canonical:
            raise ValueError(f"Entry layers must agree outside the lens path: {variant}")
        canonical = clean
        lens = (variant.parent / re.search(key, text)[1]).resolve(strict=True)
        hashes = {lens.name: sha256(lens)}
        for name in re.findall(r"(?m)^\s*(?:fit|proposal)\s+(\S+)", lens.read_text(encoding="utf8")):
            bank = lens.parent / name
            hashes[bank.name] = sha256(bank)
        cases[mode] = dict(stage=str(variant), stage_hash=sha256(variant), lens=hashes)
    return cases


def score(a, reference, uncertainty):
    """Keep the signed variance correction. A negative estimate is inconclusive."""
    diff = a - reference
    y = np.array([0.212639, 0.715169, 0.072192])
    mean = float(reference.mean((0, 1)) @ y)
    err = float(diff.mean((0, 1)) @ y)
    mse = float(np.mean(diff**2))
    corrected = mse - uncertainty
    return dict(
        mse=mse,
        rmse=math.sqrt(mse),
        corrected_mse=corrected,
        adjusted_rmse=math.sqrt(corrected) if corrected >= 0 else None,
        delta_y=err,
        bias=err / mean if mean > 0 else None,
    )


def analyze(entries, reference_noise):
    records = {}
    for mode, family in entries.items():
        row = {}
        records[mode] = row
        for cost in ("fixed", "budget"):
            trials = family[cost]
            fields = {}
            baseline = entries["Loop"]["fixed"]
            if [r["seed"] for r in trials] != [r["seed"] for r in baseline]:
                raise ValueError("Unpaired seeds")
            for key in [
                "spp",
                "render_s",
                "wall_s",
                "peak_rss_mib",
                "peak_vram_mib",
                "delta_y",
                "bias",
                "rmse",
                "adjusted_rmse",
                "corrected_mse",
            ]:
                a = [r[key] for r in trials]
                if any(x is None for x in a):
                    continue
                fields[key] = dict(
                    mean=float(np.mean(a)), se=float(np.std(a, ddof=1) / math.sqrt(len(a)))
                )
            for timer in ["render_s", "wall_s"]:
                for err in ["mse", "corrected_mse"]:

                    def metric(d):
                        return d[err] * d[timer]

                    if min(metric(t) for t in baseline) <= 0 or min(metric(t) for t in trials) <= 0:
                        continue
                    v = [metric(x) / metric(y) for x, y in zip(trials, baseline)]
                    fields[err + "_" + timer + "_ratio"] = dict(
                        mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / math.sqrt(len(v)))
                    )
            row[cost] = fields
    return dict(reference_rmse=math.sqrt(reference_noise), statistics=records)


def run(args):
    w, n = args.width, args.spp
    h = w * 2 // 3
    exe = args.executable.resolve(strict=True)
    modes = args.arms
    seeds = args.seeds
    reserved = [9921, 4363, 2801]
    if not 3 <= w <= 8190 or w % 3 or n < 1 or args.reference_spp <= 0 or args.depth < 1:
        raise ValueError("Use a 3:2 raster and positive counts")
    if not args.stage.stem or args.stage.suffix != ".usda":
        raise ValueError("Expected an entry .usda")
    if "Loop" not in modes or len(set(modes)) != len(modes) or len(modes) < 2:
        raise ValueError("Select the exact loop and unique comparison arms")
    if len(seeds) < 2 or len(set(seeds + reserved)) != len(seeds) + 3 or min(seeds) < 0:
        raise ValueError(f"Use independent nonnegative seeds. Reserved: {reserved}")
    cases = collect_stages(args.stage.resolve(strict=True), modes)
    dest = args.output.resolve()
    dest.mkdir(parents=True)
    data = dict(
        executable=str(exe),
        sha256=sha256(exe),
        width=w,
        height=h,
        depth=args.depth,
        backend=args.backend,
        cases=cases,
        cost=args.cost,
        trials=[],
    )

    def write():
        part = dest / "scores.partial"
        part.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
        part.replace(dest / "scores.json")

    def frame(kind, mode, spp, seed):
        folder = dest / f"{kind}-{mode}-{seed}"
        folder.mkdir()
        stage = cases[mode]["stage"]
        cmd = list(
            map(
                str,
                [
                    exe,
                    "--usd",
                    stage,
                    "--backend",
                    args.backend,
                    "--scheduler",
                    "wavefront-staged",
                    "--width",
                    w,
                    "--height",
                    h,
                    "--spp",
                    spp,
                    "--seed",
                    seed,
                    "--spectral-mode",
                    "hero4",
                    "--sampler",
                    "pmj02bn",
                    "--enable-depth-of-field",
                    "--max-bounces",
                    args.depth,
                    "--no-nee-ris-adaptive",
                    "--nee-ris-candidates",
                    1,
                    "--out-exr",
                    "linear.exr",
                    "--out-png",
                    "native.png",
                    "--camera",
                    "/Bench/Eye",
                    "--strict",
                    "--material-purpose",
                    "full",
                    "--camera-model",
                    "authored",
                    "--gaussian-filter",
                    1,
                    0.333333333,
                ],
            )
        )
        env = {**os.environ, "PSYCLES_SAMPLE_AUDIT": "1"}
        path = folder / "run.log"
        (folder / "launch.json").write_text(json.dumps(dict(argv=cmd), indent=2), encoding="utf8")
        with path.open("xb") as f:
            start = time.perf_counter()
            subprocess.run(cmd, cwd=folder, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
            elapsed = time.perf_counter() - start
        measures = ledger(path.read_text(encoding="utf8", errors="replace"), w, h, spp)
        if measures["backend"] != args.backend or measures["render_s"] <= 0:
            raise RuntimeError("Check backend or timer resolution")
        exr = folder / "linear.exr"
        image = read_color(exr, w, h)
        row = dict(
            kind=kind,
            mode=mode,
            spp=spp,
            seed=seed,
            folder=folder.name,
            image_hash=sha256(exr),
            wall_s=elapsed,
            **measures,
        )
        data["trials"].append(row)
        print(folder.name, spp, round(row["render_s"], 4), round(row["wall_s"], 4), flush=True)
        write()
        return image, row

    if args.cost == "wall_s":
        for mode in modes:
            frame("warm", mode, 1, reserved[0])
    pilot = {m: frame("pilot", m, n, reserved[0])[1][args.cost] for m in modes}
    budgets = {m: max(1, min(4 * n, round(n * pilot["Loop"] / pilot[m]))) for m in modes}
    data["planned_spp"] = budgets
    a, b = (frame("reference", "Loop", args.reference_spp, s)[0] for s in reserved[1:])
    ref = 0.5 * (a + b)
    noise = 0.25 * float(np.mean((a - b) ** 2))
    del a, b
    rows = {mode: dict(fixed=[], budget=[]) for mode in modes}
    order = [("fixed", m, n) for m in modes] + [
        ("budget", m, budgets[m]) for m in modes if budgets[m] != n
    ]
    for j, seed in enumerate(seeds):
        k = j % len(order)
        for phase, mode, count in order[k:] + order[:k]:
            image, row = frame(phase, mode, count, seed)
            row.update(score(image, ref, noise))
            rows[mode][phase].append(row)
            if phase == "fixed" and budgets[mode] == n:
                rows[mode]["budget"].append(row)
            write()
    data.update(analyze(rows, noise))
    write()
    print(dest / "scores.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("executable", type=Path)
    cli.add_argument("stage", type=Path, help="Exact loop .usda entry of a calibrated family")
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--arms",
        nargs="+",
        choices=["Loop", "Fixed", "Guide", "Fit"],
        default=["Loop", "Fixed", "Guide", "Fit"],
    )
    cli.add_argument("--backend", choices=["fallback", "vk", "dx", "hip"], default="fallback")
    cli.add_argument("--width", type=int, default=288)
    cli.add_argument("--depth", type=int, default=2)
    cli.add_argument("--cost", choices=["render_s", "wall_s"], default="render_s")
    cli.add_argument("--spp", type=int, default=144)
    cli.add_argument(
        "--reference-spp", type=int, default=4096, help="Per independent reference, two in total"
    )
    cli.add_argument("--seeds", type=int, nargs="+", default=[17, 81, 211, 5609])
    run(cli.parse_args())
