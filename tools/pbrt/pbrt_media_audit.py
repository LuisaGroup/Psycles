"""Diagnostics for the camera- and spectrum-paired PBRT media windows.

Only reads original EXRs and run logs. For a reference crop, the upstream EXR
must carry its original full film extent and the requested data window.
"""
from pathlib import Path
from collections import Counter
import argparse
import json
import re

import numpy as np
import OpenImageIO as oiio

from pbrt_compare import metrics, read_rgb
from pbrt_compare_rois import window


def stats(rgb):
    return dict(mean=rgb.mean((0, 1)).tolist(), median=np.median(rgb, axis=(0, 1)).tolist(),
                negative_pixels=int((rgb < 0).any(axis=2).sum()),
                all_negative_pixels=int((rgb < 0).all(axis=2).sum()),
                minimum=float(rgb.min()), maximum=float(rgb.max()))


def exr(directory, bounds, settings):
    run = json.loads((directory / "result.json").read_text(encoding="utf8"))
    record = json.loads((directory / "report.json").read_text(encoding="utf8"))
    if run["status"] != "finite" or not (record["complete"] and record["finite"]):
        raise ValueError(f"incomplete render in {directory}")
    if not (record["min_spp"] == record["max_spp"] == record["spp"]):
        raise ValueError(f"incomplete samples in {directory}")
    keys = ("entry", "source_width", "source_height", "width", "height", "seed", "spectrum", "spp", "max_depth")
    for key in keys:
        if settings.setdefault(key, record[key]) != record[key]:
            raise ValueError(f"mismatched {key} in {directory}")
    if settings["spectrum"] != "xyz3":
        raise ValueError("expected spectral XYZ3")
    w, h = record["width"], record["height"]
    data = read_rgb(directory / "linear.exr")
    x, x1, y, y1 = bounds
    if record["window"] not in (bounds, [0, w, 0, h]):
        raise ValueError(f"unexpected window in {directory}")
    if data.shape[:2] == (h, w):
        data = data[y:y1, x:x1]
    if data.shape != (y1-y, x1-x, 3) or not np.isfinite(data).all():
        raise ValueError(f"unexpected image dimensions or NaN in {directory}")
    text = (directory / "run.log").read_text(encoding="utf-8", errors="replace")
    guards = re.findall(r"PSYCLES_VOLUME_SHADOW_AUDIT [^\n]+", text)
    cert = Counter(re.findall(r"Certified extinction bounds=\w+ ratio tracking=\w+", text))
    plugin = re.findall(r"PSYCLES_KERNEL_SPECTRUM=[^\n]+", text)
    return data, dict(path=str(directory), window=record["window"], image=stats(data), majorants=dict(cert),
                      guard_hits=run["shadow_guard_hits"], first_guard=guards, kernel=plugin)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--baseline", type=Path, action="append", required=True)
    p.add_argument("--reference", type=Path, help="JSON mapping entry labels to upstream EXR paths")
    p.add_argument("--windows", type=Path, required=True)
    args = p.parse_args()
    oiio.attribute("threads", 1)
    refs = json.loads(args.reference.read_text()) if args.reference else {}
    boxes = json.loads(args.windows.read_text())
    result = {}
    for entry, box in boxes.items():
        name = Path(entry).with_suffix("").as_posix()
        target = args.candidate / name
        if not (target / "report.json").exists() or not (target / "result.json").exists():
            result[name] = {"status": "incomplete"}
            continue
        settings = {}
        candidate, current = exr(target, box, settings)
        base = next(r / name for r in args.baseline if (r / name / "report.json").is_file())
        original, old = exr(base, box, settings)
        row = dict(settings=settings, window=box, current=current, previous=old,
                   change=metrics(original, candidate), status="measured")
        if name in refs:
            path = Path(refs[name])
            source = window(path, box, (settings["width"], settings["height"]))
            row.update(reference=str(path), reference_image=stats(source),
                       old_score=metrics(source, original), new_score=metrics(source, candidate))
        result[name] = row
        print(name, "mean", current["image"]["mean"], "negative", current["image"]["negative_pixels"],
              "all negative", current["image"]["all_negative_pixels"], "guards", current["guard_hits"],
              "bounds", current["majorants"])
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
