"""Compare the pinned repository's published EXRs to full-frame spectral runs.

These are appearance diagnostics at a common resolution. The published images
use different sample counts, sensors and potentially different historical scene
settings. Strict comparisons against newly executed PBRT use pbrt_compare_rois.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import OpenImageIO as oiio

from pbrt_compare import metrics, read_rgb
from pbrt_corpus import CORPUS, save
from pbrt_report import table


def average_axis(values, size, axis):
    """Area-conserving, piecewise-constant integration on the full unit film."""
    x = np.moveaxis(values, axis, 0)
    if x.shape[0] == size:
        return values
    boundaries = np.linspace(0, x.shape[0], size + 1)
    # Use a float64 prefix even when a hot pixel dominates a column.
    prefix = np.empty((x.shape[0] + 1, *x.shape[1:]), dtype=np.float64)
    prefix[0] = 0
    np.cumsum(x, axis=0, dtype=np.float64, out=prefix[1:])
    j = np.minimum(boundaries.astype(np.int64), x.shape[0] - 1)
    integral = prefix[j] + (boundaries - j)[:, None, None] * x[j]
    y = np.diff(integral, axis=0) * (size / x.shape[0])
    return np.moveaxis(y, 0, axis)


def fit(rgb, w, h):
    if not np.isfinite(rgb).all():
        raise ValueError("nonfinite image")
    return average_axis(average_axis(rgb, w, 1), h, 0)


def git_tree(corpus):
    raw = subprocess.check_output(["git", "-C", str(corpus), "ls-tree", "-rz", CORPUS, "--", "images"])
    blobs = {}
    for line in raw.decode().split("\0"):
        if not line:
            continue
        metadata, name = line.split("\t", 1)
        if name.endswith(".exr"):
            blobs[name] = metadata.split()[-1]
    return blobs


def fingerprint(path):
    h = hashlib.sha1(("blob %d\0" % path.stat().st_size).encode())
    with path.open("rb") as f:
        while block := f.read(2**20):
            h.update(block)
    return h.hexdigest()


def metadata(path):
    f = oiio.ImageInput.open(str(path))
    if not f:
        raise ValueError(f"unreadable {path}")
    s = f.spec()
    result = dict(width=s.width, height=s.height, spp=s.getattribute("samplesPerPixel"),
                  camera=s.getattribute("worldToCamera"), projection=s.getattribute("worldToNDC"),
                  chromaticities=s.getattribute("chromaticities"), channels=list(s.channelnames),
                  full=[s.full_x, s.full_y, s.full_width, s.full_height], origin=[s.x, s.y])
    f.close()
    return result


def compare(corpus, rel, sha, run, edge):
    p = corpus / rel
    if fingerprint(p) != sha:
        raise ValueError(f"modified published reference {p}")
    pub = metadata(p)
    w, h = pub["width"], pub["height"]
    out = Path(run["path"])
    candidate = out / "linear.exr"
    info = json.loads((out / "report.json").read_text())
    if info["spectrum"] != "xyz3" or not info["finite"] or not info["complete"]:
        raise ValueError(f"expected completed XYZ3 image {candidate}")
    result = dict(exr=str(p), git_blob=sha, metadata=pub, candidate=str(candidate), candidate_spp=info["spp"])
    if pub["full"] != [0, 0, w, h] or pub["origin"] != [0, 0]:
        return dict(result, status="published data window differs")
    if abs(h * info["width"] / w - info["height"]) > 1.01 * max(1, h / w):
        return dict(result, status="aspect mismatch")
    if pub["chromaticities"] or info["color_space"] != "srgb":
        return dict(result, status="color conversion needs verification")
    if pub["camera"] and info.get("pbrt_camera_to_world"):
        world = np.array(pub["camera"]).reshape(4, 4)
        inverse = np.array(info["pbrt_camera_to_world"]).reshape(4, 4).T
        err = np.max(np.abs(world @ inverse - np.eye(4)))
        result["camera_matrix_error"] = float(err)
        if err > 1.e-3:
            return dict(result, status="camera matrix mismatch")
        result["camera"] = "extrinsics matched"
    else:
        result["camera"] = "extrinsics unverified"
    # The projection, aperture and exposure are not certified by a pose match.
    scale = min(edge / max(w, h), info["width"]/w, info["height"]/h, 1.)
    tw, th = max(1, round(w*scale)), max(1, round(h*scale))
    a = fit(read_rgb(p), tw, th)
    b_raw = read_rgb(candidate)
    b = fit(b_raw, tw, th)
    scores = metrics(a, b)
    # No exposure or tint scaling is applied.
    scores.update(delta_median=np.median(b-a, axis=(0, 1)).tolist(),
                  medians=[np.median(i, axis=(0, 1)).tolist() for i in (a, b)],
                  all_negative=int((b_raw < 0).all(axis=-1).sum()),
                  any_negative=int((b_raw < 0).any(axis=-1).sum()),
                  range_native=[float(np.min(b_raw)), float(np.max(b_raw))])
    return dict(result, status="diagnostic", grid=[tw, th], scores=scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("visual", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--edge", type=int, default=512)
    args = p.parse_args()
    if args.edge < 1:
        p.error("invalid common grid")
    oiio.attribute("threads", 1)
    corpus = args.corpus.resolve()
    visual = json.loads(args.visual.read_text())
    if visual["corpus"] != CORPUS:
        raise ValueError("corpus revision mismatch")
    index = git_tree(corpus)
    rows = {}
    matched = set()
    for name, runs in visual["rows"].items():
        target = "images/" + str(Path(name).with_suffix(".exr").as_posix())
        row = dict(status="pending", matches=[])
        if target in index:
            refs = [target]
        else:
            # Distinguish published resolution variants from exact filenames.
            refs = sorted(k for k in index if k.startswith(target[:-4]+"-") and
                          k[len(target)-4:] in ("-hd.exr","-sd.exr"))
        row["published_paths"] = refs
        matched.update(refs)
        if not refs:
            row["status"] = "no matching reference"
        elif runs and runs[-1]["status"] == "finite":
            row["matches"] = [compare(corpus, n, index[n], runs[-1], args.edge) for n in refs]
            row["status"] = row["matches"][0]["status"]
        rows[name] = row
    counts = dict(Counter(r["status"] for r in rows.values()))
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"published.json",dict(corpus=CORPUS,tree=index,counts=counts,
                                         unassigned=sorted(set(index)-matched),rows=rows))
    lines = []
    for name, row in rows.items():
        for item in row["matches"] or [{}]:
            s = item.get("scores", {})
            lines.append([name,item.get("status",row["status"]),item.get("camera"),
                          item.get("metadata",{}).get("spp"),s.get("relative_rmse"),
                          s.get("mae"),s.get("all_negative")])
    body = ["# Published PBRT-v4 image diagnostics","",
            "Linear RGB values are averaged by pixel area on a common grid. No gain or display transform is applied.",
            "Camera checks cover extrinsics only. Different historical sampling, film response and optics can remain.",
            "Negative counts use native-resolution XYZ3 output, before averaging.","",
            *table(["Entry","Status","Pose","Published spp","Relative RMSE","MAE","RGB all negative"],lines)]
    (args.output/"published.md").write_text("\n".join(body)+"\n",encoding="utf-8")
    print(len(index), "pinned EXRs", counts)


if __name__ == "__main__":
    main()
