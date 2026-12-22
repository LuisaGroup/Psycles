"""Compare shipped Psycles linear EXRs with direct, unmodified PBRT pixel windows.

Reference directory contains <id>.json (the PBRT CLI argument vector) and
<id>.exr. Candidate directory contains <id>.json (Psycles report) and <id>.exr.
Image origin, data window and full frame are checked before comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import OpenImageIO as oiio
from pbrt_corpus import CORPUS, ORACLE, save
from pbrt_compare import read_rgb, metrics


def window(path, box, dims):
    x0, x1, y0, y1 = box
    f = oiio.ImageInput.open(str(path))
    if not f:
        raise ValueError(f"Cannot read {path}")
    s = f.spec()
    x, y, w, h = s.x, s.y, s.width, s.height
    full = s.full_width, s.full_height
    f.close()
    if tuple(dims) != full or not (x <= x0 < x1 <= x+w and y <= y0 < y1 <= y+h):
        raise ValueError(f"EXR data window mismatch {path}, {x,y,w,h}, {full}, expected {box} in {dims}")
    return read_rgb(path)[y0-y:y1-y, x0-x:x1-x]


def compare(reference: Path, candidate: Path, stem: str) -> dict:
    cmd = json.loads((reference / f"{stem}.json").read_text(encoding="utf-8-sig"))
    report = json.loads((candidate / f"{stem}.json").read_text(encoding="utf-8-sig"))
    if Path(cmd[-1]).resolve() != Path(report["entry"]).resolve():
        raise ValueError(f"entry mismatch {stem}")
    if not (report["finite"] and report["complete"] and report["built"]):
        raise ValueError(f"candidate not complete for {stem}")
    ref_file = reference / f"{stem}.exr"
    candidate_file = candidate / f"{stem}.exr"
    frame = report["source_width"], report["source_height"]
    if frame != (report["width"], report["height"]):
        raise ValueError("resolution mismatch")
    box = list(map(int, cmd[cmd.index("--pixelbounds")+1].split(",")))
    ref_spp = int(cmd[cmd.index("--spp")+1])
    actual_spp = report["spp"]
    scores = metrics(window(ref_file, box, frame), window(candidate_file, box, frame))
    status = "compared" if actual_spp == ref_spp else "unequal spp"
    return dict(entry="/".join(Path(cmd[-1]).parts[-2:]), reference=str(ref_file.resolve()),
                candidate=str(candidate_file.resolve()), pixelbounds=box, frame=frame,
                reference_spp=ref_spp, candidate_spp=actual_spp, status=status, metrics=scores,
                approximations=report.get("approximations", []))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("ids", nargs="+")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh output")
    oiio.attribute("threads", 1)
    rows = [compare(args.reference, args.candidate, stem) for stem in args.ids]
    save(args.output, dict(corpus=CORPUS, pbrt=ORACLE, rows=rows))
    for row in rows:
        print(row["entry"], row["status"], row["metrics"]["relative_rmse"])


if __name__ == "__main__":
    main()
