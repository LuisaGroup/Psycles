"""Compare the optional Psycles world-space GBuffer with an official PBRT Film.

Use the same full film and an opaque static, non-volume control first. For
transparency and mixed pixels the renderers may define first hits differently.
PBRT normalizes position by visible-surface weight. Psycles stores the sum
per camera sample and exposes the corresponding fractional coverage in P.A.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import OpenImageIO as oiio


def channels(path):
    src = oiio.ImageInput.open(str(path))
    if not src:
        raise OSError(str(path))
    try:
        spec = src.spec()
        names = tuple(spec.channelnames)
        bounds = (spec.x, spec.y, spec.width, spec.height)
        px = src.read_image(format=oiio.FLOAT)
        if px is None:
            raise OSError(src.geterror())
        return bounds, (spec.full_width, spec.full_height), {k: px[..., i] for i, k in enumerate(names)}
    finally:
        src.close()


def vector(ch, name, suffix="XYZ"):
    v = np.stack([ch[name+"."+axis] for axis in suffix], -1).astype(np.float64)
    if not np.isfinite(v).all():
        raise ValueError(f"non-finite {name}")
    return v


def summarize(values):
    if not values.size:
        return None
    return dict(count=int(values.size), mean=float(np.mean(values)),
                rms=float(np.sqrt(np.mean(values**2))), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), maximum=float(np.max(values)))


def compare(reference, candidate, report):
    if report.get("gbuffer_space") != "world" or not report.get("complete"):
        raise ValueError("require a complete Psycles world-space --gbuffer run")
    bs, full, src = channels(reference)
    bd, image_size, dst = channels(candidate)
    if full != (report["width"], report["height"]):
        raise ValueError("different full film dimensions")
    x0,x1,y0,y1 = report["window"]
    # The Psycles EXR writer may store an isolated crop at an image-local
    # origin. Only the verified CLI window may relocate it to film coordinates.
    if bd == (0,0,x1-x0,y1-y0) and image_size == (x1-x0,y1-y0):
        bd = (x0,y0,bd[2],bd[3])
    elif image_size != full:
        raise ValueError("candidate display window mismatch")
    x,y,w,h = bs
    if not (max(bd[0],x0) <= x < x+w <= min(bd[0]+bd[2],x1)
            and max(bd[1],y0) <= y < y+h <= min(bd[1]+bd[3],y1)):
        raise ValueError(f"reference outside rendered window {bs}, {bd}")
    dx,dy = x-bd[0], y-bd[1]
    dst = {k: data[dy:dy+h,dx:dx+w] for k,data in dst.items()}
    samples = dst["ViewLayer.SampleCount.X"]
    if not np.all(samples == report["spp"]):
        raise ValueError("missing samples")
    w = dst["ViewLayer.P.A"].astype(np.float64)
    if not np.isfinite(w).all() or np.any(w < -1.e-6) or np.any(w > 1. + 1.e-6):
        raise ValueError("bad first-surface coverage")
    p = vector(dst, "ViewLayer.P") / np.maximum(w[..., None], 1.e-20)
    ng = vector(dst, "ViewLayer.N")
    ns = vector(dst, "ViewLayer.Ns")
    rp, rg, rs = (vector(src, name) for name in ("P", "N", "Ns"))
    space = report["gbuffer_reference_space"]
    if space == "camera":
        c2w = np.array(report["pbrt_camera_to_world"], dtype=float).reshape((4, 4), order="F")
        world_to_camera = np.linalg.inv(c2w)
        p = p @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
        # Transform normals as covectors. Do not compensate for a sign
        # disagreement or a reflected image with an empirical flip.
        ng, ns = ng @ c2w[:3, :3], ns @ c2w[:3, :3]
    elif space != "world":
        raise ValueError("unknown reference space")
    valid = np.linalg.norm(rg, axis=-1) > 1.e-6
    full = w >= 1. - 1.e-6
    matched = valid & full
    # Remove the 1-pixel boundary from both sides of a common silhouette.
    def erode(mask):
        padded = np.pad(mask, 1)
        return np.logical_and.reduce([padded[i:i+bs[3], j:j+bs[2]]
                                      for i in range(3) for j in range(3)])
    interior = erode(matched)
    # PBRT reports a hit even if only one boundary sample intersects.
    # Exclude one extra ring from the reference to assess expected overlap.
    core = erode(erode(valid))
    if not interior.any():
        raise ValueError("no matching full-coverage interior")
    def angle(a, b):
        a, b = a[interior], b[interior]
        if np.any(np.linalg.norm(a, axis=1) < 1.e-7) or np.any(np.linalg.norm(b, axis=1) < 1.e-7):
            raise ValueError("zero length normal on accepted pixels")
        return summarize(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b), axis=1), (a*b).sum(-1))))
    return dict(reference=str(reference.resolve()), candidate=str(candidate.resolve()), bounds=bs,
                reference_space=space, candidate_space="world", spp=report["spp"],
                reference_hits=int(valid.sum()), candidate_full=int(full.sum()),
                candidate_partial=int(((w > 0) & ~full).sum()),
                candidate_misses=int((w == 0).sum()),
                candidate_missed_reference_hits=int(((w == 0) & valid).sum()),
                reference_missed_full_candidate=int((full & ~valid).sum()),
                matched_full=int(matched.sum()), interior=int(interior.sum()), reference_core=int(core.sum()),
                missed_reference_core=int((core & ~interior).sum()),
                position_distance=summarize(np.linalg.norm((p-rp)[interior],axis=1)),
                geometric_degrees=angle(ng,rg), shading_degrees=angle(ns,rs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--control", action="store_true", help="enforce the small opaque test thresholds")
    args = parser.parse_args()
    oiio.attribute("threads", 1)
    stats = compare(args.reference, args.candidate, json.loads(args.report.read_text()))
    text = json.dumps(stats, indent=2)
    print(text)
    if args.save:
        with args.save.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    if args.control and (stats["reference_core"] == 0 or stats["missed_reference_core"] > .01 * stats["reference_core"]
                         or stats["geometric_degrees"]["p95"] > .05
                         or stats["shading_degrees"]["p95"] > .5
                         or stats["position_distance"]["p95"] > .02):
        raise SystemExit("opaque GBuffer control failed")


if __name__ == "__main__":
    main()
