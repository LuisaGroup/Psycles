"""Small CPU-only PBRT-v4 directional and radiometric comparisons.

Use the unmodified official pbrt executable built from ORACLE in pbrt_corpus.py.
The input EXR is an asymmetric *equal-area square*, never a lat-long image.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import OpenImageIO as oiio

from pbrt_corpus import ORACLE, save


def read_rgb(path: Path) -> np.ndarray:
    f = oiio.ImageInput.open(str(path))
    if not f:
        raise RuntimeError(f"cannot open {path}")
    names = f.spec().channelnames
    data = f.read_image(format=oiio.FLOAT)
    f.close()
    prefix = "ViewLayer.Combined." if "ViewLayer.Combined.R" in names else ""
    rgb = data[:, :, [names.index(prefix + c) for c in "RGB"]].astype(np.float64)
    if not np.isfinite(rgb).all():
        raise ValueError(f"nonfinite image {path}")
    return rgb


def write_rgb(path: Path, data: np.ndarray) -> None:
    h, w, n = data.shape
    out = oiio.ImageOutput.create(str(path))
    spec = oiio.ImageSpec(w, h, n, oiio.FLOAT)
    if not out or not out.open(str(path), spec) or not out.write_image(np.ascontiguousarray(data, np.float32)):
        raise RuntimeError(f"EXR write failed for {path}")
    out.close()


def metrics(ref: np.ndarray, candidate: np.ndarray) -> dict:
    if ref.shape != candidate.shape:
        raise ValueError("reference and candidate must have matching data windows")
    d = candidate - ref
    den = np.mean(ref * ref)
    scale = np.mean(candidate * ref) / den if den else 0.
    score = dict(rmse=float(np.sqrt(np.mean(d*d))),
                 mae=float(np.mean(np.abs(d))),
                 relative_rmse=float(np.sqrt(np.mean(d*d)/max(den, 1.e-20))),
                 mean_reference=ref.mean(axis=(0, 1)).tolist(),
                 mean_candidate=candidate.mean(axis=(0, 1)).tolist(),
                 gain=float(scale), max_abs=float(np.max(np.abs(d))))
    y = np.array([.2126, .7152, .0722])
    a, b = ref @ y, candidate @ y

    def corr(x, z):
        x, z = x - x.mean(), z - z.mean()
        return float((x*z).mean() / max(1.e-20, np.sqrt((x*x).mean()*(z*z).mean())))

    variants = {"identity": b, "flip_x": b[:, ::-1], "flip_y": b[::-1], "flip_xy": b[::-1, ::-1]}
    if b.shape[0] == b.shape[1]:
        variants.update({k + "_T": v.T for k, v in tuple(variants.items())})
    score["orientation"] = {k: corr(a, v) for k, v in variants.items()}
    return score


def environment(size=256):
    # Distinct lobes in each part of the map distinguish swapped axes, one
    # flipped coordinate, the lower-hemisphere folds and a reversed direction.
    v, u = (np.indices((size, size), dtype=np.float64) + .5) / size
    energy = .05 + .13*u + .21*v
    for a, b, r, w in [(.16, .11, .055, 1.8), (.19, .51, .04, 1.2), (.87, .51, .046, .9),
                        (.64, .08, .073, .65), (.55, .92, .06, 1.1), (.58, .59, .054, .95),
                        (.39, .34, .045, .75), (.75, .78, .08, .46), (.95, .96, .07, 1.4)]:
        energy += w * np.exp((-(u-a)**2 - (v-b)**2) / (2*r*r))
    return np.repeat(energy[:, :, np.newaxis], 3, axis=2)


def fixtures(path: Path):
    write_rgb(path / "asymmetric.exr", environment())
    settings = """Film "rgb" "integer xresolution" 48 "integer yresolution" 48
PixelFilter "box"
Sampler "independent"
Integrator "path" "integer maxdepth" 4
"""
    for name, axis, up, rotation in (
            ("px", (1, 0, 0), "0 1 0", ""), ("nx", (-1, 0, 0), "0 1 0", ""),
            ("py", (0, 1, 0), "0 0 1", ""), ("ny", (0, -1, 0), "0 0 1", ""),
            ("pz", (0, 0, 1), "0 1 0", ""), ("nz", (0, 0, -1), "0 1 0", ""),
            ("rotated", (0, 0, 1), "0 1 0", "Rotate 41 1 2 3\n")):
        dst = " ".join(str(v) for v in axis)
        back = " ".join(str(-5*v) for v in axis)
        # A small off-axis primitive provides non-empty acceleration bounds.
        yield name, settings + f"""LookAt 0 0 0 {dst} {up}
Camera "perspective" "float fov" 88
WorldBegin
AttributeBegin
{rotation}LightSource "infinite" "string filename" "asymmetric.exr"
AttributeEnd
Translate {back}
Shape "sphere" "float radius" .01
"""
    camera = """LookAt 0 0 -3 0 0 0 0 1 0
Camera "perspective" "float fov" 42
WorldBegin
"""
    yield "point", settings + camera + """LightSource "point" "point3 from" [0 0 -2] "rgb I" [4 4 4]
Material "diffuse" "rgb reflectance" [.8 .8 .8]
ReverseOrientation
Shape "disk" "float radius" 2
"""
    yield "sun", settings + camera + """LightSource "distant" "point3 from" [0 0 -1] "point3 to" [0 0 0] "rgb L" [1 1 1]
Material "diffuse" "rgb reflectance" [.8 .8 .8]
ReverseOrientation
Shape "disk" "float radius" 2
"""
    yield "sky", settings + camera + """LightSource "infinite" "rgb L" [.4 .4 .4]
Material "diffuse" "rgb reflectance" [.8 .8 .8]
ReverseOrientation
Shape "disk" "float radius" 2
"""
    yield "area", settings + camera + """AttributeBegin
AreaLightSource "diffuse" "rgb L" [4 4 4]
Translate 1.8 0 -1
Shape "disk" "float radius" .35
AttributeEnd
Material "diffuse" "rgb reflectance" [.8 .8 .8]
ReverseOrientation
Shape "disk" "float radius" 2
"""


def run(cmd, work: Path, tag: str, timeout: int) -> bool:
    start = time.monotonic()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENIMAGEIO_THREADS": "1", "LUISA_FALLBACK_THREADS": "1"}
    with (work / f"{tag}.log").open("wb") as log:
        try:
            rc = subprocess.run(cmd, env=env, cwd=work, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    save(work / f"{tag}-run.json", dict(command=cmd, elapsed_s=time.monotonic()-start, result=rc))
    return rc == 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--renderer", type=Path, required=True)
    p.add_argument("--pbrt", type=Path, required=True)
    p.add_argument("--spp", type=int, default=64)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--spectrum", choices=("srgb", "xyz3", "hero_4"), default="srgb")
    p.add_argument("--case", action="append", default=[])
    p.add_argument("--reuse-reference", type=Path)
    args = p.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    src = dest / "fixture"
    src.mkdir()
    result = dict(oracle=ORACLE, settings={"spp": args.spp, "spectrum": args.spectrum}, cases={})
    errors = []
    for name, scene in fixtures(src):
        if args.case and name not in args.case:
            continue
        entry = src / (name + ".pbrt")
        entry.write_text(scene, encoding="utf-8")
        out = dest / name
        out.mkdir()
        reference = out / "reference.exr"
        candidate = out / "candidate.exr"
        if args.reuse_reference is not None:
            ref = args.reuse_reference.resolve(strict=True)
            if ((ref / "fixture" / entry.name).read_text() != entry.read_text() or
                    not np.array_equal(read_rgb(ref / "fixture/asymmetric.exr"), read_rgb(src / "asymmetric.exr")) or
                    json.loads((ref / "results.json").read_text())["settings"]["spp"] != args.spp):
                raise ValueError("incompatible reference")
            reference = ref / name / "reference.exr"
        else:
            cmd = [str(args.pbrt.resolve(strict=True)), "--nthreads", "1", "--spp", str(args.spp),
                   "--outfile", str(reference), str(entry)]
            if not run(cmd, out, "reference", args.timeout):
                errors.append(name + " reference")
                continue
        cmd = [str(args.renderer.resolve(strict=True)), str(entry), "--backend", "fallback", "--spp", str(args.spp),
               "--spectrum", args.spectrum, "--exr", str(candidate), "--png", str(out / "candidate.png"),
               "--report", str(out / "report.json")]
        if not run(cmd, out, "candidate", args.timeout):
            errors.append(name + " candidate")
            continue
        score = metrics(read_rgb(reference), read_rgb(candidate))
        score["reference_exr"] = str(reference)
        score["candidate_exr"] = str(candidate)
        if name not in {"point", "sun", "sky", "area"}:
            c = score["orientation"]
            score["orientation_ok"] = c["identity"] > .97 and max(c, key=c.get) == "identity"
            if not score["orientation_ok"]:
                errors.append(name + " orientation")
        print(f"{name} rrmse={score['relative_rmse']:.5f} gain={score['gain']:.5f} "
              f"corr={score['orientation']['identity']:.5f}", flush=True)
        result["cases"][name] = score
        save(dest / "results.json", result)
    result["errors"] = errors
    save(dest / "results.json", result)
    if errors or not result["cases"]:
        raise SystemExit(f"failed: {errors}")


if __name__ == "__main__":
    main()
