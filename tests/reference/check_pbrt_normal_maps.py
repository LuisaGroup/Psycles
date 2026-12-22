#!/usr/bin/env python3
"""Check orientation and separate two shading-normal policies on the normalmaps chart."""
import argparse
import math
from pathlib import Path
import json
from tempfile import TemporaryDirectory

from compare_pbrt_materials import load
from generate_material_charts import normal_maps
from run_material_pairs import digest, fixture_hashes, save


def unit(v):
    length = math.hypot(*v)
    return tuple(x / length for x in v)


def masking(tilt, cosine):
    # Cycles' diffuse bump-shadowing convention in cycles_svm_bsdf.cpp.
    alpha2 = min(1., max(0., .125 * (1. / (tilt * tilt) - 1.)))
    return 2. / (1. + math.sqrt(1. + alpha2 * (1. / (cosine * cosine) - 1.)))


def dome(tilt, steps=8192):
    """Integrate the projected lobe over directions above the smooth surface.

    At fixed smooth cosine x, the bump cosine is a + b*cos(phi).
    Integrate its positive part analytically over phi before the midpoint rule.
    The unclipped lobe integrates to 1. Clipping without masking integrates
    to (1 + tilt) / 2. Use that closed form to check the quadrature.
    """
    plain = masked = 0.
    for i in range(steps):
        x = (i + .5) / steps
        a, b = tilt*x, math.sqrt((1.-tilt*tilt)*(1.-x*x))
        cap = math.pi if a >= b else math.acos(-a/b)
        projected = 2. * (a*cap + b*math.sin(cap)) / math.pi
        plain += projected
        masked += projected * masking(tilt, x)
    if abs(plain/steps - (1. + tilt)*.5) > 1.e-7:
        raise RuntimeError("Projected hemisphere quadrature failed")
    return masked / steps


def model(normal):
    light = unit((.54, -.29, -1.))
    tilt = -normal[2]
    direct = .7 * max(0., sum(x*y for x, y in zip(light, normal))) / math.pi
    ambient = .7 * .12
    return dict(normal=normal, unmasked_direct=direct, unmasked_dome=ambient,
                clipped_dome=ambient*(1.+tilt)*.5, masked_dome=ambient*dome(tilt),
                masked_direct=direct*masking(tilt, -light[2]))


def observe(image, column, row, prediction):
    x, y = (41, 99, 157, 215)[column], (35, 93)[row]
    roi = image[y-14:y+14, x-14:x+14].mean(axis=2)
    se = float(roi.std(ddof=1)) / math.sqrt(roi.size)
    error = float(roi.mean()) - prediction
    return dict(prediction=prediction, observed=float(roi.mean()), residual=error,
                spatial_se=se, within_tolerance=abs(error) < .001 + 6*se)


def check(entry, legacy=False):
    cmd = entry["candidate"]["argv"]
    if cmd[cmd.index("--spectrum")+1] != "xyz3" or entry["candidate"]["audit"]["min_spp"] < 64:
        raise ValueError("Expected the XYZ3 control at 64 or more samples")
    inputs = fixture_hashes(Path(entry["scene"]))
    if inputs != entry["fixture_sha256"]:
        raise ValueError("Changed input")
    with TemporaryDirectory() as tmp:
        normal_maps(Path(tmp))
        expected = fixture_hashes(Path(tmp) / "normalmaps.pbrt")
        by_name = lambda files: {Path(p).name: h for p, h in files.items()}
        if by_name(inputs) != by_name(expected):
            raise ValueError("Not the generated normal map fixture")
    def image(record):
        path = Path(record["path"])
        if digest(path) != record["sha256"]:
            raise ValueError(f"Changed image {path}")
        return load(path)
    ref = image(entry["reference"])
    test = image(entry["candidate"])
    # Raw (179,128,244) and (128,179,244) decoded with 2*x/255-1.
    # On a front-facing card N=-Z, T=+X, B=N x T=-Y. An authored S=+Y
    # rotates both axes, while mirrored U reverses both T and B.
    cases = {"control": ((0, 0, -1), 0, 0), "lateral": ((103, -1, -233), 1, 0),
             "vertical": ((1, -103, -233), 2, 0), "authored_S": ((1, 103, -233), 0, 1),
             "mirror_U": ((-103, 1, -233), 1, 1)}
    rows = {}
    for name, (n, column, row) in cases.items():
        result = model(unit(n))
        result["reference"] = observe(ref, column, row, result["unmasked_direct"]+result["unmasked_dome"])
        # PBRT diffuse integrates the entire projected shading hemisphere.
        # Keep both predictions in the report for historical comparisons.
        mode = "masked" if legacy else "unmasked"
        prediction = result[mode + "_direct"] + result[mode + "_dome"]
        result["candidate"] = observe(test, column, row, prediction)
        print(name, *(f"{result[k]['observed']:.6f}/{result[k]['prediction']:.6f}"
                      for k in ("reference", "candidate")))
        rows[name] = result
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--legacy-cycles", action="store_true",
                        help="Check archived charts from before PBRT shading-frame support")
    args = parser.parse_args()
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    match, = (r for r in data if r["chart"] == "normalmaps")
    results = check(match, args.legacy_cycles)
    if args.json:
        save(args.json, dict(legacy=args.legacy_cycles, inputs=match["fixture_sha256"], rows=results))
    if not all(r[k]["within_tolerance"] for r in results.values() for k in ("reference", "candidate")):
        raise SystemExit("Normal map model mismatch")
