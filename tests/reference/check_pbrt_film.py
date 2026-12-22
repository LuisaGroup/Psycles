#!/usr/bin/env python3
"""PBRT film sensor and saturation regression through the XYZ3 production CLI.

The half-covered column is intentional. Saturating after averaging the camera
samples would make that column as bright as the fully illuminated half.
Unclamped sensor means can be checked against an independent, pinned PBRT CPU
build. PBRT and XYZ3 use different wavelength proposals so their nonlinear
clipped estimates need not coincide, even for converged estimates.
"""
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
from pathlib import Path

import numpy as np
import OpenImageIO as oi

from run_material_pairs import digest, run, runtime_hashes, save


SENSORS = {
    "cie1931": (0, 40, np.array([
        [.4124580622, .3575753868, .1804371029],
        [.2126736939, .7151507735, .07217483222],
        [.01933397353, .1191917434, .9503020048]])),
    "nikon_d850": (5000, 150, np.linalg.inv([
        [3.572983265, -.4950385094, -.1656937152],
        [-.2809111476, 1.811445355, -.6147184372],
        [.1745795459, -.7844921947, 2.764751911]])),
    "canon_eos_100d": (6500, 100, np.linalg.inv([
        [4.72185564, -1.152763724, .1867559999],
        [-.454880625, 1.777897954, -.7474091053],
        [.1083116606, -.6270291805, 2.158532381]])),
}
CAP = 0.25


def fixture(name, limit):
    temp, iso, _ = SENSORS[name]
    extra = "" if limit is None else f' "float maxcomponentvalue" {limit}'
    if temp and name != "canon_eos_100d":  # check default 6500K too
        extra += f' "float whitebalance" {temp}'
    return f"""Film "rgb" "integer xresolution" 65 "integer yresolution" 40
    "string sensor" "{name}" "float iso" {iso}{extra}
PixelFilter "box"
Sampler "independent"
Integrator "path" "integer maxdepth" 3
LookAt 0 0 -2   0 0 0   0 1 0
Camera "perspective" "float fov" 45
WorldBegin
LightSource "infinite" "rgb L" [1 .45 .15] "float scale" 8
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "trianglemesh" "integer indices" [0 2 1 0 3 2]
    "point3 P" [-4 -4 0  0 -4 0  0 4 0  -4 4 0]
"""


def read(path, official):
    f = oi.ImageInput.open(str(path))
    if not f:
        raise RuntimeError(oi.geterror())
    try:
        names = f.spec().channelnames
        data = f.read_image(format=oi.FLOAT)
        channels = list("RGB") if official else ["ViewLayer.Combined." + c for c in "RGBA"]
        image = data[..., [names.index(c) for c in channels]].astype(np.float64)
    finally:
        f.close()
    assert image.shape == (40, 65, len(channels)) and np.isfinite(image).all()
    return image


def cap(raw, sensor):
    peak = np.max(raw[..., :3] @ sensor.T, axis=-1, keepdims=True)
    return raw[..., :3] * (CAP / np.maximum(peak, CAP))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--psycles", type=Path, required=True)
    cli.add_argument("--pbrt", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--sensor", choices=SENSORS, action="append")
    cli.add_argument("--scheduler", default="wavefront-staged")
    opts = cli.parse_args()
    exe = opts.psycles.resolve(strict=True)
    out = opts.out.resolve()
    out.mkdir(parents=True)
    env = dict(os.environ, LUISA_FALLBACK_THREADS="1", OMP_NUM_THREADS="1",
               PSYCLES_SPECTRUM_AUDIT="1")
    commands = {"runtime": runtime_hashes(exe)}
    results = {}
    for name in opts.sensor or SENSORS:
        temp, iso, inverse = SENSORS[name]
        result = results[name] = {}
        for spp in (1, 64):
            pair = []
            for limit in (None, CAP):
                label = f"{name}-{spp}-" + ("open" if limit is None else "capped")
                stem = out / label
                path, scene = stem.with_suffix(".exr"), stem.with_suffix(".pbrt")
                scene.write_text(fixture(name, limit), encoding="utf-8")
                args = ["--seed", "17", "--spp", str(spp)]
                report = stem.with_suffix(".json")
                cmd = [exe, scene, "--backend", "fallback", "--spectrum", "xyz3",
                       "--multi-ggx", "--scheduler", opts.scheduler, *args,
                       "--exr", path, "--report", report]
                commands[label] = run(cmd, stem, env)
                commands[label].update(input_sha256=digest(scene), output_sha256=digest(path))
                save(out / "commands.json", commands)
                audit = json.loads(report.read_text(encoding="utf-8"))
                assert audit["complete"] and audit["finite"] and not audit["missing"]
                assert audit["spectrum"] == "xyz3" and audit["sensor"] == name
                assert audit["min_spp"] == audit["max_spp"] == spp
                assert audit["white_balance_kelvin"] == temp
                assert abs(audit["film_exposure"] - iso * .01) < 1.e-6
                assert audit["sensor_max_component"] == limit
                image = read(path, False)
                pair.append(image)
                if opts.pbrt and spp == 64 and limit is None:
                    binary = opts.pbrt.resolve(strict=True)
                    other = out / (name + "-reference")
                    reference = other.with_suffix(".exr")
                    cmd = [binary, "--nthreads", 1, *args, "--outfile", reference, scene]
                    commands[name + "-reference"] = run(cmd, other, env)
                    save(out / "commands.json", commands)
                    rhs = read(reference, True)
                    lhs_mean = image[:, 36:, :3].mean(axis=(0, 1))
                    rhs_mean = rhs[:, 36:].mean(axis=(0, 1))
                    error = float(np.linalg.norm(lhs_mean - rhs_mean) / np.linalg.norm(rhs_mean))
                    result.update(reference=rhs_mean.tolist(), candidate=lhs_mean.tolist(),
                                  relative_mean_error=error)
                    save(out / "metrics.json", results)
                    assert error < .025, result
            raw, clipped = pair
            assert np.array_equal(raw[..., 3], clipped[..., 3])
            expected = cap(raw, inverse)
            exposed = clipped[..., :3] @ inverse.T
            assert exposed.max() <= CAP + 2.e-6
            if spp == 1:
                difference = float(np.max(np.abs(clipped[..., :3] - expected)))
                result.update(peak=float(exposed.max()), one_sample_max_error=difference)
                save(out / "metrics.json", results)
                assert exposed.max() > CAP - 2.e-6 and difference < 3.e-6, result
            else:
                full = exposed[:, 36:].max(axis=-1).mean()
                coverage = float(exposed[:, 32].max(axis=-1).mean() / full)
                post = float((expected[:, 32] @ inverse.T).max(axis=-1).mean() / full)
                result.update(edge_ratio=coverage, final_clamp_ratio=post)
                save(out / "metrics.json", results)
                assert .40 < coverage < .60 and post > .95, result
        print(name, result, flush=True)


if __name__ == "__main__":
    main()
