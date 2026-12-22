"""Check that instrumenting a single path does not turn OOC shadow misses into occlusion."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


# The camera sees only the receiver. The light rays at the top of the frame
# pass through a gap between quads in a single, initially cold mesh. Rays at
# the bottom hit the lower quad. Its proxy alone cannot determine visibility.
SCENE = """LookAt 0 0 4  0 0 0  0 1 0
Camera "perspective" "float fov" 6
Film "rgb" "integer xresolution" 24 "integer yresolution" 16
Integrator "path" "integer maxdepth" 1
WorldBegin
LightSource "distant" "point3 from" [1 0 1] "point3 to" [0 0 0] "rgb L" [1 1 1]
Material "diffuse" "rgb reflectance" [.7 .7 .7]
Shape "trianglemesh"
    "point3 P" [-2 -2 0   2 -2 0   2 2 0   -2 2 0]
    "integer indices" [0 1 2  0 2 3]
Material "diffuse" "rgb reflectance" [0 0 0]
Shape "trianglemesh"
    "point3 P" [.4 -1 1   1.6 -1 1   1.6 0 1   .4 0 1
                .4 .7 1   1.6 .7 1   1.6 1 1   .4 1 1]
    "integer indices" [0 1 2  0 2 3  4 5 6  4 6 7]
"""


def render(args, scene, name, trace, warm):
    d = scene.parent / name
    d.mkdir()
    command = [
        str(args.renderer), str(scene), "--backend", args.backend,
        "--device-index", str(args.device), "--scheduler", "wavefront-staged",
        "--spectrum", "xyz3", "--multi-ggx", "--spp", "4", "--seed", "17",
        "--ooc-mib", "128", "--frame-capacity", "4096",
        "--exr", str(d / "film.exr"), "--report", str(d / "report.json"),
    ]
    if trace:
        command.extend(["--trace", "12", "3", "0", str(d / "trace.json")])
    env = dict(os.environ, PSYCLES_OOC_ACCEL="1", PSYCLES_OOC_ACCEL_STATS="1",
               PSYCLES_OOC_ACCEL_STORAGE="disk", PSYCLES_OOC_ACCEL_DIR=str(d / "archive"),
               PSYCLES_OOC_ACCEL_INITIAL_RESIDENT="2" if warm else "0",
               PSYCLES_SAMPLE_AUDIT="1")
    log = d / "render.log"
    with log.open("wb") as f:
        subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    stats = json.loads(log.read_text(errors="replace").split(
        "PSYCLES_OOC_ACCEL_STATS_JSON=")[-1].splitlines()[0])
    report = json.loads((d / "report.json").read_text())
    assert report["min_spp"] == report["max_spp"] == 4
    assert stats["total_geometries"] == 2
    assert stats["initial_resident_geometries"] == (2 if warm else 0)
    if trace:
        assert json.loads((d / "trace.json").read_text())["pixel"] == [12, 3]
    f = oiio.ImageInput.open(str(d / "film.exr"))
    assert f
    try:
        ch = list(f.spec().channelnames).index("ViewLayer.Combined.R")
        image = f.read_image(chbegin=ch, chend=ch + 3, format=oiio.FLOAT)
    finally:
        f.close()
    assert image.shape == (16, 24, 3) and np.isfinite(image).all()
    print(name, "mean", image.mean(), "imports", stats["blas_imports"], flush=True)
    return image, stats


def check(args, folder):
    scene = folder / "gap.pbrt"
    scene.write_text(SCENE)
    ref, _ = render(args, scene, "warm", True, True)
    cold, plain = render(args, scene, "cold", False, False)
    traced, traced_stats = render(args, scene, "traced", True, False)
    # Both halves must be present, with at least four rows away from the edge.
    ends = sorted([ref[:4].mean(), ref[-4:].mean()])
    assert ends[1] > .01 and abs(ends[0]) < 1e-6, ends
    for probe in [cold, traced]:
        np.testing.assert_allclose(probe, ref, atol=3e-6, rtol=3e-5)
    assert plain["blas_imports"] == traced_stats["blas_imports"] == 2


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("renderer", type=Path)
    p.add_argument("--backend", default="fallback")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    a.renderer = a.renderer.resolve(strict=True)
    if a.output:
        a.output.mkdir(parents=True, exist_ok=False)
        check(a, a.output.resolve())
    else:
        with tempfile.TemporaryDirectory() as d:
            check(a, Path(d))
