"""Spectral PBRT depth controls for opaque, transparent and volume events."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


def fixture(kind, depth):
    head = f"""LookAt 0 0 0  0 0 1  0 1 0
Camera "perspective" "float fov" 8
Film "rgb" "integer xresolution" 16 "integer yresolution" 12
Sampler "independent"
Integrator "volpath" "integer maxdepth" {depth}
WorldBegin
"""
    if kind == "diffuse":
        # The camera and the point light are at the center. Each bounce
        # adds half the previous irradiance in this diffuse enclosure.
        return head + """LightSource "point" "rgb I" [1 1 1]
Material "diffuse" "rgb reflectance" [.5 .5 .5]
ReverseOrientation
Shape "sphere" "float radius" [1]
"""
    if kind == "thermal":
        # PBRT collects volume emission at an absorption event. A transparent
        # boundary consumes no depth, but a preceding scattering vertex does.
        return head + """MakeNamedMedium "fire" "string type" "uniformgrid"
    "integer nx" 2 "integer ny" 2 "integer nz" 2
    "point3 p0" [-4 -4 -2] "point3 p1" [4 4 6]
    "spectrum sigma_a" [300 .5 830 .5] "spectrum sigma_s" [300 .5 830 .5]
    "float density" [1 1 1 1 1 1 1 1]
    "float temperature" [3000 3000 3000 3000 3000 3000 3000 3000]
    "float Lescale" [.01 .01 .01 .01 .01 .01 .01 .01]
Material "interface"
MediumInterface "fire" ""
Translate 0 0 2
Shape "sphere" "float radius" [1]
"""
    # Looking straight through the diameter. Optical depth is about 2.
    # The interface changes the medium without consuming a scattering event.
    return head + """LightSource "infinite" "rgb L" [1 1 1]
MakeNamedMedium "mist" "string type" "homogeneous"
    "spectrum sigma_a" [300 0 830 0] "spectrum sigma_s" [300 1 830 1]
Material "interface"
MediumInterface "mist" ""
Translate 0 0 2
Shape "sphere" "float radius" [1]
"""


def render(args, root, case, n, reference):
    folder = root / (case + str(n) + ("-reference" if reference else ""))
    folder.mkdir()
    scene = folder / "scene.pbrt"
    scene.write_text(fixture(case, n))
    output = folder / "film.exr"
    cmd = [args.reference if reference else args.renderer, "--spp", str(args.spp), "--seed", "71"]
    if reference:
        cmd += ["--nthreads", "1", "--outfile", output, scene]
    else:
        cmd += [scene, "--backend", args.backend, "--scheduler", "wavefront-staged",
                "--spectrum", "xyz3", "--multi-ggx", "--frame-capacity", "4096",
                "--exr", output, "--report", folder / "report.json"]
    with (folder / "render.log").open("wb") as f:
        subprocess.run(cmd, check=True, env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"),
                       stdout=f, stderr=subprocess.STDOUT)
    if not reference:
        report = json.loads((folder / "report.json").read_text())
        assert report["min_spp"] == report["max_spp"] == args.spp
        assert report["max_depth"] == report["source_depth"] == n
    f = oiio.ImageInput.open(str(output))
    assert f
    try:
        name = "R" if reference else "ViewLayer.Combined.R"
        start = list(f.spec().channelnames).index(name)
        x = f.read_image(chbegin=start, chend=start + 3, format=oiio.FLOAT)
    finally:
        f.close()
    assert x.shape == (12, 16, 3) and np.isfinite(x).all()
    value = float((x @ [.2126, .7152, .0722]).mean())
    print(folder.name, value, flush=True)
    return value


def check(args, root):
    results = {}
    for kind in ("diffuse", "volume", "thermal"):
        rows = []
        for i in (0, 1, 2):
            app = render(args, root, kind, i, False)
            ref = render(args, root, kind, i, True) if args.reference else None
            rows.append([app, ref])
        results[kind] = rows
    (root / "values.json").write_text(json.dumps(results, indent=2))
    d0, d1, d2 = (row[0] for row in results["diffuse"])
    assert abs(d0) < 1e-6 and d1 > 0.
    np.testing.assert_allclose(d2 / d1, 1.5, atol=.06)
    v0, v1, v2 = (row[0] for row in results["volume"])
    assert .1 < v0 < .18 and v0 < v1 < v2
    e0, e1, e2 = (row[0] for row in results["thermal"])
    assert abs(e0) < 1e-6 and 0. < e1 < e2
    if args.reference:
        for rows in results.values():
            a, b = np.array(rows).T
            np.testing.assert_allclose(a, b, rtol=.05, atol=.005)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--backend", default="fallback")
    parser.add_argument("--spp", type=int, default=256)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.output:
        options.output.mkdir(parents=True, exist_ok=False)
        check(options, options.output.resolve())
    else:
        with tempfile.TemporaryDirectory() as out:
            check(options, Path(out))
