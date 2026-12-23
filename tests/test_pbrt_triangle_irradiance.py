"""Triangle-emitter irradiance against the analytic inscribed polygon integral."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


def irradiance(radius, distance, segments):
    # At azimuth phi within a sector the polygon edge is at a / cos(phi)
    # with apothem a. Integrate cos(theta) over that cone and divide by pi.
    sector = math.pi / segments
    apothem = radius * math.cos(sector)
    k = apothem / math.hypot(apothem, distance)
    return k * math.atan(k * math.tan(sector)) / sector


def check(args, directory, segments, radius, distance):
    directory.mkdir()
    scene = directory / "light.pbrt"
    scene.write_text(f"""LookAt 0 0 1 0 0 0 0 1 0
Camera "perspective" "float fov" 0.5
Film "rgb" "integer xresolution" 40 "integer yresolution" 24
PixelFilter "box"
Sampler "halton" "integer pixelsamples" 512
Integrator "path" "integer maxdepth" 1
WorldBegin
AttributeBegin
    Material "diffuse" "rgb reflectance" [0 0 0]
    AreaLightSource "diffuse" "rgb L" [50 50 50]
    Translate 0 0 {distance}
    ReverseOrientation
    Shape "disk" "float radius" {radius}
AttributeEnd
Material "diffuse" "rgb reflectance" [.5 .5 .5]
Shape "trianglemesh" "point3 P" [-1 -1 0 1 -1 0 1 1 0 -1 1 0]
    "integer indices" [0 1 2 0 2 3]
""")
    report = directory / "report.json"
    film = directory / "film.exr"
    cmd = [str(args.renderer), str(scene), "--backend", args.backend,
           "--device-index", str(args.device), "--scheduler", "wavefront-staged",
           "--spectrum", "xyz3", "--seed", "179", "--spp", "512",
           "--radial-segments", str(segments), "--exr", str(film),
           "--report", str(report)]
    env = dict(os.environ, PSYCLES_SAMPLE_AUDIT="1")
    with (directory / "render.log").open("wb") as log:
        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    result = json.loads(report.read_text())
    assert result["finite"] and result["complete"]
    assert result["min_spp"] == result["max_spp"] == 512
    f = oiio.ImageInput.open(str(film))
    assert f
    try:
        channels = list(f.spec().channelnames)
        indices = [channels.index("ViewLayer.Combined." + name) for name in "RGB"]
        rgb = f.read_image()[:, :, indices].astype(np.float64)
    finally:
        f.close()
    assert np.isfinite(rgb).all()
    measured = float((rgb @ [.2126, .7152, .0722]).mean())
    # The small field of view keeps off-axis error below sampling noise.
    expected = 50 * .5 * irradiance(radius, distance, segments)
    print(segments, radius, distance, measured, expected, flush=True)
    assert math.isclose(measured, expected, rel_tol=.004), (measured, expected)


def run(args, folder):
    for name, values in (("far", (128, 40, 800)), ("dense", (512, 150, 800)),
                         ("coarse", (16, 150, 800)), ("scaled", (128, 4, 80))):
        check(args, folder / name, *values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="fallback")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    opts.renderer = opts.renderer.resolve(strict=True)
    if opts.output:
        opts.output.mkdir(parents=True, exist_ok=False)
        run(opts, opts.output.resolve())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(opts, Path(tmp))
