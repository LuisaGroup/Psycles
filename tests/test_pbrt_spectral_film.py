# SPDX-License-Identifier: Apache-2.0
"""PBRT four-wavelength camera calibration and RGB emitter regression.

Run against the shipped renderer. An optional upstream pbrt executable can
regenerate the independent mean controls locally. Compare exposed linear
camera output, never a screenshot or a tone-mapped image.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


WIDTH, HEIGHT, SPP = 64, 32, 512
COLOR = [3.0, 0.18, 0.7]
# Uniform sky or a flat emitter filling the film. Reference means from
# mmp/pbrt-v4 b606ad9939ba076952c99e3a1a3e0a5d10f37fd9, CPU volpath,
# independent, seed 17, 512 spp. The film is sRGB for every input space.
REFERENCE = {
    "white": [0.79756784, 1.01114368, 1.30115509],
    "srgb": [2.73361206, 0.21682775, 0.87013769],
    "limit": [1.90742636, 0.17135543, 0.70445752],
    "rec2020": [4.30222, -0.10398, 0.78640],
    "dci-p3": [3.28317, 0.11028, 0.84315],
    "aces2065-1": [6.00661, -0.04440, 1.27707],
}


def read_linear(path, own):
    file = oiio.ImageInput.open(str(path))
    if not file:
        raise OSError(oiio.geterror())
    try:
        channels = list(file.spec().channelnames)
        names = [("ViewLayer.Combined." if own else "") + c for c in "RGB"]
        data = file.read_image(format=oiio.FLOAT)
        rgb = data[..., [channels.index(n) for n in names]].astype(np.float64)
        assert rgb.shape == (HEIGHT, WIDTH, 3) and np.isfinite(rgb).all()
        return rgb
    finally:
        file.close()


def make_scene(folder, source, medium, exposure):
    illuminant = "1 1 1" if source == "white" else " ".join(map(str, COLOR))
    space = source if source in ("rec2020", "aces2065-1", "dci-p3") else "srgb"
    # Keep the camera in the default working space. Only the light is tagged.
    cap = ' "float maxcomponentvalue" [.65]' if source == "limit" else ""
    sky = f'LightSource "infinite" "rgb L" [{illuminant}]'
    if medium == "image":
        assert space == "srgb" and source != "white"
        out = oiio.ImageOutput.create(str(folder / "uniform.exr"))
        try:
            if not out.open(str(folder / "uniform.exr"), oiio.ImageSpec(4, 4, 3, oiio.FLOAT)):
                raise OSError(out.geterror())
            pixels = np.empty((4, 4, 3), np.float32)
            pixels[...] = COLOR
            if not out.write_image(pixels):
                raise OSError(out.geterror())
        finally:
            out.close()
        sky = 'LightSource "infinite" "string filename" "uniform.exr"'
    if medium == "panel":
        # Opaque, black reverse side. Only emitted light reaches the camera.
        body = f"""Material "diffuse" "rgb reflectance" [0 0 0]
AreaLightSource "diffuse" "rgb L" [{illuminant}]
Shape "trianglemesh" "point3 P" [-20 -20 3 0 20 3 20 -20 3] "integer indices" [0 1 2]"""
    else:
        body = f"""{sky}
Material "diffuse" "rgb reflectance" [.25 .5 .75]
Shape "trianglemesh" "point3 P" [-1 -1 -3 1 -1 -3 0 1 -3] "integer indices" [0 1 2]"""
    path = folder / "input.pbrt"
    path.write_text(f"""LookAt 0 0 0  0 0 1  0 1 0
Camera "perspective" "float fov" [42]
Film "rgb" "integer xresolution" [{WIDTH}] "integer yresolution" [{HEIGHT}]
    "float iso" [{exposure}] "string sensor" "nikon_d850" "float whitebalance" [5000]{cap}
Sampler "independent" "integer pixelsamples" [{SPP}]
Integrator "volpath" "integer maxdepth" [5]
WorldBegin
ColorSpace "{space}"
{body}
""", encoding="utf-8")
    return path


def render(args, root, source, medium, mode="hero_4", iso=100):
    folder = root / f"{source}-{medium}-{mode}-{iso}"
    folder.mkdir()
    entry = make_scene(folder, source, medium, iso)
    output = folder / "linear.exr"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PSYCLES_")}
    flags = ["--seed", "17", "--spp", str(SPP)]
    if mode == "mmp":
        cmd = [str(args.pbrt), "--outfile", str(output), *flags, str(entry)]
    else:
        env["PSYCLES_SAMPLE_AUDIT"] = "1"
        cmd = [str(args.renderer), str(entry), "--backend", args.backend,
               "--device-index", str(args.device), "--scheduler", "wavefront-staged",
               "--spectrum", mode, *flags, "--exr", str(output), "--report", "report.json"]
    with (folder / "run.log").open("wb") as f:
        subprocess.run(cmd, cwd=folder, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
    if mode != "mmp":
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        assert report["complete"] and report["finite"] and report["spectrum"] == mode
        assert report["sensor"] == "nikon_d850" and report["white_balance_kelvin"] == 5000
        assert abs(report["film_exposure"] - iso / 100) < 1e-6
        assert report["sensor_limit_mode"] == ("sensor" if source == "limit" else "off")
        assert report["min_spp"] == report["max_spp"] == SPP and report["seed"] == 17
        assert report["effective_sampler"] == "independent"
    return read_linear(output, mode != "mmp")


def run(args, root):
    for source, expectation in REFERENCE.items():
        image = render(args, root, source, "sky")
        goal = np.array(expectation)
        if args.pbrt:
            goal = render(args, root, source, "sky", "mmp").mean((0, 1))
        mean = image.mean((0, 1))
        # Allow Monte Carlo variation in both independent renders and
        # quantization of the official half-float film.
        se = image.std((0, 1), ddof=1) * np.sqrt(2 / (WIDTH * HEIGHT))
        tolerance = 6 * se + np.abs(goal) * 0.0005
        assert np.all(abs(mean - goal) <= tolerance), (source, mean, goal, tolerance)
        print(source, mean, "mmp", goal)
        if source == "white":
            dark = render(args, root, source, "sky", iso=90)
            np.testing.assert_allclose(dark, image * 0.9, rtol=1e-5, atol=1e-5)
            continue
        panel = render(args, root, source, "panel")
        np.testing.assert_allclose(panel, image, rtol=1e-5, atol=1e-5)
        if source in ("limit", "srgb"):
            lookup = render(args, root, source, "image")
            np.testing.assert_allclose(lookup, image, rtol=1e-5, atol=1e-5)
            # Nonlinear sample clamping depends on wavelength sampling.
            # Compare the same estimator to itself, not XYZ3 to Hero4.
            a, b = (render(args, root, source, m, "xyz3") for m in ("sky", "image"))
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("renderer", type=Path)
    p.add_argument("--pbrt", type=Path)
    p.add_argument("--backend", default="fallback")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--output", type=Path)
    opts = p.parse_args()
    opts.renderer = opts.renderer.resolve(strict=True)
    if opts.pbrt:
        opts.pbrt = opts.pbrt.resolve(strict=True)
    if opts.output:
        opts.output.mkdir(parents=True, exist_ok=False)
        run(opts, opts.output.resolve())
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(opts, Path(tmp))
