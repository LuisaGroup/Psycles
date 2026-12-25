"""Render the native SMS dome fixture. Check longitude, scanline order, HDR range and fallback."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


def radiance(longitude, row):
    # Continuous across the azimuth seam, with a different signature in each axis.
    return np.stack((1.0 + 0.8 * np.sin(longitude),
                     1.0 + 0.8 * np.cos(longitude),
                     0.25 + 1.5 * row), axis=-1)


def write_sky(path):
    w, h = 512, 256
    row, u = np.mgrid[:h, :w] + 0.5
    pixels = radiance(2.0 * np.pi * u / w, row / h)
    path.parent.mkdir()
    # Use an EXR stream behind a virtual .tx key as production packages do.
    tmp = path.with_suffix(".exr")
    out = oiio.ImageOutput.create(str(tmp))
    assert out.open(str(tmp), oiio.ImageSpec(w, h, 3, oiio.FLOAT))
    assert out.write_image(pixels.astype(np.float32))
    assert out.close()
    tmp.rename(path)


def run(args, root):
    renderer = args.renderer.resolve()
    writer = renderer.with_name("psycles_bridge_smaray_tests" + renderer.suffix)
    scene = root / "dome.sms"
    subprocess.run([str(writer), "--write-dome-fixture", str(scene)], cwd=root, check=True)
    write_sky(root / "virtual" / "studio.tx")
    w, h = 192, 96
    # The fixture looks down -Z with world +Y up. Its dome uses the same axes.
    # Phi is zero along -Z and positive towards +X. Row zero is the north pole.
    row, col = np.mgrid[:h, :w] + 0.5
    x = (col - w / 2) / (1.25 * w)
    y = (h / 2 - row) / (1.25 * w)
    elevation = np.arctan2(y, np.hypot(1.0, x))
    expected = 2.0 * radiance(np.arctan(x), 0.5 - elevation / np.pi)
    # Skip both emissive mesh faces and leave room for the reconstruction filter.
    sky = (np.abs(x) > 0.355) | (np.abs(y) > 0.184)
    for recover in (False, True):
        out = root / ("external" if recover else "embedded")
        out.mkdir()
        cmd = [str(renderer), "--sms", str(scene), "--camera", "/camera",
               "--backend", args.backend, "--device-index", str(args.device),
               "--width", str(w), "--height", str(h), "--spp", "8", "--seed", "0",
               "--max-bounces", "1", "--mip-mode", "mip0", "--out-exr", "film.exr"]
        if recover:
            cmd.extend(["--strict", "--texture-root", str(root)])
        (out / "argv.json").write_text(json.dumps(cmd), encoding="utf-8")
        with (out / "run.log").open("xb") as log:
            subprocess.run(cmd, cwd=out, env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        log = (out / "run.log").read_text(errors="replace")
        assert f"expected=8 pixels={w*h} mismatched=0 missing=0 extra=0" in log
        assert f"external_textures={int(recover)}" in log
        image = oiio.ImageInput.open(str(out / "film.exr"))
        try:
            channels = image.spec().channelnames
            first = channels.index("ViewLayer.Combined.R")
            rgb = image.read_image(0, 0, first, first + 3, oiio.FLOAT)
        finally:
            image.close()
        assert np.isfinite(rgb).all()
        # Without the explicit mirror root, use linear 0.5 times light intensity 2.
        error = np.abs(rgb[sky] - (expected[sky] if recover else 1.0))
        print(out.name, "sky pixels", sky.sum(), "mean", error.mean(), "max", error.max())
        if recover:
            # Subpixel jitter, not a tolerance on exposure or orientation.
            assert error.mean() < 0.0025 and error.max() < 0.015
        else:
            assert error.max() < 1e-5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="fallback")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    if options.out:
        options.out.mkdir(parents=True, exist_ok=False)
        run(options, options.out.resolve())
    else:
        with tempfile.TemporaryDirectory() as work:
            run(options, Path(work).resolve())
