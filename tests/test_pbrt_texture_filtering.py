# SPDX-License-Identifier: Apache-2.0
"""PBRT imagemap transfer, scalar channel selection and bilinear filtering."""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

import numpy as np
import OpenImageIO as oiio


def write_png(path, bits, alpha, gray=False):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data)))

    # A vertical step in RGB, constant fractional alpha. A 16-bit PNG must
    # take the high-precision path, including when A is the scalar signal.
    def pixel(value):
        codes = [64] if gray else [value] * 3
        if alpha:
            codes.append(192 if gray else (1 << (bits - 1)))
        fmt = "B" if bits == 8 else "H"
        return struct.pack(">" + fmt * len(codes), *codes)

    png_type = 4 if gray else (6 if alpha else 2)
    header = struct.pack(">IIBBBBB", 128, 128, bits, png_type, 0, 0, 0)
    row = b"\0" + pixel(0) * 64 + pixel((1 << bits) - 1) * 64
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(row * 128)) + chunk(b"IEND", b""))


def make_scene(folder):
    for bits in (8, 16):
        for alpha in (False, True):
            name = "rgba" if alpha else "rgb"
            write_png(folder / f"{name}{bits}.png", bits, alpha)

    # Gray+alpha PNG is Y in PBRT. The float channel rule for RGBA does
    # not apply even if the file contains fractional alpha.
    write_png(folder / "ya8.png", 8, True, gray=True)

    text = """LookAt 0 0 4 0 0 0 0 1 0
Camera "perspective" "float fov" 17.0615312
Film "gbuffer" "integer xresolution" 256 "integer yresolution" 32
    "string coordinatesystem" "world" "bool savefp16" false
PixelFilter "box"
Integrator "path" "integer maxdepth" 4
WorldBegin
LightSource "infinite" "rgb L" [1 1 1]
"""
    # The same file can have two encodings in one scene. A sampler that
    # decodes *after* interpolation returns ~0.214 instead of 0.5 at the step.
    cases = [("rgb8", "sRGB"), ("rgb8", "linear"), ("rgba8", "sRGB"),
             ("rgba8", "linear"), ("rgb16", "sRGB"), ("rgba16", "sRGB"),
             ("ya8", "sRGB"), ("ya8", "linear")]
    for i, (image, encoding) in enumerate(cases):
        kind = "float" if image.startswith(("rgba", "ya")) else "spectrum"
        name = f"t{i}"
        text += f"""Texture "{name}" "{kind}" "imagemap" "string filename" "{image}.png"
    "string encoding" "{encoding}" "string filter" "bilinear"
    "float udelta" .5 "float vdelta" .5 "float uscale" 0 "float vscale" 0
"""
        if kind == "float":
            text += f"""Texture "r{i}" "spectrum" "mix" "rgb tex1" [0 0 0]
    "rgb tex2" [1 1 1] "texture amount" "{name}"
"""
            name = f"r{i}"
        x = (i - 4) * 1.2
        text += f"""Material "diffuse" "texture reflectance" "{name}"
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3]
    "point3 P" [{x} -1 0  {x+1.2} -1 0  {x+1.2} 1 0  {x} 1 0]
    "point2 uv" [0 0 1 0 1 1 0 1]
"""
    scene = folder / "test.pbrt"
    scene.write_text(text, encoding="utf-8")
    return scene


def check_film(path):
    image = oiio.ImageInput.open(str(path))
    assert image, oiio.geterror()
    try:
        names = list(image.spec().channelnames)
        pixels = image.read_image(format=oiio.FLOAT)
    finally:
        image.close()
    assert pixels.shape[:2] == (32, 256)

    def linear(code):
        return ((code + .055) / 1.055) ** 2.4

    expected = [.5, .5, linear(128 / 255), 128 / 255, .5, linear(32768 / 65535),
                linear(64 / 255), 64 / 255]
    pos = pixels[..., names.index("ViewLayer.P.X")]
    if pos[15, 3] > pos[15, -8]:
        pixels = pixels[:, ::-1]
    for layer in ("Albedo", "Combined"):
        rgb = pixels[..., [names.index(f"ViewLayer.{layer}.{c}") for c in "RGB"]]
        assert np.isfinite(rgb).all()
        # Ignore silhouette pixels. The light is uniform white, so the same
        # expected values apply to both the G-buffer and the integrated film.
        means = [rgb[5:27, i*32+5:i*32+27].mean(dtype=np.float64) for i in range(len(expected))]
        print(path.parent.name, layer, means, flush=True)
        np.testing.assert_allclose(means, expected, rtol=0, atol=.002)


def run(args, folder):
    scene = make_scene(folder)
    for vt in (False, True):
        out = folder / ("virtual" if vt else "direct")
        out.mkdir()
        env = dict(os.environ, PSYCLES_SAMPLE_AUDIT="1", PSYCLES_VT_CACHE=str(int(vt)),
                   PSYCLES_VT_COMPRESSION="off", PSYCLES_VT_STATS="1")
        cmd = [str(args.renderer), str(scene), "--backend", args.backend,
               "--device-index", str(args.device), "--scheduler", "wavefront-staged",
               "--spectrum", "xyz3", "--seed", "17", "--spp", "128", "--gbuffer",
               "--vt-mib", "256" if vt else "0", "--exr", "linear.exr",
               "--report", "report.json", "--bindings", "bindings.jsonl"]
        log = out / "run.log"
        with log.open("wb") as f:
            subprocess.run(cmd, cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT,
                           check=True)
        stats = json.loads((out / "report.json").read_text())
        assert stats["complete"] and stats["finite"] and stats["spectrum"] == "xyz3"
        assert stats["min_spp"] == stats["max_spp"] == 128
        # Different transfer modes of a single source are distinct views.
        records = [json.loads(line) for line in
                   (out / "bindings.jsonl").read_text(encoding="utf-8").splitlines()]
        views = [(item["name"], item["space"]) for item in records if item["kind"] == "image"]
        assert sorted(views) == sorted([
            (name + ".png", "srgb_linear_filter")
            for name in ("rgb8", "rgb16", "rgba8", "rgba16", "ya8")
        ] + [(name + ".png", "linear") for name in ("rgb8", "rgba8", "ya8")]), views
        marker = "PSYCLES_VT_CACHE_STATS_JSON="
        reports = [json.loads(line.split(marker)[1]) for line in
                   log.read_text(errors="replace").splitlines() if marker in line]
        assert max((r["virtual_images"] for r in reports), default=0) == (8 if vt else 0)
        check_film(out / "linear.exr")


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
