#!/usr/bin/env python3
"""Generate native PBRT controls with deterministic test data outside the scene corpus.

The measured chart references, and never alters, the official v4 corpus. The
normal chart's files are raw, untagged PNG test vectors in RGB order.
"""
import argparse
from pathlib import Path
import struct
import zlib


HEADER = """Film "rgb" "integer xresolution" 256 "integer yresolution" 128
PixelFilter "box"
Sampler "independent" "integer pixelsamples" 64
Integrator "path" "integer maxdepth" 6
LookAt 0 0 -8  0 0 0  0 1 0
Camera "perspective" "float fov" 28
WorldBegin
LightSource "infinite" "rgb L" [.12 .12 .12]
"""
CARD = (Path(__file__).resolve().parents[1] / "fixtures/pbrt/materials/card.pbrt").read_text(encoding="utf-8")


def png(path, top, bottom):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    header = struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)
    pixels = b"".join(b"\0" + bytes(top if y < 4 else bottom) * 8 for y in range(8))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
                     chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def card(index, material, mesh=CARD):
    x = (-2.7, -.9, .9, 2.7)[index % 4]
    y = .9 if index < 4 else -.9
    return f"AttributeBegin\n Translate {x} {y} 0\n {material}\n{mesh}\nAttributeEnd\n"


def normal_maps(root):
    x = (179, 128, 244)
    y = (128, 179, 244)
    png(root / "lateral.png", x, x)
    png(root / "vertical.png", y, y)
    png(root / "split.png", x, (76, 128, 244))
    png(root / "roughness.png", (9, 9, 9), (91, 91, 91))
    png(root / "color.png", (198, 64, 30), (22, 165, 204))
    scene = HEADER + """LightSource "distant" "point3 from" [.54 -.29 -1] "point3 to" [0 0 0] "rgb L" [1 1 1]
Texture "rough" "float" "imagemap" "string filename" "roughness.png" "string encoding" "linear" "string filter" "bilinear"
Texture "albedo" "spectrum" "imagemap" "string filename" "color.png" "string encoding" "sRGB" "string filter" "bilinear"
"""
    diffuse = 'Material "diffuse" "rgb reflectance" [.7 .7 .7]'
    scene += card(0, diffuse)
    scene += card(1, diffuse + ' "string normalmap" "lateral.png"')
    scene += card(2, diffuse + ' "string normalmap" "vertical.png"')
    scene += card(3, diffuse + ' "string normalmap" "split.png"')
    s = CARD + ' "normal N" [0 0 -1  0 0 -1  0 0 -1  0 0 -1]\n "vector3 S" [0 1 0  0 1 0  0 1 0  0 1 0]\n'
    mirrored = CARD.replace("0 0  1 0  1 1  0 1", "1 0  0 0  0 1  1 1")
    if mirrored == CARD:
        raise ValueError("The UV fixture changed")
    scene += card(4, diffuse + ' "string normalmap" "lateral.png"', s)
    scene += card(5, diffuse + ' "string normalmap" "lateral.png"', mirrored)
    scene += card(6, 'Material "conductor" "rgb reflectance" [.55 .55 .55] "texture roughness" "rough"')
    scene += card(7, 'Material "conductor" "texture reflectance" "albedo" "float roughness" .05')
    (root / "normalmaps.pbrt").write_text(scene, encoding="utf-8")


def measured(root, corpus):
    names = ["barcelona-pavilion/bsdfs/cm_white_spec.bsdf",
             "contemporary-bathroom/bsdfs/satin_white_spec.bsdf",
             "lte-orb/bsdfs/cc_blue_agat_spec.bsdf",
             "lte-orb/bsdfs/cc_ibiza_sunset_spec.bsdf",
             "sportscar/bsdfs/acrylic_felt_white_spec.bsdf",
             "sportscar/bsdfs/ilm_l3_37_metallic_spec.bsdf",
             "sportscar/bsdfs/laika_ceiling_paint_18_gray_spec.bsdf",
             "sportscar/bsdfs/vch_silk_blue_spec.bsdf"]
    scene = HEADER + 'LightSource "distant" "point3 from" [-.07 .19 -2] "point3 to" [0 0 0] "rgb L" [1 1 1]\n'
    for index, name in enumerate(names):
        path = (corpus / name).resolve(strict=True).as_posix()
        scene += card(index, f'Material "measured" "string filename" "{path}"')
    (root / "measured.pbrt").write_text(scene, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    normal_maps(args.output)
    if args.corpus:
        measured(args.output, args.corpus)


if __name__ == "__main__":
    main()
