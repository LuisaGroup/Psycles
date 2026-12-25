"""Deterministic optical targets made entirely from physical USD geometry.
Coordinates are metres. Each cell is a constant-radiance card.
Run python -B tools/optics/targets.py from the repository root with a new output path.
"""

from __future__ import annotations
import argparse
import math
from pathlib import Path
from collections import defaultdict


def point(x):
    return "(" + ",".join(f"{a:.9g}" for a in x) + ")"


def layer():
    return """#usda 1.0
(
    defaultPrim = "Bench"
    metersPerUnit = 1
    upAxis = "Y"
)
"""


class Board:
    def __init__(self):
        self.panels = defaultdict(list)

    def face(self, rgb, *points):
        self.panels[tuple(rgb)].append(points)

    def rect(self, col, x, y, z, w, h):
        u, v = w / 2, h / 2
        self.face(col, (x - u, y - v, -z), (x + u, y - v, -z), (x + u, y + v, -z), (x - u, y + v, -z))

    def disk(self, col, x, y, z, r, steps=36):
        self.face(
            col,
            *(
                (x + r * math.cos(2 * math.pi * i / steps), y + r * math.sin(2 * math.pi * i / steps), -z)
                for i in range(steps)
            ),
        )

    def radial(self, x, y, z, r, spokes=36):
        self.disk((6.5, 6.5, 6.5), x, y, z + 0.0005, r * 1.055, 80)
        for i in range(spokes):
            a = i * 2 * math.pi / spokes
            b = a + math.pi / spokes
            self.face(
                (0.032,) * 3,
                (x, y, -z),
                (x + r * math.cos(a), y + r * math.sin(a), -z),
                (x + r * math.cos(b), y + r * math.sin(b), -z),
            )

    def save(self, path):
        out = [layer(), 'def Xform "Bench" {']
        for i, (rgb, faces) in enumerate(self.panels.items()):
            pts = ",".join(point(p) for f in faces for p in f)
            counts = ",".join(str(len(f)) for f in faces)
            ids = ",".join(map(str, range(sum(map(len, faces)))))
            out.append(f"""    def Material "M{i}"
    {{
        token outputs:surface.connect = </Bench/M{i}/Surface.outputs:surface>
        def Shader "Surface"
        {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0,0,0)
            color3f inputs:emissiveColor = {point(rgb)}
            float inputs:roughness = 1
            float inputs:ior = 1
            token outputs:surface
        }}
    }}
    def Mesh "Panel{i}" (prepend apiSchemas = ["MaterialBindingAPI"])
    {{
        rel material:binding = </Bench/M{i}>
        uniform token subdivisionScheme = "none"
        point3f[] points = [{pts}]
        int[] faceVertexCounts = [{counts}]
        int[] faceVertexIndices = [{ids}]
    }}""")
        path.write_text("\n".join(out + ["}\n"]), encoding="utf8")


def dial(board, x, y, z, width):
    # Alternate Siemens targets and square-wave gratings at varying frequencies.
    board.rect((0.3, 0.37, 0.45), x, y, z + 0.003, 1.01 * width, 1.01 * width)
    board.rect((0.025, 0.032, 0.045), x, y, z + 0.001, width, width)
    board.radial(x, y, z, width * 0.353)
    for i in range(10):
        for k in range(2):
            sign = (-1) ** k
            board.rect(
                (6.0,) * 3,
                x + sign * width * 0.43,
                y + width * (i - 4.5) * 0.083,
                z,
                width * 0.046,
                width * 0.038,
            )
            board.rect(
                (6.0,) * 3,
                x + width * (i - 4.5) * 0.083,
                y + sign * width * 0.43,
                z,
                width * 0.038,
                width * 0.046,
            )


def chart(f_mm=50, focus=2.3, scale=1):
    # Scale fixture dimensions to put its fiducials at the same nominal
    # angular field on the reference sensor. The prescription is unchanged.
    b = Board()
    z = focus
    k = scale * 50 / f_mm * z / 2.3
    b.rect((0.10, 0.13, 0.185), 0, 0, z + 0.05, k * 2.5, k * 1.9)
    for i in range(-16, 17):
        for j in range(-11, 12):
            u = k * 0.05
            b.rect(
                (0.21, 0.26, 0.34) if (i + j) % 2 else (0.44, 0.51, 0.60),
                i * u,
                j * u,
                z + 0.015,
                0.962 * u,
                0.962 * u,
            )
    for j in [-1, 0, 1]:
        for i in [-2, -1, 0, 1, 2]:
            if (i + j) % 2 == 0:
                dial(b, i * 0.315 * k, j * 0.342 * k, z, k * 0.256)
            else:
                x, y = i * 0.315 * k, j * 0.342 * k
                b.disk((0.04, 0.056, 0.075), x, y, z, 0.092 * k)
                b.disk((255.0, 255.0, 255.0), x, y, z - 0.001, 0.0028 * k)
    colors = [
        (1, 0.065, 0.043),
        (1, 0.41, 0.022),
        (1, 0.9, 0.02),
        (0.1, 0.85, 0.14),
        (0.05, 0.66, 1),
        (0.12, 0.21, 1),
        (0.72, 0.16, 1),
    ]
    for j, c in enumerate(colors):
        b.rect([6 * v for v in c], (j - 3) * 0.048 * k, 0.18 * k, z, k * 0.044, k * 0.037)
    return b


def points(f_mm=50, focus=2.3, scale=1):
    b = Board()
    for i in range(-6, 7):
        for j, z in enumerate(
            [0.55 * focus, 0.82 * focus, 0.96 * focus, focus, 1.05 * focus, 1.5 * focus, 6 * focus]
        ):
            unit = z * scale / f_mm
            b.disk((850.0, 850.0, 850.0), unit * 2.57 * i, unit * (3 - j) * 3.19, z, unit * 0.036)
    b.rect((0.007, 0.009, 0.017), 0, 0, 7 * focus, 24, 18)
    return b


def eye(path, base, lens=None, f_mm=50.0, distance=2.3, stop=None, gate=(36, 24), fstop=2.8):
    lens_code = ""
    if lens:
        lens_code = f"custom asset psycles:lens:file = @{Path(lens).resolve().as_posix()}@"
    if stop:
        lens_code += f"\n        custom float psycles:lens:stopDiameterMm = {stop}"
    body = layer().replace(
        "    defaultPrim", f"    subLayers = [@{Path(base).resolve().as_posix()}@]\n    defaultPrim"
    )
    body += f"""
over "Bench" {{
    def Camera "Eye" {{
        uniform token projection = "perspective"
        float horizontalAperture = {gate[0] / 100}
        float verticalAperture = {gate[1] / 100}
        float focalLength = {f_mm / 100}
        float focusDistance = {distance}
        float fStop = {fstop}
        float2 clippingRange = (0.001, 1000)
        {lens_code}
    }}
}}
"""
    path.write_text(body, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lens", type=Path)
    parser.add_argument("--focal", type=float, default=50.0)
    parser.add_argument("--focus", type=float, default=2.3)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    for maker in [chart, points]:
        target = args.output / (maker.__name__ + "-board.usda")
        maker(args.focal, args.focus).save(target)
        eye(args.output / (maker.__name__ + ".usda"), target, args.lens, args.focal, args.focus)
