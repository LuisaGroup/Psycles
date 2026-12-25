"""The Meridian Room. Procedural night still life, units in metres.

Build this next to the other optical experiments. All models and maps
are synthesized locally. Each entry is an ordinary USD scene so the
same lights, maps, positions and focus can be used with several lenses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

import numpy as np

import studio
from studio import X, Y, Z, pi, unit, rot


def png(path, linear):
    """Encode a diffuse reflectance map using the sRGB transfer curve."""
    a = np.clip(linear, 0.0, 1.0)
    s = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1.0 / 2.4) - 0.055)
    rgb = np.rint(255.0 * s).astype(np.uint8)
    h, w, c = rgb.shape
    assert c == 3

    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key + data))

    with path.open("xb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"sRGB", b"\0"))
        f.write(chunk(b"IDAT", zlib.compress(b"".join(b"\0" + line.tobytes() for line in rgb), 4)))
        f.write(chunk(b"IEND", b""))


def pigment(size=768):
    """Tileable clouds of oxidation, enamel flecks, paper and fine grain."""
    rng = np.random.default_rng(275822)
    u = np.arange(size, dtype=np.float32) / size

    def noise(w, h=None):
        def expand(a, n):
            z = u * n
            j = np.floor(z).astype(int)
            t = z - j
            t = (t * t * (3.0 - 2.0 * t)).astype("f4")
            return a[:, j] + t * (a[:, (j + 1) % n] - a[:, j])

        if h is None:
            h = w
        a = rng.standard_normal((h, w)).astype("f4")
        return expand(expand(a, w).T, h).T

    x, y = u[None, :], u[:, None]
    patches = sum(noise(f) * a for f, a in [(4, 0.65), (16, 0.41), (32, 0.25), (64, 0.18), (144, 0.14)])
    dust = noise(size)
    pits = np.clip((noise(173) + dust * 0.46 + patches - 1.9) * 0.57, 0.0, 1.0)
    grain = noise(8, 186) * 0.112 + noise(18, 384) * 0.14 + noise(80, 690) * 0.11
    grain += np.sin((y * 68.0 + 0.65 * np.sin(x * 6.0 * pi) + patches * 1.1) * 2.0 * pi) * 0.036
    patina = np.clip(0.57 - dust * 0.03 + 0.12 * patches + 0.12 * noise(65), 0.08, 0.98)

    def rgb(s, c):
        return s[:, :, None] * np.array(c, dtype="f4")

    gold = 1.0 - np.clip(pits * 0.82 + 0.075 * patches + 0.06 * dust, 0.0, 1.0)
    yield "Alloy", rgb(gold, (0.875, 0.459, 0.144)) + rgb(1.0 - gold, (0.055, 0.136, 0.093)), 13.0
    yield "Sea", rgb(patina, (0.009, 0.198, 0.242)) + rgb(1.0 - patina, (0.006, 0.027, 0.056)), 10.0
    yield (
        "Ebony",
        rgb(np.clip(1.0 + grain + patches * 0.26 + dust * 0.05, 0.23, 1.86), (0.053, 0.0188, 0.0095)),
        3.0,
    )
    yield (
        "Chart",
        rgb(np.clip(1.0 + dust * 0.128 + patches * 0.14, 0.46, 1.8), (0.019, 0.050, 0.084)),
        3.8,
    )
    yield "Hide", rgb(np.clip(1.0 + dust * 0.16 + patches * 0.21, 0.3, 2.1), (0.154, 0.022, 0.008)), 6.4


def varnish(g, folder):
    """Use linear projections on triangle corners, with no generated seams."""
    path = folder / "patina.usda"
    with path.open("x", encoding="utf8") as f:
        f.write('#usda 1.0\nover "Bench" {\n')
        for name, colors, freq in pigment():
            tex = folder / (name + ".png")
            png(tex, colors)
            p, n, idx, count = g.groups[name]
            vertices = np.concatenate(p)
            assert len(vertices) == count
            axes = np.array([[0.974, -0.17, 0.13], [0.021, 0.85, 0.94]])
            uv = vertices @ axes.T * freq
            f.write(f'''    over "{name}Mat" {{
        over "P" {{
            color3f inputs:diffuseColor.connect = </Bench/{name}Mat/Map.outputs:rgb>
        }}
        def Shader "Map" {{
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./{name}.png@
            token inputs:sourceColorSpace = "sRGB"
            token inputs:wrapS = "repeat"
            token inputs:wrapT = "repeat"
            float2 inputs:st.connect = </Bench/{name}Mat/Read.outputs:result>
            float3 outputs:rgb
        }}
        def Shader "Read" {{
            uniform token info:id = "UsdPrimvarReader_float2"
            string inputs:varname = "st"
            float2 outputs:result
        }}
    }}
    over "{name}" {{
        texCoord2f[] primvars:st = [''')
            f.write(",".join("(%.8g,%.8g)" % tuple(v) for v in uv))
            f.write('] (interpolation = "vertex")\n    }\n')
        f.write("}\n")
    return path


def pier(g):
    # Beyond the window, a bank of violet hills, harbour masts and windows.
    # Defocus is entirely optical. The sky is built from emissive cards.
    rng = np.random.default_rng(1802)
    for i in range(96):
        y = -2.6 + i * 0.06
        # A thin warm strip at the horizon with the last indirect sun.
        t = np.clip((y + 0.8) * 0.77, 0.0, 1.0)
        low = np.array([0.105, 0.135, 0.338])
        high = np.array([0.008, 0.027, 0.149])
        c = (
            (1.0 - t) * low
            + t * high
            + np.exp(-(((y + 0.72) / 0.29) ** 2)) * np.array([0.238, 0.096, 0.035])
        )
        m = g.glow(f"Belt{i}", c, 2.7)
        g.panel(m, (0, y, -6.6), 5.0 * X, 0.03003 * Y)
    for i in range(120):
        x = rng.uniform(-2.3, 2.3)
        y = rng.uniform(-0.17, 1.6)
        g.sphere("Ice" if i % 7 else "Milk", (x, y, -5.7), rng.uniform(0.002, 0.009), 8)
    for i in range(74):
        z = -rng.uniform(2.4, 4.1)
        x = (i - 37) * 0.051
        roof = 0.508 - 0.162 * (1.465 - z) + 0.059 * math.sin(x * 4.0) + rng.uniform(-0.07, 0.105)
        w = rng.uniform(0.045, 0.12)
        g.box("Steel", (x, roof - 0.6, z), (w, 1.2, 0.06))
        h = rng.uniform(0.018, 0.042)
        g.tri(
            "Steel",
            np.array([x - w / 2, roof, z + 0.029]),
            np.array([x + w / 2, roof, z + 0.029]),
            np.array([x, roof + h, z + 0.029]),
        )
        for j in range(6):
            if rng.random() < 0.39:
                continue
            color = rng.choice(
                ["Ice", "Spark", "Milk", "Frost", "Amber"], p=[0.055, 0.145, 0.23, 0.27, 0.30]
            )
            g.panel(
                color,
                (x + w * 0.16 * (-1) ** j, roof - 0.02 - 0.039 * j, z + 0.031),
                0.006 * X,
                0.010 * Y,
            )
    for x, z, h in [
        (-0.58, -2.25, 0.125),
        (-0.74, -2.42, 0.31),
        (0.616, -2.63, 0.248),
        (0.858, -2.98, 0.19),
    ]:
        t = np.array([x, h, z])
        g.rod("Ebony", t - 1.2 * Y, t, 0.0033, 10)
        g.sphere("Amber", t, 0.013, 16)
        for sign in [-1, 1]:
            g.rod("Ebony", t, t + sign * 0.29 * X - 0.69 * Y, 0.00076, 6)
        g.rod("Ebony", t - 0.091 * X - 0.13 * Y, t + 0.091 * X - 0.13 * Y, 0.004, 8)
    for x in [-0.498, 0.492]:
        g.box("Ebony", (x, 0.135, -0.86), (0.052, 1.24, 0.065))
        g.box("Tarnish", (x + 0.022, 0.135, -0.812), (0.006, 1.24, 0.006))
    # One string of real bulbs. Support cable follows the same catenary.
    last = None
    for i in range(19):
        x = (i - 9) * 0.105 + 0.009
        knot = np.array([x, 0.173 + 0.232 * (math.cosh(1.76 * (x + 0.16)) - 1.0), -1.42 + 0.17 * x])
        if last is not None:
            g.rod("Bakelite", last, knot, 0.0013, 6)
        bulb = knot - Y * rng.uniform(0.023, 0.055)
        g.rod("Steel", knot, bulb, 0.00165, 8)
        g.rod("Tarnish", bulb, bulb + 0.013 * Y, 0.005, 8)
        g.sphere("Spark" if i % 5 else "Ice", bulb - 0.008 * Y, 0.011, 14)
        last = knot


def lamp(g):
    # A frosted practical sits on the top volume. Its surface emission
    # also illuminates the desk. There is no second light in its glass.
    p = np.array([0.304, 0.0975, -0.124])
    g.glow("Opal", (1.0, 0.385, 0.099), 43.0)
    g.lathe(
        "Tarnish",
        p,
        Y,
        [
            (0, 0),
            (0.044, 0),
            (0.044, 0.005),
            (0.039, 0.008),
            (0.032, 0.008),
            (0.023, 0.014),
            (0.017, 0.022),
            (0.012, 0.022),
            (0.012, 0.032),
            (0.027, 0.037),
            (0, 0.037),
        ],
        76,
    )
    for h, r in [(0.004, 0.044), (0.008, 0.035), (0.024, 0.012), (0.034, 0.022), (0.037, 0.027)]:
        g.ring("Bright", p + h * Y, Y, r, 0.0013, 76, 8)
    c = p + 0.070 * Y
    g.sphere("Opal", c, 0.0405, 64)
    for j in range(8):
        axis = rot(Y, j * pi / 4) @ X
        a = c - 0.034 * Y + axis * 0.027
        b = c + 0.033 * Y + axis * 0.027
        mid = c + axis * 0.046
        for sign, point in [(-1, a), (1, b)]:
            q = c + axis * 0.044 + sign * Y * 0.022
            g.rod("Alloy", point, q, 0.00093)
            g.rod("Alloy", q, mid, 0.00095)
            g.sphere("Tarnish", q, 0.0023, 12)
    for step in [-0.014, 0.014]:
        g.ring("Alloy", c + Y * step, Y, 0.0447, 0.0012, 80)
    g.lathe(
        "Alloy",
        c,
        Y,
        [
            (0, 0.032),
            (0.027, 0.032),
            (0.027, 0.035),
            (0.018, 0.038),
            (0.014, 0.044),
            (0.014, 0.046),
            (0.009, 0.046),
            (0, 0.046),
        ],
        48,
    )
    for j in range(16):
        a = j * pi / 8
        v = rot(Y, a) @ X
        g.rod("Tarnish", c + 0.034 * Y + v * 0.025, c + 0.042 * Y + v * 0.014, 0.0012, 8)
    g.sphere("Bright", c + 0.051 * Y, 0.007, 20)


def protractor(g):
    """Etched brass scale inset on the front of the black base."""
    c = np.array([0.079, 0.0017, -0.017])
    for r in [0.072, 0.0765]:
        g.ring("Bright", c + 0.016 * Y, Y, r, 0.00047, 160, 8)
    for i in range(120):
        axis = rot(Y, pi * i / 60) @ Z
        up = 0.0167 * Y
        g.rod(
            "Bright", c + axis * 0.073 + up, c + axis * (0.0757 if i % 5 == 0 else 0.074) + up, 0.00031, 5
        )
    # Three linking brass leaves on the pen, each one ridged.
    c = np.array([0.021, 0.006, 0.225])
    u = unit(X - 0.32 * Z)
    v = np.cross(u, Y)
    for side in [-1, 1]:
        g.tri("Bright", c - 0.005 * u, c + 0.019 * u + side * 0.0031 * v, c + 0.020 * u + 0.0003 * Y)
    for a in range(15):
        g.rod(
            "Bright",
            c + u * (0.087 + a * 0.0011) + Y * 0.00393,
            c + u * (0.0875 + a * 0.0011) + Y * 0.00393,
            0.00029,
            5,
        )


def emit(folder, bank, finish=True):
    folder.mkdir(parents=True)
    g = studio.Studio()
    eye, target, focus = studio.still(g, light=0.82, backdrop=pier)
    lamp(g)
    protractor(g)
    # Edge light on the rear dial and a narrow key in the telescope.
    g.rectlight((0.038, 0.575, -0.422), (0.079, 0.192, -0.017), 0.077, 0.275, (0.161, 0.419, 1.0), 157.0)
    g.rectlight((-0.314, 0.259, 0.357), (-0.170, 0.154, -0.064), 0.093, 0.072, (0.435, 0.714, 1.0), 127.0)
    g.look["Land"] = ((0.685, 0.364, 0.095), 0.27, 0.83, (0.0,) * 3)
    g.look["Milk"] = ((0.0,) * 3, 0.5, 0.0, (11.0, 5.0, 1.57))
    g.look["Spark"] = ((0.0,) * 3, 0.5, 0.0, (89.0, 43.0, 10.5))
    g.look["Bright"] = ((0.981, 0.66, 0.255), 0.113, 1.0, (0.0,) * 3)
    base = folder / "instruments.usda"
    g.save(base)
    if finish:
        varnish(g, folder)
    views = {
        "Desk": ("Orchard50", 50, eye, target, focus),
        "Map": ("Maple65", 65, (-0.062, 0.72, 1.835), (-0.019, 0.112, 0.043), 1.866),
        "Close": studio.FRAMING["rings"],
        "Wide": studio.FRAMING["deck"],
        "Harbour": ("Orchard50", 50, (0.037, 0.405, 1.472), (0.009, 0.125, 0.011), 1.541),
        "Quay": ("Cove28", 28, (0.058, 0.326, 0.907), (0.002, 0.122, 0.012), 0.986),
        "Coast": ("Linden85", 85, (0.17, 0.452, 2.572), (0.006, 0.131, 0.002), 2.460),
        "North": ("Orchard50", 50, (0.094, 0.597, 1.277), (0.007, 0.119, -0.004), 1.321),
        "Clock": ("Linden85", 85, (-0.093, 0.367, 1.276), (0.074, 0.188, 0.003), 1.272),
    }
    meta = {}
    for key, (model, mm, p, t, d) in views.items():
        variants = [model]
        # Keep the same paraxial curvature, focus, pose and iris in both arms.
        if (bank / (model + "Sphere.lensx")).is_file():
            variants.append(model + "Sphere")
        if d >= 1.0:
            variants.extend(model + s for s in ("Fit", "Guide"))
        if mm == 50:
            variants.extend(
                ["WavePortrait", "Orchard50Residual", "pairMixed", "bareMixed", "pairGhost", "WaveBase"]
            )
        for var in variants:
            original = bank / (var + ".lensx")
            if not original.exists():
                if var.endswith(("Fit", "Guide")) or var == "Maple65":
                    continue
                raise FileNotFoundError(original)
            lens = folder / original.name
            lens.write_bytes(original.read_bytes())
            for line in lens.read_text(encoding="utf8").splitlines():
                part = line.split()
                if part and part[0] in ("fit", "proposal"):
                    if Path(part[1]).name != part[1]:
                        raise ValueError("Expected a local pupil calibration")
                    binary = folder / part[1]
                    if not binary.exists():
                        binary.write_bytes((bank / part[1]).read_bytes())
            stage = folder / (key + "-" + var + ".usda")
            studio.camera(stage, base, lens, p, t, mm, d)
            source = stage.read_text(encoding="utf8").replace(lens.resolve().as_posix(), "./" + lens.name)
            if finish:
                source = source.replace(
                    "[@./instruments.usda@]", "[@./patina.usda@, @./instruments.usda@]"
                )
            stage.write_text(source, encoding="utf8")
            meta[stage.stem] = dict(focus_m=d, model=lens.name, pose=p, aim=t)
    report = dict(
        views=meta,
        materials=len(g.look),
        triangles=sum(len(i) for v, n, idx, k in g.groups.values() for i in idx),
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()},
    )
    (folder / "index.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("bank", type=Path, help="Output of suite.py")
    parser.add_argument(
        "--plain", action="store_true", help="Use homogeneous materials for timing comparisons"
    )
    args = parser.parse_args()
    report = emit(args.folder, args.bank, not args.plain)
    print(len(report["views"]), "camera variants,", report["triangles"], "triangles")
