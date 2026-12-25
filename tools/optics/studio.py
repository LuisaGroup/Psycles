"""Original miniature optical targets and a clockmaker's observatory.

All geometry, lights, materials and placement come from this file. No
network access, external models or texture assets are needed. Units: m.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import math
import numpy as np

from targets import layer, point

pi = math.pi
X, Y, Z = np.eye(3)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-18)


def basis(axis):
    n = unit(np.asarray(axis, float))
    u = unit(np.cross(Y if abs(n[1]) < 0.95 else Z, n))
    return u, np.cross(n, u), n


def rot(axis, theta):
    a = unit(np.asarray(axis, float))
    x, y, z = a
    return (
        np.eye(3) * math.cos(theta)
        + (1 - math.cos(theta)) * np.outer(a, a)
        + math.sin(theta) * np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    )


def matrix(p, u=X, v=Y, n=Z):
    rows = [point([*a, 0.0]) for a in [u, v, n]] + [point([*p, 1.0])]
    return "(\n            " + ",\n            ".join(rows) + "\n        )"


def camera(path, scene, lens, p, target, focal=50, distance=None, stop=None):
    if distance is None:
        distance = np.linalg.norm(np.subtract(p, target))
    body = layer().replace("    defaultPrim", f"    subLayers = [@./{scene.name}@]\n    defaultPrim")
    code = ""
    if lens:
        code = f"custom asset psycles:lens:file = @{Path(lens).resolve().as_posix()}@"
    if stop is not None:
        code += f"\n        custom float psycles:lens:stopDiameterMm = {stop}"
    body += f"""
over "Bench" {{
    def Camera "Eye" {{
        matrix4d xformOp:transform = {matrix(p, *basis(np.subtract(p, target)))}
        uniform token[] xformOpOrder = ["xformOp:transform"]
        uniform token projection = "perspective"
        float horizontalAperture = 0.24
        float verticalAperture = 0.16
        float focalLength = {focal / 100}
        float focusDistance = {distance}
        float fStop = 2.4
        float2 clippingRange = (0.0001, 240)
        {code}
    }}
}}
"""
    path.write_text(body, encoding="utf8")


class Studio:
    def __init__(self):
        self.look = {}
        self.groups = {}
        self.lamps = []

    def material(self, name, diffuse, roughness=0.45, metal=0.0, emission=(0.0, 0.0, 0.0)):
        self.look[name] = (diffuse, roughness, metal, emission)
        self.groups[name] = [[], [], [], 0]
        return name

    def glow(self, name, color, power):
        return self.material(name, (0.0, 0.0, 0.0), emission=np.array(color) * power)

    def rectlight(self, pos, target, w, h, color, power):
        u, v, n = basis(np.subtract(pos, target))
        ident = len(self.lamps)
        self.lamps.append(f"""
    def RectLight "Box{ident}" {{
        matrix4d xformOp:transform = {matrix(pos, u, v, n)}
        uniform token[] xformOpOrder = ["xformOp:transform"]
        float inputs:width = {w}
        float inputs:height = {h}
        float inputs:intensity = {power}
        color3f inputs:color = {point(color)}
        bool inputs:normalize = false
    }}
""")

    def add(self, name, points, normals, idx):
        p, n, f, k = self.groups[name]
        pts = np.asarray(points, float).reshape(-1, 3)
        ns = np.asarray(normals, float).reshape(-1, 3)
        assert pts.shape == ns.shape
        p.append(pts)
        n.append(ns)
        f.append(np.asarray(idx, int).reshape(-1, 3) + k)
        self.groups[name][3] += len(pts)

    def tri(self, m, a, b, c):
        n = unit(np.cross(b - a, c - a))
        self.add(m, [a, b, c], [n, n, n], [0, 1, 2])

    def quad(self, m, a, b, c, d):
        n = unit(np.cross(b - a, d - a))
        self.add(m, [a, b, c, d], [n] * 4, [0, 1, 2, 0, 2, 3])

    def panel(self, m, c, u, v):
        c = np.asarray(c)
        self.quad(m, c - u - v, c + u - v, c + u + v, c - u + v)

    def box(self, m, center, size, r=None):
        x, y, z = (np.eye(3) if r is None else r.T) * np.array(size)[:, None] * 0.5
        c = np.asarray(center)
        for u, v, h in ((x, y, z), (y, z, x), (z, x, y)):
            self.panel(m, c + h, u, v)
            self.panel(m, c - h, -u, v)

    def lathe(self, m, c, axis, curve, n=40, smooth=False):
        # Profile order follows an axial cross section from the bottom,
        # outwards, upwards and back into the axis.
        u, v, w = basis(axis)
        t = np.arange(n) * (2 * pi / n)
        xy = u * np.cos(t[:, None]) + v * np.sin(t[:, None])
        profile = np.array(curve)
        radial = profile[:, 0, None, None]
        high = profile[:, 1, None, None]
        pos = np.asarray(c) + radial * xy + high * w
        delta = unit(np.diff(profile, axis=0))
        N = unit(delta[:, 1, None, None] * xy - delta[:, 0, None, None] * w)
        if smooth:
            ridge = unit(N[1:] + N[:-1])
            first = np.concatenate([N[:1], ridge])
            last = np.concatenate([ridge, N[-1:]])
        else:
            first = last = N
        ids = np.arange(n)
        nxt = np.roll(ids, -1)
        f1 = np.stack([ids, nxt, nxt + n], axis=1)
        f2 = np.stack([ids, nxt + n, ids + n], axis=1)
        index = []
        for i in range(len(curve) - 1):
            if profile[i, 0] > 0:
                index.append(f1 + 2 * n * i)
            if profile[i + 1, 0] > 0:
                index.append(f2 + 2 * n * i)
        self.add(
            m,
            np.stack([pos[:-1], pos[1:]], axis=1),
            np.stack([first, last], axis=1),
            np.concatenate(index),
        )

    def rod(self, m, a, b, r, n=12):
        v = np.subtract(b, a)
        length = np.linalg.norm(v)
        self.lathe(m, a, v, [(0, 0), (r, 0), (r, length), (0, length)], n)

    def sphere(self, m, c, r, n=28):
        a = np.linspace(-pi / 2, pi / 2, max(6, n // 2 + 1))
        p = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
        p[0, 0] = p[-1, 0] = 0.0
        self.lathe(m, c, Y, p, n, True)

    def ring(self, m, c, axis, R, r, n=96, steps=10):
        a = np.linspace(-pi, pi, steps + 1)
        self.lathe(m, c, axis, np.stack([R + r * np.cos(a), r * np.sin(a)], axis=1), n, True)

    def bezel(self, m, c, n, r, w, h, N=112):
        t = min(0.00047, h / 3.0, w * 0.2)
        y = h * 0.5
        self.lathe(
            m,
            c,
            n,
            [
                (r - w, -y + t),
                (r - w + t, -y),
                (r - t, -y),
                (r, -y + t),
                (r, y - t),
                (r - t, y),
                (r - w + t, y),
                (r - w, y - t),
                (r - w, -y + t),
            ],
            N,
        )

    def save(self, path):
        with path.open("w", encoding="utf8") as f:
            f.write(layer() + 'def Xform "Bench" {\n')
            f.writelines(self.lamps)
            for name, (v, n, i, k) in self.groups.items():
                if not k:
                    continue
                c, r, m, e = self.look[name]
                vals, ns, faces = map(np.concatenate, (v, n, i))
                assert faces.min() >= 0
                assert np.isfinite(vals).all() and np.isfinite(ns).all()
                assert faces.max() < len(vals)
                f.write(f'''
    def Material "{name}Mat" {{
        token outputs:surface.connect = </Bench/{name}Mat/P.outputs:surface>
        def Shader "P" {{
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = {point(c)}
            float inputs:roughness = {r}
            float inputs:metallic = {m}
            color3f inputs:emissiveColor = {point(e)}
            token outputs:surface
        }}
    }}
    def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        rel material:binding = </Bench/{name}Mat>
        uniform token subdivisionScheme = "none"
        point3f[] points = [''')
                f.write(",".join("(%.8g,%.8g,%.8g)" % tuple(p) for p in vals))
                f.write("]\n        normal3f[] normals = [")
                f.write(",".join("(%.7g,%.7g,%.7g)" % tuple(p) for p in ns))
                f.write('] (interpolation = "vertex")\n        int[] faceVertexCounts = [')
                f.write(",".join(["3"] * len(faces)))
                f.write("]\n        int[] faceVertexIndices = [")
                f.write(",".join(str(int(j)) for j in faces.ravel()))
                f.write("]\n    }\n")
            f.write("}\n")


def palette(g):
    g.material("Alloy", (0.83, 0.425, 0.132), 0.238, 1.0)
    g.material("Bright", (0.925, 0.634, 0.292), 0.145, 1.0)
    g.material("Tarnish", (0.335, 0.139, 0.046), 0.32, 0.94)
    g.material("Nickel", (0.58, 0.68, 0.75), 0.195, 1.0)
    g.material("Copper", (0.665, 0.199, 0.084), 0.23, 1.0)
    g.material("Steel", (0.054, 0.068, 0.093), 0.23, 1.0)
    g.material("Bakelite", (0.011, 0.015, 0.023), 0.22)
    g.material("Enamel", (0.011, 0.078, 0.089), 0.19, 0.31)
    g.material("Sea", (0.008, 0.112, 0.145), 0.185, 0.35)
    g.material("Land", (0.434, 0.245, 0.079), 0.328, 0.70)
    g.material("Garnet", (0.366, 0.007, 0.014), 0.125, 0.28)
    g.material("Optic", (0.005, 0.027, 0.069), 0.058, 0.69)
    g.material("Paper", (0.66, 0.484, 0.272), 0.72)
    g.material("Ink", (0.061, 0.035, 0.038), 0.59)
    g.material("Chart", (0.014, 0.035, 0.063), 0.658)
    g.material("Wood", (0.064, 0.0178, 0.009), 0.38)
    g.material("Ebony", (0.021, 0.011, 0.009), 0.315)
    g.material("Hide", (0.105, 0.022, 0.009), 0.49)
    g.material("Plaster", (0.42, 0.37, 0.304), 0.78)
    g.glow("Milk", (1.0, 0.54, 0.185), 8.0)
    g.glow("Frost", (0.20, 0.57, 1.0), 14.0)
    g.glow("Amber", (1.0, 0.345, 0.078), 32.0)
    g.glow("Spark", (1.0, 0.642, 0.235), 148.0)
    g.glow("Ice", (0.285, 0.565, 1.0), 47.0)
    g.glow("Red", (0.99, 0.044, 0.01), 35.0)


def stripe(g, m, p, u, v, r, w, h, theta):
    d = math.cos(theta) * u + math.sin(theta) * v
    t = -math.sin(theta) * u + math.cos(theta) * v
    g.panel(m, p + r * d, w * 0.5 * d, h * 0.5 * t)


def star(g, m, p, x, y, r, N=4):
    pts = []
    for j in range(2 * N):
        a = j * pi / N
        d = r * (0.28 if j % 2 else 1.0)
        pts.append(p + d * (math.cos(a) * x + math.sin(a) * y))
    for i, a in enumerate(pts):
        g.tri(m, p, a, pts[(i + 1) % len(pts)])


def pedestal(g, p):
    g.lathe(
        "Ebony",
        p,
        Y,
        [
            (0, 0.001),
            (0.084, 0.001),
            (0.086, 0.003),
            (0.086, 0.009),
            (0.082, 0.014),
            (0.080, 0.015),
            (0.072, 0.017),
            (0.068, 0.022),
            (0, 0.022),
        ],
        128,
    )
    g.lathe(
        "Enamel",
        p,
        Y,
        [
            (0, 0.022),
            (0.056, 0.022),
            (0.05, 0.025),
            (0.035, 0.028),
            (0.029, 0.035),
            (0.023, 0.048),
            (0.025, 0.052),
            (0, 0.052),
        ],
        88,
        True,
    )
    for y, r, w in [
        (0.005, 0.086, 0.0016),
        (0.015, 0.079, 0.0012),
        (0.022, 0.067, 0.0013),
        (0.024, 0.051, 0.001),
        (0.034, 0.029, 0.0012),
        (0.050, 0.024, 0.0025),
        (0.056, 0.019, 0.002),
    ]:
        g.ring("Alloy", p + Y * y, Y, r, w)
    g.rod("Tarnish", p + Y * 0.05, p + Y * 0.063, 0.019, 40)
    for i in range(3):
        k = 2 * pi * i / 3.0 + 0.5
        g.sphere("Bright", p + 0.067 * (math.cos(k) * X + math.sin(k) * Z) + 0.002 * Y, 0.005, 16)


def planet(g, c, n):
    r = 0.042
    g.sphere("Sea", c, r, 88)
    # Stylized island chains inlaid in the enamel sphere. Spherical patches
    # share a normal at each latitude/longitude sample.
    mat = rot(Z, -0.39) @ rot(Y, 0.38)

    def pos(x, y):
        return mat @ np.array([math.sin(x) * math.cos(y), math.sin(y), math.cos(x) * math.cos(y)])

    for i in range(-90, 90):
        x = i * pi / 90
        for j in range(-37, 37):
            y = j * pi / 90
            p = pos(x, y)
            u, v, w = p
            s = (
                0.64 * math.sin(x * 3 + y * 2)
                + 0.4 * math.sin(x * 1.7 - y * 4)
                + 0.51 * math.cos(7 * u + 3 * w - 5 * v)
                + 0.21 * math.sin(16 * x + 3 * y)
                + 0.17 * math.cos(13 * y - 4 * x)
                + 0.12 * math.cos(34 * x + 19 * y)
            )
            if s > 0.34:
                ns = np.array(
                    [p, pos(x + pi / 90, y), pos(x + pi / 90, y + pi / 90), pos(x, y + pi / 90)]
                )
                g.add("Land", c + ns * (r + 0.00009), ns, [0, 1, 2, 0, 2, 3])
    for j in range(-3, 4):
        a = j * pi / 8
        g.ring("Alloy", c + n * r * math.sin(a), n, (r + 0.00012) * math.cos(a), 0.00016, 64, 6)
    u, v, n = basis(n)
    for j in range(6):
        a = j * pi / 6
        g.ring("Alloy", c, u * math.cos(a) + v * math.sin(a), r + 0.00019, 0.000133, 68, 6)


def armillary(g, p):
    pedestal(g, p)
    c = p + 0.182 * Y
    n = unit(0.384 * X + Y - 0.11 * Z)
    planet(g, c, n)
    g.rod("Bright", c - 0.106 * n, c + 0.111 * n, 0.0022)
    g.bezel("Tarnish", c, Z, 0.120, 0.0045, 0.009)
    g.ring("Bright", c + 0.0047 * Z, Z, 0.1186, 0.00145, 160)
    g.ring("Bright", c - 0.0047 * Z, Z, 0.1186, 0.00145, 160)
    g.bezel("Enamel", c + 0.0049 * Z, Z, 0.1168, 0.0064, 0.0032)
    for j in range(144):
        major = j % 6 == 0
        stripe(
            g,
            "Bright",
            c + 0.00654 * Z,
            X,
            Y,
            0.115 - 0.0006 * major,
            0.0049 if major else 0.0026,
            0.00091 if major else 0.00052,
            j * pi / 72,
        )
    for j in range(8):
        a = 2 * pi * j / 8
        d = math.cos(a) * X + math.sin(a) * Y
        g.rod("Tarnish", c + 0.119 * d, c + 0.125 * d, 0.003)
        g.sphere("Bright", c + 0.125 * d, 0.0035, 16)
    u, v, w = basis(n)
    for j in range(3):
        axis = math.cos(j * 1.01 + 0.27) * u + math.sin(j * 1.01 + 0.27) * v
        g.ring("Alloy", c, axis, 0.080 + j * 0.010, 0.00114, 100)
    g.ring("Bright", c, n, 0.075, 0.00135)
    # Ecliptic with a dark central band, gilt measuring lines and side rails.
    e = unit(np.array([-0.305, 0.906, 0.297]))
    ex, ey, _ = basis(e)
    g.bezel("Enamel", c, e, 0.109, 0.0038, 0.014)
    for sign in [-1, 1]:
        g.ring("Bright", c + sign * 0.007 * e, e, 0.1085, 0.00121, 144)
        g.ring("Tarnish", c + sign * 0.007 * e, e, 0.1056, 0.00072, 144)
    for i in range(120):
        a = 2 * pi * i / 120
        h = ex * math.cos(a) + ey * math.sin(a)
        t = np.cross(e, h)
        if i % 10 == 0:
            star(g, "Bright", c + 0.10916 * h, t, e, 0.005, 6)
        else:
            w = 0.0037 if i % 5 == 0 else 0.0018
            g.panel("Alloy", c + 0.10908 * h + 0.0034 * e, t * 0.000345, e * w * 0.5)
    for h in [-1, 1]:
        q = c + h * 0.109 * n
        g.sphere("Alloy", q, 0.0062, 24)
        g.ring("Tarnish", q, n, 0.0063, 0.00091, 40)
    g.sphere("Garnet", c + 0.124 * n, 0.007, 24)
    axis = unit(-0.8 * X + 0.55 * Y + 0.12 * Z)
    g.rod("Alloy", c, c + 0.066 * axis, 0.0016)
    g.sphere("Nickel", c + 0.066 * axis, 0.0088, 24)
    g.rod("Alloy", c, c - 0.069 * axis, 0.0017)
    g.sphere("Milk", c - 0.069 * axis, 0.011, 24)


def compass(g, p):
    g.rod("Tarnish", p + 0.002 * Y, p + 0.014 * Y, 0.055, 112)
    g.rod("Chart", p + 0.014 * Y, p + 0.015 * Y, 0.054, 112)
    g.bezel("Alloy", p + 0.014 * Y, Y, 0.055, 0.0028, 0.009)
    for m, h, r, w in [
        ("Bright", 0.005, 0.055, 0.0012),
        ("Bright", 0.016, 0.055, 0.001),
        ("Alloy", 0.01515, 0.044, 0.00045),
        ("Alloy", 0.01515, 0.032, 0.00028),
    ]:
        g.ring(m, p + Y * h, Y, r, w)
    for j in range(80):
        stripe(
            g,
            "Bright",
            p + 0.01504 * Y,
            X,
            -Z,
            0.0475,
            0.005 if j % 5 == 0 else 0.002,
            0.00072,
            j * pi / 40,
        )
    c = p + 0.01528 * Y
    for j in range(8):
        a = j * pi / 4 + 0.32
        d = math.cos(a) * X - math.sin(a) * Z
        t = unit(np.cross(Y, d))
        b = c + d * (0.041 if j % 2 == 0 else 0.023)
        g.tri("Paper", c, b, c + t * 0.0065)
        g.tri("Alloy", c, c - t * 0.0065, b)
    d = unit(X - 0.392 * Z)
    g.tri("Garnet", c + 0.002 * Y, c + 0.002 * Y + d * 0.039, c + 0.002 * Y + np.cross(Y, d) * 0.0035)
    g.tri("Nickel", c + 0.002 * Y, c + 0.002 * Y - d * 0.039, c + 0.002 * Y - np.cross(Y, d) * 0.0035)
    g.sphere("Bright", c + 0.003 * Y, 0.0037)
    g.ring("Alloy", p + 0.007 * Y + 0.066 * X, Y, 0.011, 0.0019, 40)


def telescope(g, p):
    aim = unit(-0.81 * X + 0.36 * Y + 0.94 * Z)
    c = p + 0.147 * Y
    g.rod("Alloy", p + 0.098 * Y, c, 0.0068, 24)
    g.sphere("Tarnish", p + 0.104 * Y, 0.014, 32)
    for i in range(3):
        k = 2 * pi * i / 3 + 0.82
        b = math.cos(k) * X + math.sin(k) * Z
        v = p + 0.071 * b
        q = p + 0.107 * Y
        d = unit(q - v)
        g.rod("Wood", v, q, 0.0056, 12)
        g.rod("Bright", v, v + d * 0.018, 0.0063, 16)
        g.rod("Tarnish", q, q - d * 0.024, 0.0072, 16)
        g.rod("Alloy", v + 0.043 * d, p + 0.044 * Y, 0.0011, 8)
    g.lathe(
        "Alloy",
        c,
        aim,
        [
            (0, -0.124),
            (0.012, -0.124),
            (0.014, -0.12),
            (0.014, -0.068),
            (0.019, -0.065),
            (0.019, -0.043),
            (0.023, -0.04),
            (0.025, 0.082),
            (0.03, 0.086),
            (0.030, 0.111),
            (0, 0.111),
        ],
        64,
    )
    for off, rad, w in [
        (-0.12, 0.017, 0.006),
        (-0.09, 0.015, 0.007),
        (-0.06, 0.023, 0.006),
        (-0.04, 0.025, 0.009),
        (0.018, 0.025, 0.012),
        (0.081, 0.031, 0.008),
        (0.112, 0.034, 0.014),
    ]:
        g.bezel("Tarnish", c + aim * off, aim, rad, 0.003, w, 70)
        for h in [-0.49, 0.49]:
            g.ring("Bright", c + aim * (off + w * h), aim, rad, 0.00084, 64, 7)
    g.rod("Enamel", c - aim * 0.034, c + aim * 0.074, 0.0249, 72)
    g.rod("Bakelite", c + aim * 0.111, c + aim * 0.112, 0.031, 64)
    g.lathe(
        "Optic",
        c + aim * 0.113,
        aim,
        [(0.0285, 0.0), (0.024, 0.002), (0.016, 0.003), (0, 0.004)],
        72,
        True,
    )
    g.ring("Alloy", c + aim * 0.114, aim, 0.029, 0.00053, 72, 6)
    g.rod("Tarnish", c, c + 0.029 * X, 0.008, 22)
    g.rod("Alloy", c + 0.029 * X, c + 0.037 * X, 0.014, 30)
    g.sphere("Garnet", c + 0.037 * X, 0.006, 20)


def atlas(g, c, u, v, w, h, seed):
    rng = np.random.default_rng(seed)
    g.panel("Chart", c, u * w, v * h)
    for margin, color in [(0.987, "Bright"), (0.965, "Alloy"), (0.94, "Alloy")]:
        for j in [-1, 1]:
            g.panel(color, c + j * u * w * margin + Y * 0.00004, u * 0.00022, v * h * margin)
            g.panel(color, c + j * v * h * margin + Y * 0.00004, u * w * margin, v * 0.00022)
    for r in [0.20, 0.28, 0.48, 0.69, 0.84]:
        g.ring("Alloy", c, Y, r * h, 0.00018, 96, 5)
    for i in range(161):
        a, b = rng.uniform(-0.91, 0.91, 2)
        position = c + u * w * a + v * h * b + Y * 0.000095
        if i % 19 == 0:
            star(g, "Paper", position, u, v, 0.0037)
        else:
            g.sphere("Paper" if i % 3 else "Alloy", position, 0.00068 if i % 2 else 0.00045, 7)
    for k in range(5):
        q = c + Y * 0.00016 + (k - 2) * 0.055 * u + rng.uniform(-0.03, 0.03) * v
        for _ in range(6):
            next_q = q + u * rng.uniform(-0.018, 0.018) + v * rng.uniform(-0.021, 0.027)
            g.sphere("Bright", q, 0.00105, 9)
            g.rod("Alloy", q, next_q, 0.000135, 6)
            q = next_q


def window(g):
    rng = np.random.default_rng(367)
    for x in [-0.84, -0.235, 0.48, 0.86]:
        g.box("Ebony", (x, 0.12, -0.96), (0.036, 1.36, 0.068))
        g.box("Tarnish", (x + 0.019, 0.12, -0.94), (0.006, 1.24, 0.005))
    for j in [-0.052, 0.31, 0.73]:
        g.box("Ebony", (0, j, -0.96), (2, 0.038, 0.066))
    # Layered dusk beyond the room.
    for j in range(36):
        c = np.array([0.23, 0.21, 0.235]) * math.exp(-0.31 * (j - 5)) + np.array([0.012, 0.059, 0.209])
        m = g.glow("Sky%02d" % j, c, 2.2)
        g.panel(m, (0.0, -0.96 + j * 0.091, -6.0), 3.8 * X, Y * 0.0456)
    for i in range(67):
        x = (i - 33) * 0.074
        z = -rng.uniform(2.8, 5.6)
        height = rng.uniform(-0.29, 0.10)
        g.box("Steel", (x, height - 0.53, z), (0.078, 1.06, 0.07))
        for j in range(6):
            for k in [-1, 1]:
                if rng.random() > 0.35:
                    continue
                m = rng.choice(["Amber", "Milk", "Frost", "Spark"], p=[0.2, 0.54, 0.21, 0.05])
                g.panel(m, (x + 0.016 * k, height - 0.03 - 0.062 * j, z + 0.036), X * 0.006, Y * 0.011)
    for i in range(84):
        g.sphere(
            "Ice" if i % 9 else "Spark",
            (rng.uniform(-2.25, 2.25), rng.uniform(-0.23, 1.1), -4.8),
            rng.uniform(0.002, 0.007),
            8,
        )
    for i in range(17):
        x = (i - 8) * 0.105
        h = 0.275 + 0.12 * math.sin(3.53 * x + 0.5)
        g.sphere("Spark" if i % 3 else "Ice", (x, h, -1.8), 0.010, 14)


def still(g, light=1.0, backdrop=window):
    palette(g)
    backdrop(g)
    g.box("Wood", (0, -0.031, 0.03), (2, 0.06, 1.58))
    g.box("Ebony", (0, -0.0038, 0.027), (0.94, 0.007, 1.25))
    for i in [-1, 1]:
        g.box("Alloy", (i * 0.339, 0, 0.11), (0.0013, 0.0005, 1.2))
    c = np.array([-0.024, 0.001, 0.088])
    frame = rot(Y, -0.254)
    atlas(g, c, frame @ X, frame @ (-Z), 0.212, 0.128, 23)
    armillary(g, np.array([0.079, 0.0017, -0.017]))
    telescope(g, np.array([-0.169, 0.002, -0.063]))
    compass(g, np.array([-0.077, 0.003, 0.139]))
    for i in range(3):
        c = np.array([0.308, 0.0175 + i * 0.032, -0.145])
        r = rot(Y, i * 0.25 - 0.21)
        g.box("Paper", c, (0.178, 0.026, 0.201), r)
        for k in [-1, 1]:
            g.box(["Hide", "Sea", "Ebony"][i], c + k * Y * 0.0145, (0.186, 0.003, 0.206), r)
        g.box(["Hide", "Sea", "Ebony"][i], c + r @ Z * 0.101, (0.185, 0.03, 0.006), r)
        for k in [-1, 1]:
            for d in [0.067, 0.072]:
                g.box("Bright", c + r @ Z * 0.1042 + r @ X * k * d, (0.001, 0.03, 0.0006), r)
    # A quill-like lacquer pen laid across the corner of the chart.
    a = np.array([0.021, 0.006, 0.225])
    d = unit(X - 0.32 * Z)
    g.rod("Copper", a, a + 0.022 * d, 0.0011)
    g.rod("Bakelite", a + 0.019 * d, a + 0.132 * d, 0.00385, 32)
    for x in [0.019, 0.023, 0.088, 0.103, 0.128]:
        g.rod("Bright", a + x * d, a + (x + 0.0018) * d, 0.00405, 28)
    g.rod("Alloy", a + 0.018 * d, a + 0.032 * d, 0.00221)
    # Key outside the camera frustum; narrow cool rim and warm kicker.
    g.rectlight((-0.42, 0.53, 0.38), (0.02, 0.11, 0), 0.39, 0.48, (1.0, 0.609, 0.313), 73 * light)
    g.rectlight((0.42, 0.46, -0.11), (0.04, 0.15, 0.05), 0.24, 0.42, (0.31, 0.575, 1.0), 112 * light)
    g.rectlight((0.053, 0.56, 0.38), (0.03, 0.09, 0.06), 0.47, 0.26, (0.57, 0.75, 1.0), 18 * light)
    g.rectlight((-0.75, 0.335, -0.38), (-0.07, 0.12, 0.08), 0.17, 0.22, (1.0, 0.305, 0.092), 290 * light)
    return (0.032, 0.46, 1.465), (0.001, 0.128, 0.0), 1.479


LAMPS = (
    (-0.331, 0.212, -0.384, 0.019, (1.0, 0.424, 0.113)),
    (0.358, 0.195, -0.395, 0.013, (0.077, 0.446, 1.0)),
)


def night(g):
    """Two collimator-like lamps behind the instruments. Strong on purpose."""
    p, t, d = still(g, light=0.022)
    for name, (color, rough, metal, emission) in list(g.look.items()):
        g.look[name] = (color, rough, metal, np.array(emission) * 0.016)
    for k, (x, y, z, r, c) in enumerate(LAMPS):
        center = np.array([x, y, z])
        # An opaque barrel encloses the exit disk. Surface normal faces
        # the camera. The lamps remain visible as real objects in the frame.
        u, v, w = basis(np.subtract(p, center))
        foot = np.array([x, 0.0, z])
        g.rod("Steel", foot + 0.0002 * Y, foot + 0.007 * Y, 0.039, 40)
        g.rod("Copper", foot + 0.007 * Y, center, 0.0028)
        g.rod("Ebony", center - 0.068 * w, center + 0.004 * w, r + 0.005, 60)
        g.bezel("Alloy", center + 0.007 * w, w, r + 0.007, 0.007, 0.012, 80)
        g.ring("Bright", center + 0.016 * w, w, r + 0.002, 0.0011, 80)
        m = g.glow("Arc%d" % k, c, 4200.0)
        g.rod(m, center + 0.008 * w, center + 0.011 * w, r - 0.00012, 88)
    return p, t, d


# Target positions and focus distances are in metres. The empirical focus
# positions refer to the real entrance geometry for each framing.
FRAMING = {
    "deck": ("Cove28", 28, (0.015, 0.339, 0.854), (0.003, 0.106, 0.0), 0.855),
    "brass": ("Linden85", 85, (-0.094, 0.552, 2.47), (-0.01, 0.129, 0.0), 2.47),
    "rings": ("Linden85", 85, (0.34, 0.356, 1.934), (0.055, 0.158, 0.0), 1.912),
}


def architecture(g):
    palette(g)
    for k in range(-7, 8):
        for j in range(9):
            p = np.array([0.42 * k, 0.386 * j - 0.82, -5.65])
            g.box("Plaster", p, (0.418, 0.382, 0.10))
            g.box("Alloy", p + 0.057 * Z, (0.284, 0.311, 0.018))
            g.box("Enamel", p + 0.069 * Z, (0.256, 0.288, 0.018))
            for i in [-1, 1]:
                g.box(
                    "Milk" if (k + j + i) % 3 else "Frost",
                    p + 0.066 * i * X + 0.081 * Z,
                    (0.116, 0.266, 0.004),
                )
        g.box("Tarnish", (0.42 * k + 0.209, 0.64, -5.56), (0.024, 3.48, 0.115))
    g.box("Steel", (0, 2.48, -5.53), (6.3, 0.079, 0.36))
    for k in [-1, 1]:
        g.box("Tarnish", (k * 1.70, 0.72, -5.46), (0.085, 3.68, 0.21))
    for j in range(10):
        g.box("Tarnish", (0, 0.386 * j - 1.013, -5.55), (6.32, 0.016, 0.055))
    for j in range(4):
        g.box("Steel", (0, -1.19 - 0.073 * j, -5.33 - 0.04 * j), (6.28, 0.07, 0.76))
    # Recessed entrance, illuminated canopy, turret and a dial. These give
    # the vertical shift a visible registration point on the roof and street.
    sky = g.glow("ArcSky", (0.058, 0.155, 0.4), 2.0)
    g.panel(sky, (0, 0, -6.0), 7 * X, 6 * Y)
    g.box("Steel", (0, -1.47, -4.6), (14.0, 0.06, 6.0))
    g.box("Steel", (0, -0.526, -5.3), (1.32, 1.10, 0.45))
    for j in range(-2, 3):
        g.box("Enamel", (0.24 * j, -0.609, -5.05), (0.225, 0.922, 0.082))
        g.box("Amber", (0.24 * j, -0.48, -5.0), (0.196, 0.561, 0.008))
        g.box("Bright", (0.24 * j, -0.71, -4.994), (0.216, 0.012, 0.011))
    for j in range(4):
        g.box(["Steel", "Tarnish"][j % 2], (0, 0.068 + 0.041 * j, -5.13), (1.64 - j * 0.08, 0.04, 0.64))
    for j in [-1, 1]:
        g.box("Plaster", (j * 0.731, -0.51, -5.05), (0.12, 1.15, 0.14))
        g.box("Tarnish", (j * 0.731, -0.51, -4.972), (0.038, 1.15, 0.046))
        g.box("Plaster", (j * 2.03, 0.65, -5.328), (0.35, 3.72, 0.5))
        g.box("Steel", (j * 2.03, 2.526, -5.328), (0.41, 0.074, 0.57))
        for x in [-1, 0, 1]:
            g.box("Alloy", (j * 2.03 + x * 0.09, 0.84, -5.068), (0.011, 3.04, 0.032))
    for j in range(5):
        g.box("Enamel", (0, 2.54 + j * 0.069, -5.47), (1.63 - j * 0.21, 0.068, 0.24))
    q = np.array([0, 2.2, -5.21])
    g.box("Tarnish", (0, 2.07, -5.38), (0.86, 1.26, 0.24))
    g.rod("Milk", q - Z * 0.055, q, 0.349, 88)
    g.bezel("Bright", q, Z, 0.38, 0.041, 0.05, 96)
    for i in range(60):
        stripe(
            g,
            "Steel",
            q + Z * 0.003,
            X,
            Y,
            0.309,
            0.042 if i % 5 == 0 else 0.02,
            0.011 if i % 5 == 0 else 0.006,
            i * pi / 30.0,
        )
    for a, hand in [(0.89, 0.131), (2.75, 0.102)]:
        arm = X * math.cos(a) + Y * math.sin(a)
        g.panel("Steel", q + Z * 0.008 + hand * arm, hand * arm, np.cross(Z, arm) * 0.012)
    g.rod("Copper", q + 0.009 * Z, q + 0.022 * Z, 0.024)
    g.rectlight((-5.1, 2.0, -3.32), (0, 1.0, -5.65), 2.0, 2.0, (1.0, 0.74, 0.47), 220)
    return (0, -0.32, 7.42), (0, -0.32, -5.38), 12.8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lens", type=Path, default=Path(__file__).parent / "lenses/Orchard50.lensx")
    parser.add_argument("--scene", choices=("still", "architecture", "night"), default="still")
    o = parser.parse_args()
    bench = Studio()
    p, t, d = {"still": still, "architecture": architecture, "night": night}[o.scene](bench)
    o.output.mkdir(parents=True)
    path = o.output / "subject.usda"
    bench.save(path)
    camera(o.output / "scene.usda", path, o.lens, p, t, distance=d)


if __name__ == "__main__":
    main()
