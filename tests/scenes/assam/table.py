"""Citrine Atelier. Tabletop scene lit by two physical bulbs. Mesh dimensions in millimetres."""

import math
import random
from math import cos, exp, pi, sin, sqrt, tau

import bpy
import numpy as np
from mathutils import Matrix
from mathutils import Vector as V
from scene_mesh import Batch, X, Z, axis, circ


def build_table():
    R = random.Random(33109)
    U = R.uniform
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    S = bpy.context.scene
    current = S.collection
    S.render.engine = "CYCLES"
    S.render.resolution_x, S.render.resolution_y = 3000, 2000
    S.render.resolution_percentage = 100
    S.render.image_settings.file_format = "PNG"
    S.render.image_settings.color_mode = "RGB"
    S.render.filepath = "//Assam.png"
    S.unit_settings.system = "METRIC"
    S.unit_settings.length_unit = "MILLIMETERS"
    S.world = bpy.data.worlds.new("Black environment")
    S.world.use_nodes = True
    S.world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    S.view_settings.view_transform = "AgX"
    S.view_settings.look = "AgX - Medium High Contrast"
    S.view_settings.exposure = -1.21
    C = S.cycles
    C.samples = 768
    C.seed = 313
    C.use_adaptive_sampling = False
    C.use_denoising = True
    C.max_bounces = 18
    C.glossy_bounces = 10
    C.transmission_bounces = 14
    C.volume_bounces = 7
    C.diffuse_bounces = 5
    C.sample_clamp_indirect = 0
    C.caustics_refractive = True
    C.caustics_reflective = True
    C.blur_glossy = 0.0

    def group(name):
        nonlocal current
        current = bpy.data.collections.new(name)
        S.collection.children.link(current)

    def obj(name, data, p=(0, 0, 0)):
        o = bpy.data.objects.new(name, data)
        current.objects.link(o)
        o.location = V(p) * 0.001
        return o

    def principled(name, c, rough=0.4, metal=0, coat=0, sss=0, radii=(1, 0.62, 0.32), power=0, ior=1.45):
        m = bpy.data.materials.new(name)
        m.diffuse_color = (*c, 1)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        for k, v in [
            ("Base Color", (*c, 1)),
            ("Metallic", metal),
            ("Roughness", rough),
            ("IOR", ior),
            ("Coat Weight", coat),
            ("Coat Roughness", 0.13),
            ("Coat IOR", 1.36),
        ]:
            b.inputs[k].default_value = v
        if sss:
            b.subsurface_method = "RANDOM_WALK"
            b.inputs["Subsurface Weight"].default_value = 0.98
            b.inputs["Subsurface Radius"].default_value = radii
            b.inputs["Subsurface Scale"].default_value = sss * 0.001
        if power:
            b.inputs["Emission Color"].default_value = (*c, 1)
            b.inputs["Emission Strength"].default_value = power
        return m

    def patina(m, scale=130, tint=0.18, micro=1700, depth=0.08, amount=0.3, stretch=(1, 1, 1), dimples=False):
        t = m.node_tree
        b = t.nodes["Principled BSDF"]

        def node(typ, x, y):
            n = t.nodes.new("ShaderNode" + typ)
            n.location = (x, y)
            return n

        vector = node("NewGeometry", -1250, 340).outputs["Position"]
        vm = node("VectorMath", -1050, 300)
        vm.operation = "MULTIPLY"
        vm.inputs[1].default_value = stretch
        t.links.new(vector, vm.inputs[0])
        if tint:
            n = node("TexNoise", -815, 460)
            n.inputs["Scale"].default_value = scale
            n.inputs["Detail"].default_value = 4.8
            n.inputs["Roughness"].default_value = 0.68
            t.links.new(vm.outputs[0], n.inputs["Vector"])
            ramp = node("ValToRGB", -580, 440)
            for el, f, pos in zip(ramp.color_ramp.elements, (1 - tint, 1 + tint), (0.245, 0.755)):
                el.position = pos
                el.color = (*[min(1, x * f) for x in m.diffuse_color[:3]], 1)
            t.links.new(n.outputs[0], ramp.inputs[0])
            t.links.new(ramp.outputs[0], b.inputs[0])
        if not depth:
            return m
        fine = node("TexVoronoi" if dimples else "TexNoise", -825, 60)
        fine.inputs["Scale"].default_value = micro
        t.links.new(vm.outputs[0], fine.inputs[0])
        value = fine.outputs[0]
        if dimples:
            a = node("ValToRGB", -560, 10)
            for el, v in zip(a.color_ramp.elements, (0.05, 0.32)):
                el.position = v
            a.color_ramp.interpolation = "EASE"
            t.links.new(value, a.inputs[0])
            value = a.outputs[0]
        bump = node("Bump", -405, -60)
        bump.inputs["Strength"].default_value = amount
        bump.inputs["Distance"].default_value = 0.001 * depth
        t.links.new(value, bump.inputs["Height"])
        t.links.new(bump.outputs[0], b.inputs["Normal"])
        return m

    def glass(name, c, ior=1.5, rough=0.003):
        m = bpy.data.materials.new(name)
        m.diffuse_color = (*c, 1)
        m.use_nodes = True
        t = m.node_tree
        t.nodes.remove(t.nodes["Principled BSDF"])
        b = t.nodes.new("ShaderNodeBsdfGlass")
        b.inputs["Color"].default_value = (*c, 1)
        b.inputs["IOR"].default_value = ior
        b.inputs["Roughness"].default_value = rough
        t.links.new(b.outputs[0], t.nodes.get("Material Output").inputs[0])
        return m

    B = Batch(obj, unit=0.001)

    def tube(pts, r, m, n=10):
        B.pipe(pts, r, m, n)

    def surface(name, cast=False, smooth=True, bevel=0, receive=False):
        o = B.finish(name, smooth, receive, bevel)
        if cast:
            o.cycles.is_caustics_caster = True
        return o

    def lathe(p, profile, m, n=160):
        B.skin([[V(p) + V((x * r, y * r, z)) for x, y in circ(n)] for r, z in profile], m)

    def spline(ctrl, n=32):
        a, b, c, d = map(V, ctrl)
        return [
            a * (1 - t) ** 3 + b * (3 * t * (1 - t) ** 2) + c * (3 * t * t * (1 - t)) + d * t**3
            for t in [j / n for j in range(n + 1)]
        ]

    group("01   /   Morning table")
    table = patina(
        principled("Sanded travertine", (0.204, 0.193, 0.183), 0.52, coat=0.092),
        112,
        0.49,
        966,
        0.36,
        0.65,
        (0.89, 2.16, 1.4),
    )
    ceramic = patina(
        principled("Blue celadon", (0.051, 0.241, 0.258), 0.22, coat=0.485), 185, 0.235, 2211, 0.045, 0.14
    )
    milk = patina(
        principled("Bone china", (0.906, 0.818, 0.646), 0.18, coat=0.41, sss=0.55),
        140,
        0.035,
        1800,
        0.024,
        0.16,
    )
    gilt = patina(principled("Honey gilding", (0.94, 0.585, 0.194), 0.191, 1), 83, 0.08, 2350, 0.036, 0.19)
    silver = patina(
        principled("Old silver", (0.86, 0.827, 0.764), 0.164, 0.998),
        125,
        0.09,
        1975,
        0.038,
        0.26,
        (0.17, 1, 1),
    )
    brass = principled("Bronze", (0.32, 0.132, 0.044), 0.285, 0.835)
    linen = patina(
        principled("Oat linen", (0.798, 0.716, 0.575), 0.745), 160, 0.22, 2600, 0.3, 0.8, (1, 0.86, 1)
    )
    blue = patina(principled("Indigo warp", (0.033, 0.114, 0.162), 0.714), 460, 0.24, 3120, 0.206, 0.68)
    stitches = principled("Flax thread", (0.873, 0.779, 0.637), 0.81)
    B.box((0, -46, -20), (1300, 884, 40), table)
    surface("Stone • plaster and sand", False, False, 1, True)

    # The footed saucer and its inlaid rings sit below the glass cup.
    cx, cy = 37, 122
    cp = V((cx, cy, 0))
    lathe(
        cp,
        [
            (0.05, 3.2),
            (27, 3.2),
            (28, 0.42),
            (29, 0),
            (31, 0),
            (31.6, 2.1),
            (37, 3),
            (47, 5.2),
            (54, 7.2),
            (58, 9.6),
            (59, 10.25),
            (59.3, 10.83),
            (59, 11.45),
            (58.45, 11.71),
            (57.8, 11.5),
            (51, 9.85),
            (41, 7.25),
            (29, 6.1),
            (28, 5.15),
            (22, 4.8),
            (0.05, 4.8),
        ],
        ceramic,
    )
    for rad, z, t, m in [
        (59, 11.35, 0.32, gilt),
        (53.6, 10.62, 0.32, milk),
        (52.7, 10.38, 0.19, milk),
        (37, 6.81, 0.19, gilt),
    ]:
        B.ring(cp + Z * z, Z, rad, t, m, 192)
    surface("Celadon • gilded saucer", receive=True)

    group("02   /   Coloured glass")
    aqua = glass("Azurite • blown glass", (0.445, 0.944, 1), 1.514)
    clear = glass("Water white crown", (0.932, 0.991, 0.998), 1.508)
    honey = glass("Cognac crystal", (0.999, 0.774, 0.433), 1.57)
    topaz = glass("Lagoon • faceted", (0.215, 0.829, 0.972), 1.561)
    rose = glass("Rose spinel", (0.998, 0.512, 0.629), 1.561)
    water = glass("Cold water", (0.985, 0.997, 1), 1.332, 0.009)
    bubble = glass("Air in glass", (0.999, 0.999, 0.999), 0.671, 0.01)

    def orb(p, r, m, name):
        p = V(p) + Z * r
        B.ball(p, r, m, 176, 112)
        surface(name, True)
        for _ in range(round(4.06 * r)):
            v = V((U(-1, 1), U(-1, 1), U(-1, 1)))
            if v.length < 0.935:
                q = r * U(0.003, 0.022)
                B.ball(p + v * r, (q, q, q * U(1, 1.58)), bubble, 12, 8)
        surface("Trapped pin bubbles")

    orb((-71, -14, 0), 21.2, aqua, "Swimming pool • large marble")
    orb((-90, -54, 0), 10.96, clear, "Rain • clear marble")
    orb((89.1, -48.4, 0), 11.26, honey, "Honey • small marble")
    orb((-87, 21, 0), 7.73, clear, "Linen • marble")

    def brilliant(p, r, scale, m, rot):
        # Alternating star and kite facets, a thin double girdle and a small culet.
        ns = 12
        n = ns * 2
        a = Matrix.Rotation(rot, 3, "Z") @ Matrix.Rotation(0.765, 3, "X")
        v = []
        f = []

        def loop(k, z, k1=None, z1=None):
            for i in range(n):
                theta = tau * i / n
                rad = k if i % 2 == 0 or k1 is None else k1
                v.append(
                    a
                    @ V(
                        (
                            r * rad * cos(theta),
                            r * scale * rad * sin(theta),
                            r * (z if i % 2 == 0 or z1 is None else z1),
                        )
                    )
                )

        loop(0.023, -0.756)
        loop(0.565, -0.353, 0.615, -0.327)
        loop(1, 0)
        loop(1.003, 0.041)
        loop(0.794, 0.286, 0.836, 0.216)
        loop(0.557, 0.39)
        for j in range(5):
            for i in range(n):
                k = i + j * n
                next_vertex = (i + 1) % n + j * n
                if j in [1, 3, 4]:
                    f.extend(
                        [(k, next_vertex, k + n), (next_vertex, next_vertex + n, k + n)]
                        if i % 2
                        else [(k, next_vertex, next_vertex + n), (next_vertex + n, k + n, k)]
                    )
                else:
                    f.append((k, next_vertex, next_vertex + n, k + n))
        f.extend([tuple(reversed(range(n))), tuple(range(n * 5, n * 6))])
        offset = V(p) - Z * min(q.z for q in v)
        B.add([offset + q for q in v], f, m)
        surface("Meridian cut • " + m.name, True, False, 0.048)

    def cut_lagoon(cx, cy, r, front):
        # Seven-lobed glass with a faceted crown and a polished curved pavilion.
        A, Bv, N = axis(front)
        n = 14
        steps = 14
        verts = []
        faces = []
        polish = []

        def at(theta, phi):
            t = math.radians(theta)
            q = (A * cos(phi) + Bv * sin(phi)) * sin(t) + N * cos(t)
            q *= 1 + 0.064 * cos(phi * 7 + 0.65) * sin(t) ** 2.7
            return V((cx, cy, 0)) + r * V((q.x * 1.12, q.y * 0.89, max(0.0006, 0.898 * (q.z + 0.955))))

        for theta in np.linspace(179.82, 116, 37):
            for x in range(n * steps):
                verts.append(at(theta, tau * x / (n * steps)))
        for idx in range(n * steps * 36):
            j = idx - idx % (n * steps) + (idx + 1) % (n * steps)
            faces.append((idx, j, j + n * steps, idx + n * steps))
        faces.append(tuple(reversed(range(n * steps))))
        polish.extend([True] * len(faces))
        k = len(verts)
        for theta, odd, offset in [
            (116, 116, 0),
            (99, 106, 0.38),
            (84, 80, 0),
            (77, 77, 0),
            (56, 48, 0.24),
            (36, 22, -0.11),
            (11, 11, 0),
        ]:
            for i in range(n):
                verts.append(at(odd if i % 2 else theta, tau * (i + offset) / n))
        # Fan between the fine pavilion and the first engraved band.
        for i in range(n):
            a = 36 * n * steps + i * steps
            b = 36 * n * steps + ((i + 1) % n) * steps
            verts[k + i] = verts[a]
            for t0 in range(steps - 1):
                faces.append((a + t0, a + t0 + 1, b))
        for level in range(6):
            for i in range(n):
                a0 = k + level * n + i
                b0 = k + level * n + (i + 1) % n
                a = a0 if level else 36 * n * steps + i * steps
                b = b0 if level else 36 * n * steps + (i + 1) % n * steps
                if (level + i) % 2:
                    faces.extend([(a, b, a0 + n), (b, b0 + n, a0 + n)])
                else:
                    faces.extend([(a, b, b0 + n), (a, b0 + n, a0 + n)])
        faces.append(tuple(range(k + 6 * n, k + 7 * n)))
        # Discard the redundant vertices from the transition between tessellations.
        kept = sorted({v for face in faces for v in face})
        lookup = {v: i for i, v in enumerate(kept)}
        verts = [verts[v] for v in kept]
        bottom = min(v.z for v in verts)
        for v in verts:
            v.z = max(0.009, v.z - bottom - 0.32)
        faces = [tuple(lookup[v] for v in face) for face in faces]
        B.add(verts, faces, topaz)
        obj_gem = surface("Lagoon • winter rose", False, False)
        for face in obj_gem.data.polygons[: len(polish)]:
            face.use_smooth = True

    cut_lagoon(54, -50, 18.35, (0.956, -0.422, 1.14))

    brilliant((-8.9, -81.7, 0.02), 9.68, 0.869, rose, 1.083)

    rind = patina(
        principled("Oil cells", (0.854, 0.134, 0.0041), 0.425, coat=0.18, sss=1.27),
        164,
        0.338,
        1210,
        0.425,
        0.68,
        dimples=True,
    )
    # Start the produce at a fixed point in its own random stream. This keeps
    # the berry shapes, water beads and veins stable when the glass or the
    # independent 3D citrus packing changes.
    R = random.Random(33109)
    for _ in range(113879):
        R.getrandbits(32)
    U = R.uniform

    group("04   /   Muscat")
    stem = patina(principled("Vine", (0.123, 0.089, 0.013), 0.54, sss=0.49), 147, 0.45, 1709, 0.13)
    goldstem = principled("Young shoot", (0.252, 0.252, 0.026), 0.43, sss=0.69)
    grapes = [
        patina(
            principled("Muscat %d" % i, c, 0.333, coat=0.149, sss=9.18, radii=(1, 0.943, 0.301), ior=1.393),
            170,
            0.372,
            2900,
            0.076,
            0.315,
        )
        for i, c in enumerate(
            [(0.244, 0.469, 0.057), (0.38, 0.546, 0.066), (0.381, 0.573, 0.065), (0.3, 0.489, 0.036)]
        )
    ]
    grape_frames = []
    fruits = [
        (22.4, -14.7, 11.7, 11.8),
        (44, -6, 12.3, 12.1),
        (57.6, 11.58, 10.91, 10.83),
        (35.1, 15, 11.3, 11.45),
        (45.1, 6, 31.8, 12.17),
        (28.25, -1.2, 28.8, 10.78),
        (58, 30.33, 13.2, 12),
        (69.75, -5, 11.97, 11.82),
    ]
    for i, (x, y, z, r) in enumerate(fruits):
        ax = axis(V((U(-0.53, 0.59), U(-0.38, 0.38), 1)))
        radii = (r * (0.955 + 0.036 * sin(i * 2)), r, r * (1.042 + 0.046 * cos(i * 2)))
        grape_frames.append((radii, ax))
        B.ball((x, y, z), radii, grapes[i % 4], 72, 48, ax)
    surface("White muscat • translucent pulp")
    branch = spline([(25, 2, 31), (26, 15, 38), (49, 18, 39), (63, 29, 22)])
    tube(branch, [0.643 + 0.831 * t / 32 for t in range(33)], stem)
    for i, (x, y, z, r) in enumerate(fruits):
        p = V((x, y, z))
        q = branch[int((x - 20) * 0.635)] if i != 7 else branch[18]
        n = (q - p).normalized()
        B.ball(p + n * r, (0.89, 1.01, 1.42), goldstem, 14, 9, axis(n))
        tube(spline([p + n * (r - 0.54), p + n * r * 0.98, q - Z * 0.44, q]), 0.459, stem)
    surface("Vine • rachis and pedicels")
    for (x, y, z, r), (radii, axes) in zip(fruits, grape_frames):
        for j in range(72):
            n = V((U(-1, 1), U(-1, 0.17), U(-0.21, 1))).normalized()
            size = 0.147 + R.random() ** 4 * 1.17
            dist = 1 / sqrt(sum((n.dot(a) / sz) ** 2 for a, sz in zip(axes, radii)))
            B.ball(
                V((x, y, z)) + n * (dist - 0.1 * size),
                (size, size * 1.12, size * 0.795),
                water,
                15,
                10,
                axis(n),
            )
    surface("Dew")

    group("05   /   Breakfast things")

    # A bias-cut linen napkin. Material stripes follow the folds and the rolled edge.
    def drape(u, v):
        x = -111 + 0.24 * (v - 12) + u + 1.53 * sin(0.079 * v + 0.038 * u)
        y = v - 0.18 * u + 1.12 * sin(0.124 * u)
        hi = 6.6 + 4.23 * sin(u * 0.122 + 0.032 * v) + 0.93 * sin(u * 0.283 + 0.104 * v)
        hi += 1.7 * sin(v * 0.057 - u * 0.09) + 3.38 * exp(-(((u + 19 + 0.083 * v) / 6.96) ** 2))
        z = 1.61 + max(0.19, hi) * (0.68 + 0.26 * sin(0.084 * v))
        return V((x, y, z))

    n, m = 230, 235
    vv = [drape(-178 + 178 * i / n, -190 + 470 * j / m) for j in range(m + 1) for i in range(n + 1)]
    ff = [[], []]
    for j in range(m):
        for i in range(n):
            ix = j * (n + 1) + i
            stripe = (i % 13 in (4, 5)) or i in (222, 223, 224, 225, 226, 227, 228)
            ff[int(stripe)].append((ix, ix + 1, ix + n + 2, ix + n + 1))
    for faces, mat in zip(ff, [linen, blue]):
        B.add(vv, faces, mat)
    for u in [0, -1.36, -6.15]:
        pts = [drape(u, -190 + 470 * i / 382) for i in range(383)]
        tube(pts, 1.031 if u == 0 else 0.26, linen if u == 0 else blue)
    for j in range(172):
        v = -190 + j * 2.72
        tube([drape(-1.54, v + off) + Z * 0.219 for off in [0, 0.87, 1.89]], 0.128, stitches, 6)
    surface("Café linen • bias stripes", receive=True)
    # An oval spoon. Matched inside and outside surfaces, hand-rolled handle ridges.
    A = V((-0.89, -0.46, 0))
    L = Z.cross(A)
    base = V((-46, -75, 0.41))

    def spoonp(x, y, z):
        return base + A * float(x) + L * float(y) + Z * float(z)

    rings = []
    for i in range(72):
        a = pi * i / 71
        k = 0.003 + 0.997 * sin(a)
        rings.append(
            [
                spoonp(21 * k * x, 14.7 * k * y * (1 + 0.116 * x), 6.74 * k**2.19 + 0.34 - 0.38 * cos(a))
                for x, y in circ(136)
            ]
        )
    B.skin(rings, silver)
    # Concave bowl with a narrow beaded edge.
    for k in [0.984, 1.0]:
        B.pipe(
            [spoonp(21 * k * x, 14.7 * k * y * (1 + 0.116 * x), 6.74 * k**2.19 + 0.34) for x, y in circ(148)],
            0.184,
            silver,
            8,
            True,
        )
    B.skin(
        [
            [
                spoonp(
                    19 + t * 112,
                    (3.74 + 2.21 * exp(-(((t - 0.814) / 0.2) ** 2))) * x,
                    6.49 + 5.21 * sin(t * pi) - 4.68 * t + 0.84 * y,
                )
                for x, y in circ(22)
            ]
            for t in np.linspace(0, 1, 86)
        ],
        silver,
    )
    surface("Silver • teaspoon")

    group("06   /   Red currants")
    redfruit = [
        patina(
            principled("Groseille %d" % i, c, 0.242, coat=0.363, sss=8.6, radii=(1, 0.384, 0.13), ior=1.356),
            224,
            0.24,
            3135,
            0.027,
            0.22,
        )
        for i, c in enumerate([(0.523, 0.008, 0.006), (0.742, 0.01, 0.003), (0.612, 0.005, 0.002)])
    ]
    calyx = patina(principled("Currant sepals", (0.051, 0.017, 0.005), 0.65), 159, 0.52, 1200, 0.078, 0.43)
    vine = spline([(-36, -13, 6), (-28, -23, 10), (-21, -43, 6), (10, -35, 6)])
    tube(vine, [0.58 - 0.34 * i / 32 for i in range(33)], goldstem)
    for i, (x, y, r) in enumerate(
        [
            (-36.1, -27.6, 6.06),
            (-24.38, -22.86, 6.42),
            (-26.6, -37.31, 6.15),
            (-15.1, -32.81, 5.52),
            (-14, -44.35, 6.11),
            (-3, -40.1, 5.37),
            (6.1, -32.67, 5.61),
            (3.1, -50.45, 4.97),
        ]
    ):
        p = V((x, y, r))
        b = vine[min(31, 4 + i * 4)]
        tube([p, p + (b - p) * 0.64 + Z * 1.19, b], 0.239, goldstem)
        B.ball(p, (r, 0.99 * r, r), redfruit[i % 3], 56, 32)
        n = V((U(-1, 1), U(-1, -0.163), U(-0.5, 1))).normalized()
        u, v, n = axis(n)
        B.ball(p + n * (r - 0.027), (0.833, 0.73, 0.342), calyx, 14, 7, (u, v, n))
        for a, b in circ(6):
            vec = u * a + v * b
            tube(
                [
                    p + n * r + 0.33 * vec,
                    p + (r + 0.3) * n + 0.82 * vec,
                    p + (r + U(0.35, 0.86)) * n + U(0.85, 1.14) * vec,
                ],
                [0.28, 0.24, 0.039],
                calyx,
                5,
            )
    surface("Ribes • fruit and dry sepals")
    for i in range(44):
        x = U(-78, 82)
        y = U(-86, -26)
        r = 0.137 + 1.488 * R.random() ** 3
        B.ball((x, y, 0.28 * r), (r * U(0.94, 1.41), r, 0.77 * r), water, 28, 16)
    surface("Water beads")

    # A branch of organic blades, raised midribs and tapering secondary veins.
    group("07   /   Bergamot")
    leaf = patina(
        principled(
            "Bergamot leaf", (0.057, 0.184, 0.013), 0.318, coat=0.223, sss=0.39, radii=(0.59, 1, 0.151)
        ),
        117,
        0.485,
        2092,
        0.13,
        0.59,
    )
    leaf_b = patina(
        principled(
            "Leaf • sunward", (0.134, 0.312, 0.018), 0.364, coat=0.134, sss=0.63, radii=(0.52, 1, 0.246)
        ),
        116,
        0.343,
        1800,
        0.097,
        0.423,
    )
    vein = principled("Midrib", (0.326, 0.446, 0.072), 0.53, sss=0.63)

    def blade(p, d, w, h, tw, mat):
        p, d = V(p), V(d)
        n = Z.cross(d).normalized()

        def point(t, u):
            width = (
                w * (0.001 + sin(pi * t) ** 0.824) * (0.964 + 0.113 * cos(pi * t)) * (1 + 0.018 * sin(29 * t))
            )
            return (
                p
                + t * d
                + n * width * u
                + Z
                * (
                    h * sin(t * pi)
                    + tw * width * u
                    + 0.105 * width * abs(u) ** 0.57
                    + 1.41 * sin(8 * t) * u * u
                    + 0.135 * cos(t * 68 - abs(u) * 3)
                )
            )

        verts = [point(i / 90, j / 14) for i in range(91) for j in range(-14, 15)]
        inds = [(i, i + 29, i + 30, i + 1) for i in range(90 * 29) if (i + 1) % 29]
        B.add(verts, inds, mat)
        tube(
            [point(i / 66, 0) + Z * 0.295 for i in range(67)],
            [0.572 - 0.544 * i / 66 for i in range(67)],
            vein,
        )
        for i in range(1, 11):
            for sign in [-1, 1]:
                t = i * 0.077 + U(-0.014, 0.014)
                tube(
                    [
                        point(t + 0.127 * k / 16, 0.91 * sign * (k / 16) ** 0.76) + Z * 0.095
                        for k in range(17)
                    ],
                    [0.137 - 0.114 * k / 16 for k in range(17)],
                    leaf_b,
                    5,
                )

    blade((-26, 28, 5), (-75, 23, 5), 17.84, 6.26, 0.37, leaf)
    blade((-33, 42, 7), (-39, 22, 25), 14.71, 8.11, -0.45, leaf_b)
    blade((50, 21, 33), (28, -4, 3), 10.23, 3.44, -0.09, leaf)
    blade((36, 15, 35), (11, 13, 14), 8.04, 2.51, 0.39, leaf_b)
    surface("Bergamot • veined leaves", receive=True)

    # Panelled wainscot and sides of the alcove.
    flag = principled("Black walnut screens", (0.016, 0.023, 0.03), 0.86)
    B.box((0, 386, 130), (1100, 12, 445), flag)
    for j in range(-8, 9):
        B.box((j * 44, 378, 107), (39.5, 5, 254), flag)
        B.box((j * 44 + 20.6, 375, 85), (1.2, 1.5, 171), brass)
    for z in (5, 14, 168, 173):
        B.box((0, 373, z), (1100, 8, 3), brass)
    B.box((0, 375, 11), (1100, 11, 10), flag)
    B.box((255, 14, 115), (12, 685, 340), linen)
    B.box((-310, 8, 135), (8, 776, 322), milk)
    B.box((-314, 0, 240), (2, 350, 40), linen)
    B.box((385, -155, 96), (294, 8, 280), flag)
    B.box((236, -120, 125), (5, 110, 268), linen)
    B.box((-274, -172, 105), (8, 140, 210), linen)
    # Passive plaster ceiling and walnut beams. The lamps are the only emitters.
    B.box((0, -15, 277), (620, 830, 12), linen)
    for x in (-196, -164, 56, 92):
        B.box((x, -15, 268), (8, 830, 6), flag)
    B.box((0, -1000, 133), (612, 9, 260), linen)
    surface("Panelled alcove", smooth=False)

    # Another mandarin touches the wheel at its heel.
    p = V((-62, 49.75, 30))
    rings = []
    for t in np.linspace(-1.568, 1.568, 121):
        rings.append(
            [
                p
                + V(
                    (
                        (36 * cos(t) + 0.57 * cos(t * 5) ** 3) * cos(a) * (1 + 0.011 * cos(9 * a)),
                        36 * cos(t) * sin(a),
                        32.5 * sin(t)
                        - 3.51 * sin(t) * exp(-(cos(t) ** 2) * 25)
                        + 0.354 * cos(a * 10) * abs(sin(t)) ** 6,
                    )
                )
                for a in np.arange(168) * tau / 168
            ]
        )
    B.skin(rings, rind)
    B.ball(p + Z * 29.45, (3.85, 3.26, 0.98), stem, 28, 16)
    tube([p + Z * 29, p + Z * 32, p + Z * 35.24 + X * 1.36], [1.55, 1.14, 0.87], stem)
    surface("Mandarin • uncut")
    blade((-62, 50.75, 63), (-53, -16, -14), 15.82, 4.1, -0.19, leaf)
    surface("Bergamot sprig")
    # Upper moulding.
    B.box((0, 380, 245), (740, 27, 14), flag)
    surface("Sill", smooth=False)

    group("08   /   Opaline lamps")

    def luminous(name, c, power):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        g = m.node_tree
        g.nodes.clear()
        e = g.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = (*c, 1)
        e.inputs["Strength"].default_value = power
        out = g.nodes.new("ShaderNodeOutputMaterial")
        out.location = (230, 0)
        g.links.new(e.outputs[0], out.inputs["Surface"])
        return m

    def table_lamp(label, p, r, emissive, angle):
        p = V(p)
        s = r / 8
        D = V((cos(angle), sin(angle), 0))
        base = V((p.x, p.y, 0)) + D * (25 * s)
        lathe(
            base,
            [
                (0.05, 0),
                (s * 15, 0),
                (17 * s, 1),
                (17 * s, 2),
                (16 * s, 2.75),
                (13 * s, 3.1),
                (13 * s, 4.35),
                (9 * s, 5.51),
                (8 * s, 6),
                (6 * s, 8),
                (4 * s, 9),
                (0.04, 9),
            ],
            ceramic,
        )
        for rr, h, w in [(17, 1.4, 0.54), (13.1, 3.78, 0.4), (6.1, 7.76, 0.51)]:
            B.ring(base + Z * h, Z, rr * s, w, gilt, 96)
        lathe(
            base, [(s * 4, 8), (4 * s, 10), (2.8 * s, 11), (2.8 * s, 15), (1.6 * s, 17), (0.1 * s, 17)], brass
        )
        h = p.z + r * 2.04
        tube([base + Z * 15, base + Z * (h - 11 * s)], 1.66 * s, brass, 28)
        high = V((p.x, p.y, h))
        tube(
            spline([base + Z * (h - 11 * s), base + Z * (h + 7 * s), high + Z * (s * 7.25), high - Z * 2]),
            1.66 * s,
            gilt,
            24,
        )
        lathe(
            p,
            [
                (0.01, r * 0.72),
                (0.4 * r, r * 0.72),
                (0.42 * r, 1.46 * r),
                (0.48 * r, 1.59 * r),
                (0.4 * r, 1.84 * r),
                (0.2 * r, 1.91 * r),
                (0.02, r * 1.92),
            ],
            brass,
        )
        for t in range(4):
            B.ring(p + Z * r * (1.45 + 0.117 * t), Z, 0.436 * r, 0.046 * r, gilt, 64)
        lathe(
            p,
            [
                (0.02, -0.47 * r),
                (0.178 * r, -0.429 * r),
                (0.209 * r, -0.31 * r),
                (0.27 * r, 0.19 * r),
                (0.27 * r, 0.9 * r),
                (0.02, r * 0.92),
            ],
            milk,
            80,
        )
        for h in [0.34, 0.42, 0.5, 0.58, 0.66]:
            B.ring(p + Z * r * h, Z, 0.281 * r, 0.036 * r, gilt, 64)
        B.ring(base + V((-10, -6, 4.73)), Z, 2.4, 0.28, gilt, 64)
        B.ball(base + V((-10, -6, 4.91)), (2.35, 2.35, 1.41), brass, 36, 16)
        # Braided silk cord laid on the stone.
        cord = spline([base + V((15, 1, 2.2)), (182, 22, 0.8), (163, 77, 1.6), (197, 96, 1.23)], 64)
        cord += spline([(197, 96, 1.23), (217, 108, 1.29), (221, 85, 1.29), (253, 107, 1.26)], 42)[1:]
        tube(cord, 1.24, flag, 16)
        for j in range(3):
            tube(
                [
                    q
                    + V(
                        (
                            0.861 * cos(i * 1.9 + j * tau / 3),
                            0.38 * cos(i * 1.9 + j * tau / 3),
                            0.86 * sin(i * 1.9 + j * tau / 3),
                        )
                    )
                    for i, q in enumerate(cord)
                ],
                0.435,
                flag,
                5,
            )
        surface(label + " • foot, arm, socket")
        lathe(
            p,
            [
                (0.1, 1.53 * r),
                (0.63 * r, 1.52 * r),
                (0.82 * r, 1.4 * r),
                (1.34 * r, 1.19 * r),
                (1.73 * r, 0.77 * r),
                (1.92 * r, 0.346 * r),
                (2 * r, 0.17 * r),
                (1.94 * r, 0.1 * r),
                (1.84 * r, 0.34 * r),
                (1.62 * r, 0.74 * r),
                (1.34 * r, 1.08 * r),
                (0.8 * r, 1.341 * r),
                (0.1, 1.38 * r),
            ],
            ceramic,
            128,
        )
        B.ring(p + Z * r * 0.13, Z, 1.986 * r, 0.07 * r, gilt, 128)
        B.ring(p + Z * r * 1.434, Z, 0.787 * r, 0.037 * r, gilt, 96)
        surface(label + " • celadon shade")
        B.ball(p - Z * (0.15 * r + 5.5), (r * 0.318, r * 0.318, 0.428 * r), emissive, 56, 32)
        surface(label + " • opal bulb")

    reading = luminous("Reading lamp • neutral pearl", (1, 0.832, 0.638), 4860)
    porch = luminous("Window lamp • alabaster", (0.779, 0.889, 1), 303)
    table_lamp("Jade", (106, 7, 66.3), 8.86, reading, 1.11)

    def ceiling_light(p, r):
        p = V(p)
        # Turned bronze suspension and a glazed, pleated bell.
        tube([p + Z * 35, p + Z * 310], 2.1, flag, 16)
        lathe(
            p,
            [(0.1, 24), (13, 25), (13.7, 42), (18.8, 45), (17, 50), (9, 53), (7.5, 61), (4.3, 63), (0.1, 63)],
            brass,
        )
        for z in [49, 51, 54, 57]:
            B.ring(p + Z * z, Z, 18.1 if z == 49 else 10, 1, gilt, 96)
        surface("Pendant • suspension")
        rows = []
        for rad, z in [
            (11, 45),
            (28, 44),
            (48, 36),
            (62, 19),
            (67, 6),
            (70, -1),
            (73, -5),
            (72, -7),
            (69, -6),
            (65, 3),
            (59, 16),
            (46, 33),
            (26, 42),
            (11, 42),
        ]:
            rows.append(
                [
                    p
                    + V(
                        (
                            rad * cos(a) * (1 + 0.027 * cos(a * 28)),
                            rad * sin(a) * (1 + 0.027 * cos(a * 28)),
                            z,
                        )
                    )
                    for a in np.arange(336) * tau / 336
                ]
            )
        B.skin(rows, ceramic, True)
        for z in [-5, -3]:
            B.pipe(
                [
                    p
                    + V(
                        (
                            73.1 * cos(a) * (1 + 0.027 * cos(a * 28)),
                            73.1 * sin(a) * (1 + 0.027 * cos(a * 28)),
                            z,
                        )
                    )
                    for a in np.arange(336) * tau / 336
                ],
                1.02,
                gilt,
                10,
                True,
            )
        B.ring(p + Z * 45, Z, 22, 1.66, gilt, 96)
        surface("Pendant • fluted shade")
        B.ball(p, (r, r, r * 1.03), porch, 64, 36)
        surface("Pendant • opal bulb")

    ceiling_light((-74, 179, 142), 27)
    assert not any(o.type == "LIGHT" for o in S.objects)

    group("09   /   Lens")

    def camera(name, target, angle, dist, lens, f, dx=0):
        t = V(target)
        a = math.radians(angle)
        n = V((dx, -cos(a), sin(a))).normalized()
        p = t + n * dist
        c = obj(name, bpy.data.cameras.new(name), p)
        c.rotation_euler = (-n).to_track_quat("-Z", "Y").to_euler()
        c.data.lens = lens
        c.data.sensor_width = 25.6
        c.data.clip_start = 0.002
        c.data.clip_end = 10
        c.data.dof.use_dof = True
        c.data.dof.focus_distance = dist * 0.001
        c.data.dof.aperture_fstop = f
        c.data.passepartout_alpha = 1
        return c

    S.camera = camera("01 • Still life", (9, -4.5, 25), 23.7, 567, 55.6, 7.8, 0.098)
    camera("02 • Muscat", (16, -1, 32), 18.42, 281, 60, 9.64, 0.455)
    camera("03 • Cut glass", (-17, -38, 15), 26.5, 381, 58, 7.95, -0.249)
    camera("04 • Lapidary", (47, -55, 15.2), 32, 321, 60, 10.1, 0.26)
    camera("05 • Lamps", (2, 70, 73), 13.6, 965, 54, 16, 0.025)
    S["Realistic camera"] = "Orchard50 • 50 mm • ray traced by Psycles"
    for s in bpy.data.screens:
        for a in s.areas:
            if a.type == "VIEW_3D":
                v = a.spaces.active
                v.clip_start = 0.001
                v.overlay.show_overlays = False
                v.region_3d.view_perspective = "CAMERA"
                v.shading.color_type = "MATERIAL"
                v.region_3d.view_camera_zoom = 6
