"""Fit a blown glass teacup and one closed scattering liquid to the existing saucer."""

from math import cos, pi, sin, tau

import bmesh
import bpy
import numpy as np
from mathutils import Vector as V


def build_tea():
    s = bpy.context.scene
    collection = bpy.data.collections.new("10   /   Glass and Assam")
    s.collection.children.link(collection)
    origin = V((0.037, 0.122, 0))
    ng = 1.474
    nt = 1.342
    gold = bpy.data.materials["Honey gilding"]

    def glass(name, ior, rough, volume=False):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        g = m.node_tree
        g.nodes.clear()
        terminal = g.nodes.new("ShaderNodeOutputMaterial")
        terminal.location = (300, 200)
        surface = g.nodes.new("ShaderNodeBsdfGlass")
        surface.location = (0, 300)
        surface.inputs["IOR"].default_value = ior
        surface.inputs["Roughness"].default_value = rough
        surface.inputs["Color"].default_value = (1, 1, 1, 1)
        g.links.new(surface.outputs[0], terminal.inputs["Surface"])
        if volume:
            v = g.nodes.new("ShaderNodeVolumeCoefficients")
            v.phase = "HENYEY_GREENSTEIN"
            v.location = (-100, 0)
            v.inputs["Scatter Coefficients"].default_value = (12.0, 13.5, 16.25)
            v.inputs["Absorption Coefficients"].default_value = (7.0, 37.0, 103.0)
            v.inputs["Emission Coefficients"].default_value = (0.0, 0.0, 0.0)
            v.inputs["Anisotropy"].default_value = 0.4
            g.links.new(v.outputs[0], terminal.inputs["Volume"])
        return m

    clear = glass("Crystal • borosilicate", ng, 0.016)
    contact = glass("Assam • under glass", nt / ng, 0.004, True)
    air = glass("Assam • meniscus", nt, 0.006, True)

    def create(name, pts, faces, mats, ids):
        me = bpy.data.meshes.new(name)
        me.from_pydata((np.asarray(pts) * 0.001).tolist(), [], faces)
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", np.asarray(ids, np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
        me.update(calc_edges=True)
        obj = bpy.data.objects.new(name, me)
        collection.objects.link(obj)
        obj.location = origin
        return obj

    def spline(ctrl, n=6):
        p = np.array(ctrl, dtype=float)
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        tang = np.diff(p, axis=0) / d[:, None]
        deriv = np.vstack([tang[0], 0.5 * (tang[1:] + tang[:-1]), tang[-1]])
        seg = []
        for i, h in enumerate(d):
            for u in np.arange(n) / n:
                seg.append(
                    (1 - u) ** 2 * ((1 + 2 * u) * p[i] + u * h * deriv[i])
                    + u * u * ((3 - 2 * u) * p[i + 1] + (u - 1) * h * deriv[i + 1])
                )
        return np.array(seg + [p[-1]])

    N = 240
    a = np.arange(N) * tau / N
    ca, sa = np.cos(a), np.sin(a)

    def lathe(name, profile, mats, decide, upper_cap, crystal=False):
        verts = [(0.0, 0.0, float(profile[0][1]))]
        faces = []
        ids = []

        def face(f, m):
            faces.append(f)
            ids.append(m)

        for j, (r, z) in enumerate(profile):
            edge = len(verts)
            # Faint scallops fade out where the bowl turns into the straight upper wall.
            rad = r
            if crystal and z < 32 and r > 19:
                rad = r + 0.145 * (np.sin(pi * np.clip((z - 9) / 23, 0, 1)) ** 2) * np.cos(30 * a)
            verts.extend(zip(ca * rad, sa * rad, np.full_like(a, z)))
            mat = decide(j, r, z)
            for i in range(N):
                x = edge + i
                y = edge + (i + 1) % N
                face((0, y, x) if j == 0 else (x - N, y - N, y, x), mat)
        if upper_cap:
            end = len(verts)
            verts.append((0.0, 0.0, float(profile[-1][1])))
            for i in range(N):
                face((edge + i, edge + (i + 1) % N, end), ids[-1])
        return create(name, verts, faces, mats, ids)

    # Air/glass surface goes from the base to the mouth and back to the contact line.
    base = [
        (2, 6.75),
        (10, 6.75),
        (14, 6.55),
        (15.24, 6.08),
        (15.84, 5.08),
        (16.21, 4.801),
        (17.67, 4.801),
        (18.16, 5.07),
        (18.52, 5.64),
        (18.54, 6.55),
        (18.18, 7.45),
        (18.53, 8.52),
        (20.7, 9.69),
        (25.67, 12.63),
        (29.89, 17.94),
        (33.3, 25.81),
        (35.83, 36.45),
        (37.56, 48.9),
        (37.90, 52.15),
        (38.12, 54.9),
    ]
    outer = spline(base)
    outer = np.vstack(
        [
            outer,
            [
                (38.16, 55.50),
                (38.10, 55.96),
                (37.95, 56.25),
                (37.69, 56.46),
                (37.34, 56.54),
                (36.98, 56.46),
                (36.71, 56.23),
                (36.51, 55.88),
                (36.46, 55.55),
                (36.34, 54.44),
                (36.07, 51.5),
                (35.72, 48.9),
                (35.41, 46.51),
            ],
        ]
    )

    def gild(j, r, z):
        return (
            1
            if (
                (r > 37.98 and z >= 55.5)
                or (r > 37.65 and (52.1 <= z <= 52.8 or 50.88 <= z <= 51.3))
                or (r > 18.46 and 5.81 < z < 6.35)
            )
            else 0
        )

    cup = lathe("Verre • fine ribbed bowl", outer, [clear, gold], gild, False, True)
    # The wet boundary appears exactly once. Its Fresnel ratio is liquid/glass.
    wet = spline(
        [
            (1.8, 10.35),
            (11, 10.35),
            (15.3, 10.56),
            (19.44, 11.58),
            (24.23, 14.61),
            (28.16, 19.31),
            (31.18, 26.23),
            (34.08, 36.69),
            (35.41, 46.51),
        ],
        10,
    )
    free = [
        (35.367, 46.26),
        (35.296, 46.01),
        (35.19, 45.8),
        (35.026, 45.63),
        (34.836, 45.51),
        (34.56, 45.405),
        (34.25, 45.34),
        (33.66, 45.303),
        (32.68, 45.28),
        (30.1, 45.276),
        (20, 45.276),
        (2, 45.276),
    ]
    liquid = lathe(
        "Assam • infusion", np.vstack([wet, free]), [contact, air], lambda j, r, z: int(j >= len(wet)), True
    )
    # Split the normals at the three-medium contact line.
    idx = 1 + (len(wet) - 1) * N
    for e in liquid.data.edges:
        if all(idx <= v < idx + N for v in e.vertices):
            e.use_edge_sharp = True
    # Hand-pulled ear. Shape its ends into flared collars at the glass.
    control = [
        (32.2, 39.4),
        (40.57, 44.25),
        (47.21, 48.65),
        (51.32, 48.1),
        (54.05, 44.33),
        (55.12, 38.96),
        (53.74, 32.04),
        (49.88, 25.4),
        (44.32, 20.00),
        (36.89, 17.91),
        (26.3, 20.76),
    ]
    points = spline(control, 9)
    ang = 0.30
    x = V((cos(ang), sin(ang), 0))
    y = V((-sin(ang), cos(ang), 0))
    zaxis = V((0, 0, 1))
    verts = []
    faces = []
    sides = 44
    for i, (r, z) in enumerate(points):
        u = i / (len(points) - 1)
        dr, dz = points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]
        tangent = (x * dr + zaxis * dz).normalized()
        v = tangent.cross(y)
        rad = 2.8 + 0.68 * sin(pi * u) ** 2 + 1.37 * (np.exp(-u * 33) + np.exp((u - 1) * 34))
        for j in range(sides):
            theta = j * tau / sides
            b = x * r + zaxis * z + (y * cos(theta) * 1.08 + v * sin(theta) * 0.93) * rad
            verts.append(tuple(b))
            if i > 0:
                e = i * sides + j
                f = i * sides + (j + 1) % sides
                faces.append((e - sides, f - sides, f, e))
    faces += [tuple(reversed(range(sides))), tuple(range(len(verts) - sides, len(verts)))]
    handle = create("Verre • pulled ear", verts, faces, [clear], [0] * len(faces))
    # Use a temporary solid for the Boolean. The cap is removed so only the
    # liquid supplies the wet optical surface, all the way to the waterline.
    b = bmesh.new()
    b.from_mesh(cup.data)
    b.verts.ensure_lookup_table()
    b.faces.new([b.verts[i] for i in range(1 + (len(outer) - 1) * N, 1 + len(outer) * N)])
    b.to_mesh(cup.data)
    b.free()
    mod = cup.modifiers.new("Fused glass", "BOOLEAN")
    mod.operation = "UNION"
    mod.solver = "EXACT"
    mod.object = handle
    bpy.context.view_layer.objects.active = cup
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(handle, do_unlink=True)
    b = bmesh.new()
    b.from_mesh(cup.data)
    cap = [f for f in b.faces if all(abs(v.co.z - 0.04651) < 1e-7 for v in f.verts)]
    assert cap
    bmesh.ops.delete(b, geom=cap, context="FACES")
    print("Mouth edges", sum(e.is_boundary for e in b.edges))
    assert sum(e.is_boundary for e in b.edges) == N
    assert all(e.is_boundary or e.is_contiguous for e in b.edges)
    b.to_mesh(cup.data)
    b.free()
    # Give all three interfaces the same subtle irregularity of blown glass.
    for o in (cup, liquid):
        m = o.data
        q = np.empty(len(m.vertices) * 3, np.float32)
        m.vertices.foreach_get("co", q)
        q = q.reshape(-1, 3) * 1000
        r = np.hypot(q[:, 0], q[:, 1])
        phi = np.arctan2(q[:, 1], q[:, 0])
        zz = q[:, 2]
        w = (
            0.022 * np.sin(6 * phi + 0.16 * zz)
            + 0.018 * np.sin(9 * phi - 0.09 * zz)
            + 0.008 * np.cos(13 * phi + 0.38 * zz)
        )
        q[:, :2] *= (1 + w * np.clip((r - 11) / 15, 0, 1) * np.clip((zz - 8) / 9, 0, 1) / np.maximum(1, r))[
            :, None
        ]
        m.vertices.foreach_set("co", (q * 0.001).ravel())
        m.update()

    # Lens-shaped air films trapped in short groups at the pour line. Each
    # rim follows the actual meniscus and encloses a thin shell of liquid.
    rng = np.random.default_rng(10652)
    bubbles = []
    rng1 = np.array(list(reversed(free)) + [wet[-1]])

    def level(r):
        return np.interp(r, rng1[:, 0], rng1[:, 1])

    def pack(phi, sweep, density):
        for j in range(density):
            radius = 0.092 + 0.631 * rng.random() ** 3.3
            angle = phi + sweep * (2 * rng.random() - 1)
            r = 34.955 - radius - rng.exponential(0.43) * (0.85 + sin(j * 3) ** 2)
            if r < 31:
                continue
            xx = r * cos(angle)
            yy = r * sin(angle)
            if all((xx - a) ** 2 + (yy - b) ** 2 > (radius + c + 0.038) ** 2 for a, b, c in bubbles):
                bubbles.append((xx, yy, radius))

    for patch in [
        (2.39, 0.36, 99),
        (1.92, 0.114, 28),
        (0.501, 0.26, 41),
        (-0.59, 0.12, 14),
        (-2.61, 0.095, 14),
        (3.0, 0.04, 5),
    ]:
        pack(*patch)
    vs = []
    fs = []
    for xx, yy, sz in bubbles:
        n = 18 if sz > 0.38 else 12
        first = len(vs)
        for j, (rad, height) in enumerate(
            [
                (0.047, 0.804),
                (0.249, 0.781),
                (0.551, 0.682),
                (0.815, 0.487),
                (0.939, 0.283),
                (1.0, 0.035),
                (0.978, -0.028),
                (0.949, 0.029),
                (0.899, 0.265),
                (0.776, 0.448),
                (0.511, 0.635),
                (0.216, 0.722),
                (0.046, 0.745),
            ]
        ):
            p = np.arange(n) * tau / n
            a = xx + sz * rad * np.cos(p)
            b = yy + sz * rad * np.sin(p)
            h = level(np.hypot(a, b)) + sz * height
            offset = len(vs)
            vs.extend(zip(a, b, h))
            for i in range(n):
                u = offset + i
                v = offset + (i + 1) % n
                if j:
                    fs.append((u - n, u, v, v - n))
        fs.append(tuple(range(first, first + n)))
        fs.append(tuple(reversed(range(len(vs) - n, len(vs)))))
    print("Tea bubbles", len(bubbles), flush=True)
    create("Assam • rim bubbles", vs, fs, [bpy.data.materials["Cold water"]], [0] * len(fs))

    name = "08 • Assam"
    cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    collection.objects.link(cam)
    target = origin + V((0.004, -0.008, 0.0285))
    view = V((-0.012, -0.966, 0.485)).normalized()
    cam.location = target + view * 0.322
    cam.rotation_euler = (-view).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 57
    cam.data.sensor_width = 25.6
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = 0.311
    cam.data.dof.aperture_fstop = 12
    cam.data.clip_start = 0.001
    cam.data.clip_end = 6.0
    cam.data.passepartout_alpha = 1
