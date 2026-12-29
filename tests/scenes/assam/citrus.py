"""Pack, slice and place the citrus fruit. Geometry is in mm before placement."""

import random
import time
from math import atan2, cos, pi, sin, sqrt, tau

import bmesh
import bpy
import numpy as np
from mathutils import Matrix
from mathutils import Vector as V
from mathutils.bvhtree import BVHTree

T0 = time.monotonic()


def status(*args):
    print("CUT", round(time.monotonic() - T0, 2), *args, flush=True)


def build_citrus(folder):
    rs = random.Random(759343)
    U = rs.uniform
    s = bpy.context.scene

    def collection(name, hidden=False):
        c = bpy.data.collections.new(name)
        s.collection.children.link(c)
        c.hide_render = hidden
        c.hide_viewport = hidden
        return c

    cut = collection("06A   /   Cut fruit • 6.93 mm")
    cell_source = collection("Source A • whole segments and packed vesicles", True)
    slab_source = collection("Source B • clipped solids before wetting", True)
    front, back = 4.52, -2.41
    mid = (front + back) * 0.5
    R = 34.6
    AZ = 0.467
    tilt = 0.294
    X = V((cos(AZ), sin(AZ), 0))
    Z = V((sin(AZ) * cos(tilt), -cos(AZ) * cos(tilt), sin(tilt)))
    Y = Z.cross(X)
    origin = V((-9.8, 11.5, 38.21 * cos(tilt) + (front - back) * 0.5 * sin(tilt)))
    rotation = Matrix([X, Y, Z]).transposed().to_quaternion()

    def place(me, c, name):
        m = bpy.data.objects.new(name, me)
        c.objects.link(m)
        m.rotation_mode = "QUATERNION"
        m.rotation_quaternion = rotation
        m.location = (origin - Z * mid) * 0.001
        return m

    def packed_mesh(name, c, pts, indices, counts, materials, ids, smooth=True):
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(pts))
        me.vertices.foreach_set("co", np.ascontiguousarray(pts * 0.001, "f").ravel())
        me.loops.add(len(indices))
        me.loops.foreach_set("vertex_index", np.asarray(indices, dtype=np.int32))
        me.polygons.add(len(counts))
        me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(counts[:-1])].astype(np.int32))
        for mat in materials:
            me.materials.append(mat)
        me.polygons.foreach_set("material_index", np.ascontiguousarray(ids, np.int32))
        if smooth:
            me.polygons.foreach_set("use_smooth", np.ones(len(counts), dtype=bool))
        me.update(calc_edges=True)
        return place(me, c, name)

    def load(stem):
        with open(folder / (stem + ".cell"), "rb") as fp:
            nf, npnt = np.fromfile(fp, "=i4", count=2)
            faces = np.fromfile(fp, "=i4", count=nf * 4).reshape(-1, 4)
            xyz = np.fromfile(fp, "=f4", count=3 * npnt).reshape(-1, 3)
            assert len(xyz) == sum(faces[:, 3])
            return faces, xyz.astype(float)

    # All neighboring segments read the same boundary field.
    W = np.array([0.67, 0.59, 0.71, 0.536, 0.781, 0.568, 0.66, 0.478, 0.708, 0.59])
    ang = np.r_[0, np.cumsum(W) * tau / W.sum()] + 0.144
    sn, cs = np.sin, np.cos

    def sector_edge(k, x, z):
        j = k % 10
        return (
            ang[k]
            + (
                0.049 * sn(x * 0.176 + 1.33 * j + 0.036 * z)
                + 0.015 * cs(0.383 * x + j - 0.135 * z)
                + 0.0044 * sn(1.79 * x - j + 0.284 * z)
                + 0.0019 * sn(x * 4.5 + 2.6 * j + z * 0.26)
            )
            * (0.35 + 0.65 * sn(x * 0.067))
            + 0.018 * z / 17
        )

    def radius(a, z):
        return (
            38.26
            + 0.805 * sn(3 * a + 0.82)
            + 0.419 * cs(5 * a + 0.86)
            + 0.239 * sn(10 * a + 0.46)
            + 0.109 * cs(31 * a + 0.03 * z)
            + 0.074 * sn(49 * a + 0.196 * z)
            + 0.049 * sn(88 * a + 0.227 * z)
        )

    def width(a, z):
        return (
            3.92
            + 0.49 * sn(4 * a + 0.88 + z * 0.02)
            + 0.32 * cs(11 * a - 0.12)
            + 0.17 * sn(18 * a + 0.3 * z)
            + 0.086 * sn(50 * a + 0.13 * z)
        )

    def warp(x, a, z):
        t = x / R
        r = x * (radius(a, z) - width(a, z)) / R
        r += 0.46 * sn(3 * a - 1.5 * sn(a) + z * 0.14 + x * 0.115) * t * (1.0 - t)
        r += (0.31 * cs(5 * a) + 0.17 * sn(14 * a)) * (1 - t) ** 4
        return np.stack(
            (
                r * cs(a) + 1.31 * (1 - t) + 0.19 * sn(0.138 * z),
                r * sn(a) + 0.586 * (1 - t) + 0.13 * cs(0.18 * z),
                z,
            ),
            axis=-1,
        )

    def part(k, x, f, z):
        lo = sector_edge(k, x, z)
        hi = sector_edge(k + 1, x, z)
        f = np.clip(f, 0, 1)
        # Tangential growth fields bend cell axes in related groups.
        w = sn(pi * f)
        a = (
            lo
            + (hi - lo) * f
            + w
            * (
                0.077 * sn(x * 0.236 + 1.728 * k + 0.14 * z)
                + 0.033 * sn(0.522 * x + 0.53 * k + 0.31 * z + 2 * f)
                + 0.0085 * sn(2.13 * x + 2.65 * k - 9 * f + 0.55 * z)
            )
        )
        return warp(x, a, z)

    def map_points(xyz, k):
        x, y, z = xyz.T
        return part(k, x, 0.5 + y / (W[k] * x), z)

    def jitter_z(p):
        x, y, z = p.T
        return (
            0.045 * sn(x * 0.662 + y * 0.22)
            + 0.079 * cs(0.29 * y - 0.082 * x)
            + 0.04 * sn(0.817 * y + 0.463 * x)
            + 0.024 * cs(1.781 * x - 1.352 * y)
            + 0.012 * sn(4.1 * y + 2.32 * x)
        )

    def clamp(v):
        return max(0, min(1, v))

    def material(
        name,
        color,
        roughness=0.3,
        sss=0,
        ratio=(1, 0.61, 0.277),
        ior=1.38,
        coat=0,
        coat_rough=0.116,
        glass=0,
        scale=1800,
        bump=0,
        tint=0,
        grain=0.17,
    ):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        m.diffuse_color = (*color, 1)
        g = m.node_tree
        b = g.nodes.get("Principled BSDF")

        def setv(name, v):
            b.inputs[name].default_value = v

        for k, v in [
            ("Base Color", (*color, 1)),
            ("Metallic", 0),
            ("IOR", ior),
            ("Roughness", roughness),
            ("Coat Weight", coat),
            ("Coat Roughness", coat_rough),
            ("Coat IOR", 1.344),
            ("Transmission Weight", glass),
        ]:
            setv(k, v)
        if sss:
            b.subsurface_method = "RANDOM_WALK"
            setv("Subsurface Weight", 0.976)
            setv("Subsurface Radius", ratio)
            setv("Subsurface Scale", sss * 0.001)

        def node(kind, x, y):
            t = g.nodes.new("ShaderNode" + kind)
            t.location = (x, y)
            return t

        vec = node("NewGeometry", -1160, 250).outputs[0]
        if tint:
            noise = node("TexNoise", -896, 310)
            noise.inputs["Scale"].default_value = scale * 0.147
            noise.inputs["Detail"].default_value = 4.7
            noise.inputs["Roughness"].default_value = 0.615
            g.links.new(vec, noise.inputs["Vector"])
            ramp = node("ValToRGB", -634, 300)
            for a, fac, v in zip(ramp.color_ramp.elements, (1 - tint, 1 + tint), (0.218, 0.782)):
                a.color = (*[clamp(c * fac) for c in color], 1)
                a.position = v
            g.links.new(noise.outputs[0], ramp.inputs[0])
            g.links.new(ramp.outputs[0], b.inputs["Base Color"])
        if bump:
            fine = node("TexNoise", -916, -130)
            fine.inputs["Scale"].default_value = scale
            fine.inputs["Detail"].default_value = 3.35
            fine.inputs["Roughness"].default_value = 0.585
            g.links.new(vec, fine.inputs["Vector"])
            relief = node("Bump", -546, -53)
            relief.inputs["Distance"].default_value = 0.001 * bump
            relief.inputs["Strength"].default_value = grain
            g.links.new(fine.outputs[0], relief.inputs["Height"])
            g.links.new(relief.outputs[0], b.inputs["Normal"])
        return m

    pulp = [
        material(
            "Vesicle %d" % i,
            (r, g, b),
            0.187,
            5.38,
            (1, 0.684, 0.295),
            1.365,
            0.36,
            0.101,
            0.181,
            2229,
            0.149,
            0.247,
            0.273,
        )
        for i, (r, g, b) in enumerate(
            [
                (0.993, 0.102, 0.003),
                (0.989, 0.136, 0.005),
                (0.998, 0.176, 0.007),
                (0.991, 0.196, 0.011),
                (0.995, 0.071, 0.002),
                (0.994, 0.265, 0.027),
            ]
        )
    ]
    pith = material(
        "Pith • spongy albedo",
        (0.976, 0.836, 0.643),
        0.56,
        1.364,
        (1, 0.78, 0.486),
        1.39,
        0.025,
        0.38,
        0,
        3625,
        0.265,
        0.376,
        0.65,
    )
    membrane = material(
        "Membrane • intercarpellary",
        (0.992, 0.892, 0.696),
        0.399,
        1.241,
        (1, 0.77, 0.382),
        1.371,
        0.154,
        0.22,
        0.055,
        1973,
        0.123,
        0.214,
        0.38,
    )
    fiber = material(
        "Fibrous bundles",
        (0.977, 0.849, 0.602),
        0.511,
        0.829,
        (1, 0.84, 0.53),
        1.42,
        0,
        0.22,
        0,
        3570,
        0.09,
        0.262,
        0.44,
    )
    rind = bpy.data.materials["Oil cells"]
    orange_skin = material(
        "Cell walls • gilded",
        (0.998, 0.248, 0.019),
        0.287,
        2.69,
        (1, 0.693, 0.309),
        1.354,
        0.207,
        0.142,
        0.115,
        3380,
        0.062,
        0.214,
        0.235,
    )
    film = material("Clear juice • wet film", (1, 0.902, 0.586), 0.051, 0, ior=1.345, glass=0.996)
    for pm, amount in ((fiber, 0.67), (pith, 0.78), (membrane, 0.865)):
        pm.node_tree.nodes["Principled BSDF"].inputs["Subsurface Weight"].default_value = amount

    def sources():
        # Preserve independent cell interfaces in the construction collections.
        for label, key in [("Whole", "segments"), ("Uncut", "whole"), ("Clipped", "slab")]:
            fc, q = load(key)
            ns = fc[:, 3]
            seg = np.repeat(fc[:, 0], ns)
            c = np.repeat(fc[:, 1], ns)
            obj = cell_source if key != "slab" else slab_source
            pos = map_points(q, seg)
            # Per-cell index welding preserves contact between separate closed solids.
            groups = c.astype(np.int64) + seg * 1000000
            hashes = groups.copy()
            for j in range(3):
                hashes = hashes * 1000000007 + np.rint(q[:, j] * 1000000).astype(np.int64)
            _, fs, mapped = np.unique(hashes, return_index=True, return_inverse=True)
            # The binary archives use float32. If a sub-micron edge rounds
            # to the very same endpoint twice, omit the zero-length loop.
            assert np.array_equal(groups[fs[mapped]], groups)
            assert np.array_equal(q[fs[mapped]], q)
            next_loop = np.arange(len(mapped)) + 1
            end = np.cumsum(ns) - 1
            next_loop[end] -= ns
            keep = mapped != mapped[next_loop]
            if not keep.all():
                ns = np.add.reduceat(keep, end - ns + 1).astype(np.int32)
                assert ns.min() >= 3
                mapped = mapped[keep]
            points = pos[fs]
            if key == "segments":
                sgm = seg[fs]
                for j in range(10):
                    hit = sgm == j
                    mask = fc[:, 0] == j
                    tris = np.cumsum(hit) - 1
                    local = tris[mapped[np.repeat(mask, ns)]]
                    packed_mesh(
                        "Uncut segment %02d" % (j + 1),
                        obj,
                        points[hit],
                        local,
                        ns[mask],
                        [pulp[j % 4]],
                        np.zeros(sum(mask), np.int32),
                    )
            else:
                ob = packed_mesh(
                    label + " • " + str(len(np.unique(groups))) + " closed vesicles",
                    obj,
                    points,
                    mapped,
                    ns,
                    pulp,
                    (fc[:, 1] + fc[:, 0]) % len(pulp),
                    False,
                )
                count = len(np.unique(groups))
                ob["Vesicles"] = count
                mesh = ob.data
                assert len(mesh.vertices) - len(mesh.edges) + len(mesh.polygons) == 2 * count
                edge_ids = np.empty(len(mesh.loops), dtype=np.int32)
                mesh.loops.foreach_get("edge_index", edge_ids)
                assert (np.bincount(edge_ids, minlength=len(mesh.edges)) == 2).all()
            status(key, len(points), len(ns))

    sources()

    class Mesh:
        def __init__(self):
            self.p = []
            self.f = []
            self.mat = []
            self.slots = {}

        def face(self, idx, m):
            self.f.append(tuple(idx))
            self.mat.append(self.slots.setdefault(m, len(self.slots)))

        def ring(self, pts):
            base = len(self.p)
            self.p.extend(pts)
            return list(range(base, len(self.p)))

        def link(self, a, b, mat, closed=True):
            for j in range(0 if closed else 1, len(a)):
                self.face((a[j - 1], a[j], b[j], b[j - 1]), mat)

        def shell(self, rows, mat, caps=False, closed=False):
            a = first = self.ring(rows[0])
            if caps:
                self.face(first[::-1], mat)
            for row in rows[1:]:
                b = self.ring(row)
                self.link(a, b, mat)
                a = b
            if closed:
                self.link(a, first, mat)
            if caps:
                self.face(a, mat)

        def build(self, name, fix=False):
            ob = packed_mesh(
                name,
                cut,
                np.array(self.p),
                np.fromiter((k for face in self.f for k in face), np.int32),
                [len(f) for f in self.f],
                list(self.slots),
                self.mat,
            )
            if fix:
                q = np.empty(len(ob.data.vertices) * 3, dtype="f")
                ob.data.vertices.foreach_get("co", q)
                q = q.reshape(-1, 3) * 1000
                xx, yy, zz = q.T.copy()
                gain = np.clip((zz - 3.7) * 2, 0, 1)
                q[:, 0] += (
                    0.087 * sn(2.33 * yy + 0.856 * xx)
                    + 0.034 * cs(5.14 * yy + 1.95 * xx)
                    + 0.026 * sn(7.2 * yy - 3.54 * xx)
                )
                q[:, 1] += (
                    0.077 * cs(2.4 * xx - 0.72 * yy)
                    + 0.039 * sn(2.05 * yy - 4.95 * xx)
                    + 0.023 * sn(3.01 * yy + 6.73 * xx)
                )
                q[:, 2] += gain * (
                    0.04 * sn(2.91 * xx + 0.864 * yy)
                    + 0.037 * cs(4.13 * yy + 2.41 * xx)
                    + 0.021 * cs(7.18 * xx - 1.88 * yy)
                )
                ob.data.vertices.foreach_set("co", (q * 0.001).ravel())
                bm = bmesh.new()
                bm.from_mesh(ob.data)
                bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=0.000000024)
                status(
                    name,
                    len(bm.verts),
                    "open",
                    sum(not e.is_manifold for e in bm.edges),
                    "reversed",
                    sum(not e.is_contiguous for e in bm.edges),
                )
                bm.to_mesh(ob.data)
                bm.free()
            return ob

    # The shared interior partitions within the slice are dissolved for light transport.
    # Every face left by the front cut becomes an individual soft polygonal meniscus.
    fc, xyz = load("slab")
    starts = np.r_[0, np.cumsum(fc[:, 3])]
    work = [Mesh() for i in W]
    samples = []
    tips = []
    count = 0
    regions = []
    for j, (k, cell, side, n) in enumerate(fc):
        if side >= 0:
            continue
        m = work[k]
        q = xyz[starts[j] : starts[j + 1]]
        p = map_points(q, k)
        p[:, 2] += jitter_z(p)
        if side != -5:
            if side != -6 and (abs(q[:, 2] - front) < 0.00001).sum() >= 2:
                tmp = []
                for idx, pt in enumerate(p):
                    nxt = (idx + 1) % n
                    tmp.append(pt)
                    if abs(q[idx, 2] - front) < 0.00001 and abs(q[nxt, 2] - front) < 0.00001:
                        for u in (0.26, 0.5, 0.74):
                            tmp.append(pt * (1 - u) + p[nxt] * u)
                p = np.asarray(tmp)
            m.face(m.ring(p), pulp[[1, 2, 0, 3, 1, 2, 2, 3, 0, 1][k]])
            continue
        count += 1
        center = p.mean(axis=0)
        a0 = p[:, :2] - center[:2]
        a1 = np.roll(a0, -1, axis=0)
        area = np.sum(a0[:, 0] * a1[:, 1] - a1[:, 0] * a0[:, 1]) * 0.5
        regions.append(area)
        tone = rs.choices(range(6), [16, 23, 21, 14, 8, 4])[0]
        meat = pulp[tone]

        # Uneven cut. Separated edges in secondary rings bend inward, leaving a thin pale lip.

        pts = np.stack(
            [
                p,
                p * 0.74 + np.roll(p, -1, axis=0) * 0.26,
                0.5 * (p + np.roll(p, -1, axis=0)),
                p * 0.26 + np.roll(p, -1, axis=0) * 0.74,
            ],
            axis=1,
        ).reshape(-1, 3)
        ext = m.ring(pts)
        if area < 0.026:
            m.face(ext, meat)
            continue
        first = m.ring(pts * 0.955 + center * 0.045 + np.array([0, 0, 0.023]))
        rim_mat = orange_skin if U(0, 1) < 0.285 else meat
        m.link(ext, first, rim_mat)
        fold = U(0.54, 0.817)
        smooth = pts.copy()
        for _ in range(7):
            smooth = smooth * (1 - fold) + 0.5 * fold * (
                np.roll(smooth, -1, axis=0) + np.roll(smooth, 1, axis=0)
            )
        scale = min(1, sqrt(area * 0.9))
        spill = U(0, 1)
        broken = spill < 0.155
        crown = U(0.082, 0.316) * scale if not broken else U(-0.117, 0.093) * scale
        edge = U(0.018, 0.082) * scale
        ridge = U(0.024, 0.096) * scale
        spin = U(0, tau)
        x, y, z = smooth.T
        tears = np.maximum(0, np.sin(spin + x * 3.25 + y * 1.9)) ** 3 * ridge
        flex = (x - center[0]) * U(-0.021, 0.021) + (y - center[1]) * U(-0.021, 0.021)
        prev = first
        for v, u, w, d, mat in [
            (0.087, 0.16, edge, 0.61, rim_mat),
            (0.149, 0.52, edge + 0.019, 0.88, meat),
            (0.227, 0.81, crown * 0.525 + edge * 0.48, 0.57, meat),
            (0.371, 1, 0.793 * crown, 0.31, meat),
            (0.576, 1, crown * 0.97, 0.18, meat),
            (0.823, 1, crown * 1.047, 0.078, meat),
        ]:
            body = (pts * (1 - u) + smooth * u) * (1 - v) + center * v
            body[:, 2] += w + tears * d + flex * (1 - v)
            ids = m.ring(body)
            m.link(prev, ids, mat)
            prev = ids
        m.face(prev, meat)
        if area > 0.44 and U(0, 1) < 0.368:
            p0 = center.copy()
            p0[2] += crown * 1.1
            samples.append((p0, smooth, broken))
        if broken and area > 0.55 and U(0, 1) < 0.57:
            tips.append(smooth + np.stack((tears * 0, tears * 0, tears + edge), axis=1))
    status("cut faces", count, "area mm²", sum(regions))
    for j, m in enumerate(work):
        ob = m.build("Segment %02d • pressed membranes" % (j + 1), True)
        ob["open juice sacs"] = int(((fc[:, 0] == j) & (fc[:, 2] == -5)).sum())

    # A spherical skin and a porous albedo with variable thickness.
    def sph(a, z, off):
        r = radius(a, z) * sqrt(max(0.001, 1 - (z / 35.13) ** 2)) + off
        return np.stack(
            [r * cs(a) + 0.19 * sn(0.138 * z), r * sn(a) + 0.13 * cs(0.18 * z), np.full_like(a, z)], axis=-1
        )

    def inner(a, z):
        return warp(np.full_like(a, R * sqrt(1 - (z / 31.8) ** 2) - 0.117), a, np.full_like(a, z))

    def scallop(p, amt=1):
        p[:, 2] += jitter_z(p) * amt
        return p

    def rough(v, amp):
        return v + np.array([[U(-amp, amp) for i in range(3)] for _ in v])

    angle = np.arange(768) * tau / 768
    rim = Mesh()
    rows = []
    for z, offset in (
        [(back + 0.17, -1.18), (back, -0.67), (back + 0.14, -0.151)]
        + [(v, 0) for v in np.linspace(back + 0.19, front - 0.22, 19)]
        + [(front - 0.056, -0.107), (front + 0.01, -0.367), (front, -1.16)]
    ):
        p = sph(angle, z, offset + 0.109 * cs(17 * angle + 0.136 * z) + 0.045 * sn(43 * angle + 0.34 * z))
        rows.append(rough(scallop(p), 0.078))
    rim.shell(rows, rind, closed=True)
    rows = []
    for t in [0, 0.32, 0.6, 0.86, 1]:
        rows.append(rough(scallop((1 - t) * inner(angle, back) + t * sph(angle, back, -0.963)), 0.067))
    for z in np.linspace(back + 0.21, front - 0.133, 5):
        rows.append(scallop(sph(angle, z, -0.96)))
    for t in np.linspace(0, 1, 17):
        ring = (1 - t) * sph(angle, front, -0.934) + t * inner(angle, front)
        ring[:, 2] += 0.118 * sn(t * pi) - 0.136 * t**4
        rows.append(rough(scallop(ring), 0.105))
    for z in np.linspace(front - 0.45, back + 0.24, 8):
        rows.append(scallop(inner(angle, z)))
    rim.shell(rows, pith, closed=True)
    rim.build("Peel • rind and torn pith")
    # Continuous fibrous membranes, including the axial column.
    seams = Mesh()

    def rib(k, x, z, d):
        a = sector_edge(k, x, z)
        return warp(x, a + d / x, z)

    for k in range(len(W)):
        rows = []
        for t in np.linspace(0, 1, 167):
            x = 1.65 + t * 32.98
            rad = (
                0.154
                + 0.113 * cs(3 * t + k) ** 2
                + 0.136 * t
                + 0.55 * abs(2 * t - 1) ** 12
                + 0.046 * sin(25 * t + k)
                + 0.052 * sin(4 * k + 1)
            )
            h = front + 0.298 + 0.048 * sin(25 * t + k) + U(-0.061, 0.088)
            q = np.array(
                [
                    rib(k, x, z, v * rad)
                    for z, v in [
                        (back, -0.9),
                        (back, 0.95),
                        (mid, 1.02),
                        (h - 0.15, 1),
                        (h - 0.031, 0.74),
                        (h, 0.12),
                        (h - 0.042, -0.75),
                        (h - 0.175, -0.99),
                        (mid, -1),
                    ]
                ]
            )
            rows.append(scallop(q))
        seams.shell(rows, membrane, caps=True)
    a = np.arange(144) * tau / 144
    rows = []
    for z, k in [
        (back, 1),
        (mid, 1),
        (front - 0.09, 1.06),
        (front + 0.409, 1),
        (front + 0.458, 0.86),
        (front + 0.406, 0.62),
        (front + 0.291, 0.45),
        (front + 0.25, 0.279),
        (front + 0.205, 0.138),
    ]:
        rr = (
            3.31
            * k
            * (1 + 0.082 * cs(6 * a + 0.2) + 0.194 * sn(3 * a) + 0.089 * cs(9 * a) + 0.046 * sn(21 * a))
        )
        p = warp(rr, a, np.full_like(a, z))
        rows.append(rough(scallop(p), 0.059))
    seams.shell(rows, pith, caps=True)
    seams.build("Carpels • shared septa and column")
    status("shell")

    # Cut surface tissue, folds, released liquid and frayed vascular filaments.
    def cord(mesh, pts, r, mat, n=5):
        a = sn(np.arange(n) * tau / n)
        b = cs(np.arange(n) * tau / n)
        tangent = np.gradient(pts, axis=0)
        tangent /= np.maximum(1.0e-10, np.linalg.norm(tangent, axis=1))[:, None]
        normal = np.cross(tangent, [0.0, 0.0, 1.0])
        normal /= np.maximum(1.0e-10, np.linalg.norm(normal, axis=1))[:, None]
        ortho = np.cross(tangent, normal)
        rows = pts[:, None, :] + np.broadcast_to(r, (len(pts),))[:, None, None] * (
            normal[:, None, :] * b[None, :, None] + ortho[:, None, :] * a[None, :, None]
        )
        mesh.shell(rows, mat, caps=True)

    def ellipse(mesh, c, s, mat, phi=0, n=8, m=5):
        az = np.arange(n) * tau / n
        th = np.linspace(-1.49, 1.49, m)[:, None]
        a = cs(th) * cs(az) * s[0]
        b = cs(th) * sn(az) * s[1]
        h = sn(th) * s[2] + np.zeros_like(a)
        rows = c + np.stack((a * cos(phi) - b * sin(phi), a * sin(phi) + b * cos(phi), h), axis=-1)
        mesh.shell(rows, mat, caps=True)

    threads = Mesh()
    wet = Mesh()
    for k in range(10):
        for j in range(69):
            x0 = U(1.37, 33.51)
            length = min(U(0.91, 7.26), 34.78 - x0)
            t = np.linspace(0, 1, 11)
            xx = x0 + t * length
            bend = U(-0.54, 0.54)
            d = U(-0.247, 0.247) + bend * t**2 + 0.042 * sn(8 * t + j)
            zz = (
                np.full_like(xx, front + 0.306)
                + 0.076 * sn(xx * 0.778 + k)
                + U(-0.104, 0.099)
                + 0.081 * sn(t * pi)
                + 0.072 * sn(j + t * 10)
            )
            q = rib(k, xx, zz, d)
            cord(
                threads,
                rough(scallop(q), 0.036),
                U(0.016, 0.064) * np.linspace(1.13, 0.21, len(t)),
                rs.choice([membrane, pith, fiber]),
            )
        for j in range(60):
            # Soft transitional tissue at the rind, a few tapering fibers into the pulp.
            z0 = U(0.028, 0.136)
            f = U(0, 1)
            x0 = U(33.3, 34.61)
            t = np.linspace(0, 1, 8)
            phi = U(0, tau)
            x = x0 - (0.12 + 1.89 * rs.random() ** 4) * t
            q = part(k, x, f + 0.018 * t * sn(phi + t * 4), front + z0 + U(-0.049, 0.073) * t)
            cord(
                threads,
                rough(scallop(q), 0.031),
                U(0.018, 0.076) * np.linspace(1.23, 0.16, 8),
                rs.choice([pith, membrane]),
            )
    for j in range(584):
        a = U(0, tau)
        t = np.linspace(0, 1, 8)
        aa = a + U(0.01, 0.058) * t
        f = U(0.035, 0.97)
        q = inner(aa, front) * (1 - f) + sph(aa, front, -1.0) * f
        q[:, 2] += U(0.062, 0.21) + 0.073 * sn(3 * t)
        cord(threads, rough(scallop(q), 0.079), U(0.018, 0.09), rs.choice([fiber, pith, membrane]))
    for j in range(1232):
        a = np.array([U(0, tau)])
        f = U(0.067, 0.91)
        q = inner(a, front) * (1 - f) + sph(a, front, -1.0) * f
        p = scallop(q)[0]
        p[2] += U(-0.088, 0.245)
        ellipse(
            threads,
            p,
            (U(0.044, 0.261), U(0.063, 0.184), U(0.036, 0.18)),
            rs.choice([pith, fiber, membrane]),
            a[0] + U(-1, 1),
            6,
            4,
        )
    for j in range(65):
        a = U(0, tau)
        t = np.linspace(0, 1, 9)
        rr = U(1.27, 2.96) + t * U(0.82, 2.45)
        q = warp(
            rr,
            a + 0.22 * sn(3 * t + j),
            front + 0.31 + 0.132 * sn(pi * t) + 0.114 * sn(a * 3 + t * 5) + U(-0.038, 0.128) + 0 * t,
        )
        cord(
            threads,
            rough(scallop(q), 0.082),
            U(0.022, 0.103) * np.linspace(1.1, 0.2, 9),
            rs.choice([fiber, pith, membrane]),
        )
    for j in range(89):
        a = U(0, tau)
        d = U(1.61, 3.16)
        q = warp(np.array([d]), a, np.array([front + U(0.301, 0.515)]))
        ellipse(
            threads,
            scallop(q)[0],
            (U(0.084, 0.48), U(0.072, 0.272), U(0.097, 0.214)),
            rs.choice([fiber, membrane, pith]),
            a,
        )
    for pts in tips:
        if len(pts) < 7:
            continue
        k = rs.randrange(0, len(pts) - 5)
        seg = pts[k : k + rs.randint(5, 13)].copy()
        seg[:, 2] += sn(np.linspace(0, pi, len(seg))) * U(0.056, 0.229)
        cord(threads, rough(seg, 0.019), U(0.011, 0.036), rs.choice([orange_skin, membrane]))
    for k in range(10):
        t = np.linspace(0, 1, 42)
        for j in range(8):
            x = U(1.73, 2.94) + t * U(1.97, 5.62)
            d = U(-0.48, 0.48) + 0.38 * sn(pi * t + j) + U(-1.06, 1.06) * t
            z = front + 0.416 - 0.22 * t + 0.068 * sn(12 * t + j)
            q = rib(k, x, z, d)
            cord(
                threads,
                rough(scallop(q), 0.021),
                np.linspace(U(0.043, 0.141), 0.013, 42),
                rs.choice([pith, membrane]),
            )
    threads.build("Albedo • torn fibers and sacs")
    for center, q, ragged in samples:
        # Constrain a bead to the actual knife opening.
        basis = q[:, :2] - center[:2]
        _, val, axes = np.linalg.svd(basis, full_matrices=False)
        a = atan2(axes[0, 1], axes[0, 0])
        f = U(0.29, 1.07)
        if ragged:
            f *= 1.32
        u, v = val / np.sqrt(len(q)) * f
        if u < 0.036 or v < 0.031:
            continue
        p = center.copy()
        p[2] += 0.051
        ellipse(wet, p, (u, v, U(0.098, 0.26)), film, a, 12, 7)
        if U(0, 1) < 0.32:
            sz = U(0.074, 0.179)
            ellipse(
                wet, p + np.array([u * cos(a), u * sin(a), 0.029]), (sz, sz * 0.82, sz * 0.68), film, a, 8, 5
            )
    # Small patches of juice coalescing across neighboring menisci.
    for j in range(98):
        center, q, broken = rs.choice(samples)
        p = center.copy()
        phi = atan2(p[1] - 0.58, p[0] - 1.31) + U(-0.558, 0.558)
        sa, ca = sin(phi), cos(phi)
        ax = U(0.693, 2.39)
        by = U(0.264, 0.87)
        dz = U(0.092, 0.22)
        if np.hypot(*p[:2]) > 31:
            continue
        p[2] = front + U(0.058, 0.163) + float(jitter_z(p[None, :])[0])
        rows = []
        a = np.arange(20) * tau / 20
        bump = 1 + 0.11 * sn(3 * a + j) + 0.068 * cs(5 * a - j * 0.83)
        for r, h in [
            (0.82, -0.55),
            (1, -0.25),
            (0.97, 0.06),
            (0.81, 0.44),
            (0.56, 0.793),
            (0.289, 0.967),
            (0.038, 1),
        ]:
            x = ax * r * bump * cs(a)
            y = by * r * bump * sn(a) + 0.13 * sn(x * 2 + j)
            u = x * ca - y * sa
            v = y * ca + x * sa
            z = h * dz + 0.029 * sn(x * 2.98 - j) + 0.03 * cs(y * 4 + j)
            rows.append(np.stack((u, v, z), axis=1) + p)
        wet.shell(rows, film, caps=True)
    wet.build("Free juice • droplets")
    status("fibers and juice", len(samples))

    def camera(name, target, dir, dist, lens, f):
        v = V(dir).normalized()
        data = bpy.data.cameras.new(name)
        cam = bpy.data.objects.new(name, data)
        cut.objects.link(cam)
        cam.location = (target + v * dist) * 0.001
        cam.rotation_euler = (-v).to_track_quat("-Z", "Y").to_euler()
        data.sensor_width = 25.6
        data.lens = lens
        data.clip_start = 0.001
        data.clip_end = 6
        data.dof.use_dof = True
        data.dof.focus_distance = dist * 0.001
        data.dof.aperture_fstop = f
        data.dof.aperture_blades = 9
        data.passepartout_alpha = 1
        return cam

    camera(
        "06 • Orange section",
        origin + X * 7.26 + Y * 0.03 + Z * 3.52,
        (0.257, -0.914, 0.263),
        312,
        61.4,
        10.6,
    )
    camera("07 • Juice cells", origin + X * 13 + Y * 10 + Z * 3.52, (0.156, -0.89, 0.246), 243, 90, 12.4)
    s["Cut"] = "Slice normal coordinates −2.41 to +4.52 mm"
    bpy.context.view_layer.update()
    return cut, (cell_source, slab_source)


def place_citrus(cut, sources):
    """Rest the cut edge on the table and find the first contact with the whole fruit."""
    s = bpy.context.scene
    objects = s.objects
    slice_meshes = [o for o in cut.objects if o.type == "MESH"]
    peel = next(o for o in slice_meshes if o.name.startswith("Peel"))
    mandarin = objects["Mandarin • uncut"]
    sprig = objects["Bergamot sprig"]
    leaves = objects["Bergamot • veined leaves"]

    def pts(o):
        q = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get("co", q)
        return q.reshape(-1, 3).astype(float) * 1000

    def setpts(o, q):
        o.data.vertices.foreach_set("co", np.ascontiguousarray(q * 0.001, np.float32).ravel())
        o.data.update()

    def world(o):
        m = o.matrix_world
        return pts(o) @ np.array(m.to_3x3()).T + np.array(m.translation) * 1000

    def tris(o):
        m = o.data
        m.calc_loop_triangles()
        ids = np.empty(3 * len(m.loop_triangles), np.int32)
        m.loop_triangles.foreach_get("vertices", ids)
        return ids.reshape(-1, 3)

    def bvh(v, f):
        return BVHTree.FromPolygons(v, f, all_triangles=True)

    def bb(v):
        return v.min(axis=0), v.max(axis=0)

    def log(*a):
        print(*a, flush=True)

    # Keep the cut fruit and both construction stages in a common local frame.
    az = 0.451
    tilt = 0.394
    roll = -0.136
    X = V((cos(az), sin(az), 0))
    Z = V((sin(az) * cos(tilt), -cos(az) * cos(tilt), sin(tilt)))
    Y = Z.cross(X)
    rot = Matrix((X, Y, Z)).transposed() @ Matrix.Rotation(roll, 3, "Z")
    old = peel.matrix_world.copy()
    p = pts(peel) @ np.array(rot).T
    center = V((-11.2, 17.2, -p[:, 2].min() - 0.19))
    origin = center - Z * 1.055
    # The full fruit has a shallow depression around its stem and at its base.
    base = pts(mandarin)
    delta = np.array([5.2, -7.1, -base[:, 2].min() - 0.10])
    whole = base + delta
    whole[:, 2] = np.maximum(whole[:, 2], 0.0001)
    setpts(mandarin, whole)
    setpts(sprig, pts(sprig) + delta)
    # Lay the two loose leaves behind the fruit. The other two remain on the vine.
    foliage = pts(leaves)
    nv = 91 * 29 + 67 * 10 + 20 * 17 * 5
    assert len(foliage) == 4 * nv

    def lay(index, start, span, new, tip, width, twist):
        part = foliage[index * nv : (index + 1) * nv]
        d = np.array(span[:2])
        u = (part[:, :2] - start[:2]) @ d / (d @ d)
        v = (part[:, :2] - start[:2]) @ np.array([-d[1], d[0]]) / np.linalg.norm(d)
        z = part[:, 2] - start[2] - u * span[2] - twist * v
        delta = np.array(tip) - np.array(new)
        part[:, :2] = (
            np.array(new)
            + u[:, None] * delta
            + (width * v[:, None]) * np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
        )
        part[:, 2] = z * 0.48 + v * 0.036 + 0.38 * np.sin(12 * u)
        part[:, 2] -= part[:, 2].min() - 0.0001

    lay(0, (-26, 28, 5), (-75, 23, 5), (-28, 74), (-75, 125), 0.83, 0.37)
    lay(1, (-33, 42, 7), (-39, 22, 25), (-25, 71), (5, 38), 0.95, -0.45)
    setpts(leaves, foliage)

    for o in slice_meshes:
        o.rotation_quaternion = rot.to_quaternion()
        o.location = origin * 0.001
    bpy.context.view_layer.update()
    # Flatten only a fraction of a millimetre at the contact patch.
    pw = world(peel)
    pw[:, 2] = np.maximum(pw[:, 2], 0.0001)
    setpts(peel, (pw - np.array(origin)) @ np.array(rot))
    wp = [world(o) for o in slice_meshes]
    indices = [tris(o) for o in slice_meshes]
    offsets = np.cumsum([0] + [len(v) for v in wp][:-1])
    all_v = np.concatenate(wp)
    all_f = np.concatenate([f + i for f, i in zip(indices, offsets)])
    back = (all_v - np.array(origin)) @ np.array(Z)
    back_ids = all_f[np.min(back[all_f], axis=1) < -1.4]
    rear = bvh(all_v, back_ids)
    wd = np.array((sin(az), -cos(az), 0))
    mt = tris(mandarin)

    def overlap(depth):
        return bool(rear.overlap(bvh(whole + depth * wd, mt)))

    lo, hi = -15.0, 12.0
    assert not overlap(lo) and overlap(hi)
    for i in range(17):
        mid = 0.5 * (lo + hi)
        if overlap(mid):
            hi = mid
        else:
            lo = mid
    shift = -(lo - 0.001) * wd
    log("depth bracket", lo, hi, "wheel shift", shift)
    origin += V(shift)
    transform = Matrix.Translation(origin * 0.001) @ rot.to_4x4() @ old.inverted()
    for o in slice_meshes:
        o.location = origin * 0.001
    for c in sources:
        for o in c.objects:
            o.location = origin * 0.001
            o.rotation_quaternion = rot.to_quaternion()
    for o in cut.objects:
        if o.type == "CAMERA":
            o.matrix_world = transform @ o.matrix_world
    bpy.context.view_layer.update()
    log("origin", origin, "whole displacement", delta)

    def inspect():
        vv = np.concatenate([world(o) for o in slice_meshes])
        ww = world(mandarin)
        rear = bvh(vv, back_ids)
        close = [
            (rear.find_nearest(v, 0.08)[3], v) for v in ww if (v - np.array(origin)) @ np.array(Z) > -3.3
        ]
        close = [(d, v) for d, v in close if d is not None]
        log("closest mandarin vertex", min(close, key=lambda pair: pair[0]) if close else None)
        log("heel", vv[vv[:, 2].argmin()], "whole base", ww[ww[:, 2].argmin()])
        assert close, "No contact between the wheel and the whole fruit"
        table = world(objects["Stone • plaster and sand"])[:, 2].max()
        for item in (vv, ww):
            assert abs(item[:, 2].min() - table) < 0.001, "Fruit not seated on the tabletop"
        test = [
            ("slice", vv, all_f),
            ("whole", ww, mt),
            ("sprig", world(sprig), tris(sprig)),
            ("leaves", world(leaves), tris(leaves)),
        ]
        trees = [bvh(v, f) for _, v, f in test]
        for i, (name, v, f) in enumerate(test):
            for j in range(i):
                hits = trees[i].overlap(trees[j])
                if j == 0 or (i == 3 and j == 1):
                    assert not hits, (name, test[j][0], "Fruit intersection")
                if hits:
                    log("intersection", name, test[j][0], len(hits), bb(v[f[[i for i, j in hits]].ravel()]))
        for o in s.objects:
            if (
                o.type != "MESH"
                or o in slice_meshes
                or o in [mandarin, sprig, leaves]
                or o.users_collection[0].hide_render
            ):
                continue
            v = world(o)
            a, b = bb(v)
            ob = None
            for j, (name, q, _) in enumerate(test):
                lo, hi = bb(q)
                if np.any(lo > b) or np.any(hi < a):
                    continue
                if ob is None:
                    ob = bvh(v, tris(o))
                hits = trees[j].overlap(ob)
                if j in (0, 1):
                    assert not hits, (name, o.name, "Unexpected overlap")
                if hits:
                    log("intersection", name, o.name, len(hits))

    inspect()
