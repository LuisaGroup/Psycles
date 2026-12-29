"""Mesh primitives shared by the Harmonia and Assam Blender scenes."""

from functools import cache
from math import cos, pi, sin, tau

import bpy
import numpy as np
from mathutils import Vector as V

X = V((1, 0, 0))
Y = V((0, 1, 0))
Z = V((0, 0, 1))


def axis(v):
    n = V(v).normalized()
    a = n.cross(Z if abs(n.z) < 0.9 else X).normalized()
    return a, n.cross(a), n


@cache
def circ(n):
    return tuple((cos(tau * i / n), sin(tau * i / n)) for i in range(n))


class Batch:
    """Accumulate faces in modelling units and create one Blender object per finish call."""

    def __init__(self, create_object, unit=1.0):
        self.create_object = create_object
        self.unit = unit
        self._reset()

    def _reset(self):
        self.v = []
        self.f = []
        self.m = []
        self.slots = {}

    def add(self, p, f, m):
        k = len(self.v)
        self.v.extend(p)
        idx = self.slots.setdefault(m, len(self.slots))
        self.f.extend(tuple(k + i for i in face) for face in f)
        self.m.extend([idx] * len(f))

    def skin(self, rings, m, closed=False, caps=True):
        n = len(rings[0])
        size = n * len(rings)
        faces = []
        for j in range(0, size - (0 if closed else n), n):
            for i in range(n):
                a = j + i
                b = j + (i + 1) % n
                faces.append((a, b, (b + n) % size, (a + n) % size))
        if caps and not closed:
            faces.extend([tuple(reversed(range(n))), tuple(range(size - n, size))])
        self.add([p for ring in rings for p in ring], faces, m)

    def ball(self, p, r, m, n=12, k=8, frame=None):
        p = V(p)
        a, b, c = frame or (X, Y, Z)
        if type(r) in (int, float):
            r = (r, r, r)
        a = a * r[0]
        b = b * r[1]
        c = c * r[2]
        rings = []
        for j in range(k + 1):
            t = (j / k - 0.5) * (pi - 0.015)
            q = p + c * sin(t)
            rings.append([q + (a * x + b * y) * cos(t) for x, y in circ(n)])
        self.skin(rings, m)

    def pipe(self, pts, rs, m, n=8, loop=False):
        pts = [V(p) for p in pts]
        rings = []
        a = None
        for i, p in enumerate(pts):
            t = (
                pts[(i + 1) % len(pts) if loop else min(i + 1, len(pts) - 1)]
                - pts[i - 1 if loop else max(i - 1, 0)]
            ).normalized()
            if a is None:
                a = axis(t)[0]
            b = t.cross(a).normalized()
            a = b.cross(t)
            r = rs[i] if type(rs) in (list, tuple) else rs
            rings.append([p + (a * x + b * y) * r for x, y in circ(n)])
        self.skin(rings, m, loop)

    def ring(self, p, normal, r, w, m, n=64, k=8):
        p = V(p)
        a, b, c = axis(normal)
        self.pipe([p + (a * x + b * y) * r for x, y in circ(n)], w, m, k, True)

    def box(self, p, r, m, frame=None):
        p = V(p)
        a, b, c = frame or (X, Y, Z)
        a = a * (r[0] / 2)
        b = b * (r[1] / 2)
        c = c * (r[2] / 2)
        self.add(
            [p + z * c + y * b + x * a for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
            [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
            m,
        )

    def finish(self, name, smooth=True, recv=False, bevel=0):
        if not self.v:
            return
        me = bpy.data.meshes.new(name)
        vertices = self.v if self.unit == 1 else [v * self.unit for v in self.v]
        me.from_pydata(vertices, [], self.f)
        for m in self.slots:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", np.asarray(self.m, dtype=np.int32))
        if smooth:
            me.polygons.foreach_set("use_smooth", np.ones(len(self.f), dtype=bool))
        me.update()
        o = self.create_object(name, me)
        o.cycles.is_caustics_receiver = recv
        if bevel:
            mod = o.modifiers.new("Chiseled arrises", "BEVEL")
            mod.width = self.unit * bevel
            mod.segments = 2
        self._reset()
        return o
