"""Harmonia / The Glass Organ. Original procedural environment for Blender 5.3.
Run with blender -b --factory-startup -P tests/scenes/generate_harmonia_scene.py -- OUTPUT.
Writes OUTPUT/scene.blend with the full view from the central aisle.
Coordinates and scattering lengths use Blender scene units.
"""

import argparse
import math
import random
import sys
from math import cos, exp, pi, sin, tau
from pathlib import Path

import bpy
from mathutils import Vector as V


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--camera", default="01", choices=["01", "02", "03", "04"])
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from scene_mesh import Batch, X, Y, Z, axis, circ
    finally:
        sys.path.pop(0)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    S = bpy.context.scene
    collection = S.collection
    S.render.engine = "CYCLES"
    S.render.resolution_x = 3000
    S.render.resolution_y = 2000
    S.render.resolution_percentage = 100
    S.render.image_settings.file_format = "PNG"
    S.render.image_settings.color_mode = "RGB"
    S.render.filepath = "//Harmonia.png"
    S.view_settings.view_transform = "AgX"
    S.view_settings.look = "AgX - High Contrast"
    S.view_settings.exposure = -1.4
    C = S.cycles
    C.samples = 128
    C.use_denoising = True
    C.use_adaptive_sampling = False
    C.seed = 37
    C.max_bounces = 12
    C.diffuse_bounces = 6
    C.glossy_bounces = 4
    C.transmission_bounces = 8
    C.volume_bounces = 1
    C.transparent_max_bounces = 8
    C.sample_clamp_indirect = 42
    C.caustics_reflective = True
    C.caustics_refractive = True
    C.blur_glossy = 0.5
    S.world = bpy.data.worlds.new("Midnight blue")
    S.world.use_nodes = True
    S.world.node_tree.nodes["Background"].inputs[0].default_value = (1.1, 1.67, 2.37, 1)
    bpy.context.preferences.filepaths.save_version = 0
    R = random.Random(88434)

    def group(name):
        nonlocal collection
        collection = bpy.data.collections.new(name)
        S.collection.children.link(collection)

    def obj(name, data, loc=(0, 0, 0)):
        o = bpy.data.objects.new(name, data)
        collection.objects.link(o)
        o.location = loc
        return o

    def material(name, color, rough=0.4, metal=0, glow=0, sss=0, coat=0):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        m.diffuse_color = (*color, 1)
        bs = m.node_tree.nodes.get("Principled BSDF")

        def val(s, v):
            bs.inputs[s].default_value = v

        val("Base Color", (*color, 1))
        val("Roughness", rough)
        val("Metallic", metal)
        if glow:
            val("Emission Color", (*color, 1))
            val("Emission Strength", glow)
        if sss:
            val("Subsurface Scale", sss)
            val("Subsurface Weight", 0.85)
            val("Subsurface Radius", (1, 0.54, 0.26))
        if coat:
            val("Coat Weight", coat)
            val("Coat Roughness", 0.19)
        return m

    def optical(name, node, **params):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        t = m.node_tree
        t.nodes.clear()
        n = t.nodes.new("ShaderNode" + node)
        for key, v in params.items():
            n.inputs[key].default_value = v
        out = t.nodes.new("ShaderNodeOutputMaterial")
        out.location = (280, 0)
        t.links.new(n.outputs[0], out.inputs["Volume" if "Volume" in node else "Surface"])
        return m

    gilt = material("Worn fire gilding", (0.91, 0.443, 0.112), 0.26, 0.82)
    brass = material("Lacquered bronze", (0.39, 0.138, 0.033), 0.3, 0.84)
    ink = material("Obsidian", (0.006, 0.009, 0.013), 0.25, 0.38)
    lightgold = material("Solar thread", (1, 0.475, 0.102), 0.26, 0.43, 0.535)
    ivory = material("Seed pearls", (1, 0.78, 0.49), 0.24, 0.2, 0.17)
    B = Batch(obj)

    def facing(o, target):
        o.rotation_euler = (V(target) - o.location).to_track_quat("-Z", "Y").to_euler()

    def light(name, kind, p, target, power, color, size, angle=0, blend=0.5, volume=1):
        data = bpy.data.lights.new(name, kind)
        data.color = color
        data.energy = power
        data.volume_factor = volume
        o = obj(name, data, p)
        if kind != "POINT":
            facing(o, target)
        if kind == "AREA":
            data.shape = "DISK"
            data.size = size
        elif kind == "SUN":
            data.angle = size
        else:
            data.shadow_soft_size = size
            if kind == "SPOT":
                data.spot_size = math.radians(angle)
                data.spot_blend = blend
        return o

    def area(name, p, target, power, color, size, vol=1):
        return light(name, "AREA", p, target, power, color, size, volume=vol)

    def spot(name, p, target, power, color, size, angle, blend=0.5, vol=1):
        return light(name, "SPOT", p, target, power, color, size, angle, blend, vol)

    def develop(scene):
        # Keep the same gentle falloff on the highlights in either engine.
        tree = bpy.data.node_groups.new("Harmonia", "CompositorNodeTree")
        scene.compositing_node_group = tree
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        end = tree.nodes.new("NodeGroupOutput")
        end.location = (610, 0)
        glare = tree.nodes.new("CompositorNodeGlare")
        glare.location = (282, 0)
        glare.inputs["Type"].default_value = "Bloom"
        glare.inputs["Quality"].default_value = "High"
        glare.inputs["Threshold"].default_value = 2.2
        glare.inputs["Size"].default_value = 0.5
        glare.inputs["Strength"].default_value = 0.071
        glare.inputs["Smoothness"].default_value = 0.5
        source = tree.nodes.new("CompositorNodeRLayers")
        source.location = (0, 0)
        tree.links.new(source.outputs["Image"], glare.inputs[0])
        tree.links.new(glare.outputs["Image"], end.inputs[0])

    def camera(p, target, lens=27, roll=0, ev=-1.4, fstop=0):
        group("00 / Lens")
        cam = obj("Study", bpy.data.cameras.new("Lens"), p)
        cam.data.lens = lens
        cam.data.passepartout_alpha = 1
        facing(cam, target)
        cam.rotation_euler.rotate_axis("Z", roll)
        S.camera = cam
        if fstop:
            cam.data.dof.use_dof = True
            cam.data.dof.aperture_fstop = fstop
            cam.data.dof.focus_distance = (V(target) - V(p)).length
            cam.data.dof.aperture_blades = 9
        S.view_settings.exposure = ev

    def mist(p, dim, d=0.02, c=(0.76, 0.82, 0.9, 1), g=0.29):
        m = optical("Haze", "VolumeScatter", Density=d, Color=c, Anisotropy=g)
        B.box(p, dim, m)
        B.finish("Atmosphere", False).display_type = "WIRE"

    def frame(theta):
        return V((cos(theta), sin(theta), 0)), V((-sin(theta), cos(theta), 0)), Z

    def girder(p, q, w, m, depth=None):
        p = V(p)
        q = V(q)
        B.box((p + q) * 0.5, (w, depth or w, (q - p).length), m, axis(q - p))

    def grid(n, m, fn, mat):
        ps = [fn(i / n, j / m) for j in range(m + 1) for i in range(n + 1)]
        fs = []
        for j in range(m):
            for i in range(n):
                a = j * (n + 1) + i
                fs.append((a, a + 1, a + n + 2, a + n + 1))
        B.add(ps, fs, mat)

    def trace(func, n):
        return [func(i / n) for i in range(n + 1)]

    camera((0, -17.9, 3.25), (0, 9.4, 3.25), 24.5, 0, -1.435)
    S.camera.data.shift_y = 0.099
    S.camera.data.clip_end = 240
    chalk = material("Pale limestone", (0.79, 0.744, 0.641), 0.38, 0.044)
    shell = material("Pearl porcelain", (0.785, 0.871, 0.89), 0.245, 0.094, coat=0.215)
    tile = material("Opaline lacquer", (0.828, 0.807, 0.754), 0.27, 0.083, coat=0.21)
    inlay = material("Gilt fillets", (0.95, 0.514, 0.14), 0.232, 0.82)
    pearl = material("Silver", (0.59, 0.743, 0.76), 0.18, 0.76)
    gold = material("Pale electroplate", (0.86, 0.488, 0.134), 0.2, 0.85)
    sea = material("Peacock enamel", (0.013, 0.158, 0.188), 0.204, 0.61)
    # Wood, bronze and lime are common to the case and the room.
    walnut = material("European walnut", (0.181, 0.059, 0.023), 0.324, 0.068, coat=0.151)
    wood = material("Fumed oak", (0.085, 0.029, 0.017), 0.312, 0.047, coat=0.18)
    ebon = material("Ebony", (0.021, 0.015, 0.012), 0.29, 0.202)
    warm = material("Warm oak", (0.301, 0.109, 0.025), 0.28, 0.118, coat=0.316)
    linen = material("Hairline plaster", (0.814, 0.76, 0.637), 0.648, 0.006)
    ash = material("Pale ash", (0.633, 0.516, 0.32), 0.376, 0.046)
    stone = material("Jura • honed", (0.62, 0.589, 0.48), 0.421, 0.049)
    alabaster = material("Luminous alabaster", (0.969, 0.764, 0.391), 0.252, 0.026, sss=0.245, coat=0.262)
    frost = material("Opal glass", (0.792, 0.934, 0.988), 0.201, 0.015, sss=0.257, coat=0.296)
    ivory_key = material("Fine ivory", (0.99, 0.79, 0.554), 0.259, 0.049, sss=0.15, coat=0.24)
    polish = material("Polished electrum", (0.93, 0.591, 0.241), 0.153, 0.87)

    def archband(p, x, y, r, w, h, m, n=44, angle1=0, angle2=pi):
        p = V(p)
        B.skin(
            [
                [
                    p + (x * cos(t) + Z * sin(t)) * (r + dr) + y * dy
                    for dr, dy in ((0, -h), (w, -h), (w, h), (0, h))
                ]
                for t in [angle1 + (angle2 - angle1) * j / n for j in range(n + 1)]
            ],
            m,
        )

    def arcline(p, x, r, thick, m, n=64):
        B.pipe(
            [V(p) + (x * cos(t) + Z * sin(t)) * r for t in [pi * j / n for j in range(n + 1)]], thick, m, 9
        )

    def post(p, z0, z1, r=0.486):
        p = V(p)
        n = 72
        B.skin(
            [
                [
                    p + Z * z + V((x, y, 0)) * (w * r * (1 + flute * 0.036 * cos(i * tau / 4)))
                    for i, (x, y) in enumerate(circ(n))
                ]
                for z, w, flute in [
                    (z0, 1.334, 0),
                    (z0 + 0.19, 1.33, 0),
                    (z0 + 0.41, 1.16, 0),
                    (z0 + 0.58, 0.981, 1),
                    ((z0 + z1) * 0.5, 0.96, 1),
                    (z1 - 0.63, 0.829, 1),
                    (z1 - 0.34, 1.17, 0),
                    (z1 - 0.094, 1.42, 0),
                    (z1, 1.452, 0),
                ]
            ],
            chalk,
        )
        for z, w, rad, m in [
            (z0 + 0.2, 1.291, 0.081, stone),
            (z0 + 0.455, 1.104, 0.042, inlay),
            (z0 + 0.571, 1.044, 0.036, stone),
            (z1 - 0.666, 0.857, 0.043, inlay),
            (z1 - 0.55, 0.96, 0.04, gold),
            (z1 - 0.307, 1.217, 0.061, chalk),
            (z1 - 0.135, 1.388, 0.047, inlay),
        ]:
            B.ring(p + Z * z, Z, w * r, rad, m, 48, 7)
        for x, y in circ(12):
            v = V((x, y, 0))
            B.pipe(
                [
                    p + v * (r * a) + Z * z
                    for z, a in [(z1 - 0.67, 0.84), (z1 - 0.465, 1.064), (z1 - 0.235, 1.362)]
                ],
                [0.012, 0.044, 0.025],
                inlay,
                6,
            )

    def surface_grain(m, scale, depth, stretch, tint):
        tree = m.node_tree
        bs = tree.nodes.get("Principled BSDF")
        geom = tree.nodes.new("ShaderNodeNewGeometry")
        geom.location = (-1220, 220)
        sz = tree.nodes.new("ShaderNodeVectorMath")
        sz.operation = "MULTIPLY"
        sz.inputs[1].default_value = stretch
        sz.location = (-995, 220)
        noise = tree.nodes.new("ShaderNodeTexNoise")
        noise.location = (-771, 220)
        noise.inputs["Scale"].default_value = scale
        noise.inputs["Detail"].default_value = 4
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        ramp.location = (-521, 310)
        for e, u, weight in zip(ramp.color_ramp.elements, (0.29, 0.71), (1 - tint, 1 + tint)):
            e.color = tuple(x * weight for x in m.diffuse_color[:3]) + (1,)
            e.position = u
        bump = tree.nodes.new("ShaderNodeBump")
        bump.location = (-458, -120)
        bump.inputs["Strength"].default_value = 0.149
        bump.inputs["Distance"].default_value = depth
        for a, b in [
            (geom.outputs["Position"], sz.inputs[0]),
            (sz.outputs[0], noise.inputs[0]),
            (noise.outputs[0], ramp.inputs[0]),
            (ramp.outputs[0], bs.inputs[0]),
            (noise.outputs[0], bump.inputs["Height"]),
            (bump.outputs[0], bs.inputs["Normal"]),
        ]:
            tree.links.new(a, b)

    for mat in [walnut, warm, wood]:
        surface_grain(mat, 4.15, 0.0034, (4.64, 4.21, 0.243), 0.235)
    for mat in [chalk, stone, linen]:
        surface_grain(mat, 2.18, 0.0041, (1, 1, 1.76), 0.05)
    surface_grain(tile, 2.14, 0.0006, (0.61, 1.8, 1.37), 0.063)

    group("01   /   Sala • arcades")
    F = Batch(obj)
    for side in [-1, 1]:
        x = 11.33 * side
        front = -side * X
        # A vaulted aisle and its balcony share each pier.
        for i in range(7):
            y = -17 + 5.25 * i
            p = V((x, y, 0))
            for a, b, r in [(0, 5.11, 0.49), (5.41, 11.24, 0.448)]:
                post(p, a, b, r)
                for z, h, w, m in [
                    (a + 0.11, 0.22, 1.38, stone),
                    (b - 0.032, 0.186, 1.442, chalk),
                    (b + 0.12, 0.102, 1.565, ash),
                ]:
                    F.box(p + z * Z, (w, w, h), m)
            if i == 6:
                continue
            c = p + 2.625 * Y
            for z, r in [(3.04, 2.006), (11.31, 2.216)]:
                pc = c + Z * z
                archband(pc, Y, -X, r, 0.445, 0.46, chalk)
                arcline(pc + front * 0.475, Y, r + 0.083, 0.067, shell)
                arcline(pc + front * 0.471, Y, r + 0.336, 0.022, gold)
                arcline(pc + front * 0.47, Y, r + 0.41, 0.082, stone)
                for sign in (-1, 1):
                    q = pc + Y * sign * (r + 0.23)
                    h = 2.761 if z < 5 else 0.353
                    F.box(q - Z * h * 0.5, (0.931, 0.446, h), chalk)
                    F.box(q - Z * 0.033, (1.07, 0.627, 0.164), shell)
                F.box(pc + Z * (r + 0.15), (0.994, 0.392, 0.717), chalk)
                # spandrel between arch and cornice
                for j in range(34):
                    a = (j + 0.5) / 34 * pi
                    w = r + 0.348
                    a1 = j * pi / 34
                    a2 = (j + 1) * pi / 34
                    y1 = w * cos(a1)
                    y2 = w * cos(a2)
                    z1 = w * sin(a1)
                    z2 = w * sin(a2)
                    B.add(
                        [
                            pc + Y * u + Z * h + front * 0.363
                            for u, h in [(y1, z1), (y2, z2), (y2, 2.68), (y1, 2.68)]
                        ],
                        [(0, 1, 2, 3)],
                        linen,
                    )
            # Leaded side windows beyond the ambulatory
            wall = c - front * 3.846
            F.box(wall + Z * 2.57, (0.438, 5.255, 5.14), linen)
            F.box(wall + Z * 6.064, (0.64, 5.26, 1.884), stone)
            for j in [-1, 1]:
                F.box(wall + Y * j * 2.43 + Z * 10.413, (0.55, 0.416, 8.03), chalk)
            for k in range(7):
                F.box(wall + Y * (k - 3) * 0.741 + Z * 10.61, (0.095, 0.058 if k % 3 else 0.142, 7.28), brass)
            for k in range(10):
                F.box(wall + Z * (7.083 + 0.712 * k), (0.09, 4.52, 0.056), brass)
            arcline(wall + Z * 11.08, Y, 2.14, 0.097, inlay)
            for j in range(7):
                a = j * pi / 6
                B.pipe(
                    [wall + Z * 11.08, wall + Z * 11.08 + (Y * cos(a) + Z * sin(a)) * 2.144], 0.04, brass, 6
                )
            F.box(wall + Z * 15.427, (0.74, 5.27, 3.38), linen)
            # Wood-lined passage, with doors facing each bay
            for s in (-1, 1):
                F.box(wall + front * 0.298 + Y * s * 0.61 + Z * 1.43, (0.18, 1.211, 2.86), walnut)
                for z in (0.773, 2.124):
                    F.box(wall + front * 0.405 + Y * s * 0.61 + Z * z, (0.063, 0.909, 1.11), warm)
                F.box(wall + front * 0.339 + Y * s * 1.274 + Z * 1.47, (0.21, 0.15, 2.94), gold)
            F.box(wall + front * 0.341 + Z * 2.949, (0.26, 2.793, 0.17), brass)
        for z, h, w, m in [
            (5.186, 0.464, 5.8, chalk),
            (5.402, 0.108, 6.02, shell),
            (4.911, 0.093, 5.729, ash),
            (5.137, 0.055, 5.921, inlay),
            (14.018, 0.547, 5.83, chalk),
            (13.66, 0.128, 5.9, gold),
            (13.551, 0.121, 5.665, ash),
            (14.38, 0.185, 6.163, shell),
        ]:
            F.box((x + 1.499 * side, -1.25, z), (w, 31.64, h), m)
        for z, r, m in [(6.408, 0.091, walnut), (6.269, 0.031, gilt), (5.593, 0.072, gold)]:
            B.pipe([(x - 1.186 * side, -17, z), (x - 1.186 * side, 14.52, z)], r, m, 12)
        for i in range(157):
            p = V((x - 1.186 * side, -17 + 0.201 * i, 5.43))
            B.pipe([p, p + Z * 0.233, p + Z * 0.516, p + Z * 0.873], [0.073, 0.041, 0.026, 0.041], gold, 6)
            if i % 4 == 0:
                B.ring(p + Z * 0.424, X, 0.164, 0.0147, inlay, 16, 5)
        # Dentil moulding at the roof springing
        for i in range(105):
            F.box((x - 1.3 * side, -16.82 + i * 0.3, 13.843), (0.36, 0.151, 0.183), shell)
        B.finish("Arcades • %d" % side, True, True)
        F.finish("Galleries • %d" % side, False, True, 0.021)
    B.box((0, 15.67, 9), (34, 1.42, 22), linen)
    B.box((0, -22.49, 8), (34, 1.02, 23), shell)
    B.box((0, 0, -0.212), (34, 47, 0.4), stone)
    B.finish("Perimeter walls", False, True)
    for i in range(-11, 12):
        for j in range(-13, 10):
            B.box((i * 1.431, j * 1.431, -0.052), (1.423, 1.423, 0.103), R.choice([tile, shell, tile]))
    B.finish("Honed stone", False, True, 0.012)
    group("02   /   Stage")

    def tread(t, s):
        width = 10.05 - 2.46 * t
        return V((s * width, -4.35 + 7.49 * t + 2.41 * s * s, t * 2.705))

    for i in range(18):
        t = i / 18

        def pt(s, j=0):
            p = tread(t + j / 18, s)
            p.z = (t + 1 / 18) * 2.705
            return p

        B.skin(
            [
                [pt(s) - Z * 0.227, pt(s, 1) - Z * 0.227, pt(s, 1), pt(s)]
                for s in [-1 + j / 110 for j in range(221)]
            ],
            tile,
        )
        F.pipe([pt(s) - Z * 0.045 for s in [-1 + j / 100 for j in range(201)]], 0.012, gold, 6)
    B.finish("Marble tiers", False, True, 0.016)
    F.finish("Brass nosings", True)
    B.skin(
        [
            [tread(1, s), tread(1, s) - Z * 2.71, V((7.59 * s, 15.3, 0)), V((7.59 * s, 15.3, 2.705))]
            for s in [-1 + j / 99 for j in range(199)]
        ],
        warm,
    )
    B.finish("Oak stage", False, True)
    for s in (-1, 1):
        B.skin(
            [
                [
                    tread(t, s) - Z * (t * 2.705),
                    tread(t, s) + Z * 0.152,
                    tread(t, s * 1.036) + Z * 0.152,
                    tread(t, s * 1.036) - Z * (t * 2.705),
                ]
                for t in [i / 60 for i in range(61)]
            ],
            chalk,
        )
        for z, w, m in [
            (0.203, 0.129, shell),
            (0.291, 0.032, gold),
            (0.94, 0.036, inlay),
            (1.05, 0.068, walnut),
        ]:
            F.pipe([tread(i / 60, s) + Z * z for i in range(61)], w, m, 10)
        for i in range(46):
            p = tread(i / 45, s)
            F.pipe([p + Z * 0.27, p + Z * 0.69, p + Z * 1.068], [0.032, 0.023, 0.041], gold, 7)
            if i % 3 == 0:
                F.ball(p + Z * 0.653, 0.068, inlay)
        for i in (9,):
            p = tread(i / 18, s)
            F.pipe([p, p + Z * 0.29, p + Z * 0.94, p + Z * 1.18], [0.141, 0.111, 0.071, 0.139], gold, 14)
            F.ball(p + Z * 1.329, 0.147, alabaster, 16)
    B.finish("Stair cheeks", False, True)
    F.finish("Handrail", True, True)

    group("05   /   The spectral rose")
    spectrum = [
        (0.088, 0.125, 1),
        (0.014, 0.46, 1),
        (0.017, 0.873, 0.982),
        (0.018, 0.99, 0.586),
        (0.425, 1, 0.273),
        (0.997, 0.905, 0.238),
        (1, 0.515, 0.048),
        (1, 0.195, 0.023),
        (1, 0.044, 0.076),
        (0.977, 0.032, 0.266),
        (0.558, 0.12, 0.937),
        (0.258, 0.098, 0.991),
    ]
    panes = [
        optical("Cast glass %02d" % i, "BsdfGlass", IOR=1.52, Roughness=0.001, Color=(*col, 1))
        for i, col in enumerate(spectrum)
    ]

    def vault(t, x):
        return V((x, t, 18.93 - 0.045 * x * x))

    for i in range(56):
        y = -19.1 + i * 0.605
        grid(
            126,
            14,
            lambda u, v: vault(y + 0.602 * v, 21 * u - 10.5)
            + Z * (0.011 * sin(u * 27 + 0.26 * i) + 0.005 * v - 0.0075 * (2 * v - 1) ** 2),
            panes[(i + 5) % 12],
        )
    B.finish("Prismatic barrel vault", True).cycles.is_caustics_caster = True
    for i in range(57):
        y = -19.1 + i * 0.605
        B.pipe(trace(lambda t: vault(y, (t - 0.5) * 21), 68), 0.038, brass, 7)
    for i in range(29):
        x = (i - 14) * 0.736
        B.pipe([vault(-19.1, x), vault(14.9, x)], 0.029, gold, 7)
    for i in range(7):
        y = -17 + i * 5.25
        for dy, r, m in [(0, 0.244, chalk), (0.255, 0.048, gilt), (-0.255, 0.052, gilt)]:
            B.pipe(trace(lambda t: vault(y + dy, (t - 0.5) * 21.53) - Z * 0.238, 78), r, m, 16)
        B.pipe(trace(lambda t: vault(y, (t - 0.5) * 21.53) - Z * 0.48, 78), 0.058, inlay, 9)
    B.finish("Vault ribs", True, True)

    group("06   /   Organ loft")
    rank = Batch(obj)
    decoration = Batch(obj)

    def lathe(p, profile, mat, n=32):
        rank.skin([[p + V((x * r, y * r, z)) for x, y in circ(n)] for z, r in profile], mat)

    def pipebody(p, r, h, normal, metal, m):
        # The flue, resonator and upper lip are stepped independently.
        lathe(
            p,
            [
                (0, 0.68 * r),
                (0.11 * r, 0.77 * r),
                (0.39 * r, 0.79 * r),
                (0.63 * r, 0.69 * r),
                (2.3 * r, 0.65 * r),
                (3.32 * r, 0.94 * r),
            ],
            metal,
        )
        lathe(p, [(3.2 * r, r), (4 * r, r * 0.966), (6 * r, r * 0.987), (h - 0.31 * r, r), (h, 1.16 * r)], m)
        for zi, w, k in [
            (0.16, 0.82, 0.091),
            (2.4, 0.74, 0.072),
            (3.22, 1.03, 0.138),
            (4.85, 1.016, 0.096),
            (5.14, 0.99, 0.049),
            (5.34, 1, 0.036),
        ]:
            rank.ring(p + Z * r * zi, Z, r * w, r * k, polish, 24, 6)
        d = normal.normalized()
        b = Z.cross(d)

        def panel(u, w, a):
            return p + (b * (u * r) + Z * w * r + d * (r * (1.001 - 0.47 * u * u + a)))

        for h0, h1, w, m2, a in [
            (3.45, 4.84, 0.577, brass, 0.004),
            (3.55, 4.27, 0.517, ink, 0.024),
            (4.21, 4.81, 0.504, polish, 0.037),
        ]:
            grid(
                9,
                3,
                lambda u, v: panel(
                    w * (u * 2 - 1), h0 + (h1 - h0) * v, a + (0.036 * (1 - v) if h0 > 4 else 0)
                ),
                m2,
            )
        for k in range(-2, 3):
            u = k * 0.275
            decoration.pipe(
                [panel(u, 5.365, 0.019), panel(u, 6.3, 0.019), panel(u, 7.7 - abs(u) * 3, 0.019)],
                [r * 0.029, r * 0.018, 0.001],
                polish,
                6,
            )
        decoration.ball(panel(0, 6.65, 0.042), r * 0.127, lightgold, 9, 5)
        decoration.ball(p - Z * r * 0.265, (0.513 * r, 0.513 * r, 0.81 * r), ivory_key, 14, 8)

    # Rear architectural niche
    B.box((0, 13.97, 4.1), (18, 0.73, 8.2), wood)
    for side in (-1, 1):
        B.box((side * 9.95, 13.95, 8.9), (2.31, 1.57, 17.8), chalk)
        for i in range(2):
            post((side * (8.961 + 0.943 * i), 12.49, 0), 0, 14.06, 0.59)
    B.finish("Chancel", False, True)

    def peak(x):
        return (
            9.3
            + 5.29 * exp(-((x / 1.98) ** 2))
            + 3.49 * exp(-(((abs(x) - 6.4) / 1.22) ** 2))
            + 1.22 * exp(-(((abs(x) - 3.31) / 0.81) ** 2))
        )

    def front(x):
        return 10.163 - 1.225 * exp(-((x / 1.76) ** 2)) - 0.89 * exp(-(((abs(x) - 6.41) / 0.994) ** 2))

    for j in range(51):
        x = (j - 25) * 0.296
        pos = V((x, front(x), 4.663 + 0.239 * cos(x * 1.419)))
        h = peak(x) - pos.z
        m = (pearl, frost, alabaster, pearl, alabaster)[j % 5]
        pipebody(pos, 0.141, h, -Y, polish, m)
        F.ring(pos + h * Z, Z, 0.166, 0.023, polish, 20, 6)
        F.box((x, 11.85, 5.699), (0.302, 1.81, 8.21), walnut)
    for j in range(115):
        x = (j - 57) * 0.14
        h = peak(x) + 0.651
        B.pipe([(x, 10.756, 4.53), (x, 10.756, h)], 0.064, panes[int((x + 8.1) * 1.58) % 12], 9)
        B.ring((x, 10.756, h), Z, 0.072, 0.023, gold, 17, 5)
    rank.finish("Resonators", True, True)
    decoration.finish("Labium")
    B.finish("Cast crystal and voicing lips", False)
    F.finish("Oak soundboard", False, True)
    for j in range(37):
        x = (j - 18) * 0.418
        y = front(x)
        B.box((x, (y + 12.7) * 0.5, 3.667), (0.423, 12.7 - y, 2.04), walnut)
        B.box((x, y - 0.037, 3.66), (0.327, 0.091, 1.49), wood)
        B.box((x, y - 0.098, 3.66), (0.242, 0.072, 1.36), warm)
        for z, h, r, m in [
            (2.81, 0.215, 0.32, wood),
            (4.483, 0.196, 0.36, brass),
            (4.304, 0.055, 0.331, gold),
        ]:
            B.box((x, y - r * 0.49, z), (0.435, r, h), m)
    B.finish("Panelled case", False, True, 0.018)
    for side in [-1, 1]:
        for x in (1.7, 4.72, 7.88):
            p = V((side * x, front(x) + 0.267, 2.71))
            z = peak(x) - 1.89
            B.pipe([p, p + Z * 0.612, p + Z * 1.66, p + Z * z], [0.429, 0.306, 0.241, 0.166], walnut, 17)
            for h in (0.28, 1.64, z - 0.52, z - 0.23):
                B.ring(p + Z * h, Z, 0.283, 0.061, gold, 24)
            B.ball(p + Z * z, (0.294, 0.261, 0.615), gold, 16)
    B.finish("Carved towers", True, True)
    # Sgraffito and radiating bronze fillets under the apse.
    for k in range(3):
        arcline((0, 13.19 - k * 0.084, 8.34), X, 8.16 + k * 0.246, 0.135, ash if k else gold, 108)
    for j in range(75):
        a = j * pi / 74
        d = X * cos(a) + Z * sin(a)
        p = V((0, 13.433, 8.34))
        B.pipe([p + d * 3.34, p + d * 8.138], [0.018, 0.036], gold, 7)
        if j % 3 == 1:
            B.ball(p + d * 7.81, (0.102, 0.047, 0.102), brass, 9, 4)
    B.finish("Sunburst • bronze", True, True)

    # A second rank of smaller coloured flue pipes and a second set of bell mouths
    def wave(x):
        return 6.45 + 2.35 * sin(x * 0.612) ** 2 + 0.507 * cos(1.86 * x) + 0.22 * sin(x * 3)

    for j in range(57):
        x = (j - 28) * 0.246
        z = wave(x)
        p = V((x, front(x) - 0.474, 4.31))
        r = 0.115
        m = panes[round((x + 7) * 1.08 + 1) % 12]
        B.pipe([p + 0.756 * Z, p + Z * (z - 4.31)], r, m, 12)
        rank.pipe([p, p + 0.303 * Z, p + 0.764 * Z], [r * 0.4, r * 0.65, r * 1.062], polish, 12)
        for h in (0.582, 0.727, 0.9, z - 4.31):
            rank.ring(p + h * Z, Z, r, 0.023, gilt, 22, 6)
        decoration.ball(p + Z * (z - 4.21), (0.102, 0.1, 0.178), gold, 12, 6)
        decoration.ball(p + Z * (z - 4.01), 0.046, ivory, 10, 6)
    B.finish("Front • coloured resonators", False)
    rank.finish("Front • tapered bronze", True)
    decoration.finish("Front • caps", True, True)
    for z, r, m in [
        (4.43, 0.143, walnut),
        (4.302, 0.044, inlay),
        (4.632, 0.059, gilt),
        (4.818, 0.022, brass),
    ]:
        B.pipe(trace(lambda t: V(((t - 0.5) * 14, front((t - 0.5) * 14) - 0.63, z)), 190), r, m, 10)
    for j in range(19):
        x = (j - 9) * 0.74
        p = V((x, front(x) - 0.582, 4.53))
        B.ring(p, Y, 0.146, 0.032, inlay, 24)
        B.ball(p, (0.092, 0.106, 0.094), sea, 12)
    B.finish("Gilded footrail")
    # Freestanding console, pedals and organ bench
    for s in (-1, 1):
        B.box((s * 0.961, 6.97, 3.341), (0.186, 1.172, 1.278), walnut)
        B.box((s * 0.961, 6.97, 4.01), (0.229, 1.198, 0.095), gold)
        B.box((s * 0.636, 5.844, 2.985), (0.115, 0.37, 0.558), wood)
    B.box((0, 7.366, 3.44), (1.855, 0.36, 1.47), wood)
    B.box((0, 7.366, 4.165), (2.15, 0.421, 0.081), walnut)
    B.box((0, 7.131, 4.211), (0.991, 0.077, 0.483), walnut)
    B.box((0, 7.064, 4.011), (0.98, 0.128, 0.035), gold)
    B.box((0, 5.844, 3.265), (1.552, 0.509, 0.124), walnut)
    B.box((0, 5.844, 3.344), (1.57, 0.516, 0.111), ebon)
    for j in range(31):
        B.box(((j - 15) * 0.047, 6.457, 2.752), (0.043, 0.541, 0.067), warm)
    for k in range(3):
        for i in range(36):
            x = (i - 17.5) * 0.0418
            B.box((x, 6.554 + k * 0.199, 3.47 + k * 0.157), (0.041, 0.282, 0.076), ivory_key)
            if i % 7 not in (2, 6):
                B.box((x + 0.021, 6.611 + k * 0.199, 3.53 + k * 0.157), (0.023, 0.144, 0.081), ebon)
    B.finish("Console • manuals and pedalboard", False, True, 0.008)
    # Three graduated cornices follow the scalloped ranks. Each pipe is socketed in the case.
    for dz, w, m in [(0, 0.084, polish), (0.198, 0.066, walnut), (0.327, 0.031, gold)]:
        B.pipe(
            trace(
                lambda t: V((15.1 * (t - 0.5), front(15.1 * (t - 0.5)) - 0.194, peak(15.1 * (t - 0.5)) + dz)),
                236,
            ),
            w,
            m,
            10,
        )
        B.pipe(
            trace(
                lambda t: V(
                    (13.92 * (t - 0.5), front(13.92 * (t - 0.5)) - 0.614, wave(13.92 * (t - 0.5)) + dz - 0.02)
                ),
                236,
            ),
            w * 0.635,
            m,
            9,
        )
    for j in range(51):
        x = (j - 25) * 0.296
        p = V((x, front(x), peak(x)))
        B.ring(p - 0.317 * Z, Z, 0.15, 0.023, gilt, 23, 6)
        B.ring(p - 0.436 * Z, Z, 0.148, 0.016, gilt, 23, 6)
        for z in [0.221, 0.498]:
            B.ring(p - Z * z, Z, 0.143, 0.019, inlay, 24, 5)
        B.ball(p + 0.036 * Z, 0.116, polish, 12, 8)
    for side in (-1, 1):
        for x in (1.8, 4.8, 7.53):
            q = V((side * x, front(x) - 0.7, 4.41))
            z = peak(x) - 3.739
            B.pipe([q, q + 0.296 * Z, q + (z - 0.26) * Z, q + z * Z], [0.132, 0.116, 0.093, 0.15], gold, 16)
            for h in (0.312, 1.12, z - 0.333, z - 0.069):
                B.ring(q + h * Z, Z, 0.152, 0.023, brass, 19, 6)
            B.ball(q + Z * (z + 0.225), (0.165, 0.165, 0.287), ivory_key, 16, 10)
        for j in range(5):
            p = V((side * (0.842 + j * 0.081), 6.514 + j * 0.096, 3.613))
            for i in range(4):
                B.ball(p + Z * i * 0.102, 0.033, ivory, 9, 5)
    B.finish("Rounded crowns and gilded shoulders", True, True)

    group("07   /   Lamps and ironwork")

    def lampstand(p, r):
        p = V(p)

        def pp(z):
            return p + Z * (z * r)

        B.pipe(
            [pp(z) for z in (0, 0.076, 0.227, 0.623, 1.12, 1.216, 1.29)],
            [w * r for w in (0.293, 0.312, 0.224, 0.082, 0.107, 0.18, 0.277)],
            brass,
            20,
        )
        prof = [
            (1.262, 0.134),
            (1.343, 0.246),
            (1.57, 0.333),
            (1.82, 0.286),
            (2.072, 0.146),
            (2.16, 0.061),
            (2.172, 0.031),
        ]
        B.skin(
            [
                [pp(z) + V((x * w * r, y * w * r, 0)) for x, y in circ(28)]
                for z, w in prof + [(z, w - 0.025) for z, w in reversed(prof)]
            ],
            alabaster,
        )
        for z, w in [
            (0.147, 0.266),
            (0.708, 0.109),
            (1.16, 0.157),
            (1.289, 0.253),
            (1.446, 0.314),
            (2.039, 0.188),
        ]:
            B.ring(pp(z), Z, w * r, 0.026 * r, gold, 24, 6)
        for x, y in circ(8):
            v = V((x, y, 0))
            B.pipe(
                [
                    pp(h) + v * w * r
                    for h, w in [
                        (1.246, 0.18),
                        (1.36, 0.274),
                        (1.632, 0.346),
                        (1.84, 0.29),
                        (2.04, 0.181),
                        (2.201, 0.024),
                    ]
                ],
                0.013 * r,
                polish,
                6,
            )
        B.ball(pp(2.204), 0.066 * r, polish, 12, 7)
        light("Gas mantle", "POINT", pp(1.65), None, 47 * r * r, (1, 0.486, 0.101), 0.083 * r)

    for side in (-1, 1):
        for j in (0, 18):
            lampstand(tread(j / 18, side), 1 if j == 0 else 0.864)
        for i in range(6):
            p = V((side * 10.14, -17 + 5.25 * i, 6.077))
            lampstand(p, 0.659)
        for j in range(3):
            x = side * (6.98 - j * 0.586)
            lampstand((x, 7.63 + 0.491 * j, 2.71), 0.978 - 0.187 * j)
    B.finish("Alabaster torcheres", True)
    for side in (-1, 1):
        for j in range(18):
            p = tread((j + 0.5) / 18, side) + Z * 0.619
            F.ring(p, X, 0.129, 0.015, gold, 24, 6)
            F.ball(p, 0.031, gold, 8, 5)
        for i in range(6):
            y = -14.375 + 5.25 * i
            for t in range(10):
                a = t * pi / 9
                p = V((side * 11.33, y, 11.31)) + V((-side * 0.474, 2.44 * cos(a), 2.44 * sin(a)))
                F.ball(p, 0.083, gold, 10, 6)
            for j in (-1, 1):
                F.box((side * 14.68, y + j * 0.61, 1.33), (0.114, 0.843, 0.734), walnut)
                F.box((side * 14.68, y + j * 0.61, 2.13), (0.104, 0.753, 0.413), walnut)
                F.ball((side * 14.53, y + j * 0.178, 1.21), 0.091, gilt, 12, 8)
    F.finish("Door panels and tracery")
    group("08   /   Stalls")
    velvet = material("Petrol velvet", (0.019, 0.129, 0.144), 0.643, 0)
    velvet.node_tree.nodes.get("Principled BSDF").inputs["Sheen Weight"].default_value = 0.32
    for side in (-1, 1):
        for row in range(9):
            for seat in range(10):
                x = side * (2.11 + 0.768 * seat)
                t = x / 30
                p = V((x, -8.48 - 1.16 * row + x * x * 0.015, 0.0))
                u, v, w = frame(t)
                for sign in (-1, 1):
                    a = p + u * (sign * 0.348)
                    girder(a, a + Z * 0.631, 0.065, wood)
                    F.box(a + Z * 0.645, (0.086, 0.531, 0.068), walnut, (u, v, w))
                F.box(p + Z * 0.431, (0.672, 0.518, 0.168), velvet, (u, v, w))
                p = p - v * 0.264
                d = Z - v * 0.18
                B.skin(
                    [
                        [p + d * h + u * (x * r) + v * (y * 0.055 + 0.063 * x * x) for x, y in circ(22)]
                        for h, r in [
                            (0.341, 0.271),
                            (0.607, 0.336),
                            (0.933, 0.339),
                            (1.026, 0.333),
                            (1.064, 0.307),
                            (1.092, 0.258),
                            (1.109, 0.196),
                            (1.12, 0.103),
                            (1.123, 0.009),
                        ]
                    ],
                    walnut,
                )
                B.skin(
                    [
                        [
                            p + d * h - v * 0.029 + u * (x * r) + v * (y * 0.063 + 0.063 * x * x)
                            for x, y in circ(20)
                        ]
                        for h, r in [
                            (0.548, 0.261),
                            (0.918, 0.297),
                            (0.998, 0.281),
                            (1.036, 0.241),
                            (1.054, 0.143),
                            (1.066, 0.015),
                        ]
                    ],
                    velvet,
                )
                F.box(p + d * 0.856 - v * 0.118, (0.103, 0.01, 0.05), gilt, (u, v, w))
    B.finish("Walnut chairs • curved backs", True, True)
    F.finish("Stalls • armrests", False, True, 0.027)
    for i in range(3):
        B.pipe(
            trace(lambda t: V((-10 + 20 * t, -4.92 - 0.116 * i + 2.34 * (2 * t - 1) ** 2, 0.005)), 102),
            0.027 if i == 0 else 0.012,
            brass if i > 0 else inlay,
            7,
        )
    B.finish("Inlaid brass • apron")
    # Narrow cover mouldings and brass studs keep the aisle edges readable.
    for side in (-1, 1):
        for j in range(18):
            p = tread((j + 0.51) / 18, side * 0.942) + Z * (2.705 * 0.49 / 18 + 0.003)
            B.ring(p, Z, 0.074, 0.009, inlay, 22, 5)
            B.ball(p, (0.032, 0.032, 0.008), inlay, 8, 4)
        for j in range(6):
            p = V((side * 14.578, j * 5.25 - 14.375, 3.46))
            for delta in (-1, 1):
                B.pipe([p + Y * 0.47 * delta, p + Y * 0.47 * delta - X * 0.29 * side], 0.028, gold)
            B.pipe([p - Y * 0.68 - X * 0.28 * side, p + Y * 0.68 - X * 0.28 * side], 0.089, alabaster, 21)
            B.pipe(
                [p - Y * 0.81 - X * 0.28 * side + Z * 0.083, p + Y * 0.81 - X * 0.28 * side + Z * 0.083],
                0.067,
                brass,
                14,
            )
            light("Aisle lantern", "POINT", p - X * 0.375 * side, None, 25, (1, 0.51, 0.219), 0.246)
    B.finish("Aisle lights and inlaid rosettes", True, True)

    group("09   /   Early concert")
    mist((0, -1, 27), (29, 28, 60), 0.00531, (0.752, 0.82, 0.972, 1), 0.451)
    focus = spot(
        "Refracted noon", (-2.7, -6.61, 54), (0.71, -1.21, 0), 1820000, (1, 0.982, 0.922), 0.066, 30, 0.334
    )
    focus.data.cycles.is_caustics_light = True
    for side in [-1, 1]:
        for i in range(6):
            y = -14.375 + 5.25 * i
            area(
                "Skylight",
                (side * 16.29, y, 10.52),
                (0, y, 4),
                614 if side == 1 else 840,
                (0.539, 0.78, 1),
                4.3,
            )
    area("Recital lights", (3.37, 1.93, 15.25), (0, 10, 7), 960, (1, 0.832, 0.596), 5.41)
    light("Afternoon", "SUN", (-30, 16, 14), (0, 0, 0), 8.7, (1, 0.794, 0.491), 0.022)
    for i, (y, z, size, en) in enumerate(
        [
            (6.12, 11.94, 11, 401000),
            (6.87, 12.24, 4, 298000),
            (7.58, 11.9, 5, 250000),
            (5.5, 11.24, 3.7, 159000),
            (1.32, 12.01, 10, 118000),
            (1.96, 11.04, 5, 170000),
        ]
    ):
        spot(
            "Clerestory %02d" % i,
            (-11.94, y + 0.68, z + 0.57),
            (2.74, y - 7.89, z - 11.2),
            en,
            (1, 0.868, 0.674),
            0.102,
            size,
            0.645,
        )
    for i in [-1, 1]:
        area("Console backlight", (i * 4.45, 10.62, 7.51), (i * 4.45, 9, 8), 334, (1, 0.524, 0.156), 3.63)
    area("Toplight", (1, 4.84, 26.13), (0, 2, 15), 9850, (0.48, 0.697, 1), 12)

    hero = S.camera
    hero.name = "01 • Harmonia"
    group("10   /   Architectural views")
    for title, p, target, lens, shift in [
        ("02 • Gallery", (-9.22, -9.63, 7.12), (2.17, 5.23, 7.12), 21.24, -0.019),
        ("03 • Side aisle", (5.897, -14.919, 3.06), (-1.041, 7.76, 3.06), 24.051, 0.116),
        ("04 • Recital", (-4.66, -6.72, 2.17), (1.03, 1.53, 2.17), 26.116, 0.091),
    ]:
        cam = obj(title, bpy.data.cameras.new(title), p)
        cam.data.lens = lens
        cam.data.shift_y = shift
        cam.data.clip_end = 240
        cam.data.passepartout_alpha = 1
        facing(cam, target)
    S.camera = next(o for o in S.objects if o.type == "CAMERA" and o.name.startswith(args.camera + " "))

    for screen in bpy.data.screens:
        for v in screen.areas:
            if v.type == "VIEW_3D":
                v.spaces.active.region_3d.view_perspective = "CAMERA"
                v.spaces.active.overlay.show_overlays = False
                v.spaces.active.shading.color_type = "MATERIAL"
                v.spaces.active.region_3d.view_camera_zoom = 7
    develop(S)
    print("Compiled", len(S.objects), "objects", sum(len(m.polygons) for m in bpy.data.meshes), "polygons")
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "scene.blend"), compress=True)


if __name__ == "__main__":
    main()
