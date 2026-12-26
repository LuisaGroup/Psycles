"""Regression for Cycles-style point/corner/face geometry domains."""

from __future__ import annotations

import array
import io
import json
import pathlib
import runpy
import struct
import subprocess
import sys
import tempfile

import bpy
import numpy as np


def _clear_scene() -> None:
    for datablocks in (
        bpy.data.objects,
        bpy.data.materials,
        bpy.data.meshes,
    ):
        for datablock in tuple(datablocks):
            datablocks.remove(datablock, do_unlink=True)


def _read_section(
    path: pathlib.Path,
    section: dict[str, int],
) -> bytes:
    with path.open("rb") as stream:
        stream.seek(int(section["offset"]))
        return stream.read(int(section["bytes"]))


def _check_geometry_sections() -> None:
    from psycles._export.geometry import write_array, write_ndarray

    # Native arrays and non-contiguous, explicitly big-endian NumPy inputs
    # must both use the little-endian scene layout without modifying callers.
    native = array.array("f", [1.5, -2.5])
    swapped = np.array([[1, 2, 3], [4, 5, 6]], dtype=">u4")[:, ::2]
    stream = io.BytesIO()
    stream.write(b"geo")
    sections = [
        write_array(stream, native),
        write_array(stream, swapped),
        write_ndarray(stream, np.empty((0, 3), dtype=np.float32)),
    ]
    if sections != [
        {"offset": 3, "bytes": 8},
        {"offset": 11, "bytes": 16},
        {"offset": 27, "bytes": 0},
    ] or stream.getvalue() != b"geo" + struct.pack("<ffIIII", 1.5, -2.5, 1, 3, 4, 6):
        raise AssertionError("geometry section offsets or little-endian bytes changed")
    if native.tolist() != [1.5, -2.5] or swapped.tolist() != [[1, 3], [4, 6]]:
        raise AssertionError("geometry serialization modified the source arrays")

    class ShortWrite(io.BytesIO):
        def write(self, payload):
            return super().write(payload[:-1])

    try:
        write_array(ShortWrite(), swapped)
    except OSError as error:
        if "short geometry write" not in str(error):
            raise
    else:
        raise AssertionError("geometry writer accepted an incomplete section")


def _check_memory_mesh(obj, reference, binary: bytes) -> None:
    from psycles import scene_cache
    from psycles._export.geometry import extract_mesh_geometry
    from psycles._export.scene import SceneExport

    # File and memory layouts place sections in different orders and may
    # alias the active UV span. Compare the bytes addressed by each field.
    def decoded(value, buf, prefix):
        if isinstance(value, list):
            return [decoded(item, buf, prefix) for item in value]
        if not isinstance(value, dict):
            return value
        if "offset" in value and "bytes" in value:
            start = value["offset"]
            end = start + value["bytes"]
            if not prefix <= start <= end <= len(buf):
                raise AssertionError(f"Invalid rebased section {value} in {len(buf)} bytes")
            return buf[start:end]
        return {
            name: decoded(item, buf, prefix) for name, item in value.items()
            if name != "tangents" or item is not None
        }

    scene = bpy.context.scene
    graph = bpy.context.evaluated_depsgraph_get()
    records = SceneExport(scene, bpy.context.view_layer, graph, compile_scripts=False)
    cache = scene_cache.MeshExtractionCache()
    for offset in (8, 156, 32):
        cache.prepare_for_scene(scene)
        stream = io.BytesIO()
        stream.write(b"X" * offset)
        actual = extract_mesh_geometry(
            obj, graph, stream, records.rec709_to_rgb, is_viewport=True,
            requests=records.requests, mesh_cache=cache, material_name=records.material_name,
            scene=scene,
        )
        if actual is None:
            raise AssertionError("No mesh returned by interactive extraction")
        buf = stream.getvalue()
        for field in (
            "positions", "indices", "normal_domain", "normals", "triangle_smooth",
            "triangle_material_slots", "generated", "generated_transform", "uv",
            "uv_layers", "color_attributes", "default_color_attribute",
            "pointiness_source", "island_edges", "generic_attributes",
        ):
            if decoded(actual[field], buf, offset) != decoded(reference[field], binary, 8):
                raise AssertionError(f"Interactive {field} differs at stream offset {offset}")
    if cache.stats()[:3] != (2, 1, 1):
        raise AssertionError(f"Unexpected mesh reuse counts: {cache.stats()}")

    # A link edit changes the demanded attribute without changing the material
    # name or mesh pointer. Reuse the same cache at a nonzero stream offset.
    node = obj.data.materials[0].node_tree.nodes["Point Energy"]
    try:
        node.attribute_name = "Alternate Energy"
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        updated = SceneExport(scene, bpy.context.view_layer, graph, compile_scripts=False)
        stream = io.BytesIO()
        stream.write(b"prefix00")
        changed = extract_mesh_geometry(
            obj, graph, stream, updated.rec709_to_rgb, is_viewport=True,
            requests=updated.requests, mesh_cache=cache, material_name=updated.material_name,
            scene=scene,
        )
        attrs = {a["name"]: a for a in changed["generic_attributes"]}
        assert "Point Energy" not in attrs
        values = decoded(attrs["Alternate Energy"]["values"], stream.getvalue(), 8)
        assert struct.unpack("<4f", values) == (9.0, 8.0, 7.0, 6.0)
    finally:
        node.attribute_name = "Point Energy"
        bpy.context.view_layer.update()


def _main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(args) not in (1, 2):
        raise SystemExit(
            "expected exporter path (and optional inspector path) after '--'"
        )
    exporter = pathlib.Path(args[0]).resolve()
    inspector = pathlib.Path(args[1]).resolve() if len(args) == 2 else None

    _clear_scene()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.use_light_tree = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    camera_data = bpy.data.cameras.new("Domain Camera")
    camera = bpy.data.objects.new("Domain Camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera

    mesh = bpy.data.meshes.new("Domain Mesh")
    positions = (
        (-1.0, -1.0, 0.0),
        (1.0, -1.0, 0.0),
        (1.0, 1.0, 0.0),
        (-1.0, 1.0, 0.0),
    )
    mesh.from_pydata(positions, (), ((0, 1, 2, 3),))
    mesh.polygons[0].use_smooth = True

    uv = mesh.uv_layers.new(name="Domain UV")
    for index, value in enumerate(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    ):
        uv.data[index].uv = value
    edit_uv = mesh.uv_layers.new(name="Editing UV")
    for index, value in enumerate(
        ((9.0, 3.0), (8.0, 3.0), (8.0, 4.0), (9.0, 4.0))
    ):
        edit_uv.data[index].uv = value
    # Cycles' default Texture Coordinate UV follows the render/default map,
    # not the UV layer selected for editing in Blender's UI.
    mesh.uv_layers.active = edit_uv
    uv = mesh.uv_layers["Domain UV"]
    uv.active_render = True
    if mesh.uv_layers.active != edit_uv or not uv.active_render:
        raise AssertionError(
            "multi-UV regression setup did not separate editing and "
            "render/default UV maps"
        )

    point_color = mesh.color_attributes.new(
        name="Point Color",
        type="FLOAT_COLOR",
        domain="POINT",
    )
    for index, value in enumerate(
        (
            (1.0, 0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0, 1.0),
            (0.0, 0.0, 1.0, 1.0),
            (1.0, 1.0, 1.0, 1.0),
        )
    ):
        point_color.data[index].color = value

    corner_color = mesh.color_attributes.new(
        name="Corner Color",
        type="FLOAT_COLOR",
        domain="CORNER",
    )
    for index, value in enumerate(
        (
            (0.1, 0.2, 0.3, 1.0),
            (0.4, 0.5, 0.6, 1.0),
            (0.7, 0.8, 0.9, 1.0),
            (0.2, 0.4, 0.6, 1.0),
        )
    ):
        corner_color.data[index].color = value

    corner_byte_color = mesh.color_attributes.new(
        name="Corner Byte Color",
        type="BYTE_COLOR",
        domain="CORNER",
    )
    mesh.color_attributes.default_color_name = corner_byte_color.name
    for index, value in enumerate(
        (
            (0.15, 0.45, 0.90, 0.35),
            (0.80, 0.10, 0.30, 0.55),
            (0.05, 0.65, 0.20, 0.75),
            (0.95, 0.25, 0.50, 1.00),
        )
    ):
        corner_byte_color.data[index].color = value
    byte_rec709_linear = tuple(
        tuple(float(component) for component in item.color)
        for item in corner_byte_color.data
    )
    byte_storage = tuple(
        tuple(
            max(0, min(255, int(float(component) * 255.0 + 0.5)))
            for component in item.color_srgb
        )
        for item in corner_byte_color.data
    )

    for name, domain, values in (
        ("Point Energy", "POINT", [-0.25, 0.5, 1.75, 6.0]),
        ("Alternate Energy", "POINT", [9.0, 8.0, 7.0, 6.0]),
        ("Corner Energy", "CORNER", [1.0, 2.0, 3.0, 4.0]),
        ("Face Energy", "FACE", [2.25]),
    ):
        attr = mesh.attributes.new(name, "FLOAT", domain)
        attr.data.foreach_set("value", np.array(values, dtype=np.float32))

    material = bpy.data.materials.new("Domain Material")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    attribute = tree.nodes.new("ShaderNodeAttribute")
    attribute.name = "Cycles Attribute Contract"
    attribute.attribute_type = "GEOMETRY"
    attribute.attribute_name = "Corner Color"
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.name = "Color Vector Factor Consumer"
    tree.links.new(attribute.outputs[0], mix.inputs[1])
    tree.links.new(attribute.outputs[1], mix.inputs[2])
    tree.links.new(attribute.outputs[2], mix.inputs[0])
    alpha = tree.nodes.new("ShaderNodeMath")
    alpha.name = "Alpha Consumer"
    alpha.operation = "ADD"
    alpha.inputs[1].default_value = 1.0
    tree.links.new(attribute.outputs[3], alpha.inputs[0])
    emission = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(mix.outputs[0], emission.inputs[0])
    strength = alpha.outputs[0]
    for name in ("Point Energy", "Corner Energy", "Face Energy"):
        scalar = tree.nodes.new("ShaderNodeAttribute")
        scalar.name = name
        scalar.attribute_name = name
        add = tree.nodes.new("ShaderNodeMath")
        add.operation = "ADD"
        tree.links.new(strength, add.inputs[0])
        tree.links.new(scalar.outputs[2], add.inputs[1])
        strength = add.outputs[0]
    tree.links.new(strength, emission.inputs[1])
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(emission.outputs[0], output.inputs[0])
    mesh.materials.append(material)
    obj = bpy.data.objects.new("Domain Object", mesh)
    scene.collection.objects.link(obj)
    mesh.update()
    mesh.calc_loop_triangles()
    emitted_corner_indices = tuple(
        loop_index
        for triangle in mesh.loop_triangles
        for loop_index in triangle.loops
    )
    texspace_location = tuple(float(value) for value in mesh.texspace_location)
    texspace_size = tuple(float(value) for value in mesh.texspace_size)
    generated_scale = tuple(
        0.5 / value if value != 0.0 else 0.0
        for value in texspace_size
    )
    generated_offset = tuple(
        0.5 - texspace_location[axis] * generated_scale[axis]
        for axis in range(3)
    )
    expected_generated_transform = (
        generated_scale[0],
        0.0,
        0.0,
        0.0,
        0.0,
        generated_scale[1],
        0.0,
        0.0,
        0.0,
        0.0,
        generated_scale[2],
        0.0,
        generated_offset[0],
        generated_offset[1],
        generated_offset[2],
        1.0,
    )

    with tempfile.TemporaryDirectory(
        prefix="psycles-blender-attribute-domains-"
    ) as temporary:
        output = pathlib.Path(temporary)
        old_argv = sys.argv
        try:
            sys.argv = [str(exporter), "--", str(output)]
            runpy.run_path(str(exporter), run_name="__main__")
        finally:
            sys.argv = old_argv

        _check_geometry_sections()
        scene = json.loads(
            (output / "scene.json").read_text(encoding="utf-8")
        )
        if scene["schema"] != "psycles.blender-scene.v2":
            raise AssertionError(
                f"unexpected scene schema: {scene['schema']}"
            )
        geometry_path = output / "geometry.bin"
        with geometry_path.open("rb") as stream:
            if stream.read(8) != b"PSYGEO2\0":
                raise AssertionError("geometry v2 magic is missing")

        geometry = scene["geometries"][0]
        generic = {a["name"]: a for a in geometry["generic_attributes"]}
        assert set(generic) == {"Point Energy", "Corner Energy", "Face Energy"}
        for name, domain, values in (
            ("Point Energy", "POINT", [-0.25, 0.5, 1.75, 6.0]),
            ("Corner Energy", "CORNER", [1.0 + i for i in emitted_corner_indices]),
            ("Face Energy", "FACE", [2.25, 2.25]),
        ):
            attr = generic[name]
            assert attr["type"] == "FLOAT" and attr["domain"] == domain
            np.testing.assert_array_equal(
                np.frombuffer(_read_section(geometry_path, attr["values"]), dtype="<f4"),
                values,
            )
        _check_memory_mesh(obj, geometry, geometry_path.read_bytes())
        expected_counts = {
            "point_count": 4,
            "corner_count": 6,
            "triangle_count": 2,
        }
        for key, expected in expected_counts.items():
            if int(geometry[key]) != expected:
                raise AssertionError(
                    f"{key}={geometry[key]}, expected {expected}"
                )
        expected_sections = {
            "positions": 4 * 3 * 4,
            "normals": 4 * 3 * 4,
            "uv": 6 * 2 * 4,
            "generated": 4 * 3 * 4,
            "indices": 6 * 4,
        }
        for name, expected in expected_sections.items():
            actual = int(geometry[name]["bytes"])
            if actual != expected:
                raise AssertionError(
                    f"{name} has {actual} bytes, expected {expected}"
                )
        if (
            geometry["normal_domain"] != "POINT"
            or geometry["uv_domain"] != "CORNER"
            or geometry["uv_tangent_domain"] != "CORNER"
            or geometry["generated_domain"] != "POINT"
        ):
            raise AssertionError(
                "primary attribute domains do not match Cycles layout"
            )
        if geometry.get("uv") is None:
            raise AssertionError("real render UV section is missing")
        actual_generated_transform = tuple(
            float(value)
            for value in geometry["generated_transform"]
        )
        if len(actual_generated_transform) != 16 or any(
            abs(actual - expected) > 1.0e-7
            for actual, expected in zip(
                actual_generated_transform,
                expected_generated_transform,
            )
        ):
            raise AssertionError(
                "volume Generated transform does not match Blender "
                f"texspace: {actual_generated_transform}, expected "
                f"{expected_generated_transform}"
            )
        generated_values = struct.unpack(
            "<12f",
            _read_section(geometry_path, geometry["generated"]),
        )
        for point_index, position in enumerate(positions):
            expected_generated = tuple(
                position[axis] * generated_scale[axis]
                + generated_offset[axis]
                for axis in range(3)
            )
            actual_generated = generated_values[
                point_index * 3 : point_index * 3 + 3
            ]
            if any(
                abs(actual - expected) > 1.0e-6
                for actual, expected in zip(
                    actual_generated,
                    expected_generated,
                )
            ):
                raise AssertionError(
                    "surface Generated values and volume transform "
                    f"diverged at point {point_index}: "
                    f"{actual_generated}, expected {expected_generated}"
                )

        indices = struct.unpack(
            "<6I",
            _read_section(geometry_path, geometry["indices"]),
        )
        if max(indices) >= 4 or set(indices) != {0, 1, 2, 3}:
            raise AssertionError(
                f"triangles do not reference shared points: {indices}"
            )

        uv_layers = {
            layer["name"]: layer
            for layer in geometry["uv_layers"]
        }
        if uv_layers["Domain UV"]["domain"] != "CORNER":
            raise AssertionError("UV layer lost its corner domain")
        primary_uv = _read_section(geometry_path, geometry["uv"])
        render_uv = _read_section(
            geometry_path,
            uv_layers["Domain UV"]["values"],
        )
        editing_uv = _read_section(
            geometry_path,
            uv_layers["Editing UV"]["values"],
        )
        if primary_uv != render_uv:
            raise AssertionError(
                "default Texture Coordinate UV did not use Blender's "
                "render/default UV map"
            )
        if primary_uv == editing_uv:
            raise AssertionError(
                "default Texture Coordinate UV incorrectly followed the "
                "UI/editing-active UV map"
            )
        # The current exporter transmits the actual UVs and the renderer
        # generates only requested frames. No zero-filled tangent streams.
        if geometry.get("uv_tangents") is not None or any(
            layer.get("tangents") is not None for layer in uv_layers.values()
        ):
            raise AssertionError("unexpected tangents in a UV-only bundle")
        colors = {
            attribute["name"]: attribute
            for attribute in geometry["color_attributes"]
        }
        if (
            colors["Point Color"]["domain"] != "POINT"
            or colors["Point Color"]["values"]["bytes"] != 4 * 4 * 4
        ):
            raise AssertionError("point color domain was flattened")
        if (
            colors["Corner Color"]["domain"] != "CORNER"
            or colors["Corner Color"]["values"]["bytes"] != 6 * 4 * 4
        ):
            raise AssertionError("corner color domain has invalid extent")
        if (
            colors["Corner Byte Color"]["domain"] != "CORNER"
            or colors["Corner Byte Color"]["data_type"] != "BYTE_COLOR"
            or colors["Corner Byte Color"]["values"]["bytes"]
            != 6 * 4 * 4
            or colors["Corner Byte Color"]["byte_values"]["bytes"]
            != 6 * 4
        ):
            raise AssertionError("corner byte-color contract is invalid")
        if geometry.get("default_color_attribute") != "Corner Byte Color":
            raise AssertionError(
                "Cycles default vertex-color identity was not preserved"
            )
        expected_byte_storage = bytes(
            component
            for corner in emitted_corner_indices
            for component in byte_storage[corner]
        )
        raw_byte_values = _read_section(
            geometry_path,
            colors["Corner Byte Color"]["byte_values"],
        )
        if raw_byte_values != expected_byte_storage:
            raise AssertionError(
                "Cycles CORNER/BYTE_COLOR uchar4 storage changed: "
                f"{tuple(raw_byte_values)}"
            )
        rec709_to_rgb = scene["render"]["color_management"][
            "shader_transforms"
        ]["rec709_to_rgb"]
        expected_byte_scene_linear = tuple(
            tuple(
                sum(
                    float(row[channel]) * byte_rec709_linear[corner][channel]
                    for channel in range(3)
                )
                for row in rec709_to_rgb
            ) + (byte_rec709_linear[corner][3],)
            for corner in emitted_corner_indices
        )
        byte_values = struct.unpack(
            "<24f",
            _read_section(
                geometry_path,
                colors["Corner Byte Color"]["values"],
            ),
        )
        for corner in range(6):
            actual = byte_values[corner * 4 : corner * 4 + 4]
            if any(
                abs(component - expected) > 5.0e-7
                for component, expected in zip(
                    actual,
                    expected_byte_scene_linear[corner],
                )
            ):
                raise AssertionError(
                    "Cycles CORNER/BYTE_COLOR Rec.709 conversion was lost: "
                    f"{actual}, expected {expected_byte_scene_linear[corner]}"
                )
        if inspector is not None:
            inspected = subprocess.run(
                [
                    str(inspector),
                    str(output),
                    "Domain Material",
                    "--require-generated-transform",
                    "--require-default-cycles-byte-color",
                    "--require-deferred-tangents",
                ],
                check=False,
                text=True,
                capture_output=True,
            )
            if inspected.returncode != 0:
                raise AssertionError(
                    "C++ compact-geometry import failed:\n"
                    f"{inspected.stdout}\n{inspected.stderr}"
                )
            if "node type 'ATTRIBUTE'" in inspected.stderr:
                raise AssertionError(
                    "Cycles Attribute outputs fell back during typed lowering:\n"
                    f"{inspected.stderr}"
                )

        # Older v2 bundles can carry the Blender frames. Exercise both the
        # primary stream and named layers with opposite handedness.
        with geometry_path.open("ab") as stream:
            for name, layer in uv_layers.items():
                mesh.calc_tangents(uvmap=name)
                frame = b"".join(
                    struct.pack("<4f", *mesh.loops[i].tangent, mesh.loops[i].bitangent_sign)
                    for i in emitted_corner_indices
                )
                mesh.free_tangents()
                if len(frame) != 6 * 4 * 4:
                    raise AssertionError("invalid corner frame size")
                layer["tangents"] = {"offset": stream.tell(), "bytes": len(frame)}
                stream.write(frame)
        render_uv = next(layer.name for layer in mesh.uv_layers if layer.active_render)
        geometry["uv_tangents"] = uv_layers[render_uv]["tangents"]
        primary_tangents = _read_section(geometry_path, geometry["uv_tangents"])
        if primary_tangents != _read_section(geometry_path, uv_layers["Domain UV"]["tangents"]):
            raise AssertionError("primary tangent did not follow the render UV")
        if primary_tangents == _read_section(geometry_path, uv_layers["Editing UV"]["tangents"]):
            raise AssertionError("editing and render tangent frames must differ")
        (output / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
        if inspector is not None:
            subprocess.run(
                [str(inspector), str(output), "Domain Material", "--require-serialized-tangents"],
                check=True,
            )

    while mesh.uv_layers:
        mesh.uv_layers.remove(mesh.uv_layers[0])
    mesh.update()
    for authored in (False, True):
        if authored:
            layer = mesh.uv_layers.new(name="Domain UV", do_init=False)
            layer.active_render = True
            for item in layer.data:
                item.uv = (0.0, 0.0)
            mesh.update()
        with tempfile.TemporaryDirectory(prefix="psycles-uv-presence-") as temporary:
            output = pathlib.Path(temporary)
            old_argv = sys.argv
            try:
                sys.argv = [str(exporter), "--", str(output)]
                runpy.run_path(str(exporter), run_name="__main__")
            finally:
                sys.argv = old_argv
            exported = json.loads((output / "scene.json").read_text(encoding="utf-8"))
            geometry = exported["geometries"][0]
            if authored:
                section = geometry["uv"]
                if section != geometry["uv_layers"][0]["values"]:
                    raise AssertionError("primary UV must share the named storage")
                if _read_section(output / "geometry.bin", section) != bytes(6 * 2 * 4):
                    raise AssertionError("authored zero UV coordinates were lost")
            elif geometry["uv"] is not None or geometry["uv_layers"]:
                raise AssertionError("absent UV exported a placeholder layer")
            if inspector is not None:
                check = "--require-zero-uv" if authored else "--require-no-uv"
                subprocess.run([str(inspector), str(output), "Domain Material", check], check=True)

    print("Psycles Blender attribute-domain regression passed")


if __name__ == "__main__":
    _main()
