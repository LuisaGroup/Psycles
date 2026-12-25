"""Evaluate Blender meshes, native curves and particle hair and write their geometry sections."""

from __future__ import annotations

import array
import copy
import io
import sys
from typing import Any

import numpy as np

from . import hashing
from .attributes import (
    GeometryRequests,
    extract_generic_mesh_attributes,
    resolved_material_slots,
)
from .manifest import MaterialNames
from .mesh import TriangleMesh, triangulated_mesh
from .particle_hair import (
    cycles_particle_hair_color as _cycles_particle_hair_color,
    cycles_particle_hair_color_value as _cycles_particle_hair_color_value,
    cycles_particle_hair_positions as _cycles_particle_hair_positions,
    cycles_particle_hair_uv as _cycles_particle_hair_uv,
    cycles_shape_radius as _cycles_shape_radius,
    particle_hair_systems as _particle_hair_systems,
)


_CURVE_SHAPES = {"RIBBONS": "RIBBON", "THICK": "THICK", "THICK_LINEAR": "THICK_LINEAR"}


def _cycles_uint_to_float(value: int) -> float:
    return float(hashing.u32(value)) / float(hashing.UINT32_MASK)


def _write_section(stream: Any, values: Any) -> dict[str, int]:
    # array.tofile can bypass a buffered stream in Blender. Write every
    # section through that stream so its offsets match the physical bytes.
    offset = stream.tell()
    payload = memoryview(values).cast("B")
    written = stream.write(payload)
    if written != len(payload):
        raise OSError(
            f"short geometry write: expected {len(payload)} bytes, wrote {written}"
        )
    return {"offset": offset, "bytes": written}


def write_ndarray(stream: Any, values: np.ndarray[Any, Any]) -> dict[str, int]:
    contiguous = np.ascontiguousarray(values, dtype=values.dtype.newbyteorder("<"))
    return _write_section(stream, contiguous.reshape(-1))


def write_array(stream: Any, values: array.array[Any] | np.ndarray[Any, Any]) -> dict[str, int]:
    if isinstance(values, np.ndarray):
        return write_ndarray(stream, values)
    if sys.byteorder != "little" and values.itemsize > 1:
        values = values[:]
        values.byteswap()
    return _write_section(stream, values)


def _rebase_section(section: dict[str, int] | None, delta: int) -> None:
    if section is not None:
        section["offset"] += delta


def rebase_geometry_sections(mesh_dict: dict[str, Any], base_offset: int) -> dict[str, Any]:
    if base_offset != 0:
        for key in (
            "positions",
            "normals",
            "uv",
            "uv_tangents",
            "generated",
            "indices",
            "triangle_material_slots",
            "triangle_smooth",
            "triangle_random_per_island",
        ):
            _rebase_section(mesh_dict.get(key), base_offset)
        psrc = mesh_dict.get("pointiness_source")
        if psrc is not None:
            _rebase_section(psrc.get("point_normals"), base_offset)
            _rebase_section(psrc.get("edges"), base_offset)
        iedges = mesh_dict.get("island_edges")
        if iedges is not None:
            _rebase_section(iedges.get("edges"), base_offset)
        for layer in mesh_dict.get("uv_layers", ()):
            _rebase_section(layer.get("values"), base_offset)
            _rebase_section(layer.get("tangents"), base_offset)
        for attr in mesh_dict.get("color_attributes", ()):
            _rebase_section(attr.get("values"), base_offset)
            _rebase_section(attr.get("byte_values"), base_offset)
        for attr in mesh_dict.get("generic_attributes", ()):
            _rebase_section(attr.get("values"), base_offset)
    return mesh_dict


def geometry_cache_key(
    evaluated_obj: Any,
    original: Any,
    scene: Any,
    is_instance: bool,
    *,
    is_viewport: bool = False,
) -> tuple[Any, ...]:
    # Reusing an evaluated mesh is only safe when Blender reports that the
    # render geometry is identical to the source Mesh datablock and material
    # bindings match. Geometry Nodes / curve / grease pencil instances carry
    # evaluated Mesh datablocks directly on `evaluated_obj.data`.
    mesh_data = (
        evaluated_obj.data
        if evaluated_obj.type == "MESH"
        else None
    )
    material_slots = tuple(
        mat.as_pointer() if mat is not None else 0
        for mat in resolved_material_slots(evaluated_obj, mesh_data)
    )
    if (
        not is_instance
        and original.type == "MESH"
        and original.data is not None
        and not original.is_modified(scene, "PREVIEW" if is_viewport else "RENDER")
    ):
        return ("mesh", original.data.as_pointer(), material_slots)
    if is_instance and mesh_data is not None:
        return (
            "inst_mesh",
            mesh_data.as_pointer(),
            material_slots,
            uses_adaptive_subdivision(original, is_viewport),
        )
    return (
        "object",
        original.as_pointer(),
        evaluated_obj.data.as_pointer() if evaluated_obj.data is not None else 0,
        material_slots,
    )


def uses_adaptive_subdivision(
    obj: Any,
    is_viewport: bool = False,
) -> bool:
    modifiers = list(obj.modifiers)
    if not modifiers:
        return False
    modifier = modifiers[-1]
    enabled = modifier.show_viewport if is_viewport else modifier.show_render
    return bool(
        modifier.type == "SUBSURF"
        and enabled
        and getattr(modifier, "use_adaptive_subdivision", False)
    )


def write_mesh_colors(
    stream: Any, data: TriangleMesh, rec709_to_rgb: Any
) -> list[dict[str, Any]]:
    return [
        {
            "name": layer.name,
            "domain": layer.domain,
            "data_type": layer.data_type,
            "values": write_ndarray(stream, values),
            "byte_values": write_ndarray(stream, packed) if packed is not None else None,
        }
        for layer, values, packed in data.colors(rec709_to_rgb)
    ]


def write_evaluated_mesh(
    evaluated: Any,
    obj: Any,
    depsgraph: Any,
    stream: Any,
    rec709_to_rgb: tuple[tuple[float, float, float], ...],
    *,
    material_name: MaterialNames,
    requests: GeometryRequests,
    is_viewport: bool = False,
    required: tuple[frozenset[str], frozenset[str]] | None = None,
) -> dict[str, Any] | None:
    """Write the same triangulation, shading inputs and attribute domains for both exporters."""
    with triangulated_mesh(evaluated, depsgraph) as mesh:
        if mesh is None:
            return None
        slots = resolved_material_slots(evaluated, mesh)
        names, uv_names = required if required is not None else requests.named(slots)
        needs_pointiness = any(requests.uses_pointiness(mat) for mat in slots)
        data = TriangleMesh(mesh, pointiness=needs_pointiness)
        positions_sec = write_ndarray(stream, data.positions)
        normals_sec = write_ndarray(stream, data.normals)
        generated_sec = write_ndarray(stream, data.generated)
        edges_sec = write_ndarray(stream, data.edges)
        indices_sec = write_ndarray(stream, data.indices)
        materials_sec = write_ndarray(stream, data.materials)
        smooth_sec = write_ndarray(stream, data.smooth)

        pointiness_source = None
        if needs_pointiness:
            assert data.point_normals is not None
            pointiness_source = {
                "point_normals": write_ndarray(stream, data.point_normals),
                "edge_count": data.edge_count,
                "edges": dict(edges_sec),
            }

        default_uv_name = data.default_uv_name
        uv_sections = {
            name: write_ndarray(stream, uv)
            for name, uv in data.uv_layers(uv_names)
        }
        default_uv_available = default_uv_name in uv_sections
        if default_uv_available and default_uv_name is not None:
            uv_sec = dict(uv_sections[default_uv_name])
        else:
            uv_sec = write_ndarray(
                stream, np.zeros((data.corner_count, 2), dtype=np.float32)
            )

        excluded = {(attr.name, attr.domain) for attr in data.color_layers}
        excluded.update((name, domain) for name in uv_sections for domain in ("POINT", "CORNER"))
        generic = extract_generic_mesh_attributes(
            mesh, names, excluded, rec709_to_rgb, write_array, stream,
        )
        return {
            "name": evaluated.name,
            "uses_adaptive_subdivision": uses_adaptive_subdivision(
                obj, is_viewport=is_viewport
            ),
            "point_count": data.point_count,
            "corner_count": data.corner_count,
            "triangle_count": data.triangle_count,
            "positions": positions_sec,
            "normal_domain": data.normal_domain,
            "normals": normals_sec,
            "uv_domain": "CORNER",
            "default_uv_available": default_uv_available,
            "uv": uv_sec,
            "uv_tangent_domain": "CORNER",
            "uv_tangents": None,
            "uv_layers": [
                {
                    "name": name,
                    "domain": "CORNER",
                    "values": sec,
                    "tangents": None,
                }
                for name, sec in uv_sections.items()
            ],
            "generated_domain": "POINT",
            "generated": generated_sec,
            "generated_transform": data.generated_transform,
            "default_color_attribute": (
                mesh.color_attributes.default_color_name or None
            ),
            "color_attributes": write_mesh_colors(stream, data, rec709_to_rgb),
            "generic_attributes": generic,
            "pointiness_source": pointiness_source,
            "island_edges": {
                "edge_count": data.edge_count,
                "edges": dict(edges_sec),
            },
            "indices": indices_sec,
            "triangle_material_slots": materials_sec,
            "triangle_smooth": smooth_sec,
            "material_slots": [material_name(mat) for mat in slots],
        }


def extract_mesh_geometry(
    obj: Any,
    depsgraph: Any,
    stream: Any,
    rec709_to_rgb: tuple[tuple[float, float, float], ...],
    *,
    is_viewport: bool = False,
    requests: GeometryRequests,
    material_name: MaterialNames,
    mesh_cache: Any = None,
    scene: Any = None,
    evaluated: Any = None,
    is_instance: bool = False,
) -> dict[str, Any] | None:
    if evaluated is None:
        evaluated = obj.evaluated_get(depsgraph)
    slots = resolved_material_slots(evaluated, evaluated.data)
    needs_pointiness = any(requests.uses_pointiness(mat) for mat in slots)
    required = requests.named(slots)
    cache_key: tuple[Any, ...] | None = None
    # Instanced Geometry Nodes meshes can have distinct evaluated payloads
    # under one original object. The per-export instance map owns that reuse.
    if (mesh_cache is not None and scene is not None and not is_instance
            and obj.type == "MESH" and obj.data is not None):
        settings_mode = "PREVIEW" if is_viewport else "RENDER"
        material_names = tuple(material_name(mat) for mat in slots)
        mesh_ptr = (
            obj.data.original.as_pointer()
            if getattr(obj.data, "original", None)
            else obj.data.as_pointer()
        )
        adaptive_subdiv = uses_adaptive_subdivision(obj, is_viewport=is_viewport)
        if not obj.is_modified(scene, settings_mode):
            cache_key = (
                "mesh",
                mesh_ptr,
                settings_mode,
                needs_pointiness,
                rec709_to_rgb,
                material_names,
                required,
                adaptive_subdiv,
            )
        else:
            obj_ptr = (
                obj.original.as_pointer()
                if getattr(obj, "original", None)
                else obj.as_pointer()
            )
            mod_sig = tuple(
                (
                    m.type,
                    m.name,
                    bool(m.show_viewport if is_viewport else m.show_render),
                    int(getattr(m, "levels", 0))
                    if is_viewport
                    else int(getattr(m, "render_levels", 0)),
                )
                for m in obj.modifiers
            )
            cache_key = (
                "object",
                obj_ptr,
                mesh_ptr,
                settings_mode,
                needs_pointiness,
                rec709_to_rgb,
                material_names,
                required,
                adaptive_subdiv,
                mod_sig,
            )

    if cache_key is None:
        return write_evaluated_mesh(
            evaluated, obj, depsgraph, stream, rec709_to_rgb, is_viewport=is_viewport,
            material_name=material_name, requests=requests,
        )
    extracted = mesh_cache.get(cache_key)
    if extracted is None:
        local = io.BytesIO()
        geometry = write_evaluated_mesh(
            evaluated, obj, depsgraph, local, rec709_to_rgb, is_viewport=is_viewport,
            material_name=material_name, requests=requests, required=required,
        )
        if geometry is None:
            return None
        extracted = geometry, local.getvalue()
        mesh_cache.put(cache_key, *extracted)

    template, raw_bytes = extracted
    # Never rebase cached offsets in place. The next stream may start anywhere.
    mesh_dict = copy.deepcopy(template)
    mesh_dict["name"] = evaluated.name
    section = _write_section(stream, raw_bytes)
    return rebase_geometry_sections(mesh_dict, section["offset"])


def object_has_particle_hair(
    obj: Any,
    depsgraph: Any,
    is_viewport: bool = False,
) -> bool:
    if obj.type != "MESH":
        return False
    return bool(
        _particle_hair_systems(obj.evaluated_get(depsgraph), is_viewport=is_viewport)
    )


def extract_particle_hair_geometry(
    obj: Any,
    depsgraph: Any,
    stream: Any,
    shape: str,
    subdivisions: int,
    *,
    material_name: MaterialNames,
    requested_color_attributes: frozenset[str],
    is_viewport: bool = False,
) -> dict[str, Any] | None:
    """Extract Cycles legacy particle hair without tessellating or baking it."""
    evaluated = obj.evaluated_get(depsgraph)
    systems = _particle_hair_systems(evaluated, is_viewport=is_viewport)
    if not systems:
        return None

    emitter_mesh = evaluated.to_mesh(
        preserve_all_data_layers=True,
        depsgraph=depsgraph,
    )
    try:
        uv_layer_names = [layer.name for layer in emitter_mesh.uv_layers]
        eligible_color_attributes = [
            attribute.name
            for attribute in emitter_mesh.attributes
            if attribute.data_type == "BYTE_COLOR" and attribute.domain == "CORNER"
        ]
        color_attributes = [
            (name, index)
            for index, name in enumerate(eligible_color_attributes)
            if name in requested_color_attributes
        ]
        default_uv_layer = (
            emitter_mesh.uv_layers.active_render.name
            if emitter_mesh.uv_layers.active_render is not None
            else None
        )
    finally:
        evaluated.to_mesh_clear()

    object_to_world = np.asarray(evaluated.matrix_world, dtype=np.float32)
    world_to_object = np.linalg.inv(object_to_world).astype(np.float32, copy=False)
    keys = array.array("f")
    curve_first_key = array.array("I")
    curve_material_slots = array.array("I")
    intercepts = array.array("f")
    lengths = array.array("f")
    randoms = array.array("f")
    curve_uv_layers = {name: array.array("f") for name in uv_layer_names}
    curve_color_attributes = {name: array.array("f") for name, _ in color_attributes}
    segment_count = 0
    curve_index = 0
    material_slot_count = max(len(obj.material_slots), 1)

    for modifier, particle_system, settings in systems:
        parent_count = len(particle_system.particles)
        child_count = len(particle_system.child_particles)
        first_particle = (
            parent_count
            if settings.child_type != "NONE" and child_count != 0
            else 0
        )
        particle_end = parent_count + child_count
        step_attr = "display_step" if is_viewport else "render_step"
        key_count = (1 << int(getattr(settings, step_attr, settings.render_step))) + 1
        if settings.kink == "SPIRAL":
            key_count += int(settings.kink_extra_steps)
        if particle_end <= first_particle or key_count < 2:
            continue

        base_radius = np.float32(np.float32(settings.radius_scale) * np.float32(0.5))
        root_radius = np.float32(base_radius * np.float32(settings.root_radius))
        tip_radius = np.float32(base_radius * np.float32(settings.tip_radius))
        radius_shape = np.float32(settings.shape)
        close_tip = bool(settings.use_close_tip)
        material_slot = min(max(int(settings.material) - 1, 0), material_slot_count - 1)

        for particle_no in range(first_particle, particle_end):
            curve_first_key.append(len(keys) // 4)
            for uv_no, name in enumerate(uv_layer_names):
                uv = _cycles_particle_hair_uv(modifier, particle_system, particle_no, uv_no)
                curve_uv_layers[name].extend((float(uv[0]), float(uv[1])))
            for name, color_no in color_attributes:
                color = _cycles_particle_hair_color(
                    modifier, particle_system, particle_no, color_no
                )
                curve_color_attributes[name].extend(
                    _cycles_particle_hair_color_value(color)
                )
            world_positions = _cycles_particle_hair_positions(
                particle_system, evaluated, particle_no, key_count
            )
            positions: list[np.ndarray[Any, np.dtype[np.float32]]] = []
            curve_times: list[np.float32] = []
            curve_length = np.float32(0.0)
            previous: np.ndarray[Any, np.dtype[np.float32]] | None = None
            for coordinate in world_positions:
                world = np.asarray(
                    (float(coordinate[0]), float(coordinate[1]), float(coordinate[2]), 1.0),
                    dtype=np.float32,
                )
                local = np.asarray((world_to_object @ world)[:3], dtype=np.float32)
                if previous is not None:
                    delta = np.asarray(local - previous, dtype=np.float32)
                    squared_length = np.float32(np.dot(delta, delta))
                    curve_length = np.float32(
                        curve_length + np.float32(np.sqrt(squared_length))
                    )
                positions.append(local)
                curve_times.append(curve_length)
                previous = local

            for key, (position, curve_time) in enumerate(
                zip(positions, curve_times, strict=True)
            ):
                intercept = np.float32(
                    np.float32(curve_time / curve_length)
                    if curve_length > np.float32(0.0)
                    else np.float32(0.0)
                )
                radius = _cycles_shape_radius(
                    radius_shape, root_radius, tip_radius, intercept
                )
                if close_tip and key + 1 == key_count:
                    radius = np.float32(0.0)
                keys.extend(
                    (float(position[0]), float(position[1]), float(position[2]), float(radius))
                )
                intercepts.append(float(intercept))

            curve_material_slots.append(material_slot)
            lengths.append(float(curve_length))
            randoms.append(_cycles_uint_to_float(hashing.hash_uint2(curve_index, 0)))
            segment_count += key_count - 1
            curve_index += 1

    if curve_index == 0:
        return None
    return {
        "name": f"{obj.name}.particle_hair",
        "shape": _CURVE_SHAPES[shape],
        "subdivisions": int(subdivisions),
        "key_count": len(keys) // 4,
        "curve_count": curve_index,
        "segment_count": segment_count,
        "keys": write_array(stream, keys),
        "curve_first_key": write_array(stream, curve_first_key),
        "curve_material_slots": write_array(stream, curve_material_slots),
        "default_uv_layer": default_uv_layer,
        "uv_layers": [
            {"name": name, "values": write_array(stream, values)}
            for name, values in curve_uv_layers.items()
        ],
        "color_attributes": [
            {"name": name, "values": write_array(stream, values)}
            for name, values in curve_color_attributes.items()
        ],
        "intercept": write_array(stream, intercepts),
        "length": write_array(stream, lengths),
        "random": write_array(stream, randoms),
        "material_slots": [
            material_name(slot.material) for slot in obj.material_slots
        ],
    }


def _vec_hash_uint2_zero_to_float(count: int) -> np.ndarray[Any, Any]:
    """Vectorized hash_uint2(i, 0) / UINT32_MASK matching hashing.py."""
    seed = np.uint32(0xDEADBEEF + (2 << 2) + 13)
    a = seed + np.arange(count, dtype=np.uint32)
    b = np.full(count, seed, dtype=np.uint32)
    c = np.full(count, seed, dtype=np.uint32)
    with np.errstate(over="ignore"):
        def rotl(v: np.ndarray[Any, Any], k: int) -> np.ndarray[Any, Any]:
            return (v << np.uint32(k)) | (v >> np.uint32(32 - k))

        c = (c ^ b) - rotl(b, 14)
        a = (a ^ c) - rotl(c, 11)
        b = (b ^ a) - rotl(a, 25)
        c = (c ^ b) - rotl(b, 16)
        a = (a ^ c) - rotl(c, 4)
        b = (b ^ a) - rotl(a, 14)
        c = (c ^ b) - rotl(b, 24)
    return (c.astype(np.float64) / np.float64(hashing.UINT32_MASK)).astype(
        np.float32
    )


def extract_native_curves_geometry(
    obj: Any,
    stream: Any,
    shape: str,
    subdivisions: int,
    material_name: MaterialNames,
    requested_attributes: frozenset[str],
) -> dict[str, Any] | None:
    """Export an evaluated Blender CURVES object vectorized with NumPy."""
    curves_data = obj.data
    if curves_data is None:
        return None
    curve_count = len(curves_data.curves)
    point_count = len(curves_data.points)
    if curve_count == 0 or point_count == 0:
        return None

    points_length = np.empty(curve_count, dtype=np.int32)
    curves_data.curves.foreach_get("points_length", points_length)

    pos_attr = curves_data.attributes.get("position")
    if pos_attr is None:
        return None
    positions = np.empty(point_count * 3, dtype=np.float32)
    pos_attr.data.foreach_get("vector", positions)
    positions = positions.reshape(point_count, 3)

    rad_attr = curves_data.attributes.get("radius")
    if rad_attr is not None and rad_attr.domain == "POINT":
        radii = np.empty(point_count, dtype=np.float32)
        rad_attr.data.foreach_get("value", radii)
    elif rad_attr is not None and rad_attr.domain == "CURVE":
        curve_radii = np.empty(curve_count, dtype=np.float32)
        rad_attr.data.foreach_get("value", curve_radii)
        radii = np.repeat(curve_radii, points_length)
    else:
        radii = np.full(point_count, 0.005, dtype=np.float32)

    material_slot_count = max(len(obj.material_slots), 1)
    mat_attr = curves_data.attributes.get("material_index")
    if mat_attr is not None and mat_attr.domain == "CURVE":
        curve_mat_slots = np.empty(curve_count, dtype=np.int32)
        mat_attr.data.foreach_get("value", curve_mat_slots)
        np.clip(curve_mat_slots, 0, material_slot_count - 1, out=curve_mat_slots)
    else:
        curve_mat_slots = np.zeros(curve_count, dtype=np.int32)

    keep_pts = None
    valid_curves = points_length >= 2
    if not np.all(valid_curves):
        if not np.any(valid_curves):
            return None
        keep_pts = np.repeat(valid_curves, points_length)
        positions = positions[keep_pts]
        radii = radii[keep_pts]
        points_length = points_length[valid_curves]
        curve_mat_slots = curve_mat_slots[valid_curves]
        curve_count = int(points_length.shape[0])
        point_count = int(positions.shape[0])
    else:
        valid_curves = None

    curve_first_key = np.empty(curve_count, dtype=np.uint32)
    curve_first_key[0] = 0
    if curve_count > 1:
        np.cumsum(points_length[:-1], out=curve_first_key[1:])

    keys = np.empty((point_count, 4), dtype=np.float32)
    keys[:, :3] = positions
    keys[:, 3] = radii

    deltas = positions[1:] - positions[:-1]
    seg_len = np.sqrt(np.sum(deltas * deltas, axis=1, dtype=np.float32), dtype=np.float32)
    if curve_count > 1:
        seg_len[curve_first_key[1:].astype(np.int64) - 1] = 0.0
    cum = np.empty(point_count, dtype=np.float64)
    cum[0] = 0.0
    if point_count > 1:
        np.cumsum(seg_len, out=cum[1:])

    first_i64 = curve_first_key.astype(np.int64)
    last_i64 = np.empty(curve_count, dtype=np.int64)
    if curve_count > 1:
        last_i64[:-1] = first_i64[1:] - 1
    last_i64[-1] = point_count - 1
    curve_start = cum[first_i64]
    lengths = (cum[last_i64] - curve_start).astype(np.float32)

    start_per_pt = np.repeat(curve_start, points_length)
    len_per_pt = np.repeat(lengths, points_length)
    with np.errstate(divide="ignore", invalid="ignore"):
        intercepts = np.where(
            len_per_pt > 0.0, (cum - start_per_pt) / len_per_pt, 0.0
        ).astype(np.float32)

    randoms = _vec_hash_uint2_zero_to_float(curve_count)
    segment_count = int(point_count - curve_count)

    uv_layers_data: list[dict[str, Any]] = []
    color_attributes_data: list[dict[str, Any]] = []
    generic: list[dict[str, Any]] = []
    for attr in curves_data.attributes:
        if attr.name.startswith(".") or attr.domain not in {"CURVE", "POINT"}:
            continue
        if attr.data_type == "FLOAT" and attr.name in requested_attributes:
            # An invalid strand removes both its strand value and all its keys.
            # Apply the exact masks used for positions, radii and material slots.
            values = np.empty(len(attr.data), dtype=np.float32)
            attr.data.foreach_get("value", values)
            mask = valid_curves if attr.domain == "CURVE" else keep_pts
            if mask is not None:
                values = values[mask]
            generic.append({
                "name": attr.name,
                "domain": attr.domain,
                "type": "FLOAT",
                "values": write_ndarray(stream, values),
            })
            continue
        if attr.domain != "CURVE":
            continue
        if attr.data_type == "FLOAT2":
            buf = np.empty(len(curves_data.curves) * 2, dtype=np.float32)
            attr.data.foreach_get("vector", buf)
            uv = buf.reshape(-1, 2)
            if valid_curves is not None:
                uv = uv[valid_curves]
            uv_layers_data.append(
                {
                    "name": attr.name,
                    "values": write_ndarray(stream, uv),
                }
            )
        elif (
            attr.data_type in {"FLOAT_COLOR", "BYTE_COLOR"}
            and attr.name in requested_attributes
        ):
            buf = np.empty(len(curves_data.curves) * 4, dtype=np.float32)
            attr.data.foreach_get("color", buf)
            col = buf.reshape(-1, 4)
            if valid_curves is not None:
                col = col[valid_curves]
            color_attributes_data.append(
                {
                    "name": attr.name,
                    "values": write_ndarray(stream, col),
                }
            )

    uv_names = [layer["name"] for layer in uv_layers_data]
    default_uv_layer = str(getattr(curves_data, "surface_uv_map", "") or "")
    if default_uv_layer not in uv_names:
        if "surface_uv_coordinate" in uv_names:
            default_uv_layer = "surface_uv_coordinate"
        elif "UVMap" in uv_names:
            default_uv_layer = "UVMap"
        else:
            default_uv_layer = uv_names[0] if uv_names else None

    return {
        "name": f"{obj.name}.curves",
        "shape": _CURVE_SHAPES[shape],
        "subdivisions": int(subdivisions),
        "key_count": int(point_count),
        "curve_count": int(curve_count),
        "segment_count": int(segment_count),
        "keys": write_ndarray(stream, keys),
        "curve_first_key": write_ndarray(stream, curve_first_key),
        "curve_material_slots": write_ndarray(
            stream, curve_mat_slots.astype(np.uint32, copy=False)
        ),
        "default_uv_layer": default_uv_layer,
        "uv_layers": uv_layers_data,
        "color_attributes": color_attributes_data,
        "generic_attributes": generic,
        "intercept": write_ndarray(stream, intercepts),
        "length": write_ndarray(stream, lengths),
        "random": write_ndarray(stream, randoms),
        "material_slots": [
            material_name(slot.material)
            for slot in obj.material_slots
        ],
    }
