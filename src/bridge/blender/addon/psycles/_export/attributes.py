"""Helpers for extracting Geometry Nodes attributes and evaluated materials."""

from __future__ import annotations

import array
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np


_BUILTIN_OSL_ATTR_PREFIXES = (
    "geom:",
    "object:",
    "camera:",
    "shader:",
    "path:",
    "hit:",
    "material:",
)


def _scan_osl_script_attributes(
    node: Any,
    required_attrs: set[str],
    required_uv_maps: set[str],
) -> None:
    import pathlib
    import re

    def record(name: str) -> None:
        if not name or name.startswith(_BUILTIN_OSL_ATTR_PREFIXES):
            return
        required_attrs.add(name)
        required_uv_maps.add(name)

    sources: list[str] = []
    script = getattr(node, "script", None)
    if script is not None:
        try:
            sources.append(script.as_string())
        except Exception:
            pass
    filepath = str(getattr(node, "filepath", "") or "")
    if filepath:
        try:
            import bpy

            id_data = getattr(node, "id_data", None)
            lib = getattr(id_data, "library", None) if id_data is not None else None
            resolved = pathlib.Path(bpy.path.abspath(filepath, library=lib))
            if resolved.is_file():
                sources.append(resolved.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            pass

    for src in sources:
        for match in re.finditer(r"\bgetattribute\s*\(([^;{}]*)\)", src):
            for lit in re.findall(r'"((?:[^"\\]|\\.)*)"', match.group(1)):
                record(lit)

    bytecode = str(getattr(node, "bytecode", "") or "")
    if bytecode:
        str_consts: dict[str, str] = {}
        for line in bytecode.splitlines():
            line = line.strip()
            cm = re.match(
                r'^const\s+string\s+(\$\w+)\s+"((?:[^"\\]|\\.)*)"', line
            )
            if cm:
                str_consts[cm.group(1)] = cm.group(2)
            elif line.startswith("getattribute\b") or "\tgetattribute\b" in line or "getattribute " in line:
                if line.split()[0] == "getattribute":
                    tokens = line.split()
                    for tok in tokens[1:]:
                        tok_clean = tok.rstrip(",")
                        if tok_clean in str_consts:
                            record(str_consts[tok_clean])
                        elif tok_clean.startswith('"') and tok_clean.endswith('"'):
                            record(tok_clean[1:-1])


def _shader_nodes(tree: Any, visited: set[int]) -> Iterator[Any]:
    if tree is None:
        return
    identity = int(tree.as_pointer())
    if identity in visited:
        return
    visited.add(identity)
    for node in tree.nodes:
        yield node
        nested = getattr(node, "node_tree", None)
        if nested is not None:
            yield from _shader_nodes(nested, visited)


class GeometryRequests:
    """Memoize material requirements for one evaluated graph.

    The cached geometry contains data, never Blender IDs. A new evaluation
    must notice shader edits even when all material pointers stay unchanged.
    """

    def __init__(self) -> None:
        self._materials: dict[int, tuple[bool, frozenset[str], frozenset[str]]] = {}

    def _inspect(self, material: Any) -> tuple[bool, frozenset[str], frozenset[str]]:
        if material is None or not material.use_nodes:
            return False, frozenset(), frozenset()
        identity = int(material.as_pointer())
        if identity not in self._materials:
            names: set[str] = set()
            uv_maps: set[str] = set()
            pointiness = False
            for node in _shader_nodes(material.node_tree, set()):
                if node.bl_idname == "ShaderNodeNewGeometry":
                    output = node.outputs.get("Pointiness")
                    if output is not None and output.is_linked:
                        pointiness = True
                elif node.bl_idname == "ShaderNodeVertexColor":
                    if node.layer_name:
                        names.add(str(node.layer_name))
                elif node.bl_idname == "ShaderNodeAttribute":
                    if node.attribute_type == "GEOMETRY" and node.attribute_name:
                        names.add(str(node.attribute_name))
                elif node.bl_idname in {"ShaderNodeUVMap", "ShaderNodeNormalMap"}:
                    if node.uv_map:
                        uv_maps.add(str(node.uv_map))
                elif node.bl_idname == "ShaderNodeScript":
                    _scan_osl_script_attributes(node, names, uv_maps)
            self._materials[identity] = pointiness, frozenset(names), frozenset(uv_maps)
        return self._materials[identity]

    def uses_pointiness(self, material: Any) -> bool:
        return self._inspect(material)[0]

    def named(self, materials: Iterable[Any]) -> tuple[frozenset[str], frozenset[str]]:
        names: set[str] = set()
        uv_maps: set[str] = set()
        for material in materials:
            _, attrs, uvs = self._inspect(material)
            names.update(attrs)
            uv_maps.update(uvs)
        return frozenset(names), frozenset(uv_maps)

    def curve_attributes(self, obj: Any) -> frozenset[str]:
        return self.named(slot.material for slot in obj.material_slots)[0]


def resolved_material_slots(evaluated_obj: Any, mesh: Any) -> list[Any]:
    """Resolve effective material slots across object overrides and evaluated data."""
    obj_slots = getattr(evaluated_obj, "material_slots", ())
    mesh_mats = getattr(mesh, "materials", ()) if mesh is not None else ()
    count = max(len(obj_slots), len(mesh_mats))
    resolved: list[Any] = []
    for index in range(count):
        slot = obj_slots[index] if index < len(obj_slots) else None
        if slot is not None and getattr(slot, "link", "DATA") == "OBJECT":
            resolved.append(slot.material)
        elif index < len(mesh_mats):
            resolved.append(mesh_mats[index])
        elif slot is not None:
            resolved.append(slot.material)
        else:
            resolved.append(None)
    return resolved


_TYPE_INFO: dict[str, tuple[str, int, str, Any]] = {
    "FLOAT": ("FLOAT", 1, "value", np.float32),
    "BOOLEAN": ("FLOAT", 1, "value", np.bool_),
    "INT": ("FLOAT", 1, "value", np.int32),
    "INT8": ("FLOAT", 1, "value", np.int32),
    "FLOAT2": ("FLOAT2", 2, "vector", np.float32),
    "FLOAT_VECTOR": ("FLOAT3", 3, "vector", np.float32),
}


def cycles_color_attribute_value(
    attribute: Any,
    index: int,
    rec709_to_rgb: tuple[tuple[float, float, float], ...],
) -> tuple[float, float, float, float]:
    """Return the scene-linear value uploaded by Cycles for this domain."""

    value = tuple(float(component) for component in attribute.data[index].color)
    # Cycles preserves CORNER/BYTE_COLOR as ATTR_ELEMENT_CORNER_BYTE. Its
    # device fetch decodes sRGB and then converts linear Rec.709 into the
    # active scene-linear working space. Blender's `.color` accessor has
    # already performed the former, so apply exactly the latter here. Other
    # domains/types take Cycles' float-attribute upload path unchanged.
    if attribute.data_type != "BYTE_COLOR" or attribute.domain != "CORNER":
        return value
    rgb = value[:3]
    return tuple(
        sum(row[channel] * rgb[channel] for channel in range(3))
        for row in rec709_to_rgb
    ) + (value[3],)


def extract_generic_mesh_attributes(
    mesh: Any,
    required_names: frozenset[str],
    excluded_keys: set[tuple[str, str]],
    rec709_to_rgb: tuple[tuple[float, float, float], ...],
    write_array_fn: Callable[[Any, Any], dict[str, int]],
    stream: Any,
) -> list[dict[str, Any]]:
    """Extract shader-referenced generic mesh attributes in Cycles domain order."""
    attributes = getattr(mesh, "attributes", None)
    if attributes is None or not required_names:
        return []

    point_count = len(mesh.vertices)
    face_count = len(mesh.polygons)
    corner_count = len(mesh.loops)
    tri_corners: np.ndarray | None = None
    tri_faces: np.ndarray | None = None
    domain_expected = {
        "POINT": point_count,
        "CORNER": corner_count,
        "FACE": face_count,
    }

    extracted: list[dict[str, Any]] = []
    for attr in attributes:
        name = str(attr.name)
        if name.startswith(".") or name not in required_names:
            continue
        domain = str(attr.domain)
        if domain not in domain_expected or (name, domain) in excluded_keys:
            continue
        data_type = str(attr.data_type)
        src_len = domain_expected[domain]
        if len(attr.data) < src_len:
            continue

        if data_type in _TYPE_INFO:
            out_type, stride, prop, np_dtype = _TYPE_INFO[data_type]
            raw = np.empty(src_len * stride, dtype=np_dtype)
            if src_len > 0:
                attr.data.foreach_get(prop, raw)
            flat = raw.astype(np.float32, copy=False).reshape(src_len, stride)
            if domain == "POINT":
                ordered = flat
            elif domain == "CORNER":
                if tri_corners is None:
                    tri_corners = np.fromiter(
                        (li for tri in mesh.loop_triangles for li in tri.loops),
                        dtype=np.intp,
                        count=len(mesh.loop_triangles) * 3,
                    )
                ordered = flat[tri_corners] if len(tri_corners) > 0 else flat[:0]
            else:
                if tri_faces is None:
                    tri_faces = np.fromiter(
                        (tri.polygon_index for tri in mesh.loop_triangles),
                        dtype=np.intp,
                        count=len(mesh.loop_triangles),
                    )
                ordered = flat[tri_faces] if len(tri_faces) > 0 else flat[:0]
            section = write_array_fn(
                stream, np.ascontiguousarray(ordered, dtype="<f4")
            )
            extracted.append(
                {
                    "name": name,
                    "domain": domain,
                    "type": out_type,
                    "values": section,
                }
            )
        elif data_type in {"FLOAT_COLOR", "BYTE_COLOR"}:
            out_vals = array.array("f")
            if domain == "POINT":
                indices = range(point_count)
            elif domain == "CORNER":
                indices = (li for tri in mesh.loop_triangles for li in tri.loops)
            else:
                indices = (tri.polygon_index for tri in mesh.loop_triangles)
            for idx in indices:
                out_vals.extend(cycles_color_attribute_value(attr, idx, rec709_to_rgb))
            extracted.append(
                {
                    "name": name,
                    "domain": domain,
                    "type": "RGBA",
                    "values": write_array_fn(stream, out_vals),
                }
            )
    return extracted
