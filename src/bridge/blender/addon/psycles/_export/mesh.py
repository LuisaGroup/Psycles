"""Read evaluated Blender mesh domains for both Psycles exporters."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np


@contextmanager
def triangulated_mesh(evaluated: Any, depsgraph: Any) -> Iterator[Any]:
    try:
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
    except RuntimeError:
        mesh = None
    if mesh is None:
        yield None
        return
    try:
        # Keep Blender's evaluated corner triangles. Retriangulating n-gons
        # changes primitive identity, corner attributes and displacement.
        mesh.calc_loop_triangles()
        yield mesh if len(mesh.loop_triangles) else None
    finally:
        evaluated.to_mesh_clear()


def _read(data: Any, field: str, width: int, dtype: Any) -> np.ndarray:
    values = np.empty(len(data) * width, dtype=dtype)
    if values.size:
        data.foreach_get(field, values)
    return values


def render_uv_name(mesh: Any) -> str | None:
    return next((layer.name for layer in mesh.uv_layers if layer.active_render), None)


class TriangleMesh:
    """Borrow the evaluated mesh until triangulated_mesh exits.

    Only the resulting section metadata and packed bytes may enter the
    mesh cache. Read UV and color layers individually to bound scratch space.
    """

    def __init__(self, mesh: Any, *, pointiness: bool) -> None:
        self.mesh = mesh
        self.point_count = len(mesh.vertices)
        self.triangle_count = len(mesh.loop_triangles)
        self.corner_count = 3 * self.triangle_count
        self.edge_count = len(mesh.edges)
        self.loops = _read(mesh.loop_triangles, "loops", 3, np.int32)
        self.indices = _read(mesh.loop_triangles, "vertices", 3, np.int32).view(np.uint32)
        self.edges = _read(mesh.edges, "vertices", 2, np.int32).view(np.uint32)
        materials = _read(mesh.loop_triangles, "material_index", 1, np.int32)
        np.maximum(materials, 0, out=materials)
        self.materials = materials.view(np.uint32)
        self.positions = _read(mesh.vertices, "co", 3, np.float32).reshape(-1, 3)
        self._generated_coordinates()
        self._shading_normals(pointiness)

        # Cycles uses the render layer for ATTR_STD_UV. The layer selected
        # for editing can be different.
        self.default_uv_name = render_uv_name(mesh)
        self.color_layers = [
            a for a in mesh.color_attributes
            if a.data_type in {"BYTE_COLOR", "FLOAT_COLOR"} and a.domain in {"CORNER", "POINT"}
        ]

    def _generated_coordinates(self) -> None:
        scale = np.asarray([
            0.5 / float(size) if size else 0.0 for size in self.mesh.texspace_size
        ], dtype=np.float64)
        offset = np.asarray(tuple(self.mesh.texspace_location), dtype=np.float64) * scale - 0.5
        self.generated = (self.positions.astype(np.float64) * scale - offset).astype(np.float32)
        self.generated_transform = [
            float(scale[0]), 0.0, 0.0, 0.0,
            0.0, float(scale[1]), 0.0, 0.0,
            0.0, 0.0, float(scale[2]), 0.0,
            float(-offset[0]), float(-offset[1]), float(-offset[2]), 1.0,
        ]

    def _shading_normals(self, pointiness: bool) -> None:
        mesh = self.mesh
        domain = str(getattr(mesh, "normals_domain", "CORNER"))
        self.normal_domain = "CORNER" if domain == "CORNER" else "POINT"
        self.point_normals = None
        if pointiness or self.normal_domain == "POINT":
            self.point_normals = _read(mesh.vertices, "normal", 3, np.float32)
        if self.normal_domain == "CORNER":
            raw = _read(mesh.loops, "normal", 3, np.float32)
            self.normals = raw.reshape(-1, 3)[self.loops]
            # Split normals already encode sharp edges.
            self.smooth = np.ones(self.triangle_count, dtype=np.uint32)
            return
        assert self.point_normals is not None
        self.normals = self.point_normals
        sharp = mesh.attributes.get("sharp_face")
        if sharp is None:
            self.smooth = np.full(self.triangle_count, domain != "FACE", dtype=np.uint32)
        else:
            flags = _read(sharp.data, "value", 1, np.bool_)
            polygons = _read(mesh.loop_triangles, "polygon_index", 1, np.int32)
            self.smooth = (~flags[polygons]).astype(np.uint32)

    def uv_layers(self, requested: frozenset[str]) -> Iterator[tuple[str, np.ndarray]]:
        found = set()
        for layer in self.mesh.uv_layers:
            found.add(layer.name)
            raw = _read(layer.data, "uv", 2, np.float32)
            yield layer.name, raw.reshape(-1, 2)[self.loops]

        # Geometry Nodes can create named UVs without registering a UV layer.
        for name in sorted(requested - found):
            attribute = self.mesh.attributes.get(name)
            if attribute is None or attribute.data_type != "FLOAT2":
                continue
            if attribute.domain not in {"POINT", "CORNER"}:
                continue
            indices = self.indices if attribute.domain == "POINT" else self.loops
            raw = _read(attribute.data, "vector", 2, np.float32)
            yield name, raw.reshape(-1, 2)[indices]

    def colors(self, rec709_to_rgb: Any) -> Iterator[tuple[Any, np.ndarray, np.ndarray | None]]:
        transform = np.asarray(rec709_to_rgb, dtype=np.float64).T
        for layer in self.color_layers:
            values = _read(layer.data, "color", 4, np.float32).reshape(-1, 4)
            packed = None
            if layer.domain == "CORNER":
                values = values[self.loops]
                if layer.data_type == "BYTE_COLOR":
                    # Preserve both linear working RGB and the byte samples
                    # used by Cycles during corner interpolation. Alpha is linear.
                    values[:, :3] = values[:, :3].astype(np.float64) @ transform
                    srgb = _read(layer.data, "color_srgb", 4, np.float32).reshape(-1, 4)
                    rounded = np.floor(srgb[self.loops].astype(np.float64) * 255.0 + 0.5)
                    packed = np.clip(rounded, 0.0, 255.0).astype(np.uint8)
            yield layer, values, packed
