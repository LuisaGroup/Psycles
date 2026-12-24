"""Shader graph and OCIO transform extraction helpers for Psycles scene sync."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

import bpy
import numpy as np

from . import manifest

CYCLES_DEFAULT_SHADER_COUNT = 5
CYCLES_BACKGROUND_SHADER_INDEX = 3


def cycles_shader_color_space() -> dict[str, Any]:
    """Reproduce Cycles ShaderManager::init_xyz_transforms from OCIO."""
    xyz_to_rec709 = np.asarray(
        (
            (3.2404542, -1.5371385, -0.4985314),
            (-0.9692660, 1.8760108, 0.0415560),
            (0.0556434, -0.2040259, 1.0572252),
        ),
        dtype=np.float32,
    )
    xyz_to_rgb = xyz_to_rec709.copy()
    blender_luma = [0.2126, 0.7152, 0.0722]
    try:
        import PyOpenColorIO as ocio

        config = ocio.GetCurrentConfig()
        blender_luma = list(config.getDefaultLumaCoefs())
        roles = dict(config.getRoles())
        if "aces_interchange" in roles:
            processor = config.getProcessor(
                "scene_linear", "aces_interchange"
            ).getDefaultCPUProcessor()
            transformed_basis = np.asarray(
                [
                    processor.applyRGB([1.0, 0.0, 0.0]),
                    processor.applyRGB([0.0, 1.0, 0.0]),
                    processor.applyRGB([0.0, 0.0, 1.0]),
                ],
                dtype=np.float32,
            )
            aces_ap0_to_xyz_d65 = np.asarray(
                (
                    (0.938280, -0.004451, 0.016628),
                    (0.337369, 0.729522, -0.066890),
                    (0.001174, -0.003711, 1.091595),
                ),
                dtype=np.float32,
            )
            xyz_to_rgb = (
                np.linalg.inv(transformed_basis.T)
                @ np.linalg.inv(aces_ap0_to_xyz_d65)
            ).astype(np.float32)
        elif "XYZ" in roles:
            processor = config.getProcessor(
                "scene_linear", "XYZ"
            ).getDefaultCPUProcessor()
            transformed_basis = np.asarray(
                [
                    processor.applyRGB([1.0, 0.0, 0.0]),
                    processor.applyRGB([0.0, 1.0, 0.0]),
                    processor.applyRGB([0.0, 0.0, 1.0]),
                ],
                dtype=np.float32,
            )
            xyz_to_rgb = np.linalg.inv(
                transformed_basis.T
            ).astype(np.float32)
    except Exception as error:
        print(
            "Warning: could not derive Cycles OCIO shader transforms; "
            f"using Rec.709 defaults: {error}",
            file=sys.stderr,
        )

    rec709_to_rgb = (
        xyz_to_rgb @ np.linalg.inv(xyz_to_rec709)
    ).astype(np.float32)
    return {
        "blender_luma": [float(value) for value in blender_luma],
        "xyz_to_rgb": [
            [float(component) for component in row]
            for row in xyz_to_rgb
        ],
        "rec709_to_rgb": [
            [float(component) for component in row]
            for row in rec709_to_rgb
        ],
    }


def _cycles_output(
    tree: Any,
    world: bool = False,
    light: bool = False,
) -> Any | None:
    expected = (
        "ShaderNodeOutputLight"
        if light
        else ("ShaderNodeOutputWorld" if world else "ShaderNodeOutputMaterial")
    )
    # Blender prefers the exact CYCLES target over an active ALL output.
    # Using the globally active node would select EEVEE on some scenes.
    node = tree.get_output_node("CYCLES")
    if node is None or node.bl_idname != expected:
        return None
    return node


def _output_root(
    output: Any | None,
    links: dict[tuple[str, str], tuple[str, str]],
    socket: str,
) -> dict[str, str] | None:
    if output is None:
        return None
    source = links.get((output.name, socket))
    if source is None:
        return None
    return {"node": source[0], "socket": source[1]}


def serialize_shader_tree(
    tree: Any,
    world: bool = False,
    light: bool = False,
    *,
    compile_scripts: bool = False,
) -> dict[str, Any] | None:
    data = manifest.node_tree(tree, compile_scripts=compile_scripts)
    if data is not None:
        output = _cycles_output(tree, world, light)
        # Resolve roots from the exact links serialized above. Muted,
        # invalid or unavailable links must never reappear as a root.
        links = {
            (edge["to_node"], edge["to_socket"]):
                (edge["from_node"], edge["from_socket"])
            for edge in data["links"]
        }
        data["surface_root"] = _output_root(output, links, "Surface")
        data["volume_root"] = None if light else _output_root(output, links, "Volume")
        data["displacement_root"] = (
            None if (world or light) else _output_root(output, links, "Displacement")
        )
    return data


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
    """Memoize geometry inputs while one evaluated graph is being read.

    Blender keeps material pointers stable across node edits. A new graph
    evaluation must inspect the updated nodes before looking up mesh data.
    """

    def __init__(self) -> None:
        self._pointiness: dict[int, bool] = {}
        self._colors: dict[int, frozenset[str]] = {}

    def uses_pointiness(self, material: Any) -> bool:
        if material is None or not material.use_nodes:
            return False
        identity = int(material.as_pointer())
        if identity not in self._pointiness:
            used = False
            for node in _shader_nodes(material.node_tree, set()):
                if node.bl_idname == "ShaderNodeNewGeometry":
                    output = node.outputs.get("Pointiness")
                    if output is not None and output.is_linked:
                        used = True
                        break
            self._pointiness[identity] = used
        return self._pointiness[identity]

    def curve_colors(self, obj: Any) -> set[str]:
        result: set[str] = set()
        for slot in obj.material_slots:
            material = slot.material
            if material is None or not material.use_nodes:
                continue
            identity = int(material.as_pointer())
            if identity not in self._colors:
                self._colors[identity] = self._curve_colors(material.node_tree)
            result.update(self._colors[identity])
        return result

    @staticmethod
    def _curve_colors(tree: Any) -> frozenset[str]:
        # Keep only requested emitter colors before projecting to curves.
        names: set[str] = set()
        for node in _shader_nodes(tree, set()):
            if node.bl_idname == "ShaderNodeVertexColor":
                name = str(getattr(node, "layer_name", ""))
            elif (
                node.bl_idname == "ShaderNodeAttribute"
                and getattr(node, "attribute_type", "GEOMETRY") == "GEOMETRY"
            ):
                name = str(getattr(node, "attribute_name", ""))
            else:
                continue
            if name:
                names.add(name)
        return frozenset(names)


def original_id(value: Any) -> Any:
    original = getattr(value, "original", None)
    return original if original is not None else value


def id_key(value: Any) -> int:
    return int(original_id(value).as_pointer())


def cycles_shader_indices(
    depsgraph: Any,
) -> tuple[dict[int, int], dict[int, int]]:
    # Cycles inserts its five default shaders, then dependency-graph
    # lights and materials. Do not derive IDs from sorted JSON names.
    next_index = CYCLES_DEFAULT_SHADER_COUNT
    light_indices: dict[int, int] = {}
    material_indices: dict[int, int] = {}
    for expected_type, indices in (
        (bpy.types.Light, light_indices),
        (bpy.types.Material, material_indices),
    ):
        for dependency_id in depsgraph.ids:
            original = original_id(dependency_id)
            if not isinstance(original, expected_type):
                continue
            key = id_key(original)
            if key in indices:
                continue
            indices[key] = next_index
            next_index += 1
    return light_indices, material_indices
