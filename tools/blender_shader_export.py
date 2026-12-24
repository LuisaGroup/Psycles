"""Cycles shader color transforms, node graphs and geometry requirements."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from psycles._export import manifest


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


def cycles_corner_byte_color_value(
    attribute: Any,
    index: int,
) -> tuple[int, int, int, int]:
    """Return the exact uchar4 payload retained by Cycles.

    Blender's ``color_srgb`` accessor is the normalized view of the native
    BYTE_COLOR storage. Quantizing it back to 8 bits is lossless and avoids
    attempting an inverse transfer from the separate scene-linear legacy
    projection.
    """

    return tuple(
        max(0, min(255, int(float(component) * 255.0 + 0.5)))
        for component in attribute.data[index].color_srgb
    )


def _socket_links(tree: Any) -> dict[tuple[str, str], tuple[str, str]]:
    result: dict[tuple[str, str], tuple[str, str]] = {}
    for link in tree.links:
        result[(link.to_node.name, link.to_socket.identifier)] = (
            link.from_node.name,
            link.from_socket.identifier,
        )
    return result


def _cycles_output(
    tree: Any,
    world: bool = False,
    light: bool = False,
) -> Any | None:
    expected = (
        "ShaderNodeOutputLight"
        if light
        else (
            "ShaderNodeOutputWorld"
            if world
            else "ShaderNodeOutputMaterial"
        )
    )
    # This is the same target-aware selection primitive used by Cycles through
    # ntreeShaderOutputNode(..., SHD_OUTPUT_CYCLES): an exact CYCLES target is
    # preferred over an ALL target, and is_active_output only breaks ties
    # between nodes with the same target. Looking for the globally active node
    # instead makes versioned files silently export their EEVEE graph.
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


def shader_tree(
    tree: Any,
    world: bool = False,
    light: bool = False,
) -> dict[str, Any] | None:
    data = manifest.node_tree(tree, compile_scripts=True)
    if data is not None:
        output = _cycles_output(tree, world, light)
        links = _socket_links(tree)
        data["surface_root"] = _output_root(output, links, "Surface")
        data["volume_root"] = (
            None
            if light
            else _output_root(output, links, "Volume")
        )
        data["displacement_root"] = (
            None
            if world or light
            else _output_root(output, links, "Displacement")
        )
    return data


def _node_tree_uses_pointiness(
    tree: Any,
    visited: set[int] | None = None,
) -> bool:
    """Match Cycles' linked Geometry.Pointiness attribute request.

    The test is intentionally structural. It decides whether to retain the
    evaluated point normals and original edges in the scene contract; it does
    not evaluate or rewrite any part of the shader graph.
    """

    if tree is None:
        return False
    if visited is None:
        visited = set()
    identity = int(tree.as_pointer())
    if identity in visited:
        return False
    visited.add(identity)
    for node in tree.nodes:
        if node.bl_idname == "ShaderNodeNewGeometry":
            output = node.outputs.get("Pointiness")
            if output is not None and output.is_linked:
                return True
        nested = getattr(node, "node_tree", None)
        if nested is not None and _node_tree_uses_pointiness(
            nested, visited
        ):
            return True
    return False


_POINTINESS_MATERIAL_CACHE: dict[int, bool] = {}


def clear_pointiness_cache() -> None:
    """Evaluated material identities are local to a single export."""
    _POINTINESS_MATERIAL_CACHE.clear()


def material_uses_pointiness(material: Any) -> bool:
    if material is None:
        return False
    identity = int(material.as_pointer())
    cached = _POINTINESS_MATERIAL_CACHE.get(identity)
    if cached is not None:
        return cached
    result = bool(
        material is not None
        and material.use_nodes
        and _node_tree_uses_pointiness(material.node_tree)
    )
    _POINTINESS_MATERIAL_CACHE[identity] = result
    return result
