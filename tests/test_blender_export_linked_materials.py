"""Export two libraries with the same filename and overlapping material IDs."""

import json
from pathlib import Path
import runpy
import sys
import tempfile

import bpy


def _object(name: str, material: str, ior: float) -> None:
    mat = bpy.data.materials.new(material)
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["IOR"].default_value = ior
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(((0, 0, 0), (1, 0, 0), (0, 1, 0)), (), ((0, 1, 2),))
    mesh.materials.append(mat)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))


def _test(exporter: Path, root: Path) -> None:
    expected = {"First": 1.25, "Second": 1.5, "Local": 1.75, "Reserved": 2.0}
    paths = {}
    for name in ("First", "Second"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        _object(name, "Shared", expected[name])
        path = root / name / "library.blend"
        path.parent.mkdir()
        bpy.ops.wm.save_as_mainfile(filepath=str(path))
        paths[name] = path

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _object("Local", "Shared", expected["Local"])
    _object("Reserved", "Shared [library.blend]", expected["Reserved"])
    for name, path in paths.items():
        with bpy.data.libraries.load(str(path), link=True) as (_, requested):
            requested.objects = [name]
        bpy.context.scene.collection.objects.link(requested.objects[0])
    bpy.ops.wm.save_as_mainfile(filepath=str(root / "scene.blend"))
    output = root / "bundle"
    argv = sys.argv
    try:
        sys.argv = [str(exporter), "--", str(output)]
        runpy.run_path(str(exporter), run_name="__main__")
    finally:
        sys.argv = argv
    scene = json.loads((output / "scene.json").read_text(encoding="utf-8"))
    _check(scene, expected)

    sys.path.insert(0, str(exporter.parents[1] / "src/bridge/blender/addon"))
    from psycles.scene_sync import export_depsgraph_memory

    payload, _, _ = export_depsgraph_memory(
        bpy.context.evaluated_depsgraph_get(), scene=bpy.context.scene
    )
    _check(json.loads(payload), expected)


def _check(scene: dict, expected: dict[str, float]) -> None:
    iors = {}
    for mat in scene["materials"]:
        node = next(
            n for n in mat["node_tree"]["nodes"] if n["type"] == "BSDF_PRINCIPLED"
        )
        iors[mat["name"]] = next(
            s["default"] for s in node["inputs"] if s["identifier"] == "IOR"
        )
    assert len(iors) == len(scene["materials"]) == len(expected), iors
    slots = {g["name"]: g["material_slots"][0] for g in scene["geometries"]}
    assert slots["Local"] == "Shared"
    assert slots["Reserved"] == "Shared [library.blend]"
    assert {name: iors[slot] for name, slot in slots.items()} == expected, slots


if __name__ == "__main__":
    script = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    with tempfile.TemporaryDirectory(prefix="psycles-linked-materials-") as folder:
        _test(script, Path(folder))
