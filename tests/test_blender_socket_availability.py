"""Keep Blender socket availability distinct from its authored value."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import bpy


sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--") + 1]).resolve()))
from psycles._export import manifest, shader_nodes  # noqa: E402

material = bpy.data.materials.new("Socket Availability")
material.use_nodes = True
tree = material.node_tree
tree.nodes.clear()
remap = tree.nodes.new("ShaderNodeMapRange")
remap.data_type = "FLOAT"
remap.interpolation_type = "LINEAR"
steps = next(s for s in remap.inputs if s.identifier == "Steps")
steps.default_value = 3.0
assert steps.is_unavailable
record = manifest.socket_manifest(steps)
assert record["available"] is False and record["default"] == 3.0

value = tree.nodes.new("ShaderNodeValue")
tree.links.new(value.outputs[0], steps)
assert manifest.node_tree(tree)["links"] == []

remap.interpolation_type = "STEPPED"
record = manifest.socket_manifest(steps)
assert record["available"] is True and record["default"] == 3.0
assert len(manifest.node_tree(tree)["links"]) == 1

emission = tree.nodes.new("ShaderNodeEmission")
vector = next(s for s in remap.outputs if s.identifier == "Vector")
tree.links.new(vector, emission.inputs[0])
assert vector.is_unavailable
assert manifest.socket_manifest(vector)["available"] is False
assert len(manifest.node_tree(tree)["links"]) == 1

# SOCK_HIDE_VALUE participates in ShaderNodesInliner::set_input_socket_value:
# it is not just presentation metadata. An unlinked hidden group input must
# remain distinguishable from a linked, explicitly authored zero vector.
group = bpy.data.node_groups.new("Hidden Input Contract", "ShaderNodeTree")
interface = group.interface.new_socket(
    name="Normal", in_out="INPUT", socket_type="NodeSocketVector")
interface.hide_value = True
instance = tree.nodes.new("ShaderNodeGroup")
instance.node_tree = group
normal = instance.inputs["Normal"]
assert normal.hide_value and not normal.is_linked
record = manifest.socket_manifest(normal)
assert record["hide_value"] is True and record["linked"] is False
interface.hide_value = False
assert manifest.socket_manifest(normal)["hide_value"] is False
print("Unavailable socket defaults and links retain Cycles source semantics")

# The same serializer exports a final render and a viewport with distinct limits.
scene = bpy.context.scene
scene.render.use_simplify = True
scene.cycles.texture_limit = "128"
scene.cycles.texture_limit_render = "512"
final = manifest.cycles_settings(scene)
view = manifest.cycles_settings(scene, is_viewport=True)
assert final["use_simplify"] and final["texture_limit_render"] == 512
assert view["use_simplify"] and view["texture_limit_render"] == 128
scene.cycles.texture_limit_render = "OFF"
assert manifest.cycles_settings(scene)["texture_limit_render"] == 0
print("Viewport and final render retain their own texture limit")

# A depsgraph sync must never ask Cycles to compile a script on disk. Test
# the actual node descriptor with a deliberately missing external source.
script = SimpleNamespace(
    bl_idname="ShaderNodeScript", mode="EXTERNAL",
    filepath="//missing.osl", bytecode="compiled text",
)
with patch.dict(sys.modules, {"cycles": SimpleNamespace(osl=SimpleNamespace())}):
    snapshot = manifest._node_special_data(script, compile_scripts=False)["osl"]
    assert snapshot["oso"] == script.bytecode
    assert snapshot["filepath"] == script.filepath
    script.bytecode = ""
    assert manifest._node_special_data(script, compile_scripts=False)["osl"]["oso"] == ""
print("Scene sync preserves OSL bytecode without invoking an offline compiler")

output = tree.nodes.new("ShaderNodeOutputMaterial")
output.target = "CYCLES"
link = tree.links.new(emission.outputs[0], output.inputs["Surface"])
for muted in (False, True, False):
    link.is_muted = muted
    for disk in (False, True):
        data = shader_nodes.serialize_shader_tree(tree, compile_scripts=disk)
        assert data["surface_root"] == (None if muted else {
            "node": emission.name, "socket": emission.outputs[0].identifier,
        })
        assert any(e["to_node"] == output.name for e in data["links"]) == (not muted)
print("Muted links cannot reappear as a shader root in either exporter")
