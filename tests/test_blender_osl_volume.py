"""Export real Blender OSL bytecode and compare it with an equivalent volume graph."""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import bpy
from cycles import osl as cycles_osl
import numpy as np


def volume_output(tree, scripted):
    if not scripted:
        node = tree.nodes.new("ShaderNodeVolumeCoefficients")
        node.inputs["Scatter Coefficients"].default_value = (0.25, 0.125, 0.5)
        node.inputs["Absorption Coefficients"].default_value = (0.125, 0.25, 0.25)
        node.inputs["Emission Coefficients"].default_value = (0.5, 0.25, 0.125)
        node.inputs["Anisotropy"].default_value = -0.375
        return node.outputs[0]

    node = tree.nodes.new("ShaderNodeScript")
    node.mode = "INTERNAL"
    node.script = bpy.data.texts.new("medium.osl")
    node.script.from_string(
        """#include "stdcycles.h"
shader homogeneous_medium(output closure color Volume = 0) {
    Volume = color(0.25, 0.125, 0.5) * henyey_greenstein(-0.375)
           + color(0.125, 0.25, 0.25) * absorption()
           + color(0.5, 0.25, 0.125) * emission();
}
"""
    )
    messages = []
    ok = cycles_osl.update_script_node(node, lambda level, msg: messages.append(str(msg)))
    if not ok or not node.bytecode:
        raise RuntimeError(f"OSL compilation failed {messages}")
    return node.outputs["Volume"]


def scene_material():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.shading_system = True
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.samples = 4
    scene.render.resolution_x = 48
    scene.render.resolution_y = 32
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.36, 0.47, 0.68, 1.0)
    bg.inputs["Strength"].default_value = 0.45
    bpy.ops.object.camera_add(location=(0, 0, 5))
    scene.camera = bpy.context.object
    scene.camera.data.lens = 48
    bpy.ops.mesh.primitive_cube_add()
    material = bpy.data.materials.new("Fog")
    material.use_nodes = True
    bpy.context.object.data.materials.append(material)
    return material.node_tree


def render(exporter, renderer, directory, tree, scripted, strategy):
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(volume_output(tree, scripted), output.inputs["Volume"])
    original = sys.argv
    try:
        sys.argv = ["blender", "--", str(directory)]
        runpy.run_path(str(exporter), run_name="__main__")
    finally:
        sys.argv = original
    env = dict(os.environ, PSYCLES_SVM_BACKEND=strategy)
    subprocess.run(
        [renderer, directory, directory / "frame.ppm", "--backend", "fallback",
         "--width", "48", "--height", "32", "--spp", "4", "--progressive-chunk", "1"],
        cwd=directory, env=env, timeout=180, check=True,
    )
    with (directory / "frame-combined.pfm").open("rb") as image:
        assert image.readline().strip() == b"PF"
        assert image.readline().split() == [b"48", b"32"]
        dtype = "<f4" if float(image.readline()) < 0.0 else ">f4"
        rgb = np.frombuffer(image.read(), dtype=dtype).reshape(32, 48, 3)
        assert np.isfinite(rgb).all()
        assert np.max(np.abs(rgb[16, 24] - rgb[0, 0])) > 0.05, "the fog did not appear"
        return rgb


def main():
    exporter, renderer = (Path(arg).resolve() for arg in sys.argv[sys.argv.index("--") + 1:])
    tree = scene_material()
    with tempfile.TemporaryDirectory(prefix="psycles-compiled-volume-") as temp:
        root = Path(temp)
        reference = render(exporter, renderer, root / "native", tree, False, "direct_jit")
        for strategy in ("direct_jit", "bytecode_vm"):
            result = render(exporter, renderer, root / strategy, tree, True, strategy)
            np.testing.assert_array_equal(result, reference, err_msg=strategy)
            print(f"Native and OSL medium RGB match for {strategy}")


if __name__ == "__main__":
    main()
