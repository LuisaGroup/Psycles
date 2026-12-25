"""Round-trip native pass data through Blender's RenderPass.rect API."""

import ctypes
from pathlib import Path
import sys

import bpy
import numpy as np


WIDTH, HEIGHT = 13, 9
PASSES = (
    ("Combined", "RGBA", "COLOR"),
    ("Noisy Image", "RGBA", "COLOR"),
    ("Probe Vector", "XYZ", "VECTOR"),
    ("Probe Value", "X", "VALUE"),
)
completed = []


class BufferProbe(bpy.types.RenderEngine):
    bl_idname = "PSYCLES_BUFFER_PROBE"
    bl_label = "Psycles pass writer probe"

    def update_render_passes(self, scene, renderlayer):
        for name, ids, kind in PASSES:
            self.register_pass(scene, renderlayer, name, len(ids), ids, kind)

    def render(self, depsgraph):
        from psycles.engine import _write_render_pass

        result = self.begin_result(0, 0, WIDTH, HEIGHT)
        try:
            passes = result.layers[0].passes
            references = {}
            for index, (name, ids, _) in enumerate(PASSES):
                shape = (HEIGHT, WIDTH, len(ids))
                size = WIDTH * HEIGHT * len(ids)
                storage = (ctypes.c_float * size)()
                pointer = ctypes.cast(storage, ctypes.POINTER(ctypes.c_float))
                pixels = np.ctypeslib.as_array(pointer, shape=shape)
                pixels.flat[:] = np.arange(size, dtype=np.float32) / 8.0 - index
                if name == "Probe Vector":
                    pixels = pixels[::-1, :, :]
                if name == "Probe Value":
                    pixels = pixels.astype(np.float64)
                references[name] = pixels.astype(np.float32, copy=True).ravel()
                print(name, "source format", memoryview(pixels).format, flush=True)
                _write_render_pass(passes[name], pixels, size)
                pixels.fill(0)
            for name, expected in references.items():
                output = np.empty_like(expected)
                passes[name].rect.foreach_get(output)
                np.testing.assert_array_equal(output, expected)
                completed.append(name)
        finally:
            self.end_result(result)


def main():
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--") + 1]).resolve()))
    bpy.utils.register_class(BufferProbe)
    scene = bpy.context.scene
    try:
        scene.render.engine = BufferProbe.bl_idname
        scene.render.resolution_x = WIDTH
        scene.render.resolution_y = HEIGHT
        scene.render.resolution_percentage = 100
        bpy.ops.render.render()
        assert completed == [name for name, _, _ in PASSES], completed
        print("Blender pass buffer round-trip passed", completed)
    finally:
        bpy.utils.unregister_class(BufferProbe)


if __name__ == "__main__":
    main()
