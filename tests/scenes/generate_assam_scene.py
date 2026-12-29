"""Generate the Assam still life, including the full orange and the cut surface.

    blender -b --factory-startup --python-exit-code 1 \\
        -P tests/scenes/generate_assam_scene.py -- <out_dir> [--camera 08]

The result is <out_dir>/scene.blend. Building the juice cells requires
CMake and a C++20 compiler. The saved scene has no runtime dependencies.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--camera", default="01", choices=[f"{i:02}" for i in range(1, 9)])
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    output = args.out_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Blender's -P does not add the directory of the script to sys.path.
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    try:
        from assam import citrus, table, tea
    finally:
        sys.path.pop(0)

    with TemporaryDirectory(dir=output) as tmp:
        subprocess.run(["cmake", "-S", here / "assam", "-B", tmp, "-DCMAKE_BUILD_TYPE=Release"], check=True)
        subprocess.run(["cmake", "--build", tmp, "--config", "Release", "--target", "cells"], check=True)
        table.build_table()
        cut, sources = citrus.build_citrus(Path(tmp))
    citrus.place_citrus(cut, sources)
    tea.build_tea()
    scene = bpy.context.scene
    scene.camera = next(
        o for o in scene.objects if o.type == "CAMERA" and o.name.startswith(args.camera + " ")
    )
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "scene.blend"), compress=True)


if __name__ == "__main__":
    main()
