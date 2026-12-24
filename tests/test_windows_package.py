"""Smoke-test installed Windows entry points outside the build tree."""

import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def exercise(args):
    ctypes.windll.kernel32.SetErrorMode(0x8003)
    system = Path(os.environ["SystemRoot"])
    clean = os.environ.copy()
    clean["PATH"] = os.pathsep.join(map(str, [system / "System32", system]))
    clean.pop("PXR_PLUGINPATH_NAME", None)
    with tempfile.TemporaryDirectory(prefix="Psycles package ") as folder:
        work = Path(folder)
        if args.component == "PsyclesBlenderRuntime":
            package = work / "psycles.zip"
            command = [sys.executable, "-B", ROOT / "tools/package_blender_addon.py",
                       "--build-dir", args.build, "--output", package]
            if args.config:
                command += ["--config", args.config]
            subprocess.run(command, check=True, cwd=work)
            with zipfile.ZipFile(package) as archive:
                names = set(archive.namelist())
                unexpected = [n for n in names if n.lower().endswith((".pdb", ".exe", ".lib"))
                              or n.startswith(("bin/.data/", "bin/.cache/"))]
                if unexpected:
                    raise ValueError(f"Leaked build files: {unexpected}")
                for name in args.runtime:
                    if "bin/" + name not in names:
                        raise ValueError(f"Missing packaged Windows entry point: {name}")
            return

        command = [args.cmake, "--install", args.build, "--prefix", work,
                   "--component", args.component]
        if args.config:
            command += ["--config", args.config]
        subprocess.run(command, check=True, cwd=work)
        folder = work / "bin"
        for name in args.runtime:
            if not (folder / name).is_file():
                raise ValueError(f"Missing installed Windows entry point: {name}")
        if "psycles_capi.dll" in args.runtime:
            subprocess.run([sys.executable, "-I", "-B", ROOT / "tests/test_capi_exports.py",
                            folder / "psycles_capi.dll"], cwd=work, env=clean, check=True)
        for name in ("psycles_pbrt_inspect.exe", "psycles_render_pbrt_scene.exe"):
            if name in args.runtime:
                subprocess.run([folder / name, ROOT / "tests/fixtures/pbrt/nested/entry.pbrt",
                                "--inspect"], cwd=work, env=clean, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cmake", "component", "build", "config"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("runtime", nargs="+")
    exercise(parser.parse_args())
