"""Smoke-test native entry points outside the build tree."""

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
    clean = os.environ.copy()
    for key in list(clean):
        if key.startswith(("DYLD_", "LD_")):
            clean.pop(key)
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetErrorMode(0x8003)
        system = Path(os.environ["SystemRoot"])
        clean["PATH"] = os.pathsep.join(map(str, [system / "System32", system]))
    else:
        clean["PATH"] = os.defpath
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
                source = ROOT / "src/bridge/blender/addon/psycles"
                required = {"__init__.py", "blender_manifest.toml", "bridge.py",
                            "engine.py", "scene_sync.py", "_export/geometry.py"}
                if required - names:
                    raise ValueError(f"Missing extension sources at ZIP root: {required - names}")
                for script in source.rglob("*.py"):
                    member = script.relative_to(source).as_posix()
                    if archive.read(member) != script.read_bytes():
                        raise ValueError(f"Stale packaged script: {member}")
                unexpected = [n for n in names if n.lower().endswith((".pdb", ".exe", ".lib"))
                              or n.startswith(("bin/.data/", "bin/.cache/"))]
                if unexpected:
                    raise ValueError(f"Leaked build files: {unexpected}")
                for name in args.runtime:
                    if "bin/" + name not in names:
                        raise ValueError(f"Missing packaged entry point: {name}")
            return

        command = [args.cmake, "--install", args.build, "--prefix", work,
                   "--component", args.component]
        if args.config:
            command += ["--config", args.config]
        subprocess.run(command, check=True, cwd=work)
        folder = work / "bin"
        for name in args.runtime:
            if not (folder / name).is_file():
                raise ValueError(f"Missing installed entry point: {name}")
        capi = {"psycles_capi.dll", "libpsycles_capi.so", "libpsycles_capi.dylib"}
        for bridge in capi.intersection(args.runtime):
            subprocess.run([sys.executable, "-I", "-B", ROOT / "tests/test_capi_exports.py",
                            folder / bridge], cwd=work, env=clean, check=True)
        for name in args.runtime:
            if Path(name).stem in {"psycles_pbrt_inspect", "psycles_render_pbrt_scene"}:
                subprocess.run([folder / name, ROOT / "tests/fixtures/pbrt/nested/entry.pbrt",
                                "--inspect"], cwd=work, env=clean, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cmake", "component", "build", "config"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("runtime", nargs="+")
    exercise(parser.parse_args())
