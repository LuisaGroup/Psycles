"""Smoke-test native entry points outside the build tree."""

import argparse
import ctypes
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
NVRTC = "luisa_nvrtc.exe" if sys.platform == "win32" else "luisa_nvrtc"


def check_cuda_compiler(folder, env):
    version = subprocess.check_output([folder / NVRTC, "--version"], cwd=folder, env=env)
    if not version.strip().isdigit():
        raise ValueError(f"Unexpected NVRTC compiler version: {version!r}")
    name = b"smoke.cu\x00"
    src = b'extern "C" __global__ void smoke_kernel() {}\n\x00'
    payload = f"{len(name):016x}".encode() + name + f"{len(src):016x}".encode() + src
    result = subprocess.run(
        [folder / NVRTC, "-arch=compute_75"],
        input=payload, cwd=folder, env=env, capture_output=True,
    )
    if result.returncode != 0 or b".entry smoke_kernel" not in result.stdout:
        raise ValueError(
            f"NVRTC smoke compile failed (rc={result.returncode}): "
            f"{result.stderr.decode(errors='replace').strip()}"
        )


def check_blender_cuda(archive, work, env):
    helper = archive.extract("_runtime.py", work)
    archive.extract("bin/" + NVRTC, work)
    prepare = runpy.run_path(helper)["prepare_cuda_compiler"]
    if os.name == "posix":
        custom = work / "custom"
        custom.mkdir()
        (custom / NVRTC).touch(mode=0o600)
        try:
            prepare(custom)
        except PermissionError:
            pass
        else:
            raise AssertionError("Accepted a non-executable external compiler")
        if os.access(custom / NVRTC, os.X_OK):
            raise AssertionError("Modified an external runtime")
    prepare(work / "bin")
    check_cuda_compiler(work / "bin", env)


def exercise(args):
    cuda = any(Path(name).stem in {"libluisa-backend-cuda", "luisa-backend-cuda"}
               for name in args.runtime)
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
                            "engine.py", "scene_sync.py", "_export/geometry.py",
                            "_export/mesh.py", "_export/attributes.py"}
                if required - names:
                    raise ValueError(f"Missing extension sources at ZIP root: {required - names}")
                for script in source.rglob("*.py"):
                    member = script.relative_to(source).as_posix()
                    if archive.read(member) != script.read_bytes():
                        raise ValueError(f"Stale packaged script: {member}")
                allowed = {"bin/" + NVRTC} if cuda else set()
                unexpected = [n for n in names - allowed if n.lower().endswith((".pdb", ".exe", ".lib"))
                              or n.startswith(("bin/.data/", "bin/.cache/"))]
                if unexpected:
                    raise ValueError(f"Leaked build files: {unexpected}")
                for name in args.runtime:
                    if "bin/" + name not in names:
                        raise ValueError(f"Missing packaged entry point: {name}")
                if cuda:
                    check_blender_cuda(archive, work, clean)
                vulkan = "bin/libluisa-backend-vk.so"
                if sys.platform.startswith("linux") and vulkan in names:
                    # A public Builder constructor lets Blender's USD copy
                    # replace glslang's constructor during shader compilation.
                    module = archive.extract(vulkan, work)
                    exports = subprocess.check_output(
                        ["nm", "-D", "--defined-only", "--demangle", module], text=True)
                    if "spv::Builder::Builder(" in exports:
                        raise ValueError("Vulkan backend exposes glslang to Blender's symbol scope")
            return

        command = [args.cmake, "--install", args.build, "--prefix", work,
                   "--component", args.component]
        if args.config:
            command += ["--config", args.config]
        subprocess.run(command, check=True, cwd=work)
        folder = work / "bin"
        if cuda:
            check_cuda_compiler(folder, clean)
        for name in args.runtime:
            if not (folder / name).is_file():
                raise ValueError(f"Missing installed entry point: {name}")
        capi = {"psycles_capi.dll", "libpsycles_capi.so", "libpsycles_capi.dylib"}
        for bridge in capi.intersection(args.runtime):
            clean.pop("PSYCLES_CAPI_LIB", None)
            for relative in ("bin/psycles_core.py", "include/psycles/bridge/capi/api.h"):
                source = (ROOT / "src/bridge/capi/psycles_core.py" if relative.startswith("bin/")
                          else ROOT / relative)
                if (work / relative).read_bytes() != source.read_bytes():
                    raise ValueError(f"Stale C API binding: {relative}")
            subprocess.run([sys.executable, "-I", "-B", "-c", """
import pathlib
import sys
root = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import psycles_core
lib = psycles_core.load_capi()
if pathlib.Path(lib._name) != root / sys.argv[2]:
    raise ValueError(f"Loaded unexpected C API library {lib._name}")
with psycles_core.CoreSceneBuilder(lib) as scene:
    if not scene.materials.diffuse("Package", (0.4, 0.5, 0.6)):
        raise ValueError("C API material construction failed")
""", folder, bridge], cwd=work, env=clean, check=True)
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
