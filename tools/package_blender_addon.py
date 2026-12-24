#!/usr/bin/env python3
"""Stage and package the Psycles Blender extension (.zip) with native libraries."""

from __future__ import annotations

import argparse
import ast
import filecmp
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_ADDON_SOURCE = _REPO_ROOT / "src/bridge/blender/addon" / "psycles"

_EXCLUDE_DIR_NAMES = {"__pycache__", ".git", ".cache", ".data", "tests"}
_EXCLUDE_FILE_SUFFIXES = {".pyc", ".pyo", ".pdb", ".lib", ".exp", ".ilk", ".exe", ".a"}


def _bridge_filename() -> str:
    return {"win32": "psycles_blender.dll", "darwin": "libpsycles_blender.dylib"}.get(
        sys.platform, "libpsycles_blender.so"
    )


def detect_platform_tag() -> str:
    machine = platform.machine().lower()
    if sys.platform == "win32":
        return "windows-arm64" if "arm" in machine or "aarch64" in machine else "windows-x64"
    if sys.platform == "darwin":
        return "macos-arm64" if "arm" in machine or "aarch64" in machine else "macos-x64"
    return "linux-arm64" if "arm" in machine or "aarch64" in machine else "linux-x64"


def _is_runtime_payload(path: pathlib.Path) -> bool:
    if not path.is_file():
        return False
    if path.suffix.lower() in _EXCLUDE_FILE_SUFFIXES:
        return False
    if sys.platform == "win32":
        return path.suffix.lower() in {".dll", ".bc", ".hipfb"}
    if sys.platform == "darwin":
        return path.suffix.lower() in {".dylib", ".so", ".metallib"}
    return bool(re.search(r"\.so(?:\.\d+)*$", path.name)) or path.suffix.lower() in {".bc", ".hipfb"}


def _runtime_key(name: str) -> str:
    # Keep ELF and Mach-O loader spellings, including versioned aliases.
    # A Windows DLL import may spell a module using different capitalization.
    return name.casefold() if sys.platform == "win32" else name


def _copy_addon_tree(src: pathlib.Path, dst: pathlib.Path) -> None:
    def _ignore(_directory: str, names: list[str]) -> set[str]:
        ignored: set[str] = set()
        for name in names:
            if name in _EXCLUDE_DIR_NAMES or name == ".DS_Store":
                ignored.add(name)
            elif name.endswith((".pyc", ".pyo")):
                ignored.add(name)
        return ignored

    shutil.copytree(src, dst, ignore=_ignore, dirs_exist_ok=True)


def _stage_runtime_component(
    build_dir: pathlib.Path, dst_bin: pathlib.Path, config: str | None
) -> bool:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return False
    settings = {}
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("CMAKE_COMMAND:", "CMAKE_BUILD_TYPE:", "CMAKE_CONFIGURATION_TYPES:")):
            name, _, value = line.partition("=")
            settings[name.split(":")[0]] = value
    # Single-config generators can legitimately have an empty build type.
    if config is None:
        config = "Release" if settings.get("CMAKE_CONFIGURATION_TYPES") else settings.get("CMAKE_BUILD_TYPE", "")
    script = build_dir / f"PsyclesBlenderRuntime-{config}.cmake"
    if not script.exists():
        if (build_dir / f"PsyclesRuntime-{config}.cmake").exists():
            raise FileNotFoundError("Blender bridge not configured. Enable PSYCLES_BUILD_BLENDER_PLUGIN.")
        if any(p.name.startswith("PsyclesBlenderRuntime-") for p in build_dir.iterdir()):
            raise FileNotFoundError(f"Blender runtime unavailable for configuration {config!r}")
        return False
    command = settings.get("CMAKE_COMMAND") or "cmake"
    args = [command, "--install", str(build_dir), "--prefix", str(dst_bin.parent),
            "--component", "PsyclesBlenderRuntime"]
    if config:
        args += ["--config", config]
    subprocess.run(args, check=True)
    return True


def _check_runtime_archive(
    archive: pathlib.Path, scratch: pathlib.Path, source_bin: pathlib.Path
) -> None:
    """Load the actual zip payload without the developer SDK or a running Blender."""
    with zipfile.ZipFile(archive) as zf:
        # Read the packaged Python ABI constant without importing bpy or
        # NumPy into the packaging environment.
        tree = ast.parse(zf.read("bridge.py"))
        versions = [
            ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "PSYCLES_CAPI_VERSION"
                    for t in node.targets)
        ]
        if len(versions) != 1 or type(versions[0]) is not int:
            raise ValueError("Missing or ambiguous PSYCLES_CAPI_VERSION in bridge.py")
        for item in zf.infolist():
            if item.filename.startswith("bin/") and not item.is_dir():
                zf.extract(item, scratch)
    folder = scratch / "bin"
    bridge = _bridge_filename()
    if not (folder / bridge).is_file():
        raise FileNotFoundError(f"Packaged archive is missing bin/{bridge}")
    for source in source_bin.rglob("*"):
        if source.is_file():
            delivered = folder / source.relative_to(source_bin)
            if not delivered.is_file() or not filecmp.cmp(source, delivered, shallow=False):
                raise ValueError(f"Archive omitted or changed {source.relative_to(source_bin)}")
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("LD_", "DYLD_")) or key == "PSYCLES_BLENDER_LIB_DIR":
            env.pop(key)
    if sys.platform == "win32":
        system = pathlib.Path(os.environ["SystemRoot"])
        env["PATH"] = os.pathsep.join([str(system / "System32"), str(system)])
    else:
        env["PATH"] = os.defpath
    check = """
import ctypes
import os
import pathlib
import sys
root = pathlib.Path.cwd()
if sys.platform == 'win32':
    ctypes.windll.kernel32.SetErrorMode(0x8003)
    directory = os.add_dll_directory(str(root))
plugin = ctypes.CDLL(str(root / sys.argv[2]))
plugin.psycles_capi_version.restype = ctypes.c_uint32
version = plugin.psycles_capi_version()
if version != int(sys.argv[1]):
    raise RuntimeError(f'Blender C API version {version}, expected {sys.argv[1]}')
for binary in sorted(root.iterdir()):
    if (binary.name.startswith(('libluisa-backend-', 'luisa-backend-'))
            and binary.suffix.lower() in {'.dll', '.dylib', '.so'}):
        ctypes.CDLL(str(binary))
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", check, str(versions[0]), bridge],
                   cwd=folder, env=env, check=True)


def _copy_runtime_binaries(
    build_dir: pathlib.Path, dst_bin: pathlib.Path, config: str | None = None
) -> int:
    dst_bin.mkdir(parents=True, exist_ok=True)
    required = _bridge_filename()
    if _stage_runtime_component(build_dir, dst_bin, config):
        if not (dst_bin / required).is_file():
            raise FileNotFoundError(f"CMake did not install {required}")
        return sum(p.is_file() for p in dst_bin.iterdir())
    # Legacy flat builds may already contain deployed libraries.
    search_dirs = [build_dir / "bin", build_dir]
    sources: dict[str, pathlib.Path] = {}
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir()):
            if not _is_runtime_payload(entry):
                continue
            key = _runtime_key(entry.name)
            previous = sources.get(key)
            if previous is not None:
                if not filecmp.cmp(previous, entry, shallow=False):
                    raise ValueError(f"Conflicting runtime libraries: {previous} and {entry}")
                continue
            sources[key] = entry
    if _runtime_key(required) not in sources:
        raise FileNotFoundError(
            f"Required bridge library {required!r} not found under {build_dir}"
        )
    for source in sources.values():
        target = dst_bin / source.name
        if target.exists():
            raise FileExistsError(f"Staging filesystem cannot preserve library name {source.name}")
        shutil.copy2(source, target)
    return len(sources)


def _inject_manifest_platform(manifest_path: pathlib.Path, platform_tag: str) -> None:
    text = manifest_path.read_text(encoding="utf-8")
    if "platforms =" in text:
        return
    lines = text.splitlines()
    insert_at = 0
    for idx, line in enumerate(lines):
        if line.startswith("blender_version_min"):
            insert_at = idx + 1
            break
    if insert_at == 0:
        insert_at = len(lines)
    lines.insert(insert_at, f'platforms = ["{platform_tag}"]')
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_zip_fallback(source_dir: pathlib.Path, output_zip: pathlib.Path) -> None:
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(source_dir).as_posix())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-dir",
        type=pathlib.Path,
        required=True,
        help="CMake build directory containing bin/psycles_blender and Luisa backends",
    )
    parser.add_argument("--config", help="CMake configuration, e.g. Release or Debug")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Output .zip path (defaults to psycles-<platform>.zip in cwd)",
    )
    parser.add_argument(
        "--blender",
        type=pathlib.Path,
        default=None,
        help="Optional Blender executable to validate/build (and --install) the extension",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="Install the built .zip into Blender's user_default repository and enable it",
    )
    parser.add_argument(
        "--platform",
        default=detect_platform_tag(),
        help="Blender extension platform identifier (default: host platform)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.install and args.blender is None:
        raise SystemExit("--install requires --blender")

    build_dir = args.build_dir.resolve()
    output_zip = (
        args.output.resolve()
        if args.output is not None
        else pathlib.Path.cwd() / f"psycles-{args.platform}.zip"
    )
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="psycles_ext_stage_", dir=output_zip.parent) as tmp_dir:
        # Keep a prior verified archive intact if staging or loading fails.
        pending = pathlib.Path(tmp_dir) / output_zip.name
        staging = pathlib.Path(tmp_dir) / "psycles"
        _copy_addon_tree(_ADDON_SOURCE, staging)
        binary_count = _copy_runtime_binaries(build_dir, staging / "bin", args.config)
        _inject_manifest_platform(staging / "blender_manifest.toml", args.platform)
        print(f"Staged extension at {staging} ({binary_count} runtime binaries)")

        if args.blender is not None:
            blender = str(args.blender.resolve())
            subprocess.run(
                [blender, "--command", "extension", "validate", str(staging)],
                check=True,
            )
            subprocess.run(
                [
                    blender,
                    "--command",
                    "extension",
                    "build",
                    "--source-dir",
                    str(staging),
                    "--output-filepath",
                    str(pending),
                ],
                check=True,
            )
        else:
            _build_zip_fallback(staging, pending)

        _check_runtime_archive(pending, pathlib.Path(tmp_dir) / "verify", staging / "bin")
        pending.replace(output_zip)
        if args.install:
            subprocess.run(
                [str(args.blender.resolve()), "--command", "extension", "install-file",
                 "-r", "user_default", "-e", str(output_zip)],
                check=True,
            )

    size_mb = output_zip.stat().st_size / (1024.0 * 1024.0)
    print(f"Built extension archive: {output_zip} ({size_mb:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
