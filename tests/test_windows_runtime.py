"""Exercise Windows SDK deployment in a private bin directory with a system-only PATH."""

import argparse
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


@contextmanager
def runtime_directory():
    folder = tempfile.TemporaryDirectory(prefix="Psycles runtime (repair) ")
    try:
        yield Path(folder.name)
    finally:
        # The loader can briefly retain a mapped EXE after subprocess.run()
        # returns. Retry only that sharing violation, never a failed probe.
        deadline = time.monotonic() + 2.0
        while True:
            try:
                folder.cleanup()
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) != 32 or time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)


def exercise(args):
    ctypes.windll.kernel32.SetErrorMode(0x8003)
    system = Path(os.environ["SystemRoot"])
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(map(str, [system / "System32", system]))
    with runtime_directory() as work:
        providers = Path(__file__).with_name("test_windows_providers.cmake")
        subprocess.run([args.cmake, f"-DWORK={work.as_posix()}", "-P", providers],
                       cwd=work, check=True)
        root = work / "bin"
        manifest = work / "manifest.txt"
        stage = [args.cmake, f"-DINPUTS={args.inputs}", f"-DDESTINATION={root.as_posix()}",
                 f"-DMANIFEST={manifest.as_posix()}", "-P", args.script]
        subprocess.run(stage, cwd=work, check=True)
        sources = [Path(s) for s in manifest.read_text(encoding="utf-8").splitlines()[1:] if s]
        if any(source.parent == args.pbrt.parent for source in sources):
            raise AssertionError("The build output cannot be a source for the SDK runtime")
        names = {p.name.lower() for p in sources}
        missing = {name.lower() for name in args.expected} - names
        if missing:
            raise AssertionError(f"Missing required image DLLs {sorted(missing)}")
        if len(names) != len(sources):
            raise AssertionError("Multiple providers for the same Windows DLL")
        if names & {"kernel32.dll", "ntdll.dll", "user32.dll"}:
            raise AssertionError("Bundled a system DLL")
        # Simulate a partial extraction, then an interrupted overwrite.
        # These are private test copies, never files from the original build.
        resources = []
        if args.usd_dir:
            resources.append((Path(args.usd_dir) / "usd/plugInfo.json", root / "usd/plugInfo.json"))
            plugins = Path(args.usd_dir).parent / "plugin/usd"
            if (plugins / "usdShaders.dll").is_file():
                for asset in ("usdShaders.dll", "plugInfo.json", "usdShaders/resources/plugInfo.json"):
                    resources.append((plugins / asset, work / "plugin/usd" / asset))
        for source, staged in resources:
            if staged.read_bytes() != source.read_bytes():
                raise AssertionError(f"Unexpected OpenUSD asset {staged}")
            staged.rename(staged.with_suffix(".missing"))
        for index, source in enumerate(sources):
            staged = root / source.name
            if index % 2 == 0:
                staged.rename(work / source.name)
            else:
                staged.write_bytes(b"incomplete")
        subprocess.run(stage, cwd=work, check=True)
        payload = [(source, root / source.name) for source in sources]
        for source, staged in payload + resources:
            if staged.read_bytes() != source.read_bytes():
                raise AssertionError(f"Failed to restore {staged}")

        for path in args.library:
            if path.suffix.lower() == ".dll":
                shutil.copyfile(path, root / path.name)
        for exe, argv in [(args.pbrt, ["fixtures/pbrt/nested/entry.pbrt"]),
                          (args.linear, ["test_linear_light.ocio"]), (args.openexr, [])]:
            if exe is None:
                continue
            prog = root / exe.name
            shutil.copyfile(exe, prog)
            subprocess.run([prog, *(Path(__file__).parent.resolve() / s for s in argv)],
                           cwd=root, env=env, check=True)
        print(f"Verified recovery of {len(sources)} DLLs with no SDK on PATH")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cmake", "script", "inputs"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--expected", action="append", default=[])
    parser.add_argument("--usd-dir")
    parser.add_argument("--library", action="append", type=Path, required=True)
    parser.add_argument("--pbrt", type=Path, required=True)
    parser.add_argument("--linear", type=Path, required=True)
    parser.add_argument("--openexr", type=Path)
    exercise(parser.parse_args())
