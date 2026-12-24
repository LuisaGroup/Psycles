"""Exercise codec deployment in a private bin directory with a system-only PATH."""

import argparse
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def exercise(args):
    ctypes.windll.kernel32.SetErrorMode(0x8003)
    system = Path(os.environ["SystemRoot"])
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(map(str, [system / "System32", system]))
    with tempfile.TemporaryDirectory(prefix="Psycles runtime (repair) ") as folder:
        work = Path(folder)
        root = work / "bin"
        manifest = work / "manifest.txt"
        stage = [args.cmake, f"-DIMAGE_DLLS={args.images}", f"-DZLIB_IMPORT={args.zlib}",
                 f"-DDESTINATION={root.as_posix()}", f"-DMANIFEST={manifest.as_posix()}",
                 f"-DDUMPBIN={args.dumpbin}", f"-DEXTRA_DIRS={args.extra}", "-P", args.script]
        subprocess.run(stage, cwd=work, check=True)
        sources = [Path(s) for s in manifest.read_text(encoding="utf-8").splitlines()[1:] if s]
        if args.images and not sources:
            raise AssertionError("Missing image dependency list")
        names = {p.name.lower() for p in sources}
        if names & {"kernel32.dll", "ntdll.dll", "user32.dll"}:
            raise AssertionError("Bundled a system DLL")
        # Simulate a partial extraction, then an interrupted overwrite.
        # These are private test copies, never files from the original build.
        for index, source in enumerate(sources):
            staged = root / source.name
            if index % 2 == 0:
                staged.rename(work / source.name)
            else:
                staged.write_bytes(b"incomplete")
        subprocess.run(stage, cwd=work, check=True)
        for source in sources:
            if (root / source.name).read_bytes() != source.read_bytes():
                raise AssertionError(f"Failed to restore {source.name}")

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
    for key in ("cmake", "script", "dumpbin", "images", "zlib", "extra"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--library", action="append", type=Path, required=True)
    parser.add_argument("--pbrt", type=Path, required=True)
    parser.add_argument("--linear", type=Path, required=True)
    parser.add_argument("--openexr", type=Path)
    exercise(parser.parse_args())
