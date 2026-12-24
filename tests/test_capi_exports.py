"""Resolve the public C API and call only its device-independent version query."""

import argparse
from contextlib import ExitStack
import ctypes
import os
from pathlib import Path
import re
import sys


HEADER = Path(__file__).resolve().parents[1] / "include/psycles/bridge/capi/psycles_capi.h"


def public_api():
    source = re.sub(r"/\*.*?\*/|//[^\n]*", " ", HEADER.read_text(encoding="utf-8"), flags=re.S)
    version = re.search(r"^#define\s+PSYCLES_CORE_CAPI_VERSION\s+(\d+)[uU]?\b", source, re.M)
    if not version or not re.search(
        r"PSYCLES_CAPI_EXPORT\s+uint32_t\s+psycles_core_capi_version\s*\(\s*void\s*\)\s*;",
        source,
    ):
        raise ValueError("Missing or unsupported C API version declaration")

    # Pointer return types and function names may span multiple lines.
    names = set()
    for marker in re.finditer(r"^[ \t]*PSYCLES_CAPI_EXPORT\b", source, re.M):
        declaration = source[marker.end():].split(";", 1)[0]
        match = re.match(r"[^();]*?\b(psycles_core_\w+)\s*\(", declaration)
        if not match:
            raise ValueError(f"Unrecognized C export declaration {declaration!r}")
        names.add(match[1])
    if "psycles_core_capi_version" not in names:
        raise ValueError("Missing C API version export")
    return int(version[1]), names


def verify(path):
    expected, names = public_api()
    with ExitStack() as directories:
        # Python 3.8+ on Windows does not search PATH for dependent DLLs.
        if sys.platform == "win32":
            for entry in dict.fromkeys(os.environ.get("PATH", "").split(os.pathsep)):
                directory = Path(entry.strip('"'))
                if directory.is_absolute() and directory.is_dir():
                    directories.enter_context(os.add_dll_directory(str(directory)))
        library = ctypes.CDLL(str(path.resolve(strict=True)))
        missing = sorted(name for name in names if not hasattr(library, name))
        if missing:
            raise ValueError("Missing C exports: " + ", ".join(missing))

        query = library.psycles_core_capi_version
        query.argtypes = []
        query.restype = ctypes.c_uint32
        actual = query()
        if actual != expected:
            raise ValueError(f"C API version mismatch, header {expected}, library {actual}")
        print(f"Resolved {len(names)} public C exports, C API version {actual}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="Path to the built psycles_capi shared library")
    args = parser.parse_args()
    try:
        verify(args.library)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{args.library}: {exc}\n")
