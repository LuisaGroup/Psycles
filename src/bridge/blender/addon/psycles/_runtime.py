"""Prepare the native CUDA helper before LuisaCompute opens a device."""

import os
from pathlib import Path
import stat
import sys


def prepare_cuda_compiler(runtime_dir: Path) -> None:
    compiler = runtime_dir / ("luisa_nvrtc.exe" if sys.platform == "win32" else "luisa_nvrtc")
    if not compiler.is_file():
        # CUDA LLVM codegen builds do not ship a standalone luisa_nvrtc binary.
        return
    if os.name != "posix" or os.access(compiler, os.X_OK):
        return

    # Blender uses zipfile.extract, which drops the Unix executable bit.
    # Only repair the extension's own file, never a user-selected runtime.
    if runtime_dir.resolve() == Path(__file__).resolve().parent / "bin":
        with os.fdopen(os.open(compiler, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            info = os.fstat(stream.fileno())
            if stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid():
                os.fchmod(stream.fileno(), stat.S_IMODE(info.st_mode) | stat.S_IXUSR)
    if not os.access(compiler, os.X_OK):
        raise PermissionError(f"CUDA runtime compiler is not executable: {compiler}")
