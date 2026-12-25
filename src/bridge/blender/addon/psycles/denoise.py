"""Final-frame Open Image Denoise using the library bundled with Blender.

All images are scene-linear. The native pass buffers belong to the session
and remain available for progressive updates, the compositor and raw AOVs.
"""

from __future__ import annotations

from contextlib import ExitStack
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import pathlib
import sys
from typing import Any

import numpy as np

from . import bridge


@dataclass(frozen=True)
class Settings:
    denoiser: str
    inputs: str
    prefilter: str
    quality: str
    use_gpu: bool
    threads: int


def settings(scene: Any, layer: Any) -> Settings | None:
    cycles = getattr(scene, "cycles", None)
    if not getattr(cycles, "use_denoising", False):
        return None
    if not getattr(getattr(layer, "cycles", None), "use_denoising", True):
        return None
    return Settings(
        cycles.denoiser, cycles.denoising_input_passes, cycles.denoising_prefilter,
        cycles.denoising_quality, getattr(cycles, "denoising_use_gpu", False),
        int(scene.render.threads),
    )


def request_guides(options: Settings, passes: list[tuple[int, int, str, str]]) -> dict[str, int]:
    """Append only missing guides. Keep user-visible pass indices stable."""
    if options.denoiser != "OPENIMAGEDENOISE" or options.inputs == "RGB":
        return {}
    requested = [("albedo", bridge.PASS_KIND_DENOISING_ALBEDO, "Denoising Albedo")]
    if options.inputs == "RGB_ALBEDO_NORMAL":
        requested.append(("normal", bridge.PASS_KIND_DENOISING_NORMAL, "Denoising Normal"))
    indices = {kind: i for i, (kind, *_) in enumerate(passes)}
    guides = {}
    for name, kind, label in requested:
        if kind not in indices:
            indices[kind] = len(passes)
            passes.append((kind, 3, label, ""))
        guides[name] = indices[kind]
    return guides


def _library_path() -> pathlib.Path:
    import bpy

    root = pathlib.Path(bpy.app.binary_path).resolve().parent
    if sys.platform == "win32":
        candidates = (root / "blender.shared" / "OpenImageDenoise.dll", root / "OpenImageDenoise.dll")
    elif sys.platform == "darwin":
        candidates = tuple(folder / name
                           for folder in (root.parent / "Resources/lib", root.parent / "Frameworks", root / "lib")
                           for name in ("libOpenImageDenoise.2.dylib", "libOpenImageDenoise.dylib"))
    else:
        candidates = (root / "lib/libOpenImageDenoise.so.2", root / "lib/libOpenImageDenoise.so")
    for path in candidates:
        if path.is_file():
            return path
    raise RuntimeError("Blender's Open Image Denoise 2 library is unavailable")


@lru_cache(maxsize=1)
def _library() -> ct.CDLL:
    """Keep the Blender library loaded. Devices, buffers and filters are per render."""
    lib = ct.CDLL(str(_library_path()))
    ptr, string, integer, size = ct.c_void_p, ct.c_char_p, ct.c_int, ct.c_size_t

    def bind(name: str, result: Any, *args: Any) -> None:
        fn = getattr(lib, "oidn" + name)
        fn.argtypes = args
        fn.restype = result

    bind("NewDevice", ptr, integer)
    bind("SetDeviceInt", None, ptr, string, integer)
    bind("GetDeviceInt", integer, ptr, string)
    bind("GetDeviceError", integer, ptr, ct.POINTER(string))
    bind("CommitDevice", None, ptr)
    bind("ReleaseDevice", None, ptr)
    bind("NewFilter", ptr, ptr, string)
    bind("SetFilterBool", None, ptr, string, ct.c_bool)
    bind("SetFilterInt", None, ptr, string, integer)
    bind("SetFilterImage", None, ptr, string, ptr, integer, size, size, size, size, size)
    bind("CommitFilter", None, ptr)
    bind("ExecuteFilter", None, ptr)
    bind("ReleaseFilter", None, ptr)
    bind("NewBuffer", ptr, ptr, size)
    bind("ReadBuffer", None, ptr, size, size, ptr)
    bind("WriteBuffer", None, ptr, size, size, ptr)
    bind("ReleaseBuffer", None, ptr)
    return lib


def _check(lib: ct.CDLL, device: Any) -> None:
    message = ct.c_char_p()
    code = lib.oidnGetDeviceError(device, ct.byref(message))
    if code:
        reason = message.value.decode(errors="replace") if message.value else f"error {code}"
        raise RuntimeError(f"Open Image Denoise: {reason}")


_DEVICE_DEFAULT, _DEVICE_CPU = 0, 1
_FLOAT3 = 3
_QUALITY = {"FAST": 4, "BALANCED": 5, "HIGH": 6}


def denoise(options: Settings, combined: np.ndarray, guides: dict[str, np.ndarray]) -> np.ndarray:
    """Return a new RGBA image. Alpha and input buffers are never filtered in place."""
    if options.denoiser != "OPENIMAGEDENOISE":
        raise RuntimeError(f"Psycles does not support {options.denoiser} denoising")
    if combined.ndim != 3 or combined.shape[2] != 4 or combined.dtype != np.float32:
        raise ValueError("Expected a float32 RGBA Combined pass")
    height, width = combined.shape[:2]
    rgb_shape = (height, width, 3)
    if not width or not height or any(data.shape != rgb_shape for data in guides.values()):
        raise ValueError("Invalid denoising image dimensions")
    if not guides.keys() <= {"albedo", "normal"}:
        raise ValueError("Unknown denoising guide")
    lib = _library()
    with ExitStack() as resources:
        device = lib.oidnNewDevice(_DEVICE_DEFAULT if options.use_gpu else _DEVICE_CPU)
        if not device:
            _check(lib, None)
            raise RuntimeError("Could not create an Open Image Denoise device")
        resources.callback(lib.oidnReleaseDevice, device)
        if lib.oidnGetDeviceInt(device, b"versionMajor") != 2:
            raise RuntimeError("Psycles requires Open Image Denoise 2")
        if lib.oidnGetDeviceInt(device, b"type") == _DEVICE_CPU:
            lib.oidnSetDeviceInt(device, b"numThreads", options.threads)
        lib.oidnCommitDevice(device)
        _check(lib, device)
        rgb = np.empty(rgb_shape, dtype=np.float32)

        def buffer(data: np.ndarray | None = None) -> Any:
            handle = lib.oidnNewBuffer(device, rgb.nbytes)
            if not handle:
                _check(lib, device)
                raise RuntimeError("Could not allocate a denoising buffer")
            resources.callback(lib.oidnReleaseBuffer, handle)
            if data is not None:
                pixels = np.ascontiguousarray(data, dtype=np.float32)
                lib.oidnWriteBuffer(handle, 0, pixels.nbytes, pixels.ctypes.data)
                _check(lib, device)
            return handle

        def execute(images: dict[str, Any], output: Any) -> None:
            filt = lib.oidnNewFilter(device, b"RT")
            if not filt:
                _check(lib, device)
                raise RuntimeError("Could not create an Open Image Denoise RT filter")
            try:
                for name, image in (*images.items(), ("output", output)):
                    lib.oidnSetFilterImage(filt, name.encode(), image, _FLOAT3, width, height, 0, 0, 0)
                if "color" in images:
                    lib.oidnSetFilterBool(filt, b"hdr", True)
                    lib.oidnSetFilterBool(filt, b"cleanAux", options.prefilter != "FAST")
                lib.oidnSetFilterInt(filt, b"quality", _QUALITY[options.quality])
                lib.oidnCommitFilter(filt)
                _check(lib, device)
                lib.oidnExecuteFilter(filt)
                _check(lib, device)
            finally:
                lib.oidnReleaseFilter(filt)

        images = {name: buffer(pixels) for name, pixels in guides.items()}
        if options.prefilter == "ACCURATE":
            for name, image in images.items():
                execute({name: image}, image)
        images["color"] = buffer(combined[:, :, :3])
        output = buffer()
        execute(images, output)
        lib.oidnReadBuffer(output, 0, rgb.nbytes, rgb.ctypes.data)
        _check(lib, device)
    if not np.isfinite(rgb).all():
        raise RuntimeError("Open Image Denoise returned non-finite pixels")
    result = combined.copy()
    result[:, :, :3] = rgb
    return result
