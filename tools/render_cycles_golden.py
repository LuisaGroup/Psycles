"""Render authoritative linear passes with Blender Cycles.

Usage:

    blender scene.blend --background --python render_cycles_golden.py -- \
        output.exr [width height samples seed] \
        [--cycles-device CPU|HIP] [--device-name substring] \
        [--sampling-pattern TABULATED_SOBOL] \
        [--scrambling-distance 1.0]

The output is a multilayer, 32-bit float EXR before display transforms and
without compositor modifications. It is the rendering oracle for Psycles.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import bpy

_TOOLS = pathlib.Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
sys.path.insert(0, str(_TOOLS.parent / "src/bridge/blender/addon"))

from psycles._export import build_identity, cycles_hash  # noqa: E402
import render_pass_contract  # noqa: E402


_GOLDEN_PASSES = render_pass_contract.PASSES


def _positive_integer(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return result


def _nonnegative_integer(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return result


def _arguments(scene: Any) -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        description="Render authoritative Cycles linear passes"
    )
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument(
        "width", nargs="?", type=_positive_integer, default=320
    )
    parser.add_argument(
        "height", nargs="?", type=_positive_integer, default=240
    )
    parser.add_argument(
        "samples", nargs="?", type=_positive_integer, default=128
    )
    parser.add_argument(
        "seed",
        nargs="?",
        type=_nonnegative_integer,
        default=scene.cycles.seed,
    )
    parser.add_argument(
        "--cycles-device",
        default="CPU",
        help="Cycles compute backend, for example CPU or HIP",
    )
    parser.add_argument(
        "--device-name",
        default="",
        help="case-insensitive substring required in the selected device",
    )
    parser.add_argument(
        "--metalrt",
        choices=("AUTO", "ON", "OFF"),
        default=None,
        help="optional Cycles MetalRT intersection mode when using METAL",
    )
    parser.add_argument(
        "--warmup-samples",
        type=_nonnegative_integer,
        default=0,
        help="optional untracked warmup sample count rendered before timing",
    )
    parser.add_argument(
        "--warmup-min-seconds",
        type=float,
        default=3.5,
        help=(
            "minimum warmup window in seconds so background Metal PSO "
            "specialization finishes before the timed render"
        ),
    )
    parser.add_argument(
        "--sampling-pattern",
        default="TABULATED_SOBOL",
        help="Cycles sampling pattern used by the reference render",
    )
    parser.add_argument(
        "--scrambling-distance",
        type=float,
        default=1.0,
        help="Cycles sampler scrambling distance",
    )
    return parser.parse_args(argv)


def _device_record(device: Any) -> dict[str, Any]:
    return {
        "name": device.name,
        "type": device.type,
        "id": device.id,
    }


def _configure_cycles_device(
    scene: Any,
    requested_type: str,
    requested_name: str,
    metalrt_mode: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    compute_type = requested_type.strip().upper()
    name_filter = requested_name.strip().casefold()
    if not compute_type:
        raise ValueError("the Cycles device type is empty")

    preferences = bpy.context.preferences.addons[
        "cycles"
    ].preferences
    if compute_type == "CPU":
        preferences.get_devices()
        selected = [
            device
            for device in preferences.devices
            if device.type == "CPU"
            and (
                not name_filter
                or name_filter in device.name.casefold()
            )
        ]
        selected_ids = {device.id for device in selected}
        for device in preferences.devices:
            device.use = device.id in selected_ids
        if not selected:
            raise RuntimeError(
                "Cycles did not expose a CPU device matching "
                f"{requested_name!r}"
            )
        scene.cycles.device = "CPU"
        return [_device_record(device) for device in selected], None

    try:
        preferences.compute_device_type = compute_type
    except (TypeError, ValueError) as exception:
        raise RuntimeError(
            f"Cycles compute backend {compute_type!r} is unavailable"
        ) from exception
    active_metalrt: str | None = None
    if compute_type == "METAL":
        if metalrt_mode is not None:
            if not hasattr(preferences, "metalrt"):
                raise RuntimeError(
                    "Cycles preferences do not expose 'metalrt' on this build"
                )
            preferences.metalrt = metalrt_mode
        if hasattr(preferences, "metalrt"):
            active_metalrt = str(preferences.metalrt)
    preferences.get_devices()
    selected = [
        device
        for device in preferences.devices
        if device.type == compute_type
        and (
            not name_filter
            or name_filter in device.name.casefold()
        )
    ]
    selected_ids = {device.id for device in selected}
    for device in preferences.devices:
        device.use = device.id in selected_ids
    if not selected:
        available = ", ".join(
            f"{device.type}:{device.name}"
            for device in preferences.devices
        )
        raise RuntimeError(
            f"Cycles exposed no {compute_type} device matching "
            f"{requested_name!r}; available devices: {available}"
        )
    scene.cycles.device = "GPU"
    return [_device_record(device) for device in selected], active_metalrt


def _configure_view_layer_passes(view_layer: Any) -> None:
    """Replace authored outputs with the exact common benchmark workload."""
    for owner in (view_layer, view_layer.cycles):
        for prop in owner.bl_rna.properties:
            name = prop.identifier
            is_pass_toggle = (
                name.startswith("use_pass_") and name != "use_pass_cryptomatte_accurate"
            ) or name in {"pass_debug_sample_count", "pass_render_time", "denoising_store_passes"}
            if prop.type == "BOOLEAN" and is_pass_toggle:
                setattr(owner, name, False)
    # These only select output passes. Leave the original .blend untouched;
    # changes belong to this headless oracle process and are never saved.
    for name in ("aovs", "lightgroups"):
        collection = getattr(view_layer, name, ())
        for item in list(collection):
            collection.remove(item)
    view_layer.use_pass_combined = True
    view_layer.use_pass_normal = True
    view_layer.use_pass_diffuse_color = True
    view_layer.use_pass_diffuse_direct = True
    view_layer.use_pass_diffuse_indirect = True
    view_layer.use_pass_glossy_color = True
    view_layer.use_pass_glossy_direct = True
    view_layer.use_pass_glossy_indirect = True
    view_layer.use_pass_transmission_color = True
    view_layer.use_pass_transmission_direct = True
    view_layer.use_pass_transmission_indirect = True
    view_layer.use_pass_emit = True
    view_layer.use_pass_environment = True
    view_layer.cycles.use_pass_volume_direct = True
    view_layer.cycles.use_pass_volume_indirect = True


def _configure_enabled_view_layer_passes(scene: Any) -> list[str]:
    """Configure passes without changing the scene's layer selection."""

    enabled = [view_layer for view_layer in scene.view_layers if view_layer.use]
    if not enabled:
        raise RuntimeError("the scene has no enabled view layer")
    for view_layer in enabled:
        _configure_view_layer_passes(view_layer)
    return [view_layer.name for view_layer in enabled]


def _set_if_present(owner: Any, name: str, value: Any) -> None:
    if hasattr(owner, name):
        setattr(owner, name, value)


def _configure_sampler(
    scene: Any,
    sampling_pattern: str,
    scrambling_distance: float,
) -> None:
    _set_if_present(
        scene.cycles,
        "sampling_pattern",
        sampling_pattern,
    )
    _set_if_present(
        scene.cycles,
        "scrambling_distance",
        scrambling_distance,
    )
    _set_if_present(
        scene.cycles,
        "auto_scrambling_distance",
        False,
    )


def _main() -> None:
    scene = bpy.context.scene
    arguments = _arguments(scene)
    output = arguments.output.resolve()
    width = arguments.width
    height = arguments.height
    samples = arguments.samples
    seed = arguments.seed
    output.parent.mkdir(parents=True, exist_ok=True)

    render_engines = {
        item.identifier
        for item in scene.render.bl_rna.properties["engine"].enum_items
    }
    scene.render.engine = (
        "BLENDER_EEVEE_NEXT"
        if "BLENDER_EEVEE_NEXT" in render_engines
        else "BLENDER_EEVEE"
    )
    scene.render.engine = "CYCLES"
    enabled_devices, active_metalrt = _configure_cycles_device(
        scene,
        arguments.cycles_device,
        arguments.device_name,
        arguments.metalrt,
    )
    scene.cycles.samples = samples
    scene.cycles.seed = seed
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    _configure_sampler(
        scene,
        arguments.sampling_pattern,
        arguments.scrambling_distance,
    )
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.use_border = False
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.filepath = str(output)
    image_settings = scene.render.image_settings
    if hasattr(image_settings, "media_type"):
        image_settings.media_type = "MULTI_LAYER_IMAGE"
    image_settings.file_format = "OPEN_EXR_MULTILAYER"
    image_settings.color_mode = "RGBA"
    image_settings.color_depth = "32"
    image_settings.exr_codec = "ZIP"

    enabled_view_layers = _configure_enabled_view_layer_passes(scene)

    warmup_elapsed: float | None = None
    if arguments.warmup_samples > 0:
        print("=== PSYCLES_CYCLES_WARMUP_BEGIN ===", flush=True)
        warmup_begin = time.perf_counter()
        scene.cycles.samples = arguments.warmup_samples
        bpy.ops.render.render(write_still=False)
        first_warmup_elapsed = time.perf_counter() - warmup_begin
        if (
            arguments.warmup_min_seconds > 0.0
            and first_warmup_elapsed < arguments.warmup_min_seconds
        ):
            time.sleep(arguments.warmup_min_seconds - first_warmup_elapsed)
        scene.cycles.samples = min(arguments.warmup_samples, 4)
        bpy.ops.render.render(write_still=False)
        warmup_elapsed = time.perf_counter() - warmup_begin
        scene.cycles.samples = samples
        scene.render.filepath = str(output)
        print("=== PSYCLES_CYCLES_WARMUP_END ===", flush=True)
        print("=== PSYCLES_CYCLES_TIMED_RENDER_BEGIN ===", flush=True)

    begin = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    elapsed = time.perf_counter() - begin
    if arguments.warmup_samples > 0:
        print("=== PSYCLES_CYCLES_TIMED_RENDER_END ===", flush=True)

    metadata = {
        "schema": "psycles.cycles-golden.v2",
        "pass_contract": render_pass_contract.SCHEMA,
        "source": bpy.data.filepath,
        "output": str(output),
        "blender": bpy.app.version_string,
        "blender_build": build_identity.current(bpy.app),
        "cycles_device": scene.cycles.device,
        "cycles_compute_device_type": (
            arguments.cycles_device.strip().upper()
        ),
        "cycles_enabled_devices": enabled_devices,
        **(
            {"cycles_metalrt": active_metalrt}
            if active_metalrt is not None
            else {}
        ),
        "frame": scene.frame_current,
        "camera": scene.camera.name if scene.camera else None,
        "width": width,
        "height": height,
        "samples": samples,
        "seed": scene.cycles.seed,
        "effective_seed": cycles_hash.effective_scene_seed(
            scene.cycles.seed,
            scene.frame_current,
            scene.frame_subframe,
            bool(getattr(scene.cycles, "use_animated_seed", False)),
        ),
        "use_animated_seed": bool(
            getattr(scene.cycles, "use_animated_seed", False)
        ),
        "sampling_pattern": getattr(
            scene.cycles,
            "sampling_pattern",
            None,
        ),
        "scrambling_distance": getattr(
            scene.cycles,
            "scrambling_distance",
            None,
        ),
        "auto_scrambling_distance": getattr(
            scene.cycles, "auto_scrambling_distance", None
        ),
        "adaptive_sampling": scene.cycles.use_adaptive_sampling,
        "denoising": scene.cycles.use_denoising,
        "transparent": scene.render.film_transparent,
        "elapsed_seconds": elapsed,
        **(
            {
                "warmup_samples": arguments.warmup_samples,
                "warmup_elapsed_seconds": warmup_elapsed,
            }
            if warmup_elapsed is not None
            else {}
        ),
        "passes": list(_GOLDEN_PASSES),
        "view_layers": enabled_view_layers,
    }
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"Cycles golden rendered {width}x{height} at {samples} spp "
        f"on {arguments.cycles_device.strip().upper()} "
        f"in {elapsed:.3f}s: {output}"
    )


if __name__ == "__main__":
    _main()
