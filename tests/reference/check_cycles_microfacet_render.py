#!/usr/bin/env python3
"""Paired XYZ3 microfacet check through the native Blender scene entry point.

The inputs are existing exported Cycles fixture data. The only generated files
are in --out. Run once per binary. Use --baseline to compare unchanged settings
and scene-linear EXRs, including the candidate's own result and timings.
"""
# SPDX-License-Identifier: Apache-2.0
import argparse
import copy
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import OpenImageIO as oi

from run_material_pairs import digest, run, runtime_hashes, save

DATA = Path(__file__).resolve().parents[1] / "data"
WIDTH, HEIGHT = 160, 80


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def set_inputs(node, parameters):
    sockets = {x["identifier"]: x for x in node["inputs"]}
    for key, value in parameters.items():
        if sockets[key]["linked"] or not sockets[key]["available"]:
            raise RuntimeError(f"Inactive input {key}")
        sockets[key]["default"] = value


def prepare(folder, spp):
    geometry = DATA / "cycles_holdout_volume"
    count, data = (geometry / "geometry.txt").read_text().split("\n", 1)
    vertices = bytes.fromhex(data)
    if len(vertices) != int(count) or not vertices.startswith(b"PSYGEO2\0"):
        raise RuntimeError("Unknown geometry layout")
    scene = read(geometry / "scene.json")
    models = {x["name"]: x for x in read(DATA / "cycles_closure_inputs_scene.json")["materials"]}
    scene["render"].update(width=WIDTH, height=HEIGHT, transparent=False,
                           pixel_filter_type="BOX", filter_width=1.)
    scene["render"]["cycles"].update(samples=spp, seed=23, effective_seed=23, blur_glossy=0.,
        max_bounces=8, glossy_bounces=6, transmission_bounces=8, sample_clamp_indirect=0.,
        light_sampling_threshold=0., use_adaptive_sampling=False)
    scene["camera"]["transform"][12:14] = [0., 0.]
    scene["camera"]["ortho_scale"] = 4.
    emit = scene["materials"][0]
    scene["materials"] = []
    controls = (
        ("Glass", {"Roughness": .24, "IOR": 1.52}, "GGX", -11.),
        ("Metallic", {"Roughness": .39, "Anisotropy": .38, "Rotation": .15,
                      "IOR": [.24, .95, 1.26], "Extinction": [3.7, 2.48, 2.12]}, "GGX", 9.),
        ("Principled", {"Roughness": .54, "Anisotropic": .25, "Metallic": .72,
                        "Coat Weight": .6, "Coat Roughness": .22}, "MULTI_GGX", -14.),
    )
    for i, (family, values, distribution, tilt) in enumerate(controls):
        mat = models[f"Bsdf{family}-defaults"]
        node = next(n for n in mat["node_tree"]["nodes"] if n["bl_idname"] == "ShaderNodeBsdf"+family)
        node["properties"]["distribution"] = distribution
        if family == "Metallic":
            node["properties"]["fresnel_type"] = "PHYSICAL_CONDUCTOR"
            for s in node["inputs"]:
                if s["identifier"] in {"IOR", "Extinction", "Base Color", "Edge Tint"}:
                    s["available"] = s["identifier"] in {"IOR", "Extinction"}
        set_inputs(node, values)
        mat["cycles_sync"]["shader_index"] = i + 5
        mat["name"] = family
        scene["materials"].append(mat)
        mesh, obj = scene["geometries"][i], scene["instances"][i]
        mesh.update(name=family, material_slots=[family])
        obj.update(name=family, asset_name=family)
        angle = math.radians(tilt)
        c, s = 1.5*math.cos(angle), 1.5*math.sin(angle)
        obj["transform"] = [c, 0, -s, 0, 0, 1.5, 0, 0, s, 0, c, 0, i-1, 0, 0, 1]

    # A wide emitter above the camera's field of view illuminates all three.
    graph = emit["node_tree"]
    light = next(n for n in graph["nodes"] if n["bl_idname"] == "ShaderNodeEmission")
    target = next(n for n in graph["nodes"] if n["bl_idname"] == "ShaderNodeOutputMaterial")
    set_inputs(light, {"Color": [1., .78, .58, 1.], "Strength": 12.})
    for socket in target["inputs"]:
        socket["linked"] = socket["identifier"] == "Surface"
    graph.update(nodes=[light, target], surface_root={"node": light["name"], "socket": "Emission"},
                 volume_root=None, displacement_root=None, links=[{
                     "from_node": light["name"], "from_socket": "Emission",
                     "to_node": target["name"], "to_socket": "Surface"}])
    emit.update(name="Panel", emission_sampling="AUTO")
    emit["cycles_sync"]["shader_index"] = 8
    scene["materials"].append(emit)
    mesh, obj = copy.deepcopy(scene["geometries"][0]), copy.deepcopy(scene["instances"][0])
    mesh.update(name="Panel", material_slots=["Panel"])
    mesh["cycles_sync"]["primitive_offset"] = sum(g["triangle_count"] for g in scene["geometries"])
    obj.update(name="Panel", asset_name="Panel", geometry=3, random_id=1972,
               transform=[5, 0, 0, 0, 0, 1.5, 0, 0, 0, 0, .1, 0, -.6, 1.6, 1.7, 1])
    obj["cycles_sync"]["object_index"] = 3
    scene["geometries"].append(mesh)
    scene["instances"].append(obj)
    scene["cycles_sync"]["object_count"] = 5
    scene["world"] = dict(name="World", color=[.31, .43, .65], sampling_method="AUTOMATIC",
                         volume_sampling="MULTIPLE_IMPORTANCE", volume_interpolation="LINEAR",
                         sample_map_resolution=32, max_bounces=8, use_shadows=True,
                         visibility=copy.deepcopy(obj["visibility"]),
                         cycles_sync=dict(shader_index=3, pass_id=0, object_index=4, light_group=-1),
                         node_tree=None)
    folder.mkdir()
    save(folder / "scene.json", scene)
    (folder / "geometry.bin").write_bytes(vertices)
    return {name: digest(folder / name) for name in ("scene.json", "geometry.bin")}


def load(path):
    f = oi.ImageInput.open(str(path))
    if not f:
        raise RuntimeError(oi.geterror())
    names = list(f.spec().channelnames)
    pixels = f.read_image(format=oi.FLOAT)
    f.close()
    ids = next(([names.index(p + k) for k in "RGB"] for p in ("ViewLayer.Combined.", "Combined.", "")
                if all(p + k in names for k in "RGB")), None)
    if ids is None:
        raise RuntimeError(f"Unknown channels {names}")
    image = pixels[..., ids].astype(np.float64)
    if image.shape != (HEIGHT, WIDTH, 3) or not np.isfinite(image).all() or image.max() <= .01:
        raise RuntimeError(f"Invalid result {path}")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--backend", default="fallback")
    parser.add_argument("--spp", type=int, default=96)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.exe is None and not args.prepare_only:
        parser.error("--exe required unless using --prepare-only")
    if args.spp <= 0:
        parser.error("Positive spp required")
    out = args.out.resolve()
    out.mkdir(parents=True)
    folder = out / "fixture"
    inputs = prepare(folder, args.spp)
    if args.prepare_only:
        print(inputs)
        return
    exe = args.exe.resolve(strict=True)
    env = dict(os.environ, LUISA_FALLBACK_THREADS="1", OMP_NUM_THREADS="1")
    flags = ["--backend", args.backend, "--width", str(WIDTH), "--height", str(HEIGHT),
             "--spp", str(args.spp), "--spectrum", "xyz3", "--combined-only"]
    runtime = runtime_hashes(exe)
    provider = exe.parent / "psycles_bridge_blender_import.dll"
    if provider.exists():
        runtime[str(provider)] = digest(provider)
    row = run([exe, folder, out / "render.ppm", *flags], out / "render", env)
    log = Path(row["log"]).read_text(encoding="utf-8", errors="replace")
    expected = f"Rendered {WIDTH}x{HEIGHT} at {args.spp} spp from absolute sample range [0, {args.spp}) of {args.spp} in "
    if expected not in log or "spectrum=xyz3" not in log:
        raise RuntimeError(f"Incorrect sample interval or spectrum, inspect {row['log']}")
    if any(digest(Path(p)) != h for p, h in runtime.items()):
        raise RuntimeError("Changed runtime during render")
    image_path = out / "render.exr"
    image = load(image_path)
    row.update(runtime=runtime, fixture=inputs, flags=flags, output=digest(image_path),
               timing_seconds={name: float(v) for name, v in
                               re.findall(r"(Luisa shader JIT completed in|render call) ([0-9.]+) s", log)},
               cell_means=[image[30:50, x-8:x+8].mean(axis=(0, 1)).tolist() for x in (40, 80, 120)])
    if args.baseline:
        previous = read(args.baseline / "result.json")
        reference = args.baseline / "render.exr"
        if flags != previous["flags"] or inputs != previous["fixture"] or digest(reference) != previous["output"]:
            raise RuntimeError("Mismatched reference")
        delta = image-load(reference)
        row.update(rmse=float(np.mean(delta*delta)**.5), peak=float(np.max(np.abs(delta))),
                   bias=delta.mean(axis=(0, 1)).tolist(), identical=not np.any(delta))
    save(out / "result.json", row)
    print(row["cell_means"], row["timing_seconds"], row.get("rmse"), row.get("peak"))
    if row.get("rmse", 0.) > 1.e-5 or row.get("peak", 0.) > 1.e-4:
        raise RuntimeError("Microfacet compatibility regression")


if __name__ == "__main__":
    main()
