"""Verify generated CMake dependency closures and concrete link commands."""

import argparse
import json
from pathlib import Path
import re


def check(build, config, engine, headless, osl=True):
    reply = build / ".cmake/api/v1/reply"
    index = max(reply.glob("index-*.json"), key=lambda p: p.stat().st_mtime_ns)
    models = [o for o in json.loads(index.read_text())["objects"]
              if o["kind"] == "codemodel" and o["version"]["major"] == 2]
    model = json.loads((reply / models[-1]["jsonFile"]).read_text())
    source_root = Path(model["paths"]["source"])
    configurations = {c["name"]: c for c in model["configurations"]}
    targets = configurations[config]["targets"]
    by_id = {t["id"]: t for t in targets}
    by_name = {t["name"]: t for t in targets}

    def verify(name, required, allowed, device=False):
        work = [by_name[name]]
        seen = set()
        links = set()
        while work:
            ref = work.pop()
            if ref["id"] in seen:
                continue
            seen.add(ref["id"])
            t = json.loads((reply / ref["jsonFile"]).read_text())
            for edge in t.get("dependencies", []):
                work.append(by_id[edge["id"]])
            for item in t.get("link", {}).get("commandFragments", []):
                if item["role"] == "libraries":
                    links.update(re.findall(r"(?:^|[/\\\s])(?:lib)?(psycles_\w+|luisa[-\w]+)\.",
                                            item["fragment"].strip('"')))
        closure = {by_id[i]["name"] for i in seen} | links
        local = {n for n in closure if n.startswith("psycles_")}
        extra = local - allowed - {name}
        if not device:
            luisa = {n for n in closure if n.lower().startswith("luisa")}
            extra |= luisa
        if not osl and "luisa-compute-osl" in closure:
            extra.add("luisa-compute-osl")
        if extra or required - closure:
            raise ValueError(f"{name} unexpected {sorted(extra)}, missing {sorted(required - closure)}")
        print(name, "->", ", ".join(sorted(local - {name})))

    # A host library has exactly one implementation. Check what CMake will
    # link, including dependencies of private archives and shared libraries.
    core = {"psycles_host_core"}
    scene = {"psycles_scene"}
    io = {"psycles_io"}
    compiler = core | scene | io | {"psycles_compiler"}
    utility = {"psycles_windows_runtime"} & by_name.keys()
    shared = compiler | utility
    verify("psycles_core_math_tests", core, core)
    verify("psycles_scene_link_tests", scene, scene)
    verify("psycles_linear_light_tests", io, io | utility)
    verify("psycles_film_post_processor_tests", io, io | utility)
    verify("psycles_compiler", core | scene | io, shared)
    verify("psycles_cycles_svm_compiler_color_tests", compiler, shared)
    verify("psycles_osl_graph_tests", compiler, shared)
    lenses = {"psycles_host_lenses", "psycles_lens_io"}
    sensors = core | {"psycles_host_sensors"}
    pbrt = {"psycles_bridge_pbrt"} | sensors | lenses
    verify("psycles_bridge_pbrt_tests", pbrt | compiler, shared | pbrt)
    if "psycles_pbrt_inspect" in by_name:
        verify("psycles_pbrt_inspect", pbrt | compiler, shared | pbrt)
    verify("psycles_lens_calibration_tests", lenses, lenses)
    for test in ("psycles_pixel_filter_tests", "psycles_cycles_camera_projection_tests"):
        verify(test, sensors, sensors)
    verify("psycles_tabulated_sobol_tests", {"psycles_host_samplers"}, {"psycles_host_samplers"})
    for test in ("psycles_light_tree_tests", "psycles_background_distribution_tests"):
        verify(test, {"psycles_host_lights"}, {"psycles_host_lights"})
    verify("psycles_light_distribution_tests", {"psycles_host_lights", "psycles_compiler"},
           compiler | utility | {"psycles_host_lights"})
    graph = {"psycles_bridge_cycles"}
    usd_graph = {"psycles_usd_graph"}
    registry = {"psycles_bridge_registry"} | usd_graph
    verify("psycles_bridge_cycles_link_tests", graph | compiler, compiler | utility | graph)
    verify("psycles_usd_graph", compiler, shared)
    verify("psycles_bridge_registry", usd_graph, shared | usd_graph)
    verify("psycles_shader_frontends_tests", graph | registry, shared | graph | registry)
    verify("psycles_tests", graph | compiler, compiler | utility | graph)
    # Imported targets are absent from the file API. CMake checks their
    # static type. A locally compiled yyjson must be an actual static archive.
    json_lib = {"psycles_yyjson"} & by_name.keys()
    if json_lib:
        model = json.loads((reply / by_name["psycles_yyjson"]["jsonFile"]).read_text())
        if model["type"] != "STATIC_LIBRARY":
            raise ValueError("Psycles yyjson must be static")
        verify("psycles_yyjson", set(), set())
    smaray = {"psycles_bridge_smaray"} | json_lib
    verify("psycles_bridge_smaray_tests", smaray | compiler, shared | smaray)
    if "psycles_bridge_blender_import" in by_name:
        importer = {"psycles_bridge_blender_import"} | json_lib
        if "psycles_pbrt_inspect" in by_name:
            writers = {"psycles_blender_diagnostics"} | json_lib
            verify("psycles_blender_diagnostics", json_lib, json_lib)
            verify("psycles_blender_diagnostics_tests", writers, writers | utility)
        adapters = {n for n in by_name if n.startswith("psycles_blender_")
                    and n.endswith("_import_tests")}
        adapters.update({"psycles_blender_import_tests", "psycles_blender_muted_node_tests",
                         "psycles_blender_attribute_import_tests", "psycles_blender_curve_import_tests"})
        for name in sorted(adapters):
            verify(name, importer | compiler, shared | importer)
    reader = "psycles_bridge_usd_import"
    if reader in by_name:
        usd = shared | usd_graph | lenses
        verify(reader, compiler | usd_graph | lenses, usd)
        if "psycles_bridge_hydra" in by_name:
            verify("psycles_bridge_hydra", scene, scene)
            hydra = {"psycles_bridge_hydra"} | utility
            verify("psycles_public_headers_tests", hydra, scene | hydra)
    if engine:
        # Both consumers of the DSL archive must share one recording owner.
        device_core = {"psycles_device_core_objects"}
        verify("psycles_device_core_objects", set(), set(), True)
        platform = {"psycles_platform"} | device_core
        verify("psycles_platform", device_core, device_core, True)

        def library_type(name):
            return json.loads((reply / by_name[name]["jsonFile"]).read_text())["type"]

        if library_type("psycles_platform") != library_type("psycles_engine"):
            raise ValueError("Recording and engine libraries disagree on linkage")
        device = {f"psycles_{category}_objects" for category in (
            "closures",
            "device_svm",
            "direct",
            "geometry",
            "lighting",
            "translator",
            "nodes",
            "shader_context",
            "spectral_math",
            "lobes",
            "phases",
            "volume",
        )}
        optional = {"psycles_osl_compiler_objects", "psycles_osl_shaders_objects"}
        if osl:
            device |= optional
        elif optional & by_name.keys():
            raise ValueError("OSL component built when disabled")
        pch = {"psycles_dsl_pch"} & by_name.keys()
        if pch:
            verify("psycles_dsl_pch", compiler | platform, shared | platform, True)
        for name in sorted(device):
            verify(name, compiler | platform | pch, shared | platform | pch, True)
        dsl = shared | device | platform | pch | {"psycles_luisa"}
        verify("psycles_luisa", device | platform, dsl, True)
        # The sampling fixtures use a host reference and device math.
        # Pulling in the full engine would hide a missing reference library.
        for name, reference in (("psycles_luisa_camera_sampling_tests", sensors),
                                ("psycles_luisa_sobol_fallback_tests", {"psycles_host_samplers"})):
            if name in by_name:
                verify(name, {"psycles_luisa"} | reference, dsl | reference, True)
        categories = {f"psycles_{category}_objects" for category in (
            "manifold",
            "direct_lighting",
            "film",
            "integrator",
            "lens",
            "light_mis",
            "lighting_queries",
            "memory",
            "nrc",
            "ooc",
            "sampler",
            "schedule",
            "sorting",
            "sensor",
            "shader_services",
            "spectrum",
            "photon",
            "subsurface",
            "surface_transport",
            "bidir",
            "path_events",
            "traversal",
            "volume_filter",
            "volume_transport",
            "vt",
            "world",
            "world_shaders",
        )}
        for name in sorted(categories):
            verify(name, {"psycles_luisa"} | pch, dsl, True)
        for name, directory in (("psycles_world_shaders_objects", "src/render/world/shaders"),
                                ("psycles_shader_services_objects", "src/render/shaders/context")):
            target = json.loads((reply / by_name[name]["jsonFile"]).read_text())
            members = [source_root / s["path"] for s in target["sources"]
                       if not s.get("isGenerated") and s["path"].endswith(".cpp")]
            if not members or any(not p.is_relative_to(source_root / directory) for p in members):
                raise ValueError(f"{name} expected sources in {directory}, found {members}")
        portable = sensors | {"psycles_host_lenses", "psycles_host_lights", "psycles_host_samplers"}
        runtime = dsl | categories | portable
        verify("psycles_engine", categories | portable | compiler | {"psycles_luisa"}, runtime, True)
        verify("psycles_capi", {"psycles_engine"}, runtime | {"psycles_engine"}, True)
        if "psycles_optical_ray_bench" in by_name:
            verify("psycles_optical_ray_bench", {"psycles_engine"} | lenses,
                   runtime | {"psycles_engine"} | lenses, True)
        if "psycles_pbrt_inspect" in by_name:
            app = runtime | {"psycles_engine"}
            for name, bridge in (("pbrt", pbrt), ("sms", smaray)):
                verify(f"psycles_render_{name}_scene", bridge | {"psycles_engine"},
                       app | bridge, True)
            if "psycles_bridge_blender_import" in by_name:
                verify("psycles_render_blender_scene", importer | writers | {"psycles_engine"},
                       app | importer | writers, True)
            if reader in by_name:
                verify("psycles_render_usd_scene", {reader, "psycles_engine"},
                       app | usd | {reader}, True)
        verify("psycles_luisa_scene_delta_tests", {"psycles_engine"},
               runtime | {"psycles_engine"}, True)
    elif {"psycles_dsl_pch", "psycles_platform", "psycles_device_core_objects", "psycles_luisa", "psycles_engine", "psycles_capi"} & by_name.keys():
        raise ValueError("Device targets in a host-only configuration")
    if headless:
        unexpected = {"psycles_bridge_blender_import", "psycles_bridge_usd_import", "psycles_bridge_hydra", "psycles_blender",
                      "psycles_render_blender_scene", "psycles_render_usd_scene"} & by_name.keys()
        if unexpected:
            raise ValueError(f"Unexpected headless targets {sorted(unexpected)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--engine", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-osl", action="store_true")
    args = parser.parse_args()
    check(args.build, args.config, args.engine, args.headless, not args.no_osl)
