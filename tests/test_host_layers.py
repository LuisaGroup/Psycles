"""Check public/private ownership and every first-party production include edge."""

from collections import Counter
from graphlib import TopologicalSorter
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "include/psycles"
SOURCE = ROOT / "src"
INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.M)
HOST = {
    "core": set(),
    "render": set(),
    "scene": {"core"},
    "render/lenses": {"core", "scene"},
    "render/world/lights": {"core", "scene"},
    "render/samplers": {"core", "scene"},
    "render/integrators/transport/surface": {"core", "scene"},
    "render/shaders/lobes": {"core", "scene", "render/shaders/closures"},
    "render/integrators/transport/subsurface": {"core", "scene"},
    "render/shaders/closures": {"core", "scene"},
    "render/shaders/nodes": {"core", "scene"},
    "render/spectra": {"core", "scene"},
    "platform": {"core"},
    "render/schedule": {"core", "scene", "platform", "render/integrators/transport",
                        "render/schedule/memory"},
    "render/schedule/memory": {"core", "scene", "render/schedule"},
    "render/integrators/transport": {"core", "scene"},
    "render/sensors": {"core", "scene"},
    "io": {"core", "scene", "render/lenses"},
    "compiler": {"core", "scene", "io"},
    "bridge/usd/graph": {"compiler", "core", "scene"},
}
DEVICE_COMPILER = ("compiler/direct/", "compiler/translator.cpp", "compiler/translator.h",
                   "compiler/osl/translator.cpp", "compiler/osl/translator.h",
                   "compiler/osl/abi.h", "compiler/svm/translator.cpp")
RENDER_OWNERS = {
    "integrators", "lenses", "samplers",
    "schedule", "sensors", "shaders", "spectra",
    "world",
}


def sources(folder):
    for p in folder.rglob("*"):
        if p.suffix in {".h", ".cpp", ".c", ".hpp", ".inl", ".mm", ".cc",
                        ".cu", ".cxx", ".m", ".hh", ".hxx", ".ipp", ".ixx", ".hlsl", ".hip"}:
            yield p


def relative(path):
    return path.relative_to(PUBLIC if path.is_relative_to(PUBLIC) else SOURCE).as_posix()


# Only the explicitly listed portable subsets may be used by host readers.
# Private device sources and headers in the same directories remain separate.
host_manifest = (ROOT / "cmake/PsyclesHeaders.cmake").read_text(encoding="utf-8").split(
    "if(TARGET psycles_dsl_config)")[0]
HOST_RENDER = set(re.findall(r"include/psycles/(render/[a-z0-9_./]+\.h)", host_manifest))


HOST_RENDER_SOURCES = set(re.findall(
    r"src/(render/[a-z0-9_./]+\.cpp)",
    (ROOT / "cmake/PsyclesHost.cmake").read_text(encoding="utf-8")))


def host_module(path):
    name = relative(path)
    if name.startswith(("core/device/", *DEVICE_COMPILER)):
        return None
    if name.startswith("bridge/usd/graph/"):
        return "bridge/usd/graph"
    if name.startswith("platform/"):
        return "platform" if name == "platform/device_options.h" else None
    if not name.startswith("render/"):
        return name.split("/")[0]
    if path.is_relative_to(PUBLIC) and name in HOST_RENDER:
        return name.rsplit("/", 1)[0]
    if path.is_relative_to(SOURCE) and name in HOST_RENDER_SOURCES:
        return name.rsplit("/", 1)[0]
    return None


class ModuleBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = {p: p.read_text(encoding="utf-8") for directory in (PUBLIC, SOURCE)
                     for p in sources(directory)}
        cls.graph = {}
        cls.invalid = []
        for path, data in cls.files.items():
            deps = set()
            for bracket, name in INCLUDE.findall(data):
                if name.startswith("psycles/"):
                    dep = PUBLIC.parent / name
                elif bracket == '"':
                    dep = (path.parent / name).resolve()
                    if dep.is_relative_to(ROOT / "third_party"):
                        continue
                    if name == "sky_nishita.h" and path.name == "nishita.cpp":
                        continue
                else:
                    continue
                if dep not in cls.files:
                    cls.invalid.append(f"{relative(path)} -> {name}")
                else:
                    deps.add(dep)
            cls.graph[path] = deps

    def test_developer_documentation(self):
        """The module map and contributor guides must follow renamed source files."""
        guides = {"AGENTS.md", "DEVELOP.md", "BUILD.md", "README.md",
                  "docs/module-layout.md", "docs/architecture.md", "docs/render-architecture.md"}
        guides.update(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs").rglob("*.md"))
        cpp_names = {p.name for p in self.files if p.suffix == ".cpp"}
        for category in ("apps", "tools", "tests"):
            cpp_names.update(p.name for p in (ROOT / category).rglob("*.cpp"))
        source_path = re.compile(
            r"(?<![\w./-])((?:src|include/psycles|cmake|tools|tests|apps)/"
            r"[\w./-]+\.(?:h|hpp|cpp|inl|cmake|py|patch|json|txt))\b")
        for name in sorted(guides):
            path = ROOT / name
            data = path.read_text(encoding="utf-8")
            for ref in source_path.findall(data):
                self.assertTrue((ROOT / ref).is_file(), f"{name} references {ref}")
            prose = re.sub(r"(?ms)^~~~.*?^~~~|^```.*?^```", "", data)
            for unit in re.findall(r"`([\w-]+\.cpp)`", prose):
                self.assertIn(unit, cpp_names, f"{name} references {unit}")
            for link in re.findall(r"\[[^\]\n]+\]\(([^)\n]+)\)", prose):
                if link.startswith(("https://", "http://", "mailto:")):
                    continue
                ref, _, anchor = link.partition("#")
                target = path.parent / ref if ref else path
                self.assertTrue(target.exists(), f"{name} links to {link}")
                if anchor and target.suffix == ".md":
                    headings = re.findall(r"^#+\s+(.+)$", target.read_text(encoding="utf-8"), re.M)
                    names = {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings}
                    self.assertIn(anchor, names, f"{name} links to {link}")

    def test_explicit_source_lists(self):
        for path in (ROOT / "CMakeLists.txt", ROOT / "apps/CMakeLists.txt", *(ROOT / "cmake").rglob("*.cmake"),
                     *(ROOT / "src").rglob("CMakeLists.txt")):
            self.assertNotRegex(path.read_text(encoding="utf-8"),
                                r"(?i)\b(?:file\s*\(\s*glob(?:_recurse)?\b|aux_source_directory\s*\()",
                                str(path))

    def test_canonical_link_targets(self):
        aliases = {}
        for path in (ROOT / "CMakeLists.txt", ROOT / "apps/CMakeLists.txt", *(ROOT / "cmake").rglob("*.cmake"),
                     *(ROOT / "src").rglob("CMakeLists.txt")):
            text = re.sub(r"#[^\n]*", "", path.read_text(encoding="utf-8"))
            self.assertNotRegex(text, r"\bPSYCLES_BUILD_EXAMPLES\b", str(path))
            retired = r"frontend_\w+|bridge_sms|luisa_runtime|cycles_graph|contract|core"
            self.assertNotRegex(text, rf"\b(?:psycles_|Psycles::)(?:{retired})\b(?!\.py)", str(path))
            for name, target in re.findall(r"(?i)\badd_library\s*\(\s*(Psycles::\w+)\s+ALIAS\s+(\w+)\s*\)", text):
                self.assertNotIn(target, aliases, f"{name} duplicates {aliases.get(target)}")
                aliases[target] = name
        self.assertTrue(aliases)
        for target, name in aliases.items():
            expected = {"psycles_blender": "bridge_blender_plugin", "psycles_capi": "bridge_capi"}.get(
                target, target.removeprefix("psycles_"))
            self.assertEqual(name, "Psycles::" + expected, target)

    def test_source_membership(self):
        listed = Counter()
        for cmake in SOURCE.rglob("CMakeLists.txt"):
            source = cmake.read_text(encoding="utf-8")
            for group in re.findall(r"(?:add_library|target_sources)\(([^)]+)\)", source):
                for member in re.findall(r"(?:^|\s)([a-zA-Z0-9_./-]+\.(?:cpp|cc|mm|c))\b", group):
                    path = (cmake.parent / member).resolve()
                    self.assertTrue(path.is_relative_to(cmake.parent), path)
                    self.assertTrue(path.is_file(), path)
                    listed[path] += 1
            for group in re.findall(r"psycles_(?:device|engine)_component\(([^)]+)\)", source):
                _, *members = group.split()
                self.assertTrue(members, cmake)
                for filename in members:
                    path = (cmake.parent / filename).resolve()
                    self.assertTrue(path.is_relative_to(cmake.parent), path)
                    self.assertTrue(path.is_file(), path)
                    listed[path] += 1
        for p in (ROOT / "CMakeLists.txt", *(ROOT / "cmake").rglob("*.cmake")):
            text = p.read_text(encoding="utf-8")
            # Production source lists may also be variables shared by archives.
            for group in re.finditer(r"(?:add_library|target_sources|set)\(([^)]+)\)", text):
                for name in re.findall(r"\bsrc/[a-zA-Z0-9_./-]+\.(?:cpp|cc|mm|c)\b", group[1]):
                    listed[ROOT / name] += 1
        expected = {p: 1 for p in self.files if p.is_relative_to(SOURCE)
                    and p.suffix in {".cpp", ".c", ".mm", ".cc"}}
        self.assertEqual({relative(p): (expected.get(p), listed[p])
                          for p in expected.keys() | listed.keys() if expected.get(p) != listed[p]}, {})

    def test_bridge_and_tool_layout(self):
        for moved in ["blender_addon", "python", "scripts", "examples"]:
            # Ignore local bytecode caches left by a pre-migration checkout.
            old = ROOT / moved
            files = [p.relative_to(ROOT) for p in old.rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts]
            self.assertFalse(files, files)
        for module in ["src/bridge/blender/addon/psycles/__init__.py",
                       "src/bridge/capi/psycles_core.py", "tools/package_blender_addon.py"]:
            self.assertTrue((ROOT / module).is_file(), module)

    def test_namespaces(self):
        # Include executable, test and tooling sources as well as production headers.
        # C linkage, Luisa struct registration and vendor forward declarations are valid.
        old = re.compile(
            r"\bpsycles::(?:frontend(?:_\w+)?|luisa_backend|cycles_\w+|contract|examples|bridge|capi|tests?)\b"
            r"|\bnamespace\s+(?:frontend_\w+|cycles_\w+|luisa_backend)\b"
            r"|(?<!::)\b(?:backend|lb_detail)::"
            r"|\bnamespace\s+(?:svm|device_svm|svm_detail)\s*=\s*[:\w]*shaders\b")
        declared = re.compile(r"(?m)^\s*(?:inline\s+)?namespace\s+(psycles(?:::\w+)*)\s*\{")
        errors = []
        for folder in (SOURCE, PUBLIC, ROOT / "apps", ROOT / "tests", ROOT / "tools"):
            for path in sources(folder):
                source = self.files.get(path)
                if source is None:
                    source = path.read_text(encoding="utf-8")
                if found := old.search(source):
                    errors.append(f"{path.relative_to(ROOT)} uses {found[0]}")
                if folder not in (PUBLIC, SOURCE, ROOT / "apps"):
                    continue
                parts = path.relative_to(folder).parts
                owner = "apps" if folder.name == "apps" else parts[0]
                prefix = "psycles::" + owner
                if owner == "bridge":
                    prefix = "psycles::adapter"
                    if len(parts) > 2:
                        prefix += "::" + parts[1]
                for name in declared.findall(source):
                    if name == prefix or name.startswith(prefix + "::"):
                        continue
                    if owner == "core" and name == "psycles":
                        continue  # Basic value types shared by the whole tree.
                    if owner == "render" and name == "psycles::scene":
                        # Incomplete scene records avoid pulling renderer state into headers.
                        pattern = r"namespace\s+psycles::scene\s*\{([^}]*)\}"
                        if all(re.fullmatch(r"(?:\s*(?:class|struct)\s+\w+\s*;)+\s*", block)
                               for block in re.findall(pattern, source)):
                            continue
                    errors.append(f"{path.relative_to(ROOT)} defines {name}, expected {prefix}")
        self.assertFalse(errors, "\n".join(errors))

    def test_recording_lifetime(self):
        # Cached ASTs may outlive an individual recording only in explicitly
        # owned shader objects. A function-local static can freeze the first
        # device's capability set for all later sessions in the process.
        cached = re.compile(
            r"\bstatic\s+(?:(?:inline|const|thread_local)\s+)*"
            r"(?:(?:[:\w]*Callable(?:\s*<[^;{}]*?>)?|std::(?:unordered_)?map<[^;{}]*?>)\s*&?\s*\w+\s*[={;]"
            r"|auto\s+\w+\s*=\s*(?:[:\w]*Callable|[:\w]*record_(?:once|variant))\b)")
        frozen_env = re.compile(
            r"\bstatic\s+[^;(){}=]+=\s*(?:\[\s*\][^{;]*\{)?[^;}]*\b(?:getenv|_dupenv_s)\(")
        for path, data in self.files.items():
            if relative(path).startswith(("render/", "compiler/", "platform/", "core/device/")):
                self.assertNotRegex(data, cached, str(path))
                self.assertNotRegex(data, frozen_env, str(path))

    def test_public_layout(self):
        for root in (SOURCE, PUBLIC):
            for moved in ["sampling", "compiler/graph/builders", "compiler/lowering",
                          "compiler/osl/device", "compiler/svm/device",
                          "render/integrators/transport/phase",
                          "render/integrators/transport/surface/lobes",
                          "render/integrators/transport/bssrdf",
                          "render/integrators/transport/lights",
                          "render/integrators/transport/bsdf", "render/volumes", "render/lights",
                          "render/math", "render/surfaces", "render/passes", "render/film", "render/transport"]:
                self.assertFalse(any(sources(root / moved)), root / moved)
        for path, data in self.files.items():
            if path.is_relative_to(PUBLIC):
                # Public headers own declarations or definitions, not aliases.
                body = re.sub(r"/\*.*?\*/|//[^\n]*", "", data, flags=re.S)
                self.assertTrue(re.sub(r"(?m)^\s*#\s*(?:include|pragma)\b.*$", "", body).strip(), path)
                folder = path.parent.relative_to(PUBLIC)
                self.assertTrue(any(sources(SOURCE / folder)), folder)
                for dep in self.graph[path]:
                    self.assertTrue(dep.is_relative_to(PUBLIC), f"{path} -> {dep}")
            self.assertFalse(re.fullmatch(r"spectr(?:al|um)_tables?\..+", path.name), path)
            self.assertFalse(path.name.startswith(("luisa_", "cycles_")), path)
        for name in RENDER_OWNERS:
            self.assertTrue(any(sources(SOURCE / "render" / name)), name)
        self.assertEqual({relative(p).split("/")[1] for p in self.files if
                          p.is_relative_to(SOURCE / "render")}, RENDER_OWNERS)

    def test_integrator_storage(self):
        # Integrators specify the payload. Allocation and growth must stay
        # visible to both visitors in schedule/memory/buffer_plan.h.
        for path in sources(SOURCE / "render/integrators"):
            self.assertNotRegex(path.read_text(encoding="utf-8"),
                                r"\bcreate_(?:byte_)?buffer\s*[(<]", relative(path))

    def test_subpath_kernel_preparation(self):
        # Dispatch may grow scratch buffers but must not record shaders.
        root = SOURCE / "render/integrators"
        for family in ("bdpt", "mmlt", "pssmlt", "veach_mlt", "gdpt", "restir_pt"):
            plugin = (root / family / "plugin.cpp").read_text(encoding="utf-8")
            body = plugin.split("  void render(", 1)[1].split("\n  }", 1)[0]
            self.assertNotRegex(body, r"\b(?:compile\w*|ensure_\w*kernel\w*|initialize)\s*\(", family)
        walk = root / "restir_pt/walk.cpp"
        self.assertNotRegex(walk.read_text(encoding="utf-8"), r"\b(?:compile\w*|initialize)\s*\(")
        for name in ("bounce.h", "candidates.cpp", "candidates.h", "walk.cpp", "walk.h"):
            stage = root / "restir_pt" / name
            for dep in self.graph[stage]:
                self.assertNotIn(dep, {root / "transport/ris/replay.h", root / "transport/ris/reuse.h"},
                                 f"ReSTIR candidate generation depends on reuse in {relative(stage)}")
        for family in ("transport/mlt", "veach_mlt"):
            buffers = (root / family / "buffers.h").read_text(encoding="utf-8")
            self.assertNotRegex(buffers, r"\b(?:compile|initialize)\s*\(", family)

    def test_integrator_families(self):
        root = SOURCE / "render/integrators"
        for path in sources(root):
            family, *parts = path.relative_to(root).parts
            self.assertTrue(parts, f"Unowned file in integrators: {path}")
            if family in {"transport", "registry"}:
                allowed = {family}
            else:
                self.assertTrue((root / family / "plugin.cpp").is_file(), path)
                allowed = {family, "transport", "registry"}
            for dep in self.graph[path]:
                if dep.is_relative_to(root):
                    self.assertIn(dep.relative_to(root).parts[0], allowed,
                                  f"{relative(path)} -> {relative(dep)}")

    def test_header_sets(self):
        # CMake's standalone compile target must cover every public header
        # exactly once. A host header must work with the renderer disabled.
        manifest = (ROOT / "cmake/PsyclesHeaders.cmake").read_text(encoding="utf-8")
        host, device = manifest.split("if(TARGET psycles_dsl_config)")
        pattern = r"\binclude/psycles/([a-z0-9_./]+\.h)\b"
        advertised = Counter(re.findall(pattern, manifest))
        expected = Counter(relative(p) for p in self.files if p.is_relative_to(PUBLIC))
        self.assertEqual(advertised, expected)
        device_paths = {PUBLIC / name for name in re.findall(pattern, device)}
        for name in HOST_RENDER_SOURCES:
            header = name[:-4] + ".h"
            self.assertIn(header, HOST_RENDER)
            self.assertIn(PUBLIC / header, self.graph[SOURCE / name], name)
        for name in HOST_RENDER:
            self.assertIn(host_module(PUBLIC / name), HOST, name)
        for name in re.findall(pattern, host):
            path = PUBLIC / name
            self.assertFalse(self.graph[path] & device_paths, name)
            self.assertNotRegex(self.files[path], r"#\s*include\s*<luisa/", name)

    def test_application_sources(self):
        apps = ROOT / "apps"
        cmake = (apps / "CMakeLists.txt").read_text(encoding="utf-8")
        listed = Counter(re.findall(r"\b[\w/]+\.cpp\b", cmake))
        expected = Counter(p.relative_to(apps).as_posix() for p in apps.rglob("*.cpp"))
        # The inspect-only PBRT CLI and the renderer share a parser and entry point.
        expected["pbrt/main.cpp"] += 1
        self.assertEqual(listed, expected)
        for path in sources(apps):
            for bracket, name in INCLUDE.findall(path.read_text(encoding="utf-8")):
                if bracket == '"':
                    dependency = (path.parent / name).resolve()
                    self.assertTrue(dependency.is_relative_to(apps) and dependency.is_file(), dependency)

    def test_application_includes(self):
        for directory in (ROOT / "apps", ROOT / "tests"):
            for path in sources(directory):
                for bracket, name in INCLUDE.findall(path.read_text(encoding="utf-8")):
                    if name.startswith("psycles/"):
                        self.assertIn(PUBLIC.parent / name, self.files, f"{path} -> {name}")
                    elif bracket == '"':
                        dep = (path.parent / name).resolve()
                        if dep.is_relative_to(SOURCE) or dep.is_relative_to(PUBLIC):
                            self.assertIn(dep, self.files, f"{path} -> {name}")

    def test_includes(self):
        self.assertFalse(self.invalid, "\n".join(self.invalid))
        # A #pragma once guard does not make a source dependency cycle OK.
        tuple(TopologicalSorter(self.graph).static_order())

    def test_host_closure(self):
        self.assertTrue((SOURCE / "scene/scene.cpp").is_file())
        errors = []
        for path, deps in self.graph.items():
            rel = relative(path)
            module = host_module(path)
            if module not in HOST:
                continue
            for _, inc in INCLUDE.findall(self.files[path]):
                if inc.startswith(("luisa/", "pxr/", "bpy/")):
                    errors.append(f"{rel} -> {inc}")
            for dep in deps:
                target = relative(dep)
                if host_module(dep) not in HOST[module] | {module}:
                    errors.append(f"{rel} -> {target}")
        self.assertFalse(errors, "\n".join(errors))

    def test_device_core(self):
        # Optional Luisa math and recording are leaves. They consume the
        # resolved data alone. Keep probes, OS calls and scene state outside.
        for path, deps in self.graph.items():
            if relative(path).startswith("core/device/"):
                for dep in deps:
                    self.assertTrue(relative(dep).startswith("core/"), (path, dep))
        for subpath in ("recording.h", "features.h"):
            header = PUBLIC / "core/device" / subpath
            self.assertNotRegex(self.files[header], r"#\s*include\s*[<\"]luisa/")
        for path, text in self.files.items():
            rel = relative(path)
            if rel.startswith("core/") and not rel.startswith("core/device/"):
                self.assertNotRegex(text, r"\bluisa\s*::|#\s*include\s*[<\"]luisa/", rel)
            if rel.startswith("core/device/"):
                self.assertNotIn("_device.", path.name, rel)
        device_src = SOURCE / "core/device"
        for name in ("expression.h", "expression.cpp", "bindings.h"):
            self.assertIn(device_src / name, self.files)
        for name in ("transform", "vector_math", "recording"):
            self.assertIn(PUBLIC / f"core/device/{name}.h", self.graph[device_src / f"{name}.cpp"])
        self.assertIn(PUBLIC / "core/transform.h", self.graph[SOURCE / "core/transform.cpp"])

    def test_scheduler_sorting_owns_no_transport_queues(self):
        schedule = SOURCE / "render/schedule"
        self.assertFalse(any(relative(p).startswith("render/schedule/queues/") for p in self.files))
        for name in ("resume.cpp", "surface_buckets.cpp"):
            self.assertIn(schedule / "sorting" / name, self.files)
        for source, deps in self.graph.items():
            if relative(source).startswith("render/integrators/"):
                for header in deps:
                    self.assertFalse(relative(header).startswith("render/schedule/sorting/"),
                                     f"{relative(source)} -> {relative(header)}")

    def test_session_ownership(self):
        render = SOURCE / "render"
        session = render / "schedule/session.h"
        self.assertIn(session, self.graph)
        for source, deps in self.graph.items():
            if session in deps:
                self.assertEqual(source.parent, session.parent, source)
                self.assertEqual(source.suffix, ".cpp", source)
        # Follow transitive includes. Device data and pass kernels must stay
        # usable without executor state or any concrete integrator.
        def dependencies(root):
            seen = set()
            work = [root]
            while work:
                path = work.pop()
                if path not in seen:
                    seen.add(path)
                    work.extend(self.graph[path])
            return seen

        scene = render / "world/scene_data.h"
        executor = render / "schedule/executor.h"
        compiled = render / "world/compiled_scene.h"
        for name in ("world/scene_data.h", "shaders/context/program_data.h",
                     "world/geometry/resources.h", "sensors/film/pass_accessor.cpp",
                     "sensors/film/layout.cpp", "schedule/kernel_signature.h"):
            closure = dependencies(render / name)
            prohibited = {session, executor, compiled}
            if render / name != scene:
                prohibited.add(scene)
            self.assertFalse(closure & prohibited, (name, closure & prohibited))
            private = render / "integrators"
            self.assertFalse(any(path.is_relative_to(private) and
                                 not path.is_relative_to(private / "transport") for path in closure))

    def test_graph_composition_is_compiler_owned(self):
        # DCC adapters map names and bind source sockets. They must not
        # reimplement the choice of surface versus volume mix/add nodes.
        raw_pair = re.compile(r"\badd_node\s*\(\s*(?:[\w:]+::)?(?:mix|add)_(?:closure|volume)\b")
        for path, body in self.files.items():
            if path.is_relative_to(SOURCE / "bridge"):
                self.assertNotRegex(body, raw_pair, relative(path))
                for dep in self.graph[path]:
                    self.assertFalse(dep.is_relative_to(SOURCE / "compiler"),
                                     (relative(path), relative(dep)))

    def test_script_graph_stays_independent_of_emission(self):
        for source in sources(SOURCE / "compiler/graph/osl"):
            for dep in self.graph[source]:
                self.assertFalse(dep.is_relative_to(SOURCE / "compiler/svm"),
                                 (relative(source), relative(dep)))
            self.assertNotRegex(self.files[source], r"\b(?:compiler\.add_node|SVMNodeOslScript)\b",
                                relative(source))

    def test_subsurface_walks_consume_shader_models(self):
        transport = SOURCE / "render/integrators/transport"
        for path in ("subsurface/random_walk.cpp", "bidir/subsurface.cpp"):
            body = self.files[transport / path]
            self.assertIn("sample_subsurface_entry(", body)
            self.assertIn("sample_guided_subsurface_direction(", body)
            self.assertNotRegex(body, r"\b(?:sample_ggx_visible_normal|"
                                      r"sample_henyey_greenstein_cosine|henyey_greenstein_pdf)\(")

    def test_volume_material_boundary(self):
        """Local medium outputs are independent of traversal and the stack."""
        shader = SOURCE / "render/shaders/context/volume.cpp"
        self.assertIn(shader, self.graph)
        self.assertNotRegex(self.files[shader], r"\b(?:VolumeStack|VolumeStackEntry|PathVolumeShader)\b")
        for path in sources(SOURCE / "render/integrators/transport/volume"):
            self.assertNotRegex(self.files[path], r"\b(?:CLOSURE_VOLUME_\w+|volume_common|"
                                                 r"translate_svm_nodes_assume_valid)\b", relative(path))

    def test_local_scattering_ownership(self):
        """The path integrator consumes model responses. It never supplies their implementation."""
        for owner, entry, symbols in [
            ("lobes", "bsdf.cpp", ("bsdf",)),
            ("phases", "mixture.cpp", ("phase",)),
        ]:
            folder = f"render/shaders/{owner}"
            self.assertIn(SOURCE / folder / entry, self.graph)
            manifest = SOURCE / folder / "CMakeLists.txt"
            if not manifest.is_file():
                manifest = manifest.parent.parent / "CMakeLists.txt"
            match = re.search(rf"psycles_device_component\({owner}\s+([^)]+)\)",
                              manifest.read_text(encoding="utf-8"))
            self.assertIsNotNone(match, manifest)
            actual = {manifest.parent / name for name in match[1].split()}
            self.assertEqual(actual, set((SOURCE / folder).rglob("*.cpp")))
            for path, body in self.files.items():
                name = relative(path)
                if name.startswith(folder + "/"):
                    for dep in self.graph[path]:
                        self.assertFalse(relative(dep).startswith(("render/integrators/",
                                                                   "render/schedule/")),
                                         (name, relative(dep)))
                if name.startswith("render/integrators/"):
                    for symbol in symbols:
                        self.assertNotRegex(body, rf"\bnamespace\s+psycles::render::"
                                                  rf"(?:shaders::)?{symbol}\b", name)
        for header in ("bsdf.h", "mixture.h", "conventions.h"):
            for root in (SOURCE, PUBLIC):
                self.assertNotIn(root / "render/integrators/transport/surface" / header, self.graph)

    def test_scattering_contracts(self):
        """Keep storage writes and graph decoding out of scattering modules."""
        violations = []
        values = {f"render/shaders/closures/{header}.h" for header in (
            "closure", "parameters", "dispatch", "fresnel", "fresnel_math",
            "microfacet_fresnel", "microfacet_energy", "oren_nayar")}
        values.add("render/shaders/phases/parameters.h")
        volume_dir = SOURCE / "render/integrators/transport/volume"
        manifest = (volume_dir / "CMakeLists.txt").read_text(encoding="utf-8")
        volume_device = re.search(r"psycles_device_component\(volume\s+([^)]+)\)", manifest)
        self.assertIsNotNone(volume_device)
        volume_sources = {volume_dir / name for name in volume_device[1].split()}
        for path, deps in self.graph.items():
            name = relative(path)
            if (name.startswith("render/integrators/transport/") and
                    re.search(r"(?m)^\s*namespace\s+psycles::render::shaders::detail\b",
                              self.files[path])):
                violations.append(f"{name} declares shader implementation details")
            surface = name.startswith("render/shaders/lobes/")
            phase = name.startswith("render/shaders/phases/")
            volume = path in volume_sources or (
                name.startswith("render/integrators/transport/volume/") and
                (path.is_relative_to(PUBLIC) or path.with_suffix(".cpp") in volume_sources))
            if surface or volume or phase:
                for dep in deps:
                    target = relative(dep)
                    if surface and target.startswith("render/shaders/lobes/"):
                        continue
                    if phase and target.startswith("render/shaders/phases/"):
                        continue
                    if phase and target.startswith("render/shaders/"):
                        allowed = set()
                        if name == "render/shaders/phases/projection.cpp":
                            allowed.add("render/shaders/closures/pool.h")
                        if target not in allowed:
                            violations.append(f"{name} -> {target}")
                    elif volume and target in {"render/shaders/phases/mixture.h",
                                               "render/shaders/closures/coefficients.h"}:
                        continue
                    elif target.startswith("render/shaders/") and (
                            volume or dep.is_relative_to(SOURCE) or
                            (path.suffix != ".cpp" and target not in values)):
                        violations.append(f"{name} -> {target}")
                code = re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", "", self.files[path])
                if re.search(r"\bClosurePool::|\bbsdf_allocate(?:_typed)?\s*\("
                             r"|\b(?:pool|closure)\s*(?:\.|->)\s*"
                             r"(?:set_\w+|add_weight|add_sample_weight|allocate|reset)\s*\(", code):
                    violations.append(f"{name} owns shader state or closure writes")
            if name in values or name == "render/shaders/closures/pool.h":
                seen = set()
                pending = list(deps)
                while pending:
                    dep = pending.pop()
                    if dep in seen:
                        continue
                    seen.add(dep)
                    target = relative(dep)
                    if target.startswith("render/shaders/context/") or dep.is_relative_to(SOURCE):
                        violations.append(f"{name} depends on {target}")
                    pending.extend(self.graph[dep])
        self.assertFalse(violations, "\n".join(violations))

    def test_no_reverse_dependencies(self):
        errors = []
        for path, deps in self.graph.items():
            rel = relative(path)
            reader = rel.startswith(("bridge/pbrt/", "bridge/smaray/", "bridge/blender/cycles/",
                                     "bridge/blender/import/", "bridge/usd/import/"))
            for _, name in INCLUDE.findall(self.files[path]):
                if reader and name.startswith(("pxr/imaging/", "luisa/")):
                    errors.append(f"{rel} -> {name}")
                if rel.startswith("render/integrators/") and name.startswith("luisa/backends/"):
                    errors.append(f"{rel} -> {name} (query capabilities through platform)")
            for dep in deps:
                target = relative(dep)
                if (rel.startswith("bridge/blender/cycles/") and
                        target.startswith("bridge/") and not target.startswith("bridge/blender/cycles/")):
                    errors.append(f"{rel} -> {target}")
                if not rel.startswith("bridge/") and target.startswith("bridge/"):
                    errors.append(f"{rel} -> {target}")
                if (reader and target.startswith(("render/", "platform/", "core/device/", *DEVICE_COMPILER))
                        and not (rel.startswith("bridge/pbrt/") and target == "render/sensors/pixel_filter.h")):
                    errors.append(f"{rel} -> {target}")
                if rel.startswith("platform/") and not target.startswith(("core/", "platform/")):
                    errors.append(f"{rel} -> {target}")
                if (rel.startswith("render/world/") and
                        target.startswith("render/integrators/transport/lighting/")):
                    errors.append(f"{rel} -> {target}")
                if (target.startswith("render/world/shaders/") and
                        not rel.startswith("render/world/")):
                    errors.append(f"{rel} -> {target} (scene preparation belongs to world)")
                if (rel.startswith(("render/shaders/", "render/spectra/")) and
                        target.startswith("render/integrators/")):
                    errors.append(f"{rel} -> {target} (pass queries through shader services)")
                if rel.startswith("render/samplers/") and target.startswith(
                        ("render/sensors/", "render/lenses/", "render/integrators/transport/")):
                    errors.append(f"{rel} -> {target}")
                if (rel.startswith(("render/sensors/", "render/schedule/", "render/integrators/transport/")) or
                        rel in {"render/samplers/independent.cpp", "render/samplers/pmj02bn.cpp"}) and (
                        target.startswith("render/samplers/") and
                        target.endswith(("/sobol_table.h", "/tabulated_sobol.h", "/sobol_burley.h"))):
                    errors.append(f"{rel} -> {target}")
                if rel.startswith("render/lenses/") and target.startswith(
                        ("render/sensors/", "render/schedule/", "render/world/lights/",
                         "render/integrators/transport/lighting/")):
                    errors.append(f"{rel} -> {target}")
                if (not rel.startswith("render/integrators/") and
                        dep.is_relative_to(SOURCE / "render/integrators") and
                        not target.startswith("render/integrators/transport/")):
                    errors.append(f"{rel} -> {target}")
                if rel.startswith("render/integrators/transport/nrc/") and target.startswith(
                        ("render/integrators/transport/photon/", "render/schedule/sorting/",
                         "render/schedule/command_batch.h", "render/schedule/memory/buffer_clear.h")):
                    errors.append(f"{rel} -> {target}")
        self.assertFalse(errors, "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
