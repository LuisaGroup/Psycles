"""Check public/private ownership and every first-party production include edge."""

from graphlib import TopologicalSorter
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "include/psycles"
SOURCE = ROOT / "src"
INCLUDE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.M)
FORWARD = "// Compatibility forwarding header. Use the module path below in new code."
HOST = {
    "core": set(),
    "scene": {"core"},
    "sampling": {"core", "scene"},
    "io": {"core", "scene", "sampling"},
    "compiler": {"core", "scene", "io"},
}
DEVICE_COMPILER = ("compiler/direct/", "compiler/lowering/",
                   "compiler/osl/device/", "compiler/svm/device/")
RENDER_OWNERS = {
    "film", "integrators", "lenses", "lights", "math", "passes", "samplers",
    "schedule", "sensors", "shaders", "spectra", "surfaces", "transport",
    "volumes", "world",
}


def sources(folder):
    for p in folder.rglob("*"):
        if p.suffix in {".h", ".cpp", ".c", ".hpp", ".inl", ".mm", ".cc"}:
            yield p


def relative(path):
    return path.relative_to(PUBLIC if path.is_relative_to(PUBLIC) else SOURCE).as_posix()


class ModuleBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = {p: p.read_text(encoding="utf-8") for directory in (PUBLIC, SOURCE)
                     for p in sources(directory)}
        cls.old = {p for p, text in cls.files.items() if text.startswith(FORWARD)}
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
                if dep not in cls.files or dep in cls.old:
                    cls.invalid.append(f"{relative(path)} -> {name}")
                else:
                    deps.add(dep)
            cls.graph[path] = deps

    def test_explicit_source_lists(self):
        for path in (ROOT / "CMakeLists.txt", *(ROOT / "cmake").rglob("*.cmake"),
                     *(ROOT / "src").rglob("CMakeLists.txt")):
            self.assertNotRegex(path.read_text(encoding="utf-8"),
                                r"(?i)\b(?:file\s*\(\s*glob(?:_recurse)?\b|aux_source_directory\s*\()",
                                str(path))

    def test_public_layout(self):
        for path, data in self.files.items():
            if path in self.old:
                deps = self.graph[path]
                self.assertEqual(len(deps), 1, path)
                dest = next(iter(deps))
                self.assertTrue(dest.is_relative_to(PUBLIC), path)
                self.assertEqual(data.splitlines(),
                                 [FORWARD, f"#include <psycles/{relative(dest)}>"], path)
            elif path.is_relative_to(PUBLIC):
                folder = path.parent.relative_to(PUBLIC)
                if folder != Path("core"):
                    self.assertTrue(any(sources(SOURCE / folder)), folder)
                for dep in self.graph[path]:
                    self.assertTrue(dep.is_relative_to(PUBLIC), f"{path} -> {dep}")
            if path not in self.old:
                self.assertFalse(path.name.startswith(("luisa_", "cycles_")), path)
        for name in RENDER_OWNERS:
            self.assertTrue(any(sources(SOURCE / "render" / name)), name)
        self.assertEqual({relative(p).split("/")[1] for p in self.files if
                          p.is_relative_to(SOURCE / "render")}, RENDER_OWNERS)

    def test_includes(self):
        self.assertFalse(self.invalid, "\n".join(self.invalid))
        # A forwarder must terminate directly, including X-macro headers.
        # A #pragma once guard does not make a source dependency cycle OK.
        tuple(TopologicalSorter(self.graph).static_order())

    def test_host_closure(self):
        self.assertTrue((SOURCE / "scene/scene.cpp").is_file())
        errors = []
        for path, deps in self.graph.items():
            rel = relative(path)
            module = rel.split("/")[0]
            if module not in HOST or path in self.old or rel.startswith(DEVICE_COMPILER):
                continue
            for _, inc in INCLUDE.findall(self.files[path]):
                if inc.startswith(("luisa/", "pxr/", "bpy/")):
                    errors.append(f"{rel} -> {inc}")
            for dep in deps:
                target = relative(dep)
                if (target.startswith(DEVICE_COMPILER) or
                        target.split("/")[0] not in HOST[module] | {module}):
                    errors.append(f"{rel} -> {target}")
        self.assertFalse(errors, "\n".join(errors))

    def test_no_reverse_dependencies(self):
        errors = []
        for path, deps in self.graph.items():
            if path in self.old:
                continue
            rel = relative(path)
            reader = rel.startswith(("bridge/pbrt/", "bridge/sms/", "bridge/cycles/",
                                     "bridge/blender/import/", "bridge/usd/import/"))
            if reader:
                for _, name in INCLUDE.findall(self.files[path]):
                    if name.startswith(("pxr/imaging/", "luisa/")):
                        errors.append(f"{rel} -> {name}")
            for dep in deps:
                target = relative(dep)
                if not rel.startswith("bridge/") and target.startswith("bridge/"):
                    errors.append(f"{rel} -> {target}")
                if reader and target.startswith(("render/", "platform/", *DEVICE_COMPILER)):
                    errors.append(f"{rel} -> {target}")
                if rel.startswith("platform/") and not target.startswith(("core/", "platform/")):
                    errors.append(f"{rel} -> {target}")
                if rel.startswith("render/lenses/") and target.startswith(
                        ("render/sensors/", "render/schedule/", "render/lights/")):
                    errors.append(f"{rel} -> {target}")
                if not rel.startswith("render/integrators/") and dep.is_relative_to(
                        SOURCE / "render/integrators"):
                    errors.append(f"{rel} -> {target}")
                if rel.startswith("render/transport/nrc/") and target.startswith(
                        ("render/integrators/", "render/passes/", "render/schedule/queues/")):
                    errors.append(f"{rel} -> {target}")
        self.assertFalse(errors, "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
