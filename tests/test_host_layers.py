"""Check host boundaries and direct dependencies of extracted render modules."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {
    "core": set(),
    "contract": {"core"},
    "scene": {"core", "contract"},
    "sampling": {"core", "contract"},
    "io": {"core", "contract", "sampling"},
    "compiler": {"core", "contract", "io"},
}
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)', re.M)


class HostLayers(unittest.TestCase):
    def test_dependencies(self):
        self.assertTrue((ROOT / "src/scene/scene.cpp").is_file())
        errors = []
        for layer, allowed in ALLOWED.items():
            for base in (ROOT / "include/psycles", ROOT / "src"):
                for path in (base / layer).rglob("*"):
                    if path.suffix not in {".cpp", ".h", ".hpp", ".inl"}:
                        continue
                    for name in INCLUDE.findall(path.read_text(encoding="utf-8")):
                        parts = Path(name).parts
                        if parts[0] == "psycles":
                            dep = parts[1]
                        elif parts[0] in {"luisa", "pxr", "bpy"}:
                            dep = parts[0]
                        elif ".." in parts:
                            target = (path.parent / name).resolve()
                            if target.is_relative_to(ROOT / "third_party"):
                                continue
                            dep = next((target.relative_to(tree).parts[0]
                                        for tree in (ROOT / "src", ROOT / "include/psycles")
                                        if target.is_relative_to(tree)), "external")
                        else:
                            continue
                        if dep != layer and dep not in allowed:
                            errors.append(f"{path.relative_to(ROOT)} -> {name}")
        self.assertFalse(errors, "\n".join(errors))


LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)


class RenderLayers(unittest.TestCase):
    def test_private_dependencies(self):
        root = ROOT / "src/luisa"
        # Unmigrated common headers still live at root. Only constrain the
        # categories whose ownership has already been separated.
        allowed = {
            "scheduler": set(),
            "execution": {"scheduler", "film"},
            "volume": set(),
            "light": set(),
            "sensor": set(),
            "transport": {"scheduler", "sensor"},
            "passes": {"scheduler", "transport"},
            "film": {"scheduler"},
            "residency": set(),
            "scene": {"residency"},
            "integrator": {"scheduler", "transport", "passes", "film"},
        }
        for layer, deps in allowed.items():
            for path in (root / layer).rglob("*"):
                if path.suffix not in {".h", ".cpp"}:
                    continue
                source = path.read_text(encoding="utf-8")
                for name in INCLUDE.findall(source):
                    if name.startswith("psycles/"):
                        self.assertNotIn(Path(name).parts[1], {
                            "adapter", "blender_bridge", "capi", "frontend_usd",
                            "frontend_sms", "frontend_pbrt",
                        }, f"{path} -> {name}")
                for name in LOCAL_INCLUDE.findall(source):
                    if name.startswith(("psycles/", "luisa/")):
                        continue
                    target = (path.parent / name).resolve()
                    if not target.is_relative_to(root):
                        self.fail(f"{path} -> {name} escapes backend")
                    self.assertTrue(target.is_file(), f"{path} -> {name}")
                    dep = target.relative_to(root).parts[0]
                    if dep in allowed and dep != layer:
                        self.assertIn(dep, deps, f"{path} -> {name}")


if __name__ == "__main__":
    unittest.main()
