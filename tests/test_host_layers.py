"""Check direct dependencies in both the public and private host trees."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {
    "core": set(),
    "contract": {"core"},
    "sampling": {"core", "contract"},
    "io": {"core", "contract", "sampling"},
    "compiler": {"core", "contract", "io"},
}
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)', re.M)


class HostLayers(unittest.TestCase):
    def test_dependencies(self):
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


if __name__ == "__main__":
    unittest.main()
