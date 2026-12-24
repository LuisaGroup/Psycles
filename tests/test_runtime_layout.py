"""Check native library naming in the flat-build Blender package path."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import package_blender_addon as package


class RuntimeLayout(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.build = Path(folder.name) / "build"
        self.bin = self.build / "bin"
        self.bin.mkdir(parents=True)
        self.stage = Path(folder.name) / "stage/bin"

    def copy(self):
        return package._copy_runtime_binaries(self.build, self.stage)

    def test_duplicate_provider(self):
        bridge = package._bridge_filename()
        (self.bin / bridge).write_bytes(b"stable")
        (self.build / bridge).write_bytes(b"stable")
        self.assertEqual(self.copy(), 1)
        self.assertEqual((self.stage / bridge).read_bytes(), b"stable")

    def test_conflict_before_copy(self):
        bridge = package._bridge_filename()
        (self.bin / bridge).write_bytes(b"active")
        (self.build / bridge).write_bytes(b"legacy")
        with self.assertRaisesRegex(ValueError, "Conflicting runtime libraries"):
            self.copy()
        self.assertEqual(list(self.stage.iterdir()), [])

    @patch.object(sys, "platform", "win32")
    def test_dll_import_case(self):
        (self.bin / package._bridge_filename()).touch()
        (self.bin / "ZLIB1.DLL").write_bytes(b"active")
        (self.build / "zlib1.dll").write_bytes(b"legacy")
        with self.assertRaisesRegex(ValueError, "Conflicting runtime libraries"):
            self.copy()

    @patch.object(sys, "platform", "linux")
    def test_versioned_sonames(self):
        names = {package._bridge_filename(), "libz.so", "libz.so.1", "libOpenImageIO.so.3.1.0"}
        for name in names | {"libz.so.debug", "libz.so.txt", "libz.so.1.bak"}:
            (self.bin / name).write_bytes(b"same content")
        self.assertNotEqual(package._runtime_key("A.so"), package._runtime_key("a.so"))
        self.assertEqual(self.copy(), len(names))
        self.assertEqual({p.name for p in self.stage.iterdir()}, names)

    @patch.object(sys, "platform", "darwin")
    def test_macho_names_and_metal(self):
        names = {package._bridge_filename(), "libz.1.dylib", "backend.so", "kernels.metallib"}
        for name in names | {"libz.a", "old.dll"}:
            (self.bin / name).touch()
        self.assertNotEqual(package._runtime_key("A.dylib"), package._runtime_key("a.dylib"))
        self.assertEqual(self.copy(), len(names))
        self.assertEqual({p.name for p in self.stage.iterdir()}, names)

    def test_missing_configured_component_does_not_use_stale_libs(self):
        (self.build / "CMakeCache.txt").write_text("CMAKE_BUILD_TYPE:STRING=Release")
        (self.build / "PsyclesRuntime-Release.cmake").touch()
        (self.bin / package._bridge_filename()).touch()
        with self.assertRaisesRegex(FileNotFoundError, "Blender bridge not configured"):
            self.copy()


if __name__ == "__main__":
    unittest.main()
