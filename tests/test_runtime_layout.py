"""Package exactly the runtime installed by the selected CMake configuration."""

import sys
import tempfile
import unittest
import zipfile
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
        self.cache = self.build / "CMakeCache.txt"
        self.archive = Path(folder.name) / "package.zip"
        self.scratch = Path(folder.name) / "verify"

    def configure(self, config="Release", multi=False):
        self.cache.write_text("CMAKE_COMMAND:INTERNAL=cmake-test\n" + (
            "CMAKE_CONFIGURATION_TYPES:STRING=Release;Debug\n" if multi
            else f"CMAKE_BUILD_TYPE:STRING={config}\n"))
        (self.build / f"PsyclesBlenderRuntime-{config}.cmake").touch()

    def install(self, files, config=None, expected="Release"):
        def run(args, check):
            self.assertTrue(check)
            self.assertEqual(args, [
                "cmake-test", "--install", str(self.build), "--prefix", str(self.stage.parent),
                "--component", "PsyclesBlenderRuntime",
            ] + (["--config", expected] if expected else []))
            for name in files:
                dst = self.stage / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(b"installed")

        with patch.object(package.subprocess, "run", side_effect=run) as command:
            self.assertEqual(package._install_runtime(self.build, self.stage, config), len(files))
            command.assert_called_once()
        self.assertEqual({p.relative_to(self.stage).as_posix()
                          for p in self.stage.rglob("*") if p.is_file()}, files)

    def test_stale_files_never_provide_a_runtime(self):
        bridge = package._bridge_filename()
        for directory in (self.build, self.bin):
            (directory / bridge).write_bytes(b"stale")
        with self.assertRaisesRegex(FileNotFoundError, "configured CMake"):
            package._install_runtime(self.build, self.stage)
        self.cache.write_text("CMAKE_BUILD_TYPE:STRING=Release")
        (self.build / "PsyclesRuntime-Release.cmake").touch()
        with self.assertRaisesRegex(FileNotFoundError, "Blender bridge not configured"):
            package._install_runtime(self.build, self.stage)
        self.configure()
        self.install({bridge})
        self.assertEqual((self.stage / bridge).read_bytes(), b"installed")

    def test_configuration_and_incomplete_install(self):
        self.configure(multi=True)
        with self.assertRaisesRegex(FileNotFoundError, "configuration 'Debug'"):
            package._install_runtime(self.build, self.stage, "Debug")
        with patch.object(package.subprocess, "run"), self.assertRaisesRegex(
                FileNotFoundError, "CMake did not install"):
            package._install_runtime(self.build, self.stage)
        self.install({package._bridge_filename()})
        with self.assertRaisesRegex(FileExistsError, "not empty"):
            package._install_runtime(self.build, self.stage)

    def test_explicit_configuration(self):
        self.configure("Debug", multi=True)
        self.install({package._bridge_filename()}, "Debug", "Debug")

    @patch.object(sys, "platform", "linux")
    def test_versioned_sonames(self):
        self.configure("")
        (self.bin / "libz.so.1.bak").touch()
        self.assertNotEqual(package._runtime_key("A.so"), package._runtime_key("a.so"))
        self.install({"libpsycles_blender.so", "libz.so", "libz.so.1",
                      "libOpenImageIO.so.3.1.0"}, expected="")

    @patch.object(sys, "platform", "darwin")
    def test_macho_names_and_metal(self):
        self.configure()
        (self.bin / "old.dll").touch()
        self.assertNotEqual(package._runtime_key("A.dylib"), package._runtime_key("a.dylib"))
        self.install({"libpsycles_blender.dylib", "libz.1.dylib", "backend.so", "gpu/kernels.metallib"})

    @patch.object(sys, "platform", "win32")
    def test_duplicate_and_unexpected_zip_members(self):
        self.configure()
        self.install({"psycles_blender.dll", "ZLIB1.DLL"})
        for extra, reason in (("zlib1.dll", "Duplicate"), ("stale.dll", "Unexpected")):
            with zipfile.ZipFile(self.archive, "w") as zf:
                zf.writestr("bridge.py", "PSYCLES_CAPI_VERSION = 1\n")
                for name in ("psycles_blender.dll", "ZLIB1.DLL", extra):
                    zf.writestr("bin/" + name, b"installed")
            with self.assertRaisesRegex(ValueError, reason):
                package._check_runtime_archive(self.archive, self.scratch, self.stage)


if __name__ == "__main__":
    unittest.main()
