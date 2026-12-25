# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/pbrt"))
import pbrt_cpu_reference as ref


class CpuReference(unittest.TestCase):
    def setUp(self):
        self.exe = Path("with spaces/pbrt.exe").resolve()
        self.argv = [str(self.exe), "--nthreads", "2", "--seed", "17", "--spp", "64",
                     "--outfile", str(Path("with spaces/frame.exr").resolve()),
                     "--pixelbounds", "752,912,856,968"]

    def test_expected(self):
        result = ref.validate(self.argv, self.exe, self.exe, "89600")
        self.assertEqual(result["bounds"], [752, 912, 856, 968])
        self.assertEqual(result["threads"], 2)
        if os.name == "nt":
            self.assertEqual(ref.command_line(subprocess.list2cmdline(self.argv)), self.argv)

    def test_reject(self):
        for extra in ("--gpu", "--gpu=0", "--wavefront", "other.pbrt", "--nthreads"):
            self.assertIsNone(ref.validate(self.argv + [extra], self.exe, self.exe, "31"))
        self.assertIsNone(ref.validate(self.argv, self.exe, "pbrt.exe", "31"))
        self.assertIsNone(ref.validate(self.argv, self.exe, self.exe, "bad"))
        for index, value in [(0, "other.exe"), (2, "0"), (2, "4"), (2, "--gpu"),
                             (4, "-1"), (5, "--gpu"), (5, "--seed"), (6, "4097"),
                             (8, "--gpu"), (8, "out.exr"), (10, "1,42,99,98"), (10, "0,8192,0,1080")]:
            argv = self.argv.copy()
            argv[index] = value
            self.assertIsNone(ref.validate(argv, self.exe, self.exe, "31"))

    def test_bad_hash(self):
        with tempfile.TemporaryDirectory() as root:
            exe = Path(root) / "pbrt.exe"
            exe.write_bytes(b"unverified")
            with self.assertRaises(ValueError):
                ref.reference(exe)

    def test_only_verified_reference(self):
        active = [("pbrt.exe", "16"), ("pbrt.exe", "17"), ("psycles.exe", "18"),
                  ("blender.exe", "19"), ("pbrt-ref.exe", "20"), ("pbrt.exe", "21")]
        def inspect(pid):
            if pid == "21":
                raise PermissionError()
            return self.exe, self.argv + (["--gpu"] if pid == "17" else [])
        self.assertEqual(ref.classify(active, None, inspect), (active, []))
        with patch.object(ref, "reference", return_value=self.exe):
            blocked, allowed = ref.classify(active, self.exe, inspect)
        self.assertEqual(blocked, active[1:])
        self.assertEqual([p["pid"] for p in allowed], [16])


if __name__ == "__main__":
    unittest.main()
