"""Exercise the profiling CLI against Luisa's report consumer and exact workloads."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/diagnostics/profile_psycles_kernels.py"
if __name__ == "__main__" and len(sys.argv) > 1:
    os.environ["PSYCLES_LUISA_DIR"] = sys.argv.pop(1)
sys.path.insert(0, str(TOOL.parent))
import profile_psycles_kernels as profile
import run_bench as luisa_bench


def report(folder, entries):
    args = argparse.Namespace(runs=1, iterations=4, warmup=1)
    samples = {}
    for binary, shape, duration, code in entries:
        raw = {"kernel": "scatter", "shape": shape, "median_ms": duration,
               "verified": True, "correctness": "PASS"}
        samples[binary, "scatter", shape] = profile._ingest_bench_json(
            [raw], Path(binary), 0, code, folder / "raw.json")
    result = profile._merge_benchmark_runs("vk", folder, args, samples, [])
    (folder / "benchmark_vk.json").write_text(json.dumps(result), encoding="utf-8")
    return result


class KernelProfile(unittest.TestCase):
    def test_only_exact_targets(self):
        self.assertEqual(profile.select_targets("vt,vt,vt_bc_gpu"), ["vt", "vt_bc_gpu"])
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "bin").mkdir()
            exe = base / "bin" / ("psycles_luisa_vt_bc_tests" + profile.EXE_SUFFIX)
            exe.touch()
            self.assertEqual(profile.resolve_exe(base, "psycles_luisa_vt_bc_tests"), exe)
            self.assertFalse(profile.resolve_exe(base, "vt_bc_gpu").exists())

    def test_exact_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, current = Path(tmp) / "base", Path(tmp) / "current"
            base.mkdir()
            current.mkdir()
            before = report(base, [("a", "16", 10, 0), ("a", "32", 3, 0), ("a", "64", 8, 0)])
            data = report(current, [("a", "16", 20, 0), ("a", "48", 1, 0),
                                    ("b", "16", 1, 0), ("a", "64", 0.5, 1)])
            luisa = luisa_bench.compare_benchmarks(before, data)
            self.assertEqual(len(luisa["rows"]), 5)
            self.assertEqual(len(luisa["regressions"]), 1)
            self.assertNotIn("results", data)
            kernels = data["kernels"]
            self.assertEqual(len({r["kernel"] for r in kernels}), 4)
            self.assertEqual(kernels[0]["ms_per_dispatch"], 20)
            self.assertEqual(kernels[0]["timings"]["median_ms"], 20)
            self.assertNotIn("ms", kernels[0])
            self.assertNotIn("median_ms", kernels[0])
            cmd = [sys.executable, "-B", str(TOOL), "compare",
                   "--baseline", str(base), "--candidate", str(current)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            output = json.loads((current / "comparison_report.json").read_text(encoding="utf-8"))
            rows = {(r["test_binary"], r["shape"]): r for r in output["backends"]["vk"]["kernels"]}
            self.assertEqual(rows["a", "16"]["status"], "regression")
            self.assertEqual(rows["a", "16"]["speedup_x"], 0.5)
            self.assertEqual(rows["a", "32"]["status"], "missing_candidate")
            for key in [("a", "48"), ("b", "16")]:
                self.assertEqual(rows[key]["status"], "new")
                self.assertIsNone(rows[key]["speedup_x"])
            self.assertEqual(rows["a", "64"]["status"], "unverified")
            self.assertIsNone(rows["a", "64"]["speedup_x"])
            data["schema_version"] = 1
            (current / "benchmark_vk.json").write_text(json.dumps(data), encoding="utf-8")
            invalid = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("schema 2", invalid.stderr)

    def test_cuda_cache_and_tracy_timing_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            build = Path(tmp)
            (build / "CMakeCache.txt").write_text(
                "LUISA_COMPUTE_ENABLE_DX:BOOL=OFF\n"
                "LUISA_COMPUTE_ENABLE_VULKAN:BOOL=OFF\n"
                "LUISA_COMPUTE_ENABLE_TRACY:BOOL=ON\n"
                "PSYCLES_COST_MODEL_ENABLE:BOOL=OFF\n", encoding="utf-8")
            self.assertTrue(profile.check_cmake(build, require_cost=False)["ok"])
            result = subprocess.run(
                [sys.executable, "-B", str(TOOL), "bench", "--build-dir", tmp,
                 "--run-dir", tmp, "--backends", "cuda"], capture_output=True, text=True)
            self.assertEqual(result.returncode, profile.EXIT_FAILED)
            self.assertIn("Tracy enabled", result.stderr)

    def test_capture_rejects_wrong_backend_tool(self):
        with tempfile.TemporaryDirectory() as tmp:
            for backend, tool in (("cuda", "pix"), ("vk", "ncu"), ("dx", "ncu")):
                result = subprocess.run(
                    [sys.executable, "-B", str(TOOL), "capture", "--run-dir", tmp, "--backend", backend,
                     "--test", sys.executable, "--kernel", "film_clear", "--tool", tool],
                    capture_output=True, text=True)
                self.assertEqual(result.returncode, profile.EXIT_FAILED)
                self.assertIn(f"{tool} does not support {backend}", result.stderr)

    def test_cuda_capture_requires_fresh_exact_verified_workload(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = profile.prepare_run(tmp)
            args = argparse.Namespace(backend="cuda", kernel="film_clear", timeout=10)
            report = folder / "reports/nsys_cuda_film_clear.json"
            report.write_text("{}", encoding="utf-8")
            row = {"kernel": args.kernel, "verified": True, "correctness": "PASS"}

            def capture(cmd, **kwargs):
                self.assertIn("--profile-scope", cmd)
                self.assertIn("--capture-range=cudaProfilerApi", cmd)
                stem = cmd[cmd.index("--output") + 1]
                Path(stem + ".nsys-rep").write_bytes(b"capture")
                payload = {"schema_version": 2, "backend": "cuda", "results": rows}
                Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps(payload), encoding="utf-8")
                return profile.common.CommandResult(cmd, 0, "")

            with mock.patch.object(profile.common, "run_logged", side_effect=capture):
                for rows in ([], [row, row], [dict(row, kernel="other")], [dict(row, verified=False)],
                             [dict(row, correctness="FAIL")]):
                    result = profile._run_capture_tool("nsys", Path("nsys"), Path("test"), args,
                                                       "cuda_film_clear", folder, {})
                    self.assertEqual(result["exit_code"], profile.EXIT_FAILED)
                    self.assertIn("one verified benchmark", result["error"])
                    self.assertFalse(report.exists())

    def test_missing_process_is_not_a_valid_timing(self):
        args = argparse.Namespace(runs=2, iterations=2, warmup=1)
        raw = {"kernel": "test", "verified": True, "correctness": "PASS", "median_ms": 0.25}
        items = profile._ingest_bench_json([raw], Path("a"), 0, 0, Path("raw.json"))
        for runs in (items, items * 2):
            result = profile._merge_benchmark_runs("vk", ROOT, args, {("a", "test", ""): runs}, [])
            self.assertEqual(result["kernels"][0]["verification"], "FAIL")
            self.assertIsNone(result["kernels"][0]["ms_per_dispatch"])

    def test_old_millisecond_name_does_not_supply_a_median(self):
        raw = {"kernel": "scatter", "ms": 0.25, "verified": True}
        row, = profile._ingest_bench_json([raw], Path("a"), 0, 0, Path("raw.json"))
        self.assertIsNone(row["median_ms"])


if __name__ == "__main__":
    unittest.main()
