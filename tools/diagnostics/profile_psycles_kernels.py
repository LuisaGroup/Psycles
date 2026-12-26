#!/usr/bin/env python3
"""Psycles GPU profiling and kernel benchmarks.

Subcommands: probe, cost-model, bench, capture, compare.
Python 3.8+ stdlib only; all GPU runs execute strictly sequentially.
Exit codes match lc_prof_common: 0 ok, 2 missing tool/exe, 3 failure.
"""
from __future__ import annotations

import argparse, json, math, os, platform, re, shutil, sqlite3, statistics, subprocess, sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]

def luisa_checkout() -> Path:
    if os.environ.get("PSYCLES_LUISA_DIR"):
        return Path(os.environ["PSYCLES_LUISA_DIR"]).resolve()
    # Use the same external checkout as the producer, including for --help.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--build-dir", default="build")
    args, _ = parser.parse_known_args()
    cache = REPO_ROOT / args.build_dir / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.startswith("PSYCLES_LUISA_DIR:") and line.partition("=")[2]:
                return Path(line.partition("=")[2]).resolve()
    for root in (REPO_ROOT / "third_party" / "LuisaCompute", REPO_ROOT / "LuisaCompute"):
        if (root / "scripts/profiling/lc_prof_common.py").is_file():
            return root.resolve()
    raise SystemExit("Set PSYCLES_LUISA_DIR to a LuisaCompute checkout with scripts/profiling")


LC_ROOT = luisa_checkout()
LC_SCRIPTS = LC_ROOT / "scripts"
LC_PROFILING = LC_SCRIPTS / "profiling"
sys.path.insert(0, str(LC_PROFILING))

import lc_prof_common as common  # noqa: E402

EXIT_OK, EXIT_TOOL_MISSING, EXIT_FAILED = common.EXIT_OK, common.EXIT_TOOL_MISSING, common.EXIT_CAPTURE_FAILED
EXE_SUFFIX = ".exe" if os.name == "nt" else ""

# Device tests that implement the kernel benchmark protocol.
DEFAULT_TARGETS: Tuple[str, ...] = (
    "psycles_luisa_sample_dispatch_film_tests", "psycles_luisa_cycles_surface_queue_tests",
    "psycles_luisa_cycles_shadow_queue_tests", "psycles_luisa_spectral_caustics_kitchen_sink_tests",
    "psycles_luisa_cycles_svm_principled_tests", "psycles_luisa_cycles_svm_microfacet_scattering_tests",
    "psycles_luisa_cycles_svm_noise_tests", "psycles_luisa_cycles_svm_voronoi_tests", "psycles_luisa_vt_bc_tests",
    "psycles_luisa_virtual_texture_cache_tests", "psycles_luisa_vt_preflight_tests", "psycles_luisa_volume_guiding_tests",
    "psycles_luisa_volume_majorant_scene_tests", "psycles_luisa_ooc_accel_cache_tests",
    "psycles_luisa_displacement_scene_tests", "psycles_luisa_cycles_svm_sky_tests",
    "psycles_luisa_cycles_svm_background_tests")

# Kernel inventory (trailing '*' = coroutine/hash-expanded prefix).
INVENTORY_KERNELS: Tuple[str, ...] = (
    "path_megakernel", "path_megakernel_per_sample", "path_wavefront_*", "path_wavefront_graph_*",
    "path_wavefront_staged_*", "path_persistent_*", "surface_sort_fused_bucket", "surface_sort_fused_prefix",
    "surface_sort_fused_scatter", "surface_sort_fused_single_block", "surface_sort_radix_*", "surface_sort_bucket_clear",
    "surface_sort_bucket_hist", "surface_sort_bucket_scatter", "main_spatial_ray_sort_verify", "shadow_queue_clear_count",
    "shadow_queue_init", "shadow_queue_set_extent", "shadow_queue_gather", "shadow_queue_collect_reloc",
    "shadow_queue_compact", "shadow_queue_stage_*", "shadow_spatial_sort_*", "caustics_queue_*",
    "film_verify_sample_count", "film_resolve_pass", "film_clear", "lod_telemetry_clear_pixels",
    "lod_telemetry_clear_stats", "vt_clear_buffer", "vt_upload_byte4", "vt_upload_float4",
    "vt_apply_page_table_updates", "vt_collect", "vt_filter_ready", "vt_gpu_bc1", "vt_gpu_bc3", "vt_gpu_bc4",
    "vt_gpu_bc5", "vt_gpu_bc6h", "vt_gpu_bc7", "vt_preflight*", "ooc_accel_clear_u32", "ooc_accel_collect",
    "ooc_accel_filter_ready", "ooc_partition_collect", "ooc_partition_filter_ready", "volume_guiding_filter_x",
    "volume_guiding_filter_y", "volume_majorant_eval*", "displacement_eval*", "environment_importance_eval",
    "nishita_sky_precompute", "svm_principled*", "svm_microfacet*", "svm_noise*", "svm_voronoi*")

EXPECTED_CMAKE = {"LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV": "ON", "LUISA_COMPUTE_ENABLE_DXIL_BUILDER": "ON",
                  "LUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV": "OFF"}
COST_METRICS = ("dynamic_alu_cycles", "peak_live_regs_32b", "spill_bytes")

# Shared helpers
def quote_args(args: Sequence[Any]) -> str:
    items = [str(a) for a in args]
    if os.name == "nt": return subprocess.list2cmdline(items)
    import shlex
    return " ".join(shlex.quote(a) for a in items)


def parse_cmake_cache(build_dir: Path) -> Dict[str, str]:
    cache: Dict[str, str] = {}
    for raw in common.read_text(Path(build_dir) / "CMakeCache.txt").splitlines():
        line, head = raw.strip(), raw.strip().split("=", 1)[0]
        if line and not line.startswith(("#", "//")) and "=" in line and ":" in head:
            cache[head.split(":", 1)[0].strip()] = line.split("=", 1)[1].strip()
    return cache

def check_cmake(build_dir: Path, require_cost: Optional[bool] = None) -> Dict[str, Any]:
    cache, present = parse_cmake_cache(build_dir), (Path(build_dir) / "CMakeCache.txt").is_file()
    cost_on = cache.get("PSYCLES_COST_MODEL_ENABLE", "").upper() in ("ON", "1", "TRUE", "YES")
    required = dict(EXPECTED_CMAKE)
    if cache.get("LUISA_COMPUTE_ENABLE_VULKAN") == "OFF":
        required.pop("LUISA_COMPUTE_ENABLE_VK_XIR_SPIRV")
        required.pop("LUISA_COMPUTE_ENABLE_VK_AST_LLVM_SPIRV")
    if cache.get("LUISA_COMPUTE_ENABLE_DX") == "OFF":
        required.pop("LUISA_COMPUTE_ENABLE_DXIL_BUILDER")
    checks = {k: cache.get(k) == v for k, v in required.items()}
    checks["cost_model_matches"] = present and (require_cost is None or cost_on == require_cost)
    if not present: print(f"warning: {build_dir}/CMakeCache.txt not found", file=sys.stderr)
    for key, ok in checks.items():
        if not ok: print(f"warning: CMake check {key} failed in {build_dir} (value={cache.get(key, 'missing')})", file=sys.stderr)
    keys = list(EXPECTED_CMAKE) + ["PSYCLES_COST_MODEL_ENABLE", "LUISA_COMPUTE_ENABLE_TRACY", "CMAKE_BUILD_TYPE"]
    return {"present": present, "flags": {k: cache.get(k) for k in keys}, "checks": checks, "cost_model_enabled": cost_on, "ok": all(checks.values())}

def resolve_exe(build_dir: Path, target: str) -> Path:
    raw = Path(target).expanduser()
    if raw.is_absolute() or raw.name != target:
        return raw.resolve()
    name = raw.name
    if EXE_SUFFIX and not name.lower().endswith(EXE_SUFFIX):
        name += EXE_SUFFIX
    return build_dir / "bin" / name

def select_targets(subset: str) -> List[str]:
    if not subset.strip() or subset.strip().lower() == "all":
        return list(DEFAULT_TARGETS)
    return list(dict.fromkeys(t.strip() for t in subset.split(",") if t.strip()))

def parse_backends(text: str) -> Optional[List[str]]:
    backends = list(dict.fromkeys(b.strip().lower() for b in text.split(",") if b.strip()))
    bad = [b for b in backends if b not in ("dx", "vk", "cuda")]
    if bad:
        print(f"error: unsupported backend(s) {bad}; expected dx, vk, cuda", file=sys.stderr)
        return None
    return backends

def git_info(repo: Path) -> Dict[str, Any]:
    head = common.run_logged(["git", "rev-parse", "HEAD"], cwd=repo, timeout=10)
    status = common.run_logged(["git", "status", "--short"], cwd=repo, timeout=15)
    sha = head.output.strip().splitlines()[0].strip() if head.ok and head.output.strip() else "unknown"
    lines = [ln for ln in status.output.splitlines() if ln.strip()] if status.ok else []
    return {"path": str(repo), "sha": sha, "short_sha": sha[:10] if sha != "unknown" else sha, "dirty": bool(lines), "status_short": lines}

def query_nvidia_smi() -> List[Dict[str, Any]]:
    smi = shutil.which("nvidia-smi") or shutil.which("nvidia-smi.exe")
    fields = ["name", "driver_version", "clocks.sm", "clocks.mem", "clocks.max.sm", "clocks.max.mem", "temperature.gpu", "power.draw", "power.limit"]
    res = common.run_logged([smi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"], timeout=10) if smi else None
    rows: List[Dict[str, Any]] = []
    for line in res.output.splitlines() if res and res.ok else []:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and parts[0]:
            row: Dict[str, Any] = dict(zip(fields, parts))
            for key in fields[2:]:
                try: row[key] = float(row[key])
                except ValueError: pass
            rows.append(row)
    return rows

def percentile(values: Sequence[Optional[float]], q: float) -> Optional[float]:
    vals = sorted(v for v in values if v is not None and math.isfinite(v))
    if not vals: return None
    if len(vals) == 1: return float(vals[0])
    pos = q * (len(vals) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return float(vals[lo] * (1.0 - (pos - lo)) + vals[hi] * (pos - lo))

def finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None: return None
    try: num = float(value)
    except (TypeError, ValueError): return None
    return num if math.isfinite(num) else None

def fmt(value: Any, digits: int = 4) -> str: return common.format_number(value, digits)

def write_text(path: Path, text: str) -> Path:
    common.ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path

def prepare_run(run_dir_arg: str) -> Path:
    run_dir = common.ensure_dir(Path(run_dir_arg).expanduser().resolve())
    for sub in ("artifacts", "captures", "reports", "stats", "work"): common.ensure_dir(run_dir / sub)
    return run_dir

def run_py(script: Path, args: Sequence[Any], run_dir: Path, timeout: float = 600.0) -> common.CommandResult:
    return common.run_logged([sys.executable, str(script)] + [str(a) for a in args], timeout=timeout, log_path=run_dir / "run.log")

# 1. probe
def cmd_probe(args: argparse.Namespace) -> int:
    run_dir, build_dir = prepare_run(args.run_dir), (REPO_ROOT / args.build_dir).resolve()
    probe_json = run_dir / "probe_env.json"
    res = run_py(LC_PROFILING / "probe_env.py", ["--json", probe_json], run_dir)
    if not res.ok:
        print(res.last_lines(20), file=sys.stderr)
        return common.report_exit_code(res)
    probe, smi = common.load_json(probe_json) or {}, query_nvidia_smi()
    report = {"schema_version": 1, "generated_utc": common.utc_now_iso(), "build_dir": str(build_dir),
              "psycles": git_info(REPO_ROOT), "luisacompute": git_info(LC_ROOT),
              "cmake": check_cmake(build_dir), "primary_gpu": probe.get("primary_gpu", {}),
              "gpus": probe.get("gpus", []), "nvidia_smi": smi, "tools": probe.get("tools", {}),
              "platform": probe.get("platform", {"system": platform.system(), "machine": platform.machine()})}
    common.write_json(run_dir / "env.json", report)
    gpu = report["primary_gpu"]
    clocks = ", ".join(f"SM {g.get('clocks.sm')} MHz / Mem {g.get('clocks.mem')} MHz" for g in smi) or "n/a"
    print(f"Psycles SHA: {report['psycles']['short_sha']} ({'dirty' if report['psycles']['dirty'] else 'clean'})")
    print(f"LuisaCompute SHA: {report['luisacompute']['short_sha']} ({'dirty' if report['luisacompute']['dirty'] else 'clean'})")
    print(f"XIR CMake checks: {'OK' if report['cmake']['ok'] else 'MISMATCH (see warnings)'}")
    print(f"GPU: {gpu.get('name', 'unknown')} (driver {gpu.get('driver', '?')}); clocks: {clocks}")
    print(f"Wrote {run_dir / 'env.json'} and {probe_json}")
    return EXIT_OK

# 2. cost-model
def _inventory_present(pattern: str, stems: Iterable[str]) -> bool:
    stems = list(stems)
    if not pattern.endswith("*"): return pattern in stems
    prefix = pattern[:-1]
    if prefix == "path_wavefront_":
        return any(s.startswith(prefix) and not s.startswith(("path_wavefront_graph_", "path_wavefront_staged_"))
                   for s in stems)
    return any(s.startswith(prefix) for s in stems)

def _defect_summary(report: Dict[str, Any]) -> Tuple[int, int, Dict[str, Any]]:
    stages = report.get("stages")
    stage = stages[-1] if isinstance(stages, list) and stages and isinstance(stages[-1], dict) else {}
    raw = stage.get("defects")
    if isinstance(raw, dict):
        nz = {k: v for k, v in raw.items() if (finite(v) or 0) > 0}
        return len(nz), int(sum(finite(v) or 0 for v in nz.values())), nz
    return (len(raw), len(raw), {"items": raw}) if isinstance(raw, list) else (0, 0, {})

def summarize_cost_models(run_dir: Path, backends: Sequence[str], isa_reports: Dict[str, Any]) -> Dict[str, Any]:
    kernels: List[Dict[str, Any]] = []
    missing: Dict[str, List[str]] = {}
    by_backend: Dict[str, Dict[str, Dict[str, Any]]] = {}
    mkeys = ("static_alu_cycles", "dynamic_alu_cycles", "peak_live_regs_32b", "local_alloca_bytes", "spill_bytes", "physical_vgprs", "theoretical_occupancy")
    for backend in backends:
        cm_dir, by_backend[backend] = run_dir / "cost_model" / backend, {}
        for path in sorted(cm_dir.glob("*.json")) if cm_dir.is_dir() else []:
            report = common.load_json(path)
            if not isinstance(report, dict):
                continue
            stem, m = path.stem, common.extract_cost_metrics(report)
            hw = report.get("hw_isa") if isinstance(report.get("hw_isa"), dict) else {}
            n_def, def_total, defects = _defect_summary(report)
            isa, stages = isa_reports.get(f"{backend}/{stem}", {}), report.get("stages")
            last = stages[-1] if isinstance(stages, list) and stages and isinstance(stages[-1], dict) else {}
            entry = {"backend": backend, "kernel": report.get("kernel_name") or stem, "file_stem": stem, "path": str(path),
                     **{k: m.get(k) for k in mkeys}, "hw_isa_available": bool(hw.get("available")), "defect_signals": n_def,
                     "defect_signal_total": def_total, "defects": defects, "isa_instructions": isa.get("instructions"),
                     "isa_branches": isa.get("branches"), "bound_regime": last.get("bound_regime")}
            kernels.append(entry)
            by_backend[backend][stem] = entry
        missing[backend] = [p for p in INVENTORY_KERNELS if not _inventory_present(p, by_backend[backend])]
    kernels.sort(key=lambda r: (-(r["dynamic_alu_cycles"] or 0.0), r["backend"], r["file_stem"]))
    ranks: Dict[str, List[Dict[str, Any]]] = {}
    specs = (("dynamic_alu_cycles", False), ("static_alu_cycles", False), ("peak_live_regs_32b", False),
             ("spill_bytes", False), ("theoretical_occupancy", True), ("defect_signals", False))
    for metric, asc in specs:
        valid = sorted((r for r in kernels if r.get(metric) is not None),
                       key=lambda r: ((r[metric] if asc else -r[metric]), r["backend"], r["file_stem"]))
        ranks[metric] = [{"backend": r["backend"], "kernel": r["file_stem"], "value": r[metric]} for r in valid]
    asym: List[Dict[str, Any]] = []
    for stem in sorted(set(by_backend.get("dx", {})) & set(by_backend.get("vk", {}))):
        dx_r, vk_r = by_backend["dx"][stem], by_backend["vk"][stem]
        for metric in ("dynamic_alu_cycles", "static_alu_cycles", "peak_live_regs_32b", "spill_bytes"):
            a, b = dx_r.get(metric), vk_r.get(metric)
            if a is not None and b is not None and max(abs(a), abs(b)) > 0.0:
                rel = abs(a - b) / max(abs(a), abs(b))
                if rel > 0.20:
                    asym.append({"kernel": stem, "metric": metric, "dx": a, "vk": b, "asymmetry_pct": round(rel * 100.0, 2),
                                 "higher_backend": "dx" if a > b else "vk"})
    summary = {"schema_version": 1, "generated_utc": common.utc_now_iso(), "run_dir": str(run_dir), "kernel_count": len(kernels),
               "kernels": kernels, "rankings": ranks, "dx_vk_asymmetries_gt_20pct": asym, "missing_inventory": missing, "isa_reports": isa_reports}
    common.write_json(run_dir / "cost_model_summary.json", summary)
    write_text(run_dir / "cost_model_summary.md", render_cost_model_md(summary))
    return summary

def render_cost_model_md(summary: Dict[str, Any]) -> str:
    lines = ["# Psycles Cost-Model Summary", "", f"Generated: `{summary['generated_utc']}` | Kernels: {summary['kernel_count']}",
             "", "## Kernels ranked by dynamic ALU cycles", ""]
    rows = []
    for r in summary["kernels"]:
        occ = r["theoretical_occupancy"]
        flags = (["spill"] if (r["spill_bytes"] or 0) > 0 else []) + (["regs>64"] if (r["peak_live_regs_32b"] or 0) > 64 else []) \
            + (["occ<0.35"] if occ is not None and occ < 0.35 else []) \
            + (["defects:" + ",".join(r["defects"])] if r["defect_signals"] and isinstance(r["defects"], dict) else [])
        rows.append([r["backend"], f"`{r['file_stem']}`", fmt(r["dynamic_alu_cycles"], 1), fmt(r["static_alu_cycles"], 1),
                     fmt(r["peak_live_regs_32b"], 1), fmt(r["spill_bytes"], 0), fmt(occ, 3),
                     r["defect_signals"], ", ".join(flags) or "-"])
    lines.append(common.markdown_table(["Backend", "Kernel", "Dyn ALU cyc", "Static ALU cyc", "Peak live regs",
                                        "Spill B", "Theor. occ", "Defect types", "Red flags"], rows))
    lines += ["## DX vs VK asymmetry (>20%)", ""]
    asym = summary["dx_vk_asymmetries_gt_20pct"]
    lines.append(common.markdown_table(["Kernel", "Metric", "DX", "VK", "Asymmetry %", "Higher"],
                                       [[f"`{a['kernel']}`", a["metric"], fmt(a["dx"], 1), fmt(a["vk"], 1),
                                         f"{a['asymmetry_pct']:.1f}%", a["higher_backend"]] for a in asym])
                  if asym else "No >20% DX-vs-VK asymmetries detected among matched kernels.\n")
    lines += ["## Missing inventory kernels", ""]
    for backend, items in summary["missing_inventory"].items():
        lines.append(f"- **{backend}**: " + (", ".join(f"`{m}`" for m in items) if items else "none — all emitted"))
    return "\n".join(lines) + "\n"

def _bench_cmd(exe: Path, backend: str, out_dir: Path, tag: str, iterations: int, warmup: int) -> Tuple[List[str], Path]:
    json_path = out_dir / f"{tag}.json"
    cmd = [str(exe), backend]
    cmd += ["--benchmark", "--iterations", str(iterations), "--warmup", str(warmup), "--json", str(json_path)]
    return cmd, json_path

def _dump_manifest_isa(run_dir: Path, backends: Sequence[str]) -> Dict[str, Any]:
    gpu_name = str((common.load_json(run_dir / "env.json") or {}).get("primary_gpu", {}).get("name", ""))
    isa_reports: Dict[str, Any] = {}
    for backend in backends:
        manifest_path = run_dir / "artifacts" / backend / "shaders.jsonl"
        names = [str(r.get("shader_name") or r.get("symbol") or r.get("ast_kernel_name") or "")
                 for r in common.load_manifest(manifest_path)]
        for name in dict.fromkeys(n for n in names if n):
            stem = common.safe_slug(name)
            out_json = run_dir / "reports" / f"isa_{backend}_{stem}.json"
            res = run_py(LC_PROFILING / "dump_isa.py", ["--manifest", manifest_path, "--kernel", name, "--gpu", gpu_name,
                         "--run-dir", run_dir, "--json", out_json], run_dir, timeout=180.0)
            payload = common.load_json(out_json) or {}
            isa_reports[f"{backend}/{stem}"] = {"status": "ok" if res.ok else ("missing_tool" if res.returncode == 2 else "failed"),
                "returncode": res.returncode, "json": str(out_json) if res.ok else "",
                "instructions": payload.get("instructions"), "branches": payload.get("branches"),
                "error": "" if res.ok else res.last_lines(4)}
            if not res.ok:
                print(f"[{backend}] ISA dump skipped/failed for {name} (exit {res.returncode})", file=sys.stderr)
    return isa_reports

def cmd_cost_model(args: argparse.Namespace) -> int:
    run_dir, build_dir = prepare_run(args.run_dir), (REPO_ROOT / args.build_dir).resolve()
    if not check_cmake(build_dir, require_cost=True)["present"]: return EXIT_TOOL_MISSING
    backends = parse_backends(args.backends)
    if backends is None: return EXIT_FAILED
    runs: List[Dict[str, Any]] = []
    cm_root = common.ensure_dir(run_dir / "cost_model")
    for backend in backends:
        manifest_dir = common.ensure_dir(run_dir / "artifacts" / backend)
        work_dir = common.ensure_dir(run_dir / "work" / backend)
        env = {"PSYCLES_COST_MODEL_DIR": str(cm_root), "LUISA_SHADER_MANIFEST": str(manifest_dir), "LUISA_CORO_SHADER_MAP": "1"}
        before, batch_start = {p.resolve() for p in cm_root.rglob("*.json")}, len(runs)
        for target in select_targets(args.tests):
            exe = resolve_exe(build_dir, target)
            if not exe.is_file():
                runs.append({"backend": backend, "target": target, "status": "missing_exe", "exe": str(exe)})
                print(f"[{backend}] missing executable: {exe}", file=sys.stderr)
                continue
            tag = f"bench_{exe.stem}"
            cmd, _ = _bench_cmd(exe, backend, work_dir, tag, 1, 0)
            print(f"[{backend}] cost-model run: {tag}")
            res = common.run_logged(cmd, cwd=work_dir, env=env, timeout=args.timeout, log_path=run_dir / "run.log")
            runs.append({"backend": backend, "target": tag, "cmd": cmd, "returncode": res.returncode,
                         "status": "ok" if res.ok else "failed", "output_tail": "" if res.ok else res.last_lines(12)})
            if not res.ok:
                print(f"[{backend}] warning: {tag} exited {res.returncode} (continuing)", file=sys.stderr)
        copied = 0
        for fallback in (work_dir / "cost_model").rglob("*.json"):
            rel = fallback.relative_to(work_dir / "cost_model")
            dest = cm_root / (rel if len(rel.parts) > 1 else Path(backend) / rel)
            if not dest.is_file():
                common.ensure_dir(dest.parent)
                shutil.copy2(str(fallback), str(dest))
                copied += 1
        honored = bool({p.resolve() for p in cm_root.rglob("*.json")} - before)
        for item in runs[batch_start:]:
            item.update(cost_model_dir_honored=honored, fallback_files_copied=copied)
    common.write_json(run_dir / "cost_model_runs.json", {"runs": runs})
    summary = summarize_cost_models(run_dir, backends, _dump_manifest_isa(run_dir, backends))
    failures = sum(1 for r in runs if r.get("status") == "failed")
    print(f"Cost models: {summary['kernel_count']} kernels | run failures: {failures} | DX/VK asymmetries >20%: {len(summary['dx_vk_asymmetries_gt_20pct'])}")
    print(f"Summary: {run_dir / 'cost_model_summary.md'}")
    return EXIT_FAILED if summary["kernel_count"] == 0 and not any(r.get("status") == "ok" for r in runs) else EXIT_OK

# 3. bench
def _merge_benchmark_runs(backend: str, build_dir: Path, args: argparse.Namespace, samples: Dict[Tuple[str, str, str], List[Dict[str, Any]]], failures: List[Dict[str, Any]]) -> Dict[str, Any]:
    kernels = []
    for (test_binary, kernel, shape), runs in sorted(samples.items()):
        meds = [r["median_ms"] for r in runs if r["median_ms"] is not None]
        thr = [r["throughput"] for r in runs if r["throughput"] is not None]
        units = [r["unit"] for r in runs if r["unit"]]
        ok = (len(runs) == args.runs and len(meds) == args.runs and all(ms > 0.0 for ms in meds) and
              {r["run_index"] for r in runs} == set(range(args.runs)) and all(
                  r["returncode"] == 0 and r["verified"] and r["correctness"] == "PASS" for r in runs))
        med = statistics.median(meds) if ok else None
        # LuisaCompute consumes ms_per_dispatch and the distribution in timings.
        # Its kernel field is a unique display key even for multiple workloads.
        kernels.append({
            "kernel": f"{test_binary}:{kernel} [{shape}]", "canonical_kernel": kernel,
            "test_binary": test_binary, "shape": shape, "block_size": runs[-1]["block_size"],
            "dispatch_size": runs[-1]["dispatch_size"], "ms_per_dispatch": med,
            "timings": {"median_ms": med, "p10_ms": percentile(meds, 0.10),
                        "p90_ms": percentile(meds, 0.90), "min_ms": min(meds, default=None),
                        "max_ms": max(meds, default=None)},
            "throughput": statistics.median(thr) if thr else None, "unit": units[0] if units else "",
            "verification": "PASS" if ok else "FAIL", "process_count": len(runs), "processes": runs})
    return {"schema_version": 2, "backend": backend, "build_dir": str(build_dir),
            "generated_utc": common.utc_now_iso(), "runs": args.runs, "iterations": args.iterations,
            "warmup": args.warmup, "kernels": kernels, "failures": failures}

def _ingest_bench_json(items: List[Dict[str, Any]], exe: Path, run_idx: int, rc: int, json_tmp: Path) -> List[Dict[str, Any]]:
    entries = []
    for it in items:
        med, ver = finite(it.get("median_ms")), bool(it.get("verified", False))
        entries.append({"kernel": str(it.get("kernel") or "unknown"), "test_binary": exe.stem, "shape": str(it.get("shape") or ""),
                        "block_size": it.get("block_size"), "dispatch_size": it.get("dispatch_size"), "median_ms": med,
                        "p10_ms": finite(it.get("p10_ms")), "p90_ms": finite(it.get("p90_ms")),
                        "throughput": finite(it.get("throughput")), "unit": str(it.get("unit") or ""), "verified": ver,
                        "correctness": str(it.get("correctness") or ("PASS" if ver else "FAIL")),
                        "run_index": run_idx, "returncode": rc, "json_path": str(json_tmp)})
    return entries

def cmd_bench(args: argparse.Namespace) -> int:
    run_dir, build_dir = prepare_run(args.run_dir), (REPO_ROOT / args.build_dir).resolve()
    config = check_cmake(build_dir, require_cost=False)
    if (config["flags"]["LUISA_COMPUTE_ENABLE_TRACY"] or "").upper() in ("1", "ON", "YES", "TRUE"):
        print(f"error: {build_dir} has Tracy enabled; clean timings require OFF", file=sys.stderr)
        return EXIT_FAILED
    if config["cost_model_enabled"]:
        print(f"error: {build_dir} has PSYCLES_COST_MODEL_ENABLE=ON; clean timings require OFF", file=sys.stderr)
        return EXIT_FAILED
    backends = parse_backends(args.backends)
    if backends is None: return EXIT_FAILED
    tmp_dir = common.ensure_dir(run_dir / "work" / "bench")
    samples: Dict[str, Dict[Tuple[str, str, str], List[Dict[str, Any]]]] = {b: {} for b in backends}
    failures: Dict[str, List[Dict[str, Any]]] = {b: [] for b in backends}
    jobs: List[Tuple[int, str, Path]] = []
    for run_idx in range(args.runs):
        for backend in (list(reversed(backends)) if run_idx % 2 else backends):
            for target in select_targets(args.tests):
                exe = resolve_exe(build_dir, target)
                jobs.append((run_idx, backend, exe))
    for run_idx, backend, exe in jobs:
        if not exe.is_file():
            if not any(f.get("exe") == str(exe) for f in failures[backend]):
                print(f"[{backend}] missing executable: {exe}", file=sys.stderr)
            failures[backend].append({"target": exe.stem, "run": run_idx, "status": "missing_exe", "exe": str(exe)})
            continue
        tag = exe.stem
        cmd, json_tmp = _bench_cmd(exe, backend, tmp_dir, f"{backend}_{tag}_run{run_idx}", args.iterations, args.warmup)
        if json_tmp.is_file():
            json_tmp.unlink()
        print(f"[{backend}] run {run_idx + 1}/{args.runs}: {tag}")
        res = common.run_logged(cmd, cwd=tmp_dir, timeout=args.timeout, log_path=run_dir / "run.log")
        data = common.load_json(json_tmp) if json_tmp.is_file() else None
        if isinstance(data, dict) and data.get("schema_version") != 2:
            print(f"[{backend}] rebuild {tag} for benchmark schema 2", file=sys.stderr)
            failures[backend].append({"target": tag, "run": run_idx, "status": "unsupported_schema"})
            continue
        items = [it for it in (data.get("results", []) if isinstance(data, dict) else []) if isinstance(it, dict)]
        if not res.ok:
            failures[backend].append({"target": tag, "run": run_idx, "returncode": res.returncode, "tail": res.last_lines(8)})
            print(f"[{backend}] warning: {tag} exited {res.returncode}", file=sys.stderr)
        if res.ok and not items:
            failures[backend].append({"target": tag, "run": run_idx, "status": "no_benchmark_json", "tail": res.last_lines(6)})
        for entry in _ingest_bench_json(items, exe, run_idx, res.returncode, json_tmp):
            samples[backend].setdefault((exe.stem, entry["kernel"], entry["shape"]), []).append(entry)
    any_results = False
    unsuccessful = False
    for backend in backends:
        merged = _merge_benchmark_runs(backend, build_dir, args, samples[backend], failures[backend])
        common.write_json(run_dir / f"benchmark_{backend}.json", merged)
        kernels = merged["kernels"]
        any_results = any_results or bool(kernels)
        unsuccessful |= bool(merged["failures"]) or any(k["verification"] != "PASS" for k in kernels)
        print(f"\n=== Backend: {backend} ({len(kernels)} kernel entries, {len(merged['failures'])} failures) ===")
        rows = [[r["test_binary"].replace("psycles_luisa_", "").replace("_tests", ""),
                 f"`{r['canonical_kernel']}`", r["shape"], fmt(r["ms_per_dispatch"]),
                 f"{fmt(r['timings']['p10_ms'])}-{fmt(r['timings']['p90_ms'])}",
                 f"{fmt(r['throughput'], 2)} {r['unit']}".strip(), r["verification"]]
                for r in kernels]
        if rows:
            print(common.markdown_table(["Test", "Kernel", "Shape", "Median ms", "P10-P90 ms", "Throughput", "Check"], rows))
    if not any_results and all(f.get("status") == "missing_exe" for entries in failures.values() for f in entries):
        return EXIT_TOOL_MISSING
    return EXIT_FAILED if unsuccessful or not any_results else EXIT_OK

# 4. capture
def _fail(info: Dict[str, Any], res: common.CommandResult) -> Dict[str, Any]:
    return {**info, "status": "failed", "exit_code": common.report_exit_code(res) or EXIT_FAILED,
            "error": res.last_lines(10)}


CAPTURE_TOOLS = {"cuda": ("nsys", "ncu"), "vk": ("nsys", "ngfx", "renderdoc"),
                 "dx": ("ngfx", "renderdoc", "pix")}


def _cuda_capture(tool, tool_path, exe, args, slug, run_dir, env, bench_args):
    """Use the test's DebugCaptureExt scope for one measured dispatch or render."""
    reports = run_dir / "reports"
    stem = run_dir / "captures" / f"{tool}_{slug}"
    bench = reports / f"bench_{tool}_{slug}.json"
    normalized = reports / f"{tool}_{slug}.json"
    normalized.unlink(missing_ok=True)
    # An earlier run in this directory must not satisfy a failed capture.
    bench.unlink(missing_ok=True)
    if tool == "nsys":
        options = ["profile", "--trace=cuda,nvtx", "--capture-range=cudaProfilerApi",
                   "--capture-range-end=stop", "--force-overwrite=true", "--output", str(stem)]
        suffixes = (".nsys-rep",)
    else:
        options = ["--target-processes", "all", "--profile-from-start", "off",
                   "--set", "detailed", "-c", "1", "-f", "-o", str(stem)]
        suffixes = (".ncu-rep", ".ncu-repz")
    paths = [Path(str(stem) + ext) for ext in suffixes]
    for path in paths:
        path.unlink(missing_ok=True)
    cmd = [str(tool_path), *options, str(exe), *bench_args, "--profile-scope", "--json", str(bench)]
    info = {"tool": tool, "command": cmd, "bench_json": str(bench), "status": "failed", "exit_code": EXIT_FAILED}
    log = run_dir / "run.log"
    res = common.run_logged(cmd, cwd=run_dir / "work", env=env, timeout=args.timeout, log_path=log)
    capture = next((p for p in paths if p.is_file() and p.stat().st_size), None)
    if not res.ok or not capture:
        return _fail(info, res)
    info["capture"] = str(capture)
    data = common.load_json(bench)
    rows = data.get("results", []) if isinstance(data, dict) else []
    if (not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict)
            or data.get("schema_version") != 2 or data.get("backend") != "cuda"
            or rows[0].get("kernel") != args.kernel or not rows[0].get("verified")
            or rows[0].get("correctness") != "PASS"):
        return {**info, "error": "Expected exactly one verified benchmark matching --kernel"}
    if tool == "nsys":
        db = reports / f"nsys_{slug}.sqlite"
        db.unlink(missing_ok=True)
        export = common.run_logged([str(tool_path), "export", "--type", "sqlite", "--output", str(db),
                                    "--force-overwrite=true", str(capture)], timeout=args.timeout, log_path=log)
        if not export.ok or not db.is_file():
            return _fail(info, export)
        try:
            report = common.parse_nsys_sqlite(db, kernel=args.kernel)
        except (ValueError, RuntimeError, sqlite3.Error) as exc:
            return {**info, "error": str(exc)}
        if not report["kernel_count"]:
            return {**info, "error": "No CUDA launches in the profiled range"}
        # Generated CUDA symbols and OptiX entry points often omit the benchmark name.
        # Keep all launches and identify the dominant symbol instead of the first clear.
        if args.kernel.lower() not in report["kernel"].lower():
            dominant = max(report["kernels"], key=lambda row: row["total_ms"])
            report.update(kernel=dominant["name"], selected_kernel=dominant,
                          selection="largest aggregate GPU time in scope")
        report["nsys_report_path"] = str(capture)
        info["kernel_launches"] = report["kernel_count"]
    else:
        raw = common.run_logged([str(tool_path), "--import", str(capture), "--page", "raw", "--csv"],
                                timeout=args.timeout, log_path=log)
        counters = common.parse_ncu_raw_csv(raw.output)
        if not raw.ok or not counters:
            return _fail(info, raw)
        csv = write_text(reports / f"ncu_{slug}_raw.csv", raw.output)
        report = common.normalize_ncu_report(counters, raw_csv_path=str(csv), ncu_report_path=str(capture))
        report["selection"] = "first launch in scope"
    info["measured_kernel"] = report["kernel"]
    report.update(backend="cuda", requested_kernel=args.kernel)
    common.write_json(normalized, report)
    return {**info, "status": "ok", "exit_code": EXIT_OK}


def _run_capture_tool(tool: str, tool_path: Path, exe: Path, args: argparse.Namespace, slug: str, run_dir: Path, env: Dict[str, str]) -> Dict[str, Any]:
    caps, reports, log, work = run_dir / "captures", run_dir / "reports", run_dir / "run.log", run_dir / "work"
    bench_args = [args.backend, "--benchmark", "--iterations", "1", "--warmup", "1", "--batch", "1", "--kernel", args.kernel]
    info: Dict[str, Any] = {"tool": tool}
    if args.backend == "cuda":
        return _cuda_capture(tool, tool_path, exe, args, slug, run_dir, env, bench_args)
    if tool == "ngfx":
        out_dir = common.ensure_dir(caps / f"ngfx_{slug}")
        env_vars = (["LUISA_VK_FRAME_BOUNDARY=1"] if args.backend == "vk" else []) + ["LUISA_PROFILE_MARKERS=1", "LUISA_CORO_SHADER_MAP=1"]
        bench_args.append("--frame-boundary" if args.backend == "vk" else "--profile-scope")
        cmd = [str(tool_path), "--activity", "GPU Trace Profiler", "--exe", str(exe), "--args", quote_args(bench_args),
               "--output-dir", str(out_dir), "--start-after-submits", "0", "--max-duration-ms", "5000", "--auto-export", "--env", ";".join(env_vars) + ";"]
        res = common.run_logged(cmd, cwd=work, timeout=args.timeout, log_path=log)
        captures = sorted({p for pat in ("*.ngfx-gputrace", "*.ngfx", "*.ngfx-capture", "*.ngfxcapture") for p in out_dir.rglob(pat)})
        exported = sorted({p for pat in ("*.csv", "*.json") for p in out_dir.rglob(pat)})
        ok = res.ok and bool(captures)
        info.update(command=cmd, returncode=res.returncode, status="ok" if ok else "failed", output_dir=str(out_dir),
                    exit_code=EXIT_OK if ok else common.report_exit_code(res), captures=[str(p) for p in captures],
                    exported=[str(p) for p in exported], error="" if ok else res.last_lines(10))
        return info
    if tool == "nsys":
        stem, bench_json = caps / f"nsys_{slug}", reports / f"bench_{slug}.json"
        cmd = [str(tool_path), "profile", "--trace=vulkan", "--output", str(stem), "--force-overwrite", "true", str(exe),
               "vk", "--benchmark", "--iterations", "5", "--warmup", "2", "--batch", "1", "--kernel", args.kernel, "--json", str(bench_json)]
        res = common.run_logged(cmd, cwd=work, env=env, timeout=args.timeout, log_path=log)
        matches = sorted(caps.glob(f"nsys_{slug}*.nsys-rep"))
        rep = Path(str(stem) + ".nsys-rep")
        rep = rep if rep.is_file() else (matches[-1] if matches else rep)
        info.update(command=cmd, returncode=res.returncode, capture=str(rep) if rep.is_file() else "", bench_json=str(bench_json))
        if not res.ok or not rep.is_file(): return _fail(info, res)
        sqlite_path = reports / f"nsys_{slug}.sqlite"
        exp = common.run_logged([str(tool_path), "export", "--type", "sqlite", "--output", str(sqlite_path), "--force-overwrite", "true", str(rep)],
                                timeout=args.timeout, log_path=log)
        info["sqlite"] = str(sqlite_path) if exp.ok and sqlite_path.is_file() else ""
        if info["sqlite"]:
            try:
                parsed = common.parse_nsys_sqlite(sqlite_path, kernel=args.kernel)
                parsed.update(backend="vk", requested_kernel=args.kernel, nsys_report_path=str(rep))
                common.write_json(reports / f"nsys_{slug}.json", parsed)
                info["kernel_launches"] = parsed.get("kernel_count")
            except Exception as exc:
                info["parse_note"] = str(exc)
        info.update(status="ok", exit_code=EXIT_OK)
        return info
    before = {p.resolve() for p in caps.glob("*.rdc")}
    out_dir = common.ensure_dir(caps / f"pix_{slug}") if tool == "pix" else caps
    cmd = ([str(tool_path), "capture", "-c", str(caps / f"rdc_{slug}"), "-w", str(exe)] + bench_args + ["--profile-scope"]
           if tool == "renderdoc" else
           [str(tool_path), "launch", str(exe), f"--command-line={quote_args(bench_args + ['--profile-scope'])}",
            f"--working-directory={REPO_ROOT}", "programmatic-capture", "--until-exit", "save-all-captures", str(out_dir)])
    res = common.run_logged(cmd, cwd=work, env=env, timeout=args.timeout, log_path=log)
    info.update(command=cmd, returncode=res.returncode)
    if tool == "renderdoc":
        all_rdc = sorted(caps.glob(f"rdc_{slug}*.rdc"), key=lambda p: p.stat().st_mtime)
        fresh = [p for p in all_rdc if p.resolve() not in before]
        rdc_path = (fresh or all_rdc)[-1] if (fresh or all_rdc) else None
        info["capture"] = str(rdc_path) if rdc_path else ""
        if not res.ok or rdc_path is None: return _fail(info, res)
        rep_res = run_py(LC_SCRIPTS / "rdc_report.py", [str(rdc_path), "--json", "--renderdoc-cmd", str(tool_path)], run_dir, args.timeout)
        start = rep_res.output.find("{")
        try:
            parsed = json.loads(rep_res.output[start:]) if rep_res.ok and start >= 0 else None
        except ValueError:
            parsed = None
        if not isinstance(parsed, dict):
            info.update(status="failed", exit_code=EXIT_FAILED, error=f"rdc_report.py failed: {rep_res.last_lines(8)}")
            return info
        rep_path = reports / f"rdc_{slug}_report.json"
        common.write_json(rep_path, parsed)
        info.update(status="ok", exit_code=EXIT_OK, report=str(rep_path), kernel_labels=parsed.get("kernel_labels", []))
        return info
    wpix = sorted(out_dir.rglob("*.wpix"), key=lambda p: p.stat().st_mtime)
    info.update(captures=[str(p) for p in wpix], output_dir=str(out_dir))
    if not wpix: return _fail(info, res)
    csv_path = out_dir / f"pix_{slug}_events.csv"
    exp = common.run_logged([str(tool_path), "open-capture", str(wpix[-1]), "save-event-list", str(csv_path), "--counters=*"],
                            cwd=work, timeout=180.0, log_path=log)
    tolerated = "E_PIX_ENABLE_EXPERIMENTAL_FEATURES_FAILED" in exp.output or "D3D12EnableExperimentalFeatures" in exp.output
    info.update(status="ok", exit_code=EXIT_OK, export_note="" if exp.ok else exp.last_lines(6),
                export_status="exported" if exp.ok and csv_path.is_file() else ("failed_tolerated" if tolerated else "failed"))
    if tolerated:
        print(f"[dx] PIX export hit E_PIX_ENABLE_EXPERIMENTAL_FEATURES_FAILED; kept {wpix[-1]}")
    return info

def cmd_capture(args: argparse.Namespace) -> int:
    run_dir, exe = prepare_run(args.run_dir), resolve_exe((REPO_ROOT / args.build_dir).resolve(), args.test)
    if not exe.is_file():
        print(f"error: test executable not found: {exe}", file=sys.stderr)
        return EXIT_TOOL_MISSING
    slug = common.safe_slug(f"{args.backend}_{args.kernel}")
    common.write_run_metadata(run_dir, args.backend, args.kernel, ["tools/diagnostics/profile_psycles_kernels.py"] + sys.argv[1:])
    if args.tool != "all" and args.tool not in CAPTURE_TOOLS[args.backend]:
        print(f"error: {args.tool} does not support {args.backend} capture", file=sys.stderr)
        return EXIT_FAILED
    tools = CAPTURE_TOOLS[args.backend] if args.tool == "all" else [args.tool]
    env = {"LUISA_PROFILE_MARKERS": "1", "LUISA_CORO_SHADER_MAP": "1",
           "LUISA_SHADER_MANIFEST": str(common.ensure_dir(run_dir / "artifacts" / args.backend))}
    if args.backend == "vk":
        env["LUISA_VK_FRAME_BOUNDARY"] = "1"
    results: List[Dict[str, Any]] = []
    for tool in tools:
        tool_path = common.find_tool("renderdoccmd" if tool == "renderdoc" else tool)
        if tool_path is None:
            print(f"warning: tool '{tool}' not found; skipping", file=sys.stderr)
            results.append({"tool": tool, "status": "missing", "exit_code": EXIT_TOOL_MISSING})
            continue
        print(f"[{args.backend}] capturing {args.kernel} with {tool}...")
        info = _run_capture_tool(tool, tool_path, exe, args, slug, run_dir, env)
        results.append(info)
        dest = info.get("capture") or info.get("captures") or ""
        print(f"  {tool}: {info['status']}" + (f" -> {dest}" if info["status"] == "ok" else ""))
    common.write_json(run_dir / "reports" / f"capture_{slug}.json",
                      {"schema_version": 1, "backend": args.backend, "test": args.test, "exe": str(exe), "kernel": args.kernel, "slug": slug, "tools": results})
    common.copy_manifest(run_dir, run_dir / "artifacts" / args.backend)
    bot = run_py(LC_PROFILING / "analyze_bottleneck.py",
                 ["--run-dir", run_dir, "--kernel", args.kernel, "--json", run_dir / "reports/bottleneck.json",
                  "--markdown", run_dir / "reports/bottleneck.md"], run_dir)
    if bot.returncode != EXIT_OK:
        print(f"warning: analyze_bottleneck.py exited {bot.returncode} (partial evidence tolerated)", file=sys.stderr)
    print(f"Bottleneck report: {run_dir / 'reports' / 'bottleneck.md'}")
    if any(r["status"] == "failed" for r in results): return EXIT_FAILED
    if any(r["status"] == "ok" for r in results): return EXIT_OK
    return EXIT_TOOL_MISSING if results and all(r["status"] == "missing" for r in results) else EXIT_FAILED

# 5. compare
def _load_cost_index(run_dir: Path, backend: str) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    summary = common.load_json(run_dir / "cost_model_summary.json")
    for row in (summary.get("kernels", []) if isinstance(summary, dict) else []):
        if isinstance(row, dict) and row.get("backend") == backend:
            index[str(row.get("file_stem") or row.get("kernel"))] = row
    cm_dir = run_dir / "cost_model" / backend
    for path in sorted(cm_dir.glob("*.json")) if cm_dir.is_dir() else []:
        data = common.load_json(path) if path.stem not in index else None
        if isinstance(data, dict):
            m = common.extract_cost_metrics(data)
            index[path.stem] = {k: m.get(k) for k in COST_METRICS}
    return index

def _ab_verdict(b_row: Optional[Dict[str, Any]], c_row: Optional[Dict[str, Any]], threshold_pct: float = 5.0) -> Dict[str, Any]:
    b_row = b_row["timings"] if b_row and b_row["verification"] == "PASS" else {}
    c_row = c_row["timings"] if c_row and c_row["verification"] == "PASS" else {}
    base_ms, cand_ms = finite(b_row.get("median_ms")), finite(c_row.get("median_ms"))
    bp10, bp90 = finite(b_row.get("p10_ms")), finite(b_row.get("p90_ms"))
    cp10, cp90 = finite(c_row.get("p10_ms")), finite(c_row.get("p90_ms"))
    overlap = None if None in (bp10, bp90, cp10, cp90) else not (cp10 > bp90 or bp10 > cp90)
    speedup_x = (base_ms / cand_ms) if (base_ms and cand_ms) else None
    speedup_pct = ((base_ms - cand_ms) / base_ms * 100.0) if (base_ms and cand_ms) else None
    regression = bool(speedup_pct is not None and speedup_pct < -threshold_pct and (bp90 is None or cp10 is None or cp10 > bp90))
    improved = bool(speedup_pct is not None and speedup_pct >= threshold_pct and (bp10 is None or cp90 is None or cp90 < bp10))
    return {"baseline_median_ms": base_ms, "baseline_p10_ms": bp10, "baseline_p90_ms": bp90,
            "candidate_median_ms": cand_ms, "candidate_p10_ms": cp10, "candidate_p90_ms": cp90,
            "speedup_x": speedup_x, "speedup_pct": speedup_pct, "p10_p90_overlap": overlap,
            "regression": regression, "improvement": improved}

def _delta(base: Any, cand: Any) -> Dict[str, Any]:
    b, c = finite(base), finite(cand)
    diff = (c - b) if (b is not None and c is not None) else None
    return {"baseline": b, "candidate": c, "delta": diff, "delta_pct": (diff / b * 100.0) if (diff is not None and b) else None}


def _benchmark_index(folder: Path, backend: str) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    path = folder / f"benchmark_{backend}.json"
    if not path.is_file():
        return {}
    data = common.load_json(path)
    if not isinstance(data, dict) or data.get("schema_version") != 2 or data.get("backend") != backend:
        raise ValueError(f"{path} requires a fresh {backend} benchmark with schema 2")
    rows = {}
    for row in data["kernels"]:
        key = row["test_binary"], row["canonical_kernel"], row["shape"]
        if key in rows:
            raise ValueError(f"{path} has duplicate benchmark {key}")
        rows[key] = row
    return rows


def compare_runs(baseline: Path, candidate: Path) -> Dict[str, Any]:
    backends = sorted({p.stem.replace("benchmark_", "") for d in (baseline, candidate) for p in d.glob("benchmark_*.json")})
    report: Dict[str, Any] = {"schema_version": 1, "generated_utc": common.utc_now_iso(), "baseline_dir": str(baseline),
                              "candidate_dir": str(candidate), "backends": {}, "regressions": [],
                              "provenance": {k: common.load_json(d / "env.json") or {} for k, d in (("baseline", baseline), ("candidate", candidate))}}
    for backend in backends:
        b_idx = _benchmark_index(baseline, backend)
        c_idx = _benchmark_index(candidate, backend)
        b_cost, c_cost = _load_cost_index(baseline, backend), _load_cost_index(candidate, backend)
        rows: List[Dict[str, Any]] = []
        for key in sorted(set(b_idx) | set(c_idx)):
            b_row, c_row = b_idx.get(key), c_idx.get(key)
            bc, cc = b_cost.get(key[1], {}), c_cost.get(key[1], {})
            v = _ab_verdict(b_row, c_row)
            status = ("missing_candidate" if c_row is None else "new" if b_row is None else
                      "unverified" if v["speedup_x"] is None else
                      "regression" if v["regression"] else "improved" if v["improvement"] else "ok")
            rows.append({"kernel": key[1], "test_binary": key[0], "shape": key[2], "status": status, **v,
                         "cost_delta": {m: _delta(bc.get(m), cc.get(m)) for m in COST_METRICS}})
            if v["regression"]:
                report["regressions"].append(f"{backend}:{key[0]}:{key[1]} [{key[2]}]")
        report["backends"][backend] = {"kernels": rows}
    return report

def _fmt_range(row: Dict[str, Any], prefix: str, scale: float = 1.0) -> str:
    conv = lambda v: v / scale if isinstance(v, (int, float)) else None
    return f"{fmt(conv(row[prefix + '_median_ms']))} ({fmt(conv(row[prefix + '_p10_ms']))}–{fmt(conv(row[prefix + '_p90_ms']))})"

def _yes_no(value: Optional[bool]) -> str: return "yes" if value else ("no" if value is False else "n/a")

def _fmt_speedup(row: Dict[str, Any]) -> str:
    sp, pct = row["speedup_x"], row["speedup_pct"]
    return f"{sp:.3f}x / {pct:+.1f}%" if sp is not None and pct is not None else "n/a"

def render_compare_md(report: Dict[str, Any]) -> str:
    lines = ["# Psycles Baseline vs Candidate GPU Report", "", f"Generated: `{report['generated_utc']}`  ",
             f"Baseline: `{report['baseline_dir']}`  ", f"Candidate: `{report['candidate_dir']}`  ",
             f"Regressions (>5% slower outside p10–p90 noise): {len(report['regressions'])}", ""]
    for label, prov in report["provenance"].items():
        if prov:
            gpu = prov.get("primary_gpu", {})
            lines.append(f"- **{label}**: Psycles `{prov.get('psycles', {}).get('short_sha', '?')}`, "
                         f"LuisaCompute `{prov.get('luisacompute', {}).get('short_sha', '?')}`, GPU {gpu.get('name', '?')} (driver {gpu.get('driver', '?')})")
    lines.append("")
    for backend, section in report["backends"].items():
        lines += [f"## Backend `{backend}` — Per-Kernel A/B", ""]
        rows = []
        for r in section["kernels"]:
            cd_txt = lambda k: (f"{fmt(r['cost_delta'][k]['baseline'], 0)}→{fmt(r['cost_delta'][k]['candidate'], 0)}"
                                if r["cost_delta"][k]["delta"] is not None else "n/a")
            rows.append([r["test_binary"], f"`{r['kernel']}`", r["shape"], _fmt_range(r, "baseline"), _fmt_range(r, "candidate"), _fmt_speedup(r),
                         _yes_no(r["p10_p90_overlap"]), r["status"], cd_txt("dynamic_alu_cycles"), cd_txt("peak_live_regs_32b"), cd_txt("spill_bytes")])
        lines.append(common.markdown_table(["Test", "Kernel", "Shape", "Baseline ms (p10–p90)", "Candidate ms (p10–p90)", "Speedup",
                                            "Overlap", "Status", "Dyn ALU cyc", "Peak regs", "Spill B"], rows))
    if report["regressions"]:
        lines += ["## Regressions", ""] + [f"- `{r}`" for r in report["regressions"]] + [""]
    return "\n".join(lines) + "\n"

def cmd_compare(args: argparse.Namespace) -> int:
    baseline, candidate = Path(args.baseline).expanduser().resolve(), Path(args.candidate).expanduser().resolve()
    if not baseline.is_dir() or not candidate.is_dir():
        print("error: --baseline and --candidate must be existing run directories", file=sys.stderr)
        return EXIT_FAILED
    try:
        report = compare_runs(baseline, candidate)
    except (KeyError, TypeError, ValueError) as exc:
        print(f"invalid benchmark report: {exc}", file=sys.stderr)
        return EXIT_FAILED
    md_path = Path(args.out_md).expanduser().resolve() if args.out_md else candidate / "comparison_report.md"
    json_path = Path(args.out_json).expanduser().resolve() if args.out_json else md_path.with_suffix(".json")
    markdown = render_compare_md(report)
    write_text(md_path, markdown)
    common.write_json(json_path, report)
    print(markdown)
    print(f"Wrote {md_path} and {json_path}")
    return EXIT_OK if any(s["kernels"] for s in report["backends"].values()) else EXIT_FAILED

# CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_cmd(name: str, help_text: str, func: Any, build_default: str = "build",
                backends: bool = False, tests: bool = False, timeout: float = 600.0) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--run-dir", required=True, help="profiling run directory")
        p.add_argument("--build-dir", default=build_default, help=f"CMake build dir (default: {build_default})")
        if backends:
            p.add_argument("--backends", default="dx,vk", help="comma-separated backends (default: dx,vk)")
        if tests:
            p.add_argument("--tests", default="", help="exact target names or executable paths, separated by commas (default: all)")
        p.add_argument("--timeout", type=float, default=timeout, help="per-process timeout in seconds")
        p.set_defaults(func=func)
        return p

    add_cmd("probe", "probe GPU/tools, git SHAs, and XIR CMake flags", cmd_probe)
    add_cmd("cost-model", "collect cost models, manifests, offline ISA, and rankings", cmd_cost_model, "build-cost", True, True)
    p = add_cmd("bench", "run clean interleaved multi-process benchmarks (PSYCLES_COST_MODEL_ENABLE=OFF)", cmd_bench, "build", True, True, 900.0)
    p.add_argument("--runs", type=int, default=3, help="independent processes per target (default: 3)")
    p.add_argument("--iterations", type=int, default=15, help="timed samples per process (default: 15)")
    p.add_argument("--warmup", type=int, default=3, help="warmup dispatches (default: 3)")
    p = add_cmd("capture", "capture a benchmark on CUDA, DX or Vulkan", cmd_capture, "build-cost")
    p.add_argument("--backend", required=True, choices=list(CAPTURE_TOOLS), help="target backend")
    p.add_argument("--test", required=True, help="exact test target name or executable path")
    p.add_argument("--kernel", required=True, help="benchmark kernel name")
    p.add_argument("--tool", default="all", choices=["ngfx", "renderdoc", "nsys", "ncu", "pix", "all"], help="capture tool")
    p = sub.add_parser("compare", help="variance-aware A/B comparison of two profiling run directories")
    p.add_argument("--baseline", required=True, help="baseline run directory")
    p.add_argument("--candidate", required=True, help="candidate run directory")
    p.add_argument("--out-md", "--out", dest="out_md", default="", help="output Markdown path (default: <candidate>/comparison_report.md)")
    p.add_argument("--out-json", default="", help="output JSON path (default: <out-md stem>.json)")
    p.set_defaults(func=cmd_compare)
    return parser

def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "runs", 1) < 1:
        print("error: --runs must be >= 1", file=sys.stderr)
        return EXIT_FAILED
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_FAILED

if __name__ == "__main__":
    raise SystemExit(main())
