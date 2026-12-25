#!/usr/bin/env python3
"""Serial, full-frame PBRT material comparisons with no exposure fitting.

Give --pbrt to generate new CPU reference images, or --reference-dir for
previous images produced with the same seed, samples, and fixtures. Use
--psycles to run the production PBRT entry point. This script never chooses
a GPU by default. It does not acquire any machine-specific scheduling locks.
Each invocation creates a new output directory.
"""
# SPDX-License-Identifier: Apache-2.0
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "fixtures/pbrt/materials"
DEFAULT = ("uniform", "mixture", "spectra", "diffusion", "fiber")
EXTRA = ("normalmaps", "measured", "angular", "layer_frame")


def digest(path):
    with path.open("rb") as src:
        h = hashlib.sha256()
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fixture_hashes(scene):
    """Hash the known chart inputs. General PBRT parsing belongs to the importer."""
    inputs, pending = {}, [scene]
    while pending:
        path = pending.pop().resolve()
        if str(path) in inputs:
            continue
        inputs[str(path)] = digest(path)
        if path.suffix.lower() == ".pbrt":
            for name in re.findall(r'"([^"\r\n]+\.(?:pbrt|png|bsdf|spd|exr))"',
                                   path.read_text(encoding="utf-8"), re.IGNORECASE):
                pending.append(scene.parent / name)
    return inputs


def runtime_hashes(program):
    # The Windows engine and PBRT importer live in separate DLLs. Changes in
    # either can affect the rendered image without changing the executable.
    roots = [program.parent, program.parent.parent / "lib"]
    stems = ("psycles_scene", "psycles_compiler", "psycles_io", "psycles_engine", "psycles_bridge_pbrt",
             "luisa-backend-fallback", "luisa-runtime", "luisa-dsl")
    return {str(path): digest(path) for root in roots for stem in stems
            for filename in (stem + ".dll", "lib" + stem + ".so", "lib" + stem + ".dylib")
            if (path := root / filename).is_file()}


def unique(roots, name):
    matches = [root / name for root in roots if (root / name).is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one {name}, found {matches}")
    return matches[0]


def save(path, doc):
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(argv, stem, env):
    cmd = [str(x) for x in argv]
    start = time.monotonic()
    log = stem.with_suffix(".log")
    print(" ".join(cmd), flush=True)
    with log.open("xb") as stream:
        with subprocess.Popen(cmd, cwd=Path(cmd[0]).parent, env=env,
                              stdout=stream, stderr=subprocess.STDOUT) as proc:
            started = {"pid": proc.pid, "argv": cmd, "observed_unix": time.time()}
            save(stem.with_suffix(".pid.json"), started)
            rc = proc.wait()
    wall = time.monotonic() - start
    row = {"pid": proc.pid, "argv": cmd, "returncode": rc, "wall_s": wall, "log": str(log),
           "program_sha256": digest(Path(cmd[0]))}
    save(stem.with_suffix(".command.json"), row)
    if rc:
        raise RuntimeError(f"Exit {rc}, see {log}")
    return row


def audit(path, args, spectrum):
    m = json.loads(path.read_text(encoding="utf-8"))
    expected = {"assets_ok": True, "parsed": True, "built": True, "complete": True,
                "finite": True, "load_ok": True, "width": 256, "height": 128,
                "window": [0, 256, 0, 128], "min_spp": args.spp, "max_spp": args.spp,
                "spp": args.spp, "seed": args.seed, "spectrum": spectrum, "missing": []}
    for key, value in expected.items():
        if m.get(key) != value:
            raise RuntimeError(f"{path} expected {key}={value}, got {m.get(key)}")
    if m["max_depth"] != m["source_depth"]:
        raise RuntimeError(f"{path} depth override")
    return {k: m[k] for k in ("stats", "color_space", "approximations", "max_depth",
                              "render_s", "integration_s", "load_s", "compile_s", "wall_s",
                              "min_spp", "max_spp", "peak_rss_mib", "peak_vram_mib")}


def compare(args, scene, out, name, env):
    entry = {"chart": name, "scene": str(scene), "entry_sha256": digest(scene),
             "fixture_sha256": fixture_hashes(scene)}
    if args.pbrt:
        ref = out / "reference.exr"
        entry["reference"] = run([args.pbrt.resolve(), "--nthreads", 1,
                                  "--spp", args.spp, "--seed", args.seed,
                                  "--outfile", ref, scene], out / "reference", env)
    else:
        matches = [f for d in args.reference_dir for f in (d / (name + ".exr"), d / name / "reference.exr")
                   if f.is_file()]
        if len(matches) != 1:
            raise ValueError(f"Expected one reference for {name}, found {matches}")
        ref = matches[0].resolve()
        meta = ref.with_suffix(".json")
        command = ref.with_suffix(".command.json")
        entry["reference"] = {"reused": True}
        if command.is_file():
            prior = json.loads(command.read_text(encoding="utf-8"))
            argv = prior["argv"]
            valid = (prior["returncode"] == 0 and int(argv[argv.index("--spp")+1]) == args.spp and
                     int(argv[argv.index("--seed")+1]) == args.seed)
            manifest = ref.parent.parent / "manifest.json"
            if manifest.is_file():
                rows = [row for row in json.loads(manifest.read_text(encoding="utf-8")) if row["chart"] == name]
                valid &= (len(rows) == 1 and rows[0].get("entry_sha256") == entry["entry_sha256"] and
                          rows[0].get("reference", {}).get("sha256") == digest(ref))
                if valid and "fixture_sha256" in rows[0]:
                    valid &= rows[0]["fixture_sha256"] == entry["fixture_sha256"]
            entry["reference"]["settings"] = str(command)
        elif meta.is_file():
            prior = json.loads(meta.read_text(encoding="utf-8"))
            valid = (prior.get("scene", name) == name and prior["spp"] == args.spp and
                     prior["seed"] == args.seed and prior["status"] == 0)
            entry["reference"]["settings_only"] = True
            entry["reference"]["settings"] = str(meta)
        else:
            raise ValueError(f"Missing reference settings for {ref}")
        if not valid:
            raise ValueError(f"Mismatched reference inputs for {ref}")
    entry["reference"].update(path=str(ref), sha256=digest(ref))
    params = [Path(sys.executable).resolve(), "-B", HERE / "compare_pbrt_materials.py", ref]
    if args.psycles:
        exr = out / "candidate.exr"
        report = out / "report.json"
        spectrum = args.spectrum
        cmd = [args.psycles.resolve(), scene, "--backend", args.backend,
               "--spp", args.spp, "--seed", args.seed, "--spectrum", spectrum,
               "--exr", exr, "--png", out / "candidate.png", "--report", report]
        runtime = runtime_hashes(cmd[0])
        entry["candidate"] = run(cmd, out / "candidate", env)
        if runtime != runtime_hashes(cmd[0]) or fixture_hashes(scene) != entry["fixture_sha256"]:
            raise RuntimeError("Runtime or input changed during the render")
        entry["candidate"]["runtime_sha256"] = runtime
        entry["candidate"].update(path=str(exr), sha256=digest(exr),
                                  audit=audit(report, args, spectrum))
        params.append(exr)
    metrics = out / "metrics.json"
    params.extend(["--chart", name, "--json", metrics])
    if name == "mixture" and args.spp >= 64:
        params.append("--assert-mixture")
    if name == "mixture" and args.spp == 1:
        params.append("--assert-single-mixture")
    run(params, out / "comparison", env)
    entry["metrics"] = str(metrics)
    print((out / "comparison.log").read_text(encoding="utf-8"), flush=True)
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pbrt", type=Path)
    source.add_argument("--reference-dir", type=Path, action="append")
    parser.add_argument("--psycles", type=Path)
    parser.add_argument("--fixture-dir", type=Path, action="append", default=[])
    parser.add_argument("--charts", choices=DEFAULT + EXTRA, nargs="+", default=DEFAULT)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--backend", default="fallback")
    parser.add_argument("--spectrum", choices=("srgb", "xyz3", "hero_4"), default="xyz3")
    args = parser.parse_args()
    if len(set(args.charts)) != len(args.charts) or args.spp < 1 or args.seed < 0:
        parser.error("Provide unique chart names, positive spp, and nonnegative seed")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ("LUISA_FALLBACK_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    rows = []
    for name in args.charts:
        out = root / name
        out.mkdir()
        try:
            scene = unique([FIXTURES] + args.fixture_dir, name + ".pbrt").resolve()
            rows.append(compare(args, scene, out, name, env))
        except Exception as e:
            rows.append({"chart": name, "error": str(e)})
            save(root / "manifest.json", rows)
            raise
        save(root / "manifest.json", rows)


if __name__ == "__main__":
    main()
