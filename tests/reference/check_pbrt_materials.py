#!/usr/bin/env python3
"""Compile each declared material in each pinned PBRT camera entry.

No geometry or renderer is built by this test. It intentionally includes
unused named declarations. Scene construction, actual binding, rendering,
and parity are distinct gates of the frontend corpus tests.
"""
# SPDX-License-Identifier: Apache-2.0
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/pbrt"))
from pbrt_corpus import available_mib, git

CORPUS = "30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572"
REFERENCE = "b606ad9939ba076952c99e3a1a3e0a5d10f37fd9"


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, key, path):
    src = (args.corpus / key).resolve(strict=True)
    if not src.is_relative_to(args.corpus):
        raise ValueError(f"Entry outside corpus {src}")
    command = [str(args.exe), "--declarations", str(src)]
    t0 = time.monotonic()
    p = subprocess.run(command, cwd=args.out / "foreign-cwd", capture_output=True)
    row = {"entry": key, "command": command, "status": p.returncode,
           "elapsed_s": time.monotonic()-t0, "declared": {}, "nodes": {}, "metrics": {},
           "diagnostic": [], "approximation": []}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".log").write_bytes(p.stdout + p.stderr)
    if p.returncode:
        row["error"] = p.stderr.decode("utf-8", "replace")[-4096:]
    else:
        for line in p.stdout.decode("utf-8", "replace").splitlines():
            kind, _, payload = line.partition("\t")
            if kind in ("diagnostic", "approximation"):
                row[kind].append(payload)
            elif kind in ("declared", "nodes", "metrics"):
                name, value = payload.split("\t")
                row[kind][name] = float(value) if kind == "metrics" else int(value)
        metrics = row["metrics"]
        if (metrics.get("authored") != sum(row["declared"].values()) or
                metrics.get("compiled") != metrics.get("authored")):
            row.update(error="Declaration count mismatch", status=-1)
    save(path, row)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--entry", default=".")
    ap.add_argument("--launch-mib", type=int, default=0)
    ap.add_argument("--time-budget-s", type=int, default=0,
                    help="stop launching new entries after this many seconds, 0 to disable")
    args = ap.parse_args()
    if args.time_budget_s < 0:
        ap.error("--time-budget-s must be nonnegative")
    args.corpus = args.corpus.resolve(strict=True)
    args.exe = args.exe.resolve(strict=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    if (manifest["corpus"] != CORPUS or git(args.corpus, "rev-parse", "HEAD") != CORPUS or
            manifest["pbrt"] != REFERENCE):
        ap.error("inconsistent pin")
    args.out = args.out.resolve()
    provenance = {"corpus": CORPUS, "reference": REFERENCE,
                  "manifest_sha256": digest(args.manifest), "exe_sha256": digest(args.exe)}
    providers = ("psycles_bridge_pbrt", "psycles_scene", "psycles_compiler", "psycles_io")
    for so in args.exe.parent.iterdir():
        if any(provider in so.name for provider in providers) and \
                any(suffix in so.suffixes for suffix in (".dll", ".so", ".dylib")):
            provenance[so.name] = digest(so)
    if args.resume:
        if json.loads((args.out / "inputs.json").read_text(encoding="utf-8")) != provenance:
            ap.error("resume requires the same binaries, manifest and pins")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "foreign-cwd").mkdir()
        save(args.out / "inputs.json", provenance)
    rows, pending, blocked = {}, [], False
    selected = {name for name in entries if re.search(args.entry, name)}
    if not selected:
        ap.error("selection is empty")
    coverage, counts = Counter(), Counter()
    start = time.monotonic()
    for key in entries:
        path = (args.out / "entries" / (key + ".json")).resolve()
        if not path.is_relative_to(args.out / "entries"):
            raise ValueError(f"Invalid report key {key}")
        if args.resume and path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
        elif key not in selected or blocked or (
                args.time_budget_s and time.monotonic()-start >= args.time_budget_s):
            pending.append(key)
            continue
        elif args.launch_mib and min(available_mib()) < args.launch_mib:
            print("Insufficient launch headroom. Pending entries remain untested.", flush=True)
            blocked = True
            pending.append(key)
            continue
        else:
            print(key, flush=True)
            row = run(args, key, path)
        if not row["status"]:
            counts.update(row["declared"])
            coverage.update(row["declared"].keys())
        rows[key] = {k: row[k] for k in ("status", "elapsed_s", "metrics")}
    failed = [key for key, row in rows.items() if row["status"]]
    summary = {"scope": "declarations only, including unused named materials",
               "total_entries": len(entries), "passed": len(rows) - len(failed),
               "failed": failed, "pending": pending, "entry_coverage": coverage,
               "declarations": counts, "results": rows}
    save(args.out / "summary.json", summary)
    print(f"Declarations in {summary['passed']}/{len(entries)} entries passed, "
          f"{len(failed)} failed, {len(pending)} untested.")
    return int(bool(failed) or blocked)


if __name__ == "__main__":
    raise SystemExit(main())
