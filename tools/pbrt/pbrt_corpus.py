"""Inventory and serial CPU validation of a pinned, unmodified pbrt-v4-scenes checkout.

The frontend runs in a different cwd. No rendering takes place unless --gate smoke
is specified. The JSON manifest includes the full list of excluded include files.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

CORPUS = "30cf4a0346ae5a80a2d7a530a3ef7d0fa4f70572"
ORACLE = "b606ad9939ba076952c99e3a1a3e0a5d10f37fd9"
GATES = ("parse", "build", "smoke")
# Quoting and comments matter. Scene descriptions in this tree are ASCII tokens.
TOKEN = re.compile(rb'"(?:[^"\\]|\\.)*"|#[^\r\n]*|\b(?:WorldBegin|Include|Import|Camera|Film)\b')
MARKERS = (b"WorldBegin", b"Include", b"Import", b"Camera", b"Film")


def vt_budget(value: str):
    if value == "auto":
        return value
    mib = int(value)
    if not 0 <= mib <= 0xffffffff:
        raise argparse.ArgumentTypeError("expected auto or an unsigned MiB count")
    return mib


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args]).decode("utf-8").strip()


def scan(path: Path) -> dict:
    kinds = collections.defaultdict(list)
    pending = None
    count = 0
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        for line in f:
            if pending is None and not any(w in line for w in MARKERS):
                continue
            for m in TOKEN.finditer(line):
                text = m[0]
                if text.startswith(b"#"):
                    continue
                if text.startswith(b'"'):
                    if pending:
                        kinds[pending].append(text[1:-1].decode("utf-8", "replace"))
                        pending = None
                elif text == b"WorldBegin":
                    count += 1
                else:
                    pending = text.decode("ascii")
    return {"worlds": count, **kinds}


def inventory(root: Path, pin: str) -> dict:
    commit = git(root, "rev-parse", "HEAD")
    if commit != pin:
        raise ValueError(f"unexpected corpus revision {commit}, expected {pin}")
    if git(root, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("corpus has modified tracked files")
    tree = git(root, "ls-tree", "-r", "--name-only", "-z", commit).split("\0")
    sources = {p: scan(root / p) for p in tree if p.endswith((".pbrt", ".pbrt.gz"))}
    # Classify each file by its own WorldBegin. Follow the original entry directory
    # even for a doubly nested dependency. Unreferenced fragments remain explicit.
    entries = {p: data for p, data in sources.items() if data["worlds"]}
    refs = collections.defaultdict(list)
    for entry, data in entries.items():
        base = (root / entry).parent
        todo, seen, missing = [entry], set(), set()
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            if name not in sources:
                missing.add(name)
                continue
            for op in ("Include", "Import"):
                for ref in sources[name].get(op, ()):
                    path = (base / ref).resolve().relative_to(root).as_posix()
                    refs[path].append(entry)
                    todo.append(path)
        data["files"] = sorted(seen)
        data["missing_includes"] = sorted(missing)
    fragments = {p: dict(info, referenced_by=sorted(set(refs[p])))
                 for p, info in sources.items() if p not in entries}
    return dict(corpus=commit, pbrt=ORACLE, entries=entries, fragments=fragments,
                unreferenced=[p for p in fragments if not refs[p]],
                groups=dict(collections.Counter(p.split("/")[0] for p in entries)))


def save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def available_mib() -> tuple[float, float]:
    if os.name == "nt":
        import ctypes as ct

        class Memory(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("load", ct.c_uint32),
                        ("physical", ct.c_uint64), ("free", ct.c_uint64),
                        ("commit", ct.c_uint64), ("available", ct.c_uint64),
                        ("total_virtual", ct.c_uint64), ("free_virtual", ct.c_uint64),
                        ("extended", ct.c_uint64)]

        m = Memory()
        m.size = ct.sizeof(m)
        if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(m)):
            raise ct.WinError()
        return m.free/2**20, m.available/2**20
    if Path("/proc/meminfo").is_file():
        info = {k: int(v.split()[0])/1024 for k, v in
                (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())}
        return info["MemAvailable"], info["CommitLimit"]-info["Committed_AS"]
    raise OSError("memory reserve check unavailable on this platform")


def child_mib(proc):
    """Capture peaks even if the renderer cannot write a final JSON report."""
    if os.name != "nt":
        return 0., 0.
    import ctypes as ct

    class Usage(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                    ("peak_rss", ct.c_size_t), ("rss", ct.c_size_t),
                    ("peak_paged", ct.c_size_t), ("paged", ct.c_size_t),
                    ("peak_nonpaged", ct.c_size_t), ("nonpaged", ct.c_size_t),
                    ("commit", ct.c_size_t), ("peak_commit", ct.c_size_t)]

    # Popen owns this handle and retains it until the process has been reaped.
    u = Usage()
    u.size = ct.sizeof(u)
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(int(proc._handle)), ct.byref(u), u.size):
        return 0., 0.
    return u.peak_rss/2**20, u.peak_commit/2**20


def yield_to_visual(path):
    if path is None:
        return False
    try:
        # A queued launcher has not acquired the GPU. Once it acquires
        # the lock, defer all additional CPU children in this invocation.
        rows = path.read_text(encoding="utf-8").splitlines()
        return not rows or any(json.loads(row)["state"] == "acquired" for row in rows)
    except (OSError, json.JSONDecodeError, KeyError):
        return True


def run_guarded(command, log, cwd, env, opts, stdin=None):
    start = time.monotonic()
    low_ram, low_commit = available_mib() if opts.reserve_mib else (None, None)
    reason = None
    peak_rss, peak_commit = 0., 0.
    with subprocess.Popen(command, stdin=stdin, stdout=log, stderr=subprocess.STDOUT, cwd=cwd, env=env,
                          creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0) as proc:
        while proc.poll() is None:
            rss, commit = child_mib(proc)
            peak_rss, peak_commit = max(peak_rss, rss), max(peak_commit, commit)
            if opts.reserve_mib:
                ram, commit = available_mib()
                low_ram, low_commit = min(low_ram, ram), min(low_commit, commit)
                if min(low_ram, low_commit) < opts.reserve_mib:
                    reason = "memory reserve"
            if time.monotonic()-start > opts.timeout:
                reason = "timeout"
            if yield_to_visual(getattr(opts, "yield_on_acquire", None)):
                reason = "GPU reservation"
            if opts.deadline and time.time() > opts.deadline:
                reason = "deadline"
            if reason:
                # Only the process created by this run can be stopped here.
                proc.terminate()
                proc.wait()
                break
            try:
                proc.wait(timeout=.1)
            except subprocess.TimeoutExpired:
                pass
        rss, commit = child_mib(proc)
        return (reason or proc.returncode, low_ram, low_commit,
                max(peak_rss, rss) or None, max(peak_commit, commit) or None)


def run_one(root: Path, dest: Path, entry: str, opts) -> None:
    gate = opts.gate
    out = dest / gate / Path(entry).with_suffix("")
    out.mkdir(parents=True, exist_ok=opts.resume)
    info = out / "run.json"
    if info.exists() and opts.resume:
        return
    report = out / "report.json"
    if report.exists():
        raise ValueError(f"{out} contains an interrupted run, choose a fresh directory")
    command = [str(opts.exe.resolve(strict=True)), str(root / entry), "--report", str(report)]
    if gate == "parse":
        command.append("--parse-only")
    elif gate == "build":
        command.append("--inspect")
    else:
        command.extend(["--backend", "fallback", "--width", str(opts.width),
                        "--spp", str(opts.spp), "--seed", str(opts.seed),
                        "--spectrum", opts.spectrum, "--exr", str(out / "linear.exr"),
                        "--png", str(out / "preview.png")])
        if opts.full_frame_from:
            source = opts.full_frame_from / "parse" / Path(entry).with_suffix("") / "report.json"
            meta = json.loads(source.read_text(encoding="utf-8"))
            if (not meta.get("parsed") or not meta.get("assets_ok") or
                    Path(meta["entry"]).resolve() != (root / entry).resolve()):
                raise ValueError(f"Unmatched parse data {source}")
            w, h = meta["source_width"], meta["source_height"]
            if min(w, h) <= 0:
                raise ValueError(f"Invalid film dimensions {w} by {h}")
            # Match std::round for positive values with integer arithmetic.
            height = max(1, (2*opts.width*h+w)//(2*w))
            command.extend(["--height", str(height), "--pixelbounds", f"0,{opts.width},0,{height}"])
        if opts.scheduler:
            command.extend(["--scheduler", opts.scheduler])
        if opts.frame_capacity:
            command.extend(["--frame-capacity", str(opts.frame_capacity)])
        if opts.adaptive_capacity:
            command.append("--adaptive-capacity")
        if opts.vt_mib:
            command.extend(["--vt-mib", str(opts.vt_mib)])
        if opts.ooc_mib:
            command.extend(["--ooc-mib", str(opts.ooc_mib)])
    cwd = dest / "foreign-cwd"
    cwd.mkdir(exist_ok=True)
    env = {**os.environ, "LUISA_FALLBACK_THREADS": str(opts.threads),
           "OMP_NUM_THREADS": str(opts.threads), "OPENIMAGEIO_THREADS": str(opts.threads)}
    start = time.monotonic()
    with (out / "log.txt").open("wb") as log:
        code, low_ram, low_commit, peak_rss, peak_commit = run_guarded(command, log, cwd, env, opts)
    save(info, dict(entry=entry, argv=command, cwd=str(cwd), exit=code, elapsed_s=time.monotonic()-start,
                    min_free_ram_mib=low_ram, min_commit_available_mib=low_commit, binary_sha256=opts.digest,
                    vt_environment={key: env[key] for key in (
                        "PSYCLES_VT_HOST_CACHE_MB", "PSYCLES_VT_COMPRESSION",
                        "PSYCLES_VT_STATS", "PSYCLES_VT_PREPACK_DIR") if key in env},
                    threads=opts.threads, peak_rss_mib=peak_rss, peak_commit_mib=peak_commit))
    print(f"{gate} {entry} rc={code} wall={time.monotonic()-start:.3f}s", flush=True)


def summarize(index: dict, dest: Path) -> None:
    rows = {}
    features = collections.Counter()
    counts = {gate: collections.Counter() for gate in GATES}
    for entry in index["entries"]:
        row = rows[entry] = {}
        for gate in GATES:
            out = dest / gate / Path(entry).with_suffix("")
            status = "pending"
            if (out / "run.json").is_file():
                run = json.loads((out / "run.json").read_text(encoding="utf-8"))
                status = "failed"
                if (out / "report.json").is_file():
                    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
                    ok = run["exit"] == 0 and data["parsed"] and data["assets_ok"] and data["load_ok"]
                    if gate == "parse":
                        features.update(data["features"])
                        row["dependencies"] = len(data["dependencies"])
                    else:
                        ok = ok and data["built"]
                    if gate == "smoke":
                        ok = ok and data["finite"] and data["complete"] and (out / "linear.exr").is_file()
                    if ok:
                        status = "passed"
                    elif data["missing"]:
                        status = "missing"
                    row.update({k: data[k] for k in ("camera", "integrator", "stats",
                                                      "diagnostics", "approximations", "error")})
                    for key in ("load_s", "peak_rss_mib", "render_s", "mean_rgb", "peak_rgb"):
                        row[f"{gate}_{key}"] = data[key]
                row[f"{gate}_elapsed_s"] = run["elapsed_s"]
            row[gate] = status
            counts[gate][status] += 1
        row["parity"] = "unverified"
    save(dest / "summary.json", dict(corpus=index["corpus"], counts=counts, features=features, rows=rows))
    lines = ["| Entry | Parse/assets | Build | Finite smoke | Shapes | Triangles | Placements | Materials | Lights (analytic / area / infinite) | Render s | Peak RSS MiB |",
             "|---|---|---|---|---:|---:|---:|---:|---|---:|---:|"]
    for entry, row in rows.items():
        stats = row.get("stats", {})
        cols = [entry, *(row[k] for k in GATES), *(str(stats.get(k, "")) for k in
                ("shapes", "triangles", "placements", "materials")),
                " / ".join(str(stats.get(k, "")) for k in ("analytic_lights", "area_shapes", "infinite_lights")),
                str(row.get("smoke_render_s", "")), str(row.get("smoke_peak_rss_mib", ""))]
        lines.append("| " + " | ".join(cols) + " |")
    (dest / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--pin", default=CORPUS)
    ap.add_argument("--gate", choices=("inventory", "summary", *GATES), default="inventory")
    ap.add_argument("--exe", type=Path)
    ap.add_argument("--entry", default=".", help="regular expression matching a subset of entries")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--reserve-mib", type=int, default=0, help="Stop this child if physical or commit headroom drops below this value")
    ap.add_argument("--launch-mib", type=int, default=0, help="Do not start another entry without this much headroom")
    ap.add_argument("--yield-on-acquire", type=Path, help="stop this CPU child when a pbrt_visual.py event log records GPU acquisition")
    ap.add_argument("--until-utc", help="ISO 8601 UTC deadline for this invocation")
    ap.add_argument("--start-margin", type=int, default=0, help="Seconds to reserve before starting each entry")
    ap.add_argument("--timeout", type=float, default=900.)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--full-frame-from", type=Path,
                    help="Override an authored crop for full-frame smoke, using the matched parse root")
    ap.add_argument("--spp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--scheduler", help="Explicit execution scheduler, e.g. wavefront-staged for VT paging")
    ap.add_argument("--frame-capacity", type=int, default=0)
    ap.add_argument("--adaptive-capacity", action="store_true")
    ap.add_argument("--vt-mib", type=vt_budget, default=0, help="Opt into VT with auto or a fixed MiB budget")
    ap.add_argument("--ooc-mib", type=int, default=0, help="Opt into the frontend's geometry cache")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--spectrum", choices=("srgb", "xyz3", "hero_4"), default="xyz3")
    opts = ap.parse_args()
    if min(opts.width, opts.spp, opts.threads, opts.timeout) <= 0 or min(
            opts.reserve_mib, opts.launch_mib, opts.ooc_mib, opts.frame_capacity, opts.start_margin) < 0:
        ap.error("sizes and time limits must be valid and nonnegative")
    root, dest = opts.corpus.resolve(strict=True), opts.output.resolve()
    if dest.is_relative_to(root):
        ap.error("use an output folder outside the source package")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "manifest.json"
    if opts.gate == "inventory" or not path.is_file():
        index = inventory(root, opts.pin)
        save(path, index)
        print(f"Entries {len(index['entries'])}, fragments {len(index['fragments'])}")
        print(index["groups"], "unreferenced:", index["unreferenced"])
    else:
        index = json.loads(path.read_text(encoding="utf-8"))
        if index["corpus"] != opts.pin or git(root, "rev-parse", "HEAD") != opts.pin:
            ap.error("inconsistent corpus pin")
    if opts.gate in GATES:
        if not opts.exe:
            ap.error("--exe required for this gate")
        opts.deadline = None
        if opts.until_utc:
            when = datetime.datetime.fromisoformat(opts.until_utc.replace("Z", "+00:00"))
            if when.utcoffset() != datetime.timedelta(0):
                ap.error("--until-utc must specify UTC")
            opts.deadline = when.timestamp()
        opts.digest = hashlib.sha256(opts.exe.read_bytes()).hexdigest()
        for entry in index["entries"]:
            if re.search(opts.entry, entry):
                if opts.resume and (dest / opts.gate / Path(entry).with_suffix("") / "run.json").exists():
                    continue
                if yield_to_visual(opts.yield_on_acquire):
                    print("Deferring CPU batch for reserved GPU operator")
                    break
                if opts.deadline and time.time()+opts.start_margin > opts.deadline:
                    print("Stopping before the next entry for deadline")
                    break
                if max(opts.launch_mib, opts.reserve_mib):
                    limits = available_mib()
                    if min(limits) < max(opts.launch_mib, opts.reserve_mib):
                        print(f"Stopping before the next entry for headroom. RAM and commit MiB {limits}")
                        break
                run_one(root, dest, entry, opts)
    summarize(index, dest)


if __name__ == "__main__":
    main()
