"""Combine staged PBRT corpus evidence without overwriting any run.

Supply result directories from oldest to newest. Later attempts win per gate,
even if a subsequent attempt failed. Missing and blocked rows never pass.
A smoke run only counts as a build if its construction stage succeeded.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re
from pathlib import Path
from typing import Optional

from pbrt_corpus import CORPUS, GATES, ORACLE, save


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def field(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return ["| " + " | ".join(map(field, values)) + " |"
            for values in [headers, ["---"] * len(headers), *rows]]


def load_attempt(root: Path, entry: str, gate: str) -> Optional[dict]:
    out = root / gate / Path(entry).with_suffix("")
    if not (out / "run.json").is_file():
        return None
    run = read(out / "run.json")
    if run["entry"] != entry:
        raise ValueError(f"inconsistent identity {out}")
    report = read(out / "report.json") if (out / "report.json").is_file() else {}
    if report and not Path(report["entry"]).as_posix().endswith("/" + entry):
        raise ValueError(f"unexpected report entry {out}")
    data = dict(path=str(out), run=run, report=report, status="failed")
    if run["exit"] in ("timeout", "deadline", "memory reserve", "GPU reservation"):
        data["status"] = "blocked"
    elif report.get("missing"):
        data["status"] = "missing"
    elif report:
        ok = all(report[k] for k in ("parsed", "load_ok", "assets_ok"))
        if gate != "parse":
            ok &= report["built"]
        if gate == "smoke":
            ok &= (report["finite"] and report["complete"] and
                   report["spp"] == report["min_spp"] == report["max_spp"] and
                   report["spp"] > 0 and (out / "linear.exr").is_file() and
                   (out / "preview.png").is_file())
        if ok and run["exit"] == 0:
            data["status"] = "passed"
    return data


def summarize(dirs: list[Path], dest: Path, comparisons: list[Path]):
    indexes = [read(p / "manifest.json") for p in dirs]
    index = indexes[0]
    if index["corpus"] != CORPUS or index["pbrt"] != ORACLE:
        raise ValueError("unexpected upstream pin")
    if any(idx != index for idx in indexes[1:]):
        raise ValueError("manifests do not match")
    rois = {}
    for p in comparisons:
        result = read(p)
        if result["corpus"] != CORPUS or result["pbrt"] != ORACLE:
            raise ValueError("wrong reference revision")
        for record in result["rows"]:
            if record["entry"] not in index["entries"]:
                raise ValueError("unexpected reference")
            rois.setdefault(record["entry"], []).append(record)
    rows = {}
    tally = {name: Counter() for name in (*GATES, "reference")}
    approximations = Counter()
    provenances = Counter()
    pending = []
    md = []
    for entry, source in index["entries"].items():
        history = {gate: [] for gate in GATES}
        for root in dirs:
            for gate in GATES:
                attempt = load_attempt(root, entry, gate)
                if attempt:
                    history[gate].append(attempt)
        latest = {g: records[-1] for g, records in history.items() if records}
        states = {g: latest.get(g, {}).get("status", "pending") for g in GATES}
        if states["build"] == "pending" and latest.get("smoke", {}).get("report", {}).get("built"):
            states["build"] = "passed (smoke)"
        if states["smoke"] == "pending" and states["build"] in ("blocked", "failed", "missing"):
            states["smoke"] = "blocked"
        pairs = rois.get(entry, [])
        states["reference"] = pairs[-1]["status"] if pairs else "unverified"
        for k, state in states.items():
            tally[k][state] += 1
        best = next((latest[g]["report"] for g in reversed(GATES) if g in latest and latest[g]["report"]), {})
        sample = latest.get("smoke", {})
        frame = sample.get("report", {})
        deps = best.get("dependencies", [])
        stats = best.get("stats", {})
        for msg in {re.sub(r"^.*?\.pbrt(?:\.gz)?:\d+ ", "", text).strip()
                    for text in best.get("approximations", [])}:
            approximations[msg] += 1
        tags = {}
        for gate, attempt in latest.items():
            path = Path(attempt["path"])
            tag = path.parents[len(Path(entry).parts)].name
            digest = attempt["run"].get("binary_sha256", "unrecorded")
            provenances[(gate, tag, digest, attempt["status"])] += 1
            tags[gate] = tag
        if states["smoke"] != "passed":
            reason = best.get("error") or sample.get("run", {}).get("exit", "")
            pending.append([entry, states["build"], states["smoke"], reason])
        rows[entry] = dict(source=source, status=states, selected_runs=tags, attempts=history, references=pairs)
        md.append([entry, best.get("camera"), best.get("integrator"), len(deps) or None,
                   tags.get("smoke"),
                   *states.values(), *(stats.get(k) for k in ("shapes", "triangles", "strands", "placements", "materials")),
                   "/".join(str(stats.get(k, "")) for k in ("analytic_lights", "area_shapes", "infinite_lights")),
                   stats.get("media"), best.get("load_s"), frame.get("render_s"), sample.get("run", {}).get("elapsed_s"),
                   frame.get("peak_rss_mib"), sample.get("run", {}).get("peak_commit_mib")])
    sources = [dict(gate=g, run=tag, executable_sha256=d, status=status, count=n)
               for (g, tag, d, status), n in sorted(provenances.items())]
    data = dict(corpus=CORPUS, pbrt=ORACLE, evidence=list(map(str, dirs)), counts=tally,
                provenance=sources, approximation_counts=approximations,
                fragments=index["fragments"], unreferenced=index["unreferenced"], rows=rows)
    fragments = [[name, len(info["referenced_by"]), ", ".join(info["referenced_by"]) or "unreferenced"]
                 for name, info in index["fragments"].items()]
    lines = ["# PBRT-v4 corpus validation", "",
             f"Scene tree {CORPUS}, upstream renderer {ORACLE}.",
             f"Inspected {len(rows)} runnable entries and {len(fragments)} excluded fragments.",
             "Each WorldBegin entry is a separate test. Compressed inputs, cameras and frames remain separate.",
             "The latest attempt per gate is listed. The JSON includes every attempt, command, source and dependency list.",
             "A finite smoke checks all requested samples and both image files. It makes no claim of material or integrator accuracy.",
             "Reference comparisons report linear RGB, with no fitted gain applied. A crop does not establish full-frame parity.", "",
             "## Coverage", ""]
    for key, counts in tally.items():
        lines.append(f"- {key}  " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    lines += ["", "## Selected runs", "",
              "Counts combine multiple builds. The executable hash omits separately linked runtime libraries.",
              "Older runs without recorded hashes are marked unrecorded. Source locations remain in the JSON diagnostics.",
              "", *table(["Gate", "Run", "Executable SHA-256", "Status", "Entries"],
                         [[s["gate"], s["run"], s["executable_sha256"], s["status"], s["count"]]
                          for s in sources])]
    lines += ["", "## Entry results", "", *table(
        ["Entry", "Camera", "Integrator", "Files", "Smoke run", "Parse and assets", "Build", "Finite smoke", "Reference",
         "Shapes", "Triangles", "Strands", "Placements", "Materials", "Analytic/area/infinite lights",
         "Media", "Load s", "Render s", "Smoke process s", "Peak RSS MiB", "Peak commit MiB"], md)]
    if pending:
        lines += ["", "## Outstanding", "", *table(["Entry", "Build", "Smoke", "Reason"], pending)]
    if rois:
        lines += ["", "## Linear comparisons", "", *table(
            ["Entry", "Window", "Reference spp", "Psycles spp", "RMSE", "Relative RMSE", "Luma correlation", "Status"],
            [[row["entry"], row["pixelbounds"], row["reference_spp"], row["candidate_spp"], row["metrics"]["rmse"],
              row["metrics"]["relative_rmse"], row["metrics"]["orientation"]["identity"], row["status"]]
             for pair in rois.values() for row in pair])]
    lines += ["", "## Recorded approximation diagnostics", "",
              *table(["Entries", "Diagnostic"], [[count, msg] for msg, count in approximations.most_common()]),
              "", "## Excluded fragments", "", *table(["Path", "Used by", "Entry references"], fragments)]
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "report.json", data)
    (dest / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(tally, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--rois", action="append", default=[], type=Path)
    args = p.parse_args()
    summarize([path.resolve() for path in args.runs], args.dest, args.rois)


if __name__ == "__main__":
    main()
