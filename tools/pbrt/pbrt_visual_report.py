"""Cross-check full-frame visual output independently from the tiny corpus smokes.

Each run directory comes from pbrt_visual.py. A finite result means both
images, the full requested sample count, film bounds, backend and scene
identity passed. Reference metrics are measurements, not a parity label.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
from pbrt_compare_rois import window, metrics
from pbrt_corpus import CORPUS, ORACLE, save
from pbrt_report import read, table


def produced(folder: Path, item: dict, request: dict, target: dict):
    run = read(folder / "result.json")
    if run.get("frame", {}).get("label") != item["label"]:
        raise ValueError(f"inconsistent run identity {folder}")
    details = dict(path=str(folder), frame=item, status=run["status"], reason=run.get("error"),
                   source=request["runtime"].get("source"), runtime=request["runtime"]["sha256"],
                   telemetry={k: run.get(k) for k in (
                       "device", "process_s", "render_s", "wall_s", "compile_s", "peak_rss_mib",
                       "peak_vram_mib", "device_memory", "counters", "image", "residency",
                       "load_s", "peaks", "lows", "persistent_mesh")})
    if run["status"] != "finite":
        return details
    r = read(folder / "report.json")
    mode = request["options"]["spectrum"]
    if target.get("spectrum") and target["spectrum"] != mode:
        raise ValueError(f"unexpected queue spectrum {folder}")
    argv = run["argv"]
    if r.get("spectrum") != mode or argv[argv.index("--spectrum")+1] != mode:
        raise ValueError(f"inconsistent spectrum {folder}")
    plugin = {"xyz3":"xyz3", "hero4":"hero_4", "rgb":"srgb"}[mode]
    plugins = run.get("kernel_spectrum", [])
    if any(p != plugin for p in plugins) or (
            request["options"].get("require_spectrum_audit") == "True" and not plugins):
        raise ValueError(f"kernel plugin mismatch {folder}")
    multi = "--multi-ggx" in argv
    if (multi != (request["options"].get("multi_ggx") == "True") or
            multi != r.get("multi_ggx", False) or multi != run.get("multi_ggx", False)):
        raise ValueError(f"microfacet mode mismatch {folder}")
    binding_file = folder / "bindings.jsonl"
    if request["options"].get("binding_audit") == "True" and not binding_file.is_file():
        raise ValueError(f"missing binding audit {folder}")
    details.update(spectrum=mode, kernel_plugins=plugins, multi_ggx=multi,
                   bindings=str(binding_file) if binding_file.is_file() else None,
                   film_detector=run.get("film_detector"), illuminant_tables=run.get("illuminant_tables"),
                   sensor=r.get("sensor"), authored_integrator=r.get("integrator"),
                   sampler=r.get("sampler"), effective_sampler=r.get("effective_sampler"),
                   shadow_guard_hits=run.get("shadow_guard_hits"),
                   camera_to_world=r.get("pbrt_camera_to_world"), seed=r["seed"])
    src = Path(r["entry"]).resolve()
    w, h, spp = item["width"], item["height"], item["spp"]
    if src != Path(item["entry"]).resolve() or not all(r[key] for key in
            ("complete", "finite", "parsed", "built", "assets_ok", "load_ok")):
        raise ValueError(f"invalid source or result {folder}")
    if (r["width"], r["height"]) != (w, h) or r["window"] != [0, w, 0, h]:
        raise ValueError(f"not the requested full film {folder}")
    if (r["backend"] != "vk" or r["camera"] != item["camera"] or r["source_depth"] != r["max_depth"] or
            not r["spp"] == spp == r["min_spp"] == r["max_spp"]):
        raise ValueError(f"backend, camera, depth or samples changed {folder}")
    for name in ("preview.png", "linear.exr"):
        image = oiio.ImageInput.open(str(folder / name))
        if not image or (image.spec().width, image.spec().height) != (w, h):
            raise ValueError(f"missing or incomplete {name} in {folder}")
        if name == "linear.exr":
            names = image.spec().channelnames
            idx = names.index("ViewLayer.SampleCount.X")
            counts = image.read_image(0, 0, idx, idx+1, oiio.FLOAT)
            if counts is None or not np.all(counts == spp):
                raise ValueError(f"per-pixel sample mismatch {folder}")
        image.close()
    details.update(approximations=r["approximations"], diagnostics=r["diagnostics"],
                   stats=r["stats"], samples=[r["min_spp"],r["max_spp"]],
                   full_pixels=w*h, camera_samples=w*h*spp)
    if max(w,h) != target["edge"] or spp != target["spp"]:
        details["status"]="different settings"
    return details


def pair(folder, reference, data):
    ref = read(reference / "result.json")
    frame = data["frame"]
    dims = frame["width"], frame["height"]
    p = [str(reference), str(folder)]
    if (ref["corpus"] != CORPUS or ref["reference"] != ORACLE or not ref.get("finite") or ref["exit"] or
            Path(ref["entry"]).resolve() != Path(frame["entry"]).resolve() or
            (ref["width"],ref["height"]) != dims or ref["spp"] != frame["spp"] or
            "--quick" in ref["argv"] or "--spp" not in ref["argv"]):
        raise ValueError(f"unmatched PBRT reference {p}")
    if int(ref["argv"][ref["argv"].index("--spp")+1]) != frame["spp"]:
        raise ValueError(f"wrong PBRT command {p}")
    box=ref["bounds"]
    a, b = reference/"reference.exr",folder/"linear.exr"
    return dict(reference=str(a),candidate=str(b),pixelbounds=box,frame=dims,
                reference_spp=ref["spp"],candidate_spp=frame["spp"],status="compared",
                metrics=metrics(window(a, box, dims),window(b, box, dims)),
                reference_binary=ref["executable_sha256"],runtime=data["runtime"])


def report(manifest, queues, references, target):
    index=read(manifest)
    if index["corpus"] != CORPUS or index["pbrt"] != ORACLE:
        raise ValueError("manifest pin mismatch")
    labels={Path(e).with_suffix("").as_posix():e for e in index["entries"]}
    if len(labels) != len(index["entries"]):
        raise ValueError("ambiguous compressed filename")
    grouped={entry:[] for entry in index["entries"]}
    trials={}
    for directory in references:
        for path in directory.rglob("result.json"):
            ref=read(path)
            if ref.get("finite") and ref.get("reference")==ORACLE:
                trials.setdefault(Path(ref["entry"]).resolve(),[]).append(path.parent)
    for q in queues:
        meta=read(q/"queue.json")
        if meta["corpus"] != CORPUS or meta["pbrt"] != ORACLE:
            raise ValueError(f"queue pin mismatch {q}")
        events=[json.loads(line) for line in (q/"events.jsonl").read_text().splitlines() if line.strip()]
        for f in meta["frames"]:
            if f["startup"]:
                continue
            label=f["label"]
            entry=labels[label]
            out=q/label
            if (out/"result.json").exists():
                run=produced(out,f,meta,target)
            else:
                events_for=[e for e in events if e.get("label")==label]
                ended=any(e["state"] in ("released","deferred") for e in events)
                deferred=any(e["state"]=="deferred" for e in events_for)
                run=dict(status="deferred" if deferred else "unstarted" if ended else "queued",
                         frame=f,path=str(out),events=events_for)
                if (out/"settings.json").exists():
                    run["status"]="interrupted" if ended else "running"
            if run["status"]=="finite":
                run["pairs"]=[pair(out,p,run) for p in trials.get(Path(f["entry"]).resolve(),[])]
            grouped[entry].append(run)
    return grouped


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("queues",type=Path,nargs="+")
    p.add_argument("--references",type=Path,action="append",default=[])
    p.add_argument("--spectrum",choices=["xyz3","hero4","rgb"])
    p.add_argument("--edge",type=int,default=2048)
    p.add_argument("--spp",type=int,default=64)
    args=p.parse_args()
    oiio.attribute("threads",1)
    target=dict(edge=args.edge,spp=args.spp,spectrum=args.spectrum)
    grouped=report(args.manifest,[q.resolve() for q in args.queues],[r.resolve() for r in args.references],target)
    counts=Counter()
    rows=[]
    pairs=[]
    for entry, runs in grouped.items():
        run=runs[-1] if runs else {}
        counts[run.get("status","pending")]+=1
        t=run.get("telemetry",{})
        f=run.get("frame",{})
        for metric in run.get("pairs",[]):
            pairs.append(dict(entry=entry,**metric))
        metrics_for=run.get("pairs",[])
        scores=metrics_for[-1]["metrics"] if metrics_for else {}
        rows.append([entry,run.get("status","pending"),f.get("width"),f.get("height"),
                     str(run.get("samples","")),run.get("multi_ggx"),run.get("sensor"),
                     t.get("render_s"),t.get("wall_s"),t.get("process_s"),
                     t.get("peak_rss_mib"),t.get("peak_vram_mib"),scores.get("relative_rmse"),
                     run.get("reason")])
    dest=args.output
    dest.mkdir(parents=True,exist_ok=False)
    save(dest/"visual.json",dict(corpus=CORPUS,pbrt=ORACLE,target=target,counts=counts,rows=grouped))
    save(dest/"paired.json",dict(corpus=CORPUS,pbrt=ORACLE,rows=pairs))
    lines=["# PBRT-v4 full-frame visual audit","",
           f"Spectrum {args.spectrum or 'as recorded per run'}.",
           f"Long edge {args.edge} pixels at {args.spp} spp, complete film. Each entry uses its authored camera.",
           "Finite denotes sample completion and valid image files. It does not establish feature or reference parity.",
           "Reference scores use the recorded upstream pixel windows in native linear RGB without fitting a gain.",
           "Inspect visual.json for material, camera, texture, spectral and integrator limitations and full trial histories.",
           "", *table(["Entry","Latest status","W","H","Samples","Multi GGX","Detector","Render s","Wall s",
                       "Process s","RSS MiB","VRAM MiB",
                       "ROI relative RMSE","Reason"],rows)]
    (dest/"visual.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(dict(counts),len(pairs),"reference comparisons")


if __name__=="__main__":
    main()
