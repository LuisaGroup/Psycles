"""Run a pinned, unmodified upstream PBRT CPU reference for one official camera.

The optional resolution override is sent on stdin from the initial scene
directory. Only numeric Film xresolution/yresolution fields are replaced.
No exported scene or changes under the asset package are required.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import time

from pbrt_corpus import (CORPUS, ORACLE, available_mib, git, run_guarded,
                         save, yield_to_visual)


def resolution(source: bytes, width: int, height: int):
    # Hide comments for matching while retaining original offsets and bytes.
    mask = re.sub(rb'"(?:\\.|[^"\\])*"|#[^\r\n]*',
                  lambda m: b' '*len(m[0]) if m[0].startswith(b"#") else m[0], source)
    film = re.search(rb'(?m)^[ \t]*Film\s+"[^"]+"', mask)
    if not film:
        raise ValueError("a Film directive in the entry file is required")
    rest = re.search(rb'(?m)^[ \t]*[A-Z][a-zA-Z]+\b', mask[film.end():])
    end = (film.end()+rest.start()) if rest else len(source)
    fields = []
    for axis, value in ((b"x", width), (b"y", height)):
        pattern = rb'"integer\s+'+axis+rb'resolution"\s*\[?\s*(\d+)\b'
        matches = list(re.compile(pattern).finditer(mask, film.end(), end))
        if len(matches) != 1:
            raise ValueError("missing or ambiguous Film resolution")
        m, = matches
        fields.append((m.start(1), m.end(1), value))
    for begin, end, value in sorted(fields, reverse=True):
        source = source[:begin]+str(value).encode("ascii")+source[end:]
    return source


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("corpus", type=Path)
    a.add_argument("entry")
    a.add_argument("output", type=Path)
    a.add_argument("--source-repo", required=True, type=Path)
    a.add_argument("--pbrt", required=True, type=Path)
    a.add_argument("--bounds", required=True, help="pixelbounds x0,x1,y0,y1")
    a.add_argument("--size", nargs=2, type=int, required=True, help="full film width height")
    a.add_argument("--spp", default=64, type=int)
    a.add_argument("--seed", type=int, help="Explicit PBRT seed for comparison with a fixed candidate")
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--timeout", type=float, default=600.)
    a.add_argument("--launch-mib", type=int, default=0)
    a.add_argument("--reserve-mib", type=int, default=0)
    a.add_argument("--yield-on-acquire", type=Path)
    a.add_argument("--candidate", type=Path, help="optional matching Psycles run directory")
    a.add_argument("--run", action="store_true")
    args = a.parse_args()
    args.deadline = None
    if min(*args.size, args.spp, args.threads, args.timeout) <= 0:
        a.error("expected positive size, samples, threads and timeout")
    for k in ("corpus", "source_repo", "pbrt"):
        setattr(args,k,getattr(args,k).resolve(strict=True))
    for repo, rev in ((args.corpus, CORPUS), (args.source_repo, ORACLE)):
        if git(repo,"rev-parse","HEAD") != rev or git(repo,"status","--porcelain","--untracked-files=no"):
            raise ValueError(f"expected clean upstream checkout {rev}")
    src = (args.corpus / args.entry).resolve(strict=True)
    src.relative_to(args.corpus)
    out = args.output.resolve()
    if out.is_relative_to(args.corpus) or out.is_relative_to(args.source_repo) or out.exists():
        raise ValueError("expected a fresh output outside both source packages")
    box = [int(x) for x in args.bounds.split(",")]
    x0,x1,y0,y1 = box
    w,h = args.size
    if not (0<=x0<x1<=w and 0<=y0<y1<=h):
        a.error("invalid pixel bounds")
    original = src.read_bytes()
    source = gzip.decompress(original) if src.suffix==".gz" else original
    film = resolution(source, w, h)
    ref = out / "reference.exr"
    cmd = [str(args.pbrt), "--nthreads", str(args.threads), "--spp", str(args.spp),
           "--pixelbounds", args.bounds, "--outfile", str(ref)]
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    data = dict(entry=str(src), argv=cmd, cwd=str(src.parent), stdin="stdin.txt",
                source_sha256=digest(original), stdin_sha256=digest(film),
                size_changed=film!=source, width=w, height=h, bounds=box, spp=args.spp,
                corpus=CORPUS, reference=ORACLE, executable_sha256=digest(args.pbrt.read_bytes()))
    if not args.run:
        print(json.dumps(data,indent=2))
        return
    # The explicit outfile prevents Film.filename from writing under the scene.
    if yield_to_visual(args.yield_on_acquire):
        raise SystemExit("deferred for GPU reservation")
    if max(args.reserve_mib,args.launch_mib) and min(available_mib())<max(args.reserve_mib,args.launch_mib):
        raise SystemExit("insufficient headroom")
    out.mkdir(parents=True)
    (out/"stdin.txt").write_bytes(film)
    save(out/"settings.json",data)
    start = time.monotonic()
    with (out/"run.log").open("wb") as log, (out/"stdin.txt").open("rb") as stream:
        code,ram,commit,rss,charged = run_guarded(cmd,log,src.parent,dict(os.environ),args,stdin=stream)
    data.update(exit=code,process_s=time.monotonic()-start,min_ram_mib=ram,min_commit_mib=commit,
                peak_rss_mib=rss,peak_commit_mib=charged)
    save(out/"result.json",data)
    if code:
        raise SystemExit(f"reference exited: {code}")
    from pbrt_compare import metrics
    from pbrt_compare_rois import window
    import OpenImageIO as oiio
    import numpy as np
    oiio.attribute("threads",1)
    rgb = window(ref,box,args.size)
    if not np.isfinite(rgb).all():
        raise ValueError("nonfinite reference RGB")
    data.update(finite=True,mean_rgb=rgb.mean((0,1),dtype=np.float64).tolist(),peak=float(rgb.max()))
    if args.candidate:
        check = json.loads((args.candidate / "report.json").read_text())
        if not (Path(check["entry"]).resolve()==src and check["complete"] and check["finite"] and
                check["width"]==w and check["height"]==h and check["spp"]==args.spp and
                check["min_spp"]==args.spp==check["max_spp"]):
            raise ValueError("unmatched or incomplete candidate")
        proposed = args.candidate/"linear.exr"
        data.update(candidate=str(proposed.resolve()),metrics=metrics(rgb,window(proposed,box,args.size)))
    save(out/"result.json",data)
    print(json.dumps(data,indent=2))


if __name__=="__main__":
    main()
