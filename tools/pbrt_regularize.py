"""Check PBRT regularization with a direct, delta-chain and indirect point-light path.

Use the shipped Psycles PBRT executable with --backend fallback. Optionally
pass --pbrt to repeat these same in-memory-generated fixtures in upstream.
Each case is a full film with fixed sample count, seed and aperture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from pbrt_compare import read_rgb


def panel(depth: float, radius: float, reverse: bool) -> str:
    r,z = radius,depth
    indices = "0 2 1 0 3 2" if reverse else "0 1 2 0 2 3"
    return (f'Shape "trianglemesh" "integer indices" [{indices}] '
            f'"point3 P" [{-r} {-r} {z} {r} {-r} {z} {r} {r} {z} {-r} {r} {z}]\n')


def scene(case: str, enabled: bool) -> str:
    prefix = ('Camera "orthographic"\n'
              'Film "rgb" "integer xresolution" 40 "integer yresolution" 40 "bool savefp16" false\n'
              'Sampler "independent" "integer pixelsamples" 256\n'
              'PixelFilter "box"\n'
              'Integrator "volpath" "integer maxdepth" 5 "bool regularize" '
              + ("true" if enabled else "false") + '\nWorldBegin\n')
    if case in ("direct","delta"):
        # A smooth parallel glass slab may move the ray, but no diffuse or
        # glossy event occurs before the rectangular emitter is observed.
        pane = 'Material "dielectric" "float eta" 1.5 "float roughness" 0\n'
        layers = pane + panel(1,4,True) + panel(2,4,False) if case=="delta" else ""
        return (prefix+layers+'AreaLightSource "diffuse" "rgb L" [1 1 1]\n'
                'Material "diffuse" "rgb reflectance" [0 0 0]\n'+panel(3,.63,True))
    # The spot points away from the diffuse receiver and towards the mirror
    # behind the camera. Connecting it from a perfectly specular vertex has
    # zero angular measure. The path after the first diffuse interaction
    # becomes evaluable by NEE only with regularization.
    return (prefix+'LightSource "spot" "point3 from" [0 0 -1] "point3 to" [0 0 -2] '
                 '"float coneangle" 65 "float conedeltaangle" 12 "float scale" 30\n'
                 'Material "diffuse" "rgb reflectance" [.7 .7 .7]\n'
            +panel(3,2,True)+
            'Material "conductor" "rgb reflectance" [.9 .9 .9] "float roughness" 0\n'
            +panel(-2,4,False))


def check(root, program, reference):
    out = {}
    for case in ("direct","delta","diffuse_then_mirror"):
        means,images=[],[]
        for enabled in (False, True):
            p=root / (case + ("-on" if enabled else "-off"))
            p.mkdir(parents=True)
            src=p/'test.pbrt'
            src.write_text(scene(case,enabled),encoding="utf-8")
            exr=p/'linear.exr'
            cmd=[str(program),"--seed","17","--spp","256"]
            if reference:
                cmd+=["--nthreads","1","--outfile",str(exr),str(src)]
            else:
                cmd+=[str(src),"--backend","fallback","--spectrum","xyz3","--multi-ggx",
                      "--exr",str(exr),"--report",str(p/'report.json')]
            (p/'argv.json').write_text(json.dumps(cmd,indent=2))
            with (p/'run.log').open("wb") as log:
                subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=p,check=True,timeout=90)
            if not reference:
                rep=json.loads((p/'report.json').read_text())
                if (rep['spectrum']!='xyz3' or not rep['complete'] or not rep['finite']
                        or rep['min_spp']!=256 or rep['max_spp']!=256 or
                        any("integrator option regularize" in a for a in rep["approximations"])):
                    raise ValueError(f'diagnostic failed for {p}')
            rgb=read_rgb(exr)
            if rgb.shape!=(40,40,3) or not np.isfinite(rgb).all():
                raise ValueError(f'invalid output {p}')
            images.append(rgb)
            means.append(float(rgb.mean(dtype=np.float64)))
        peak=float(np.max(np.abs(images[0]-images[1])))
        ok=(peak==0 and min(means)>0.05) if case!="diffuse_then_mirror" else (
            abs(means[0])<1.e-8 and means[1]>0.001)
        out[case]=dict(off=means[0],on=means[1],peak_delta=peak,passed=ok)
        print(program.name,case,means,peak,ok,flush=True)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('program',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--pbrt',type=Path)
    a=p.parse_args()
    base=a.output.resolve()
    base.mkdir(parents=True)
    summary={}
    for ref,exe in ((True,a.pbrt),(False,a.program)):
        if not exe:
            continue
        label="upstream" if ref else "candidate"
        begin=time.monotonic()
        cases=check(base/label,exe.resolve(strict=True),ref)
        summary[label]=dict(cases=cases,seconds=time.monotonic()-begin,
                           sha256=hashlib.sha256(exe.read_bytes()).hexdigest())
        (base/'result.json').write_text(json.dumps(summary,indent=2))
    if not all(c["passed"] for s in summary.values() for c in s["cases"].values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
