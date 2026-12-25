"""Check outgoing-side medium assignment against Beer attenuation on reflected and direct light paths."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/pbrt'))
from pbrt_compare import read_rgb


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pbrt", action="store_true")
    parser.add_argument("--path", choices=["mirror", "shadow"], default="mirror")
    parser.add_argument("--spectrum", choices=["srgb", "xyz3", "hero_4"], default="xyz3")
    parser.add_argument("--spp", type=int, default=128)
    a = parser.parse_args()
    template = (ROOT / f"tests/fixtures/pbrt/media/{a.path}.pbrt").read_text()
    exe = str(a.executable.resolve(strict=True))
    out = a.output.resolve()
    out.mkdir(parents=True)
    tag = 'MediumInterface "" "absorber"'
    assert template.count(tag) == 1
    cases = {
        'air': '',
        'outside': tag,
        'inside': 'MediumInterface "absorber" ""',
        'reverse': 'ReverseOrientation\n    MediumInterface "absorber" ""',
    }
    # A second boundary separates the last unit of the light path
    # from the first two. It lies behind the camera on the return leg.
    cut = """
AttributeBegin
    Material "interface"
    MediumInterface "absorber" ""
    Shape "trianglemesh" "integer indices" [0 2 1 0 3 2]
        "point3 P" [-1 -1 -2  1 -1 -2  1 1 -2  -1 1 -2]
AttributeEnd
"""
    cases["exit"] = tag
    cases["enter"] = ""
    data = {}
    for name, medium in cases.items():
        entry = out / (name + '.pbrt')
        layer = ""
        if name == "exit":
            layer = cut
        if name == "enter":
            layer = cut.replace('MediumInterface "absorber" ""', tag)
        entry.write_text(template.replace(tag, medium) + layer)
        image = out / (name + '.exr')
        report = out / (name + '.json')
        if a.pbrt:
            cmd = [exe, '--nthreads', '1', '--spp', str(a.spp), '--seed', '17', '--outfile', str(image), str(entry)]
        else:
            cmd = [exe, str(entry), '--backend', 'fallback', '--spp', str(a.spp), '--seed', '17',
                   '--spectrum', a.spectrum, '--report', str(report), '--exr', str(image)]
        env = {k: v for k, v in os.environ.items() if not k.startswith(('PSYCLES_', 'LUISA_'))}
        env.update(LUISA_FALLBACK_THREADS='1', PSYCLES_SAMPLE_AUDIT='1', PSYCLES_SPECTRUM_AUDIT='1')
        start = time.monotonic()
        with (out / (name + '.log')).open('wb') as log:
            subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not a.pbrt:
            info = json.loads(report.read_text())
            assert info['complete'] and info['finite'] and info['min_spp'] == info['max_spp'] == a.spp
        rgb = read_rgb(image)
        assert rgb.shape == (24, 32, 3) and np.isfinite(rgb).all()
        datum = dict(rgb=rgb.mean((0,1), dtype=np.float64).tolist(), seconds=time.monotonic()-start,
                     mean=float(rgb.mean(dtype=np.float64)), argv=cmd)
        data[name] = datum
        datum['ratio'] = datum['mean'] / data['air']['mean']
        print(name, datum['ratio'], datum['rgb'], flush=True)
    # A 2-degree FOV changes the analytic path length by <0.05%.
    for name, datum in data.items():
        length = {"outside": 3., "reverse": 3., "exit": 2., "enter": 1.}.get(name, 0.)
        expected = math.exp(-0.5 * length)
        datum['expected'] = expected
        datum['error'] = datum['ratio'] - expected
    (out / 'metrics.json').write_text(json.dumps(data, indent=2))
    if max(abs(d['error']) for d in data.values()) > .025:
        raise SystemExit('outgoing medium mismatch')


if __name__ == '__main__':
    main()
