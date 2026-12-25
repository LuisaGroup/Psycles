"""Independent walks require resident image bindings and geometry before recording."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from test_usd_opaque_reflection import read_rgb
from test_usd_texture_sampling import fixture


def stats(log, key):
    entries = re.findall(key + r"=(\{.*\})", log)
    assert entries, key
    return json.loads(entries[-1])


def run(renderer, backend, root, kinds):
    renderer = renderer.resolve(strict=True)
    bundle = root / "plate"
    # Five distinct tiled EXRs and a missing UDIM with a known fallback.
    fixture(bundle, False)
    env = dict(os.environ, PSYCLES_SVM_BACKEND="bytecode_vm", PSYCLES_SAMPLE_AUDIT="1",
               PSYCLES_OOC_ACCEL_INITIAL_RESIDENT="0", PSYCLES_OOC_ACCEL_PIN_AUX="0")
    vt = ("--vt-budget-mb", "3", "--vt-copy-queue", "direct", "--vt-preflight")
    ooc = ("--ooc-budget-mb", "32", "--ooc-storage", "memory")

    def render(kind, label, flags):
        dst = root / f"{kind}-{label}"
        dst.mkdir()
        output = dst / "combined.exr"
        cmd = [renderer, "--usd", bundle / "entry.usda", "--camera", "/Camera",
               "--backend", backend, "--scheduler", "wavefront-staged",
               "--width", "48", "--height", "32", "--spp", "3", "--seed", "7",
               "--max-bounces", "3", "--pixel-filter", "center", "--integrator", kind,
               "--material-purpose", "full", "--texture-limit", "0", "--mip-mode", "mip0",
               "--vt-compression", "off", "--wavefront-frame-capacity", "4096",
               "--out-exr", output, *flags]
        result = subprocess.run(cmd, cwd=dst, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=300)
        (dst / "render.log").write_bytes(result.stdout)
        log = result.stdout.decode(errors="replace")
        assert result.returncode == 0, (cmd, log[-1800:])
        assert "expected=3 pixels=1536 mismatched=0 missing=0 extra=0" in log, log[-1800:]
        rgb = read_rgb(output, (32, 48))
        if "--vt-budget-mb" in flags:
            info = stats(log, "PSYCLES_VT_CACHE_STATS_JSON")
            assert info["virtual_images"] == 5 and info["images_decoded"] >= 5, info
        if "--ooc-budget-mb" in flags:
            info = stats(log, "PSYCLES_OOC_ACCEL_STATS_JSON")
            assert info["blas_imports"] > 0, info
        return rgb

    for kind in kinds:
        reference = render(kind, "resident", ())
        # The missing tile alone must not mask broken texture bindings.
        assert len(np.unique(reference.reshape(-1, 3), axis=0)) >= 11
        for label, flags in (("textures", vt), ("geometry", ooc), ("both", vt + ooc)):
            actual = render(kind, label, flags)
            print(kind, label, "max abs", np.abs(actual - reference).max(), flush=True)
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1.e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--integrators", nargs="+", default=["restir_pt", "bdpt"])
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True)
        run(args.renderer, args.backend, args.out.resolve(), args.integrators)
    else:
        with tempfile.TemporaryDirectory(prefix="psycles-resident-") as tmp:
            run(args.renderer, args.backend, Path(tmp), args.integrators)
