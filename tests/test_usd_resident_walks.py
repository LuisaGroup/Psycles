"""Check resident and paged inputs on the same textured plate and audit staged frames."""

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


def check_frame(log, label):
    # A slot can pass through one or more continuations without a store.
    # On this plate the path has no external payload producer. A slot read
    # without a writer anywhere in the graph is redundant or uninitialized.
    plans = [part for part in log.split("Psycles Coro plan ") if part.startswith(f"'{label}'")]
    assert plans, f"missing frame plan for {label}"
    for plan in plans:
        shape = re.match(rf"'{label}' fields=(\d+) struct_bytes=(\d+) nodes=(\d+) edges=(\d+)", plan)
        assert shape, plan[:160]
        fields, stride, node_count, edge_count = map(int, shape.groups())
        nodes = re.findall(rf"Coro node '{label}' index=(\d+) name='([^']+)' read=(\d+) \[([0-9,]*)\]", plan)
        edges = re.findall(rf"Coro edge '{label}' from=\d+ to=\d+ write=(\d+) \[([0-9,]*)\]", plan)
        assert len(nodes) == node_count and len(edges) == edge_count, shape.group()
        assert any(name == "intersect_closest" for _, name, _, _ in nodes)

        def slots(size, values):
            indices = {int(value) for value in values.split(",") if value}
            assert 0 <= int(size) <= stride and all(i < fields for i in indices)
            assert bool(int(size)) == bool(indices)
            return indices

        written = set().union(*(slots(size, values) for size, values in edges))
        for index, name, size, values in nodes:
            missing = slots(size, values) - written
            assert not missing, (index, name, "frame fields read but never written", sorted(missing))
            if label == "restir_candidates" and name == "intersect_closest":
                # Only the pixel and depth cross this cut. The full ray is
                # already in the path buffer, even on a shadow-free bounce.
                assert int(size) <= 8, (name, "unexpected continuation payload", size, values)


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
        run_env = dict(env, PSYCLES_DUMP_COROUTINE_FRAME="1") if kind in ("path", "restir_pt") else env
        result = subprocess.run(cmd, cwd=dst, env=run_env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=300)
        (dst / "render.log").write_bytes(result.stdout)
        log = result.stdout.decode(errors="replace")
        assert result.returncode == 0, (cmd, log[-1800:])
        assert "expected=3 pixels=1536 mismatched=0 missing=0 extra=0" in log, log[-1800:]
        if kind == "path":
            check_frame(log, "path_staged")
        elif kind == "restir_pt":
            # This test pairs the scalar fallback with staged GPU backends.
            if backend == "fallback":
                assert "Psycles Coro plan 'restir_candidates'" not in log
            else:
                check_frame(log, "restir_candidates")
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
