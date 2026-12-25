"""Check scalar and vector depth layouts through the Smaray renderer and progressive EXR writer."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from test_smaray_indexed_packing import film


def run(args, root):
    renderer = args.renderer.resolve()
    writer = args.writer or renderer.with_name("psycles_bridge_smaray_tests" + renderer.suffix)
    scene = root / "depth.sms"
    subprocess.run([str(writer.resolve()), "--write-indexed-fixture", str(scene)], check=True)

    def render(name, optional, window, vectors=False):
        x, y, w, h = window
        folder = root / name
        folder.mkdir()
        env = dict(os.environ, PSYCLES_SAMPLE_AUDIT="1",
                   PSYCLES_OPTIONAL_LIGHT_PASSES=str(int(optional)))
        cmd = [str(renderer), "--sms", str(scene), "--camera", "/camera",
               "--backend", args.backend, "--device-index", str(args.device),
               "--width", "96", "--height", "48", "--seed", "0", "--spp", "4",
               "--window", str(x), str(y), str(w), str(h),
               "--scheduler", "wavefront-staged", "--queue-size", "8192",
               "--max-bounces", "2", "--vt-mib", "16", "--ooc-mib", "0",
               "--subdivision", "indexed", "--aovs" if vectors else "--depth-pass",
               "--progress-spp", "2", "--checkpoint", "--out-exr", "film.exr"]
        with (folder / "run.log").open("wb") as log:
            subprocess.run(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        log = (folder / "run.log").read_text(errors="replace")
        packed = optional and not vectors
        assert ("Scalar camera depth storage:" in log) == packed
        size = w * h
        if packed:
            assert f"pixels={size} saved_bytes={16 * (size * 2 - (size + 3) // 4)}" in log
        for n in (2, 4):
            assert f"expected={n} pixels={size} mismatched=0 missing=0 extra=0" in log
        first = film(folder / "spp2" / "film.exr")
        final = film(folder / "film.exr")
        key = "ViewLayer.Depth.Z"
        np.testing.assert_array_equal(first[key], final[key], err_msg=name)
        z = final[key][y:y + h, x:x + w]
        assert np.all(((2.5 < z) & (z < 3.5)) | (z == 1e10))
        print(name, w, h, "hits", np.count_nonzero(z < 1e9), flush=True)
        return final

    full = (0, 0, 96, 48)
    ref = render("reference", False, full)
    zref = ref["ViewLayer.Depth.Z"]
    assert np.count_nonzero(zref < 1e9) > 1500 and np.any(zref == 1e10)
    for name, rect in (("scalar", full), ("vector", full), ("one", (24, 24, 1, 1)),
                       ("empty", (1, 1, 3, 1)), ("tail", (2, 1, 91, 45))):
        out = render(name, True, rect, name == "vector")
        x, y, w, h = rect
        roi = np.s_[y:y + h, x:x + w]
        np.testing.assert_allclose(out["ViewLayer.Depth.Z"][roi], zref[roi],
                                   rtol=0, atol=2e-6, err_msg=name)
        if name == "scalar":
            for channel in "RGB":
                key = "ViewLayer.Combined." + channel
                np.testing.assert_allclose(out[key], ref[key], rtol=6.2e-5, atol=1e-5)
        if name == "vector":
            for prefix in ("ViewLayer.ObjectID.", "ViewLayer.GeomNormal."):
                assert any(k.startswith(prefix) and np.any(v) for k, v in out.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--writer", type=Path)
    parser.add_argument("--backend", default="fallback")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    if options.out:
        options.out.mkdir(parents=True, exist_ok=False)
        run(options, options.out.resolve())
    else:
        with tempfile.TemporaryDirectory() as work:
            run(options, Path(work).resolve())
