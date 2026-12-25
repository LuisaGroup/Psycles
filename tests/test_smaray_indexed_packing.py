"""Check lossless indexed geometry through the Smaray adapter, including both UDIM tiles."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


def film(path):
    image = oiio.ImageInput.open(str(path))
    assert image
    try:
        names = list(image.spec().channelnames)
        data = image.read_image(format=oiio.FLOAT)
    finally:
        image.close()
    assert data.shape[:2] == (48, 96) and np.isfinite(data).all()
    return {name: data[:, :, i] for i, name in enumerate(names)}


def run(args, root):
    renderer = args.renderer.resolve()
    writer = args.writer or renderer.with_name("psycles_bridge_smaray_tests" + renderer.suffix)
    scene = root / "strip.sms"
    subprocess.run([str(writer.resolve()), "--write-indexed-fixture", str(scene)], check=True)
    reference = None
    modes = ("off", "position", "uv", "bounds", "delta", "auto", "all", "all-delta", "all-auto")
    for label in (*modes, "split"):
        split = label == "split"
        mode = "all-auto" if split else label
        complete = mode in ("all", "all-delta", "all-auto")
        vertex = mode if mode in ("position", "uv") else str(int(complete))
        folder = root / label
        folder.mkdir()
        env = dict(os.environ, PSYCLES_SAMPLE_AUDIT="1",
                   PSYCLES_INDEXED_VERTEX_PACKING="split" if split else vertex,
                   PSYCLES_INDEXED_FRAME_PACKING="split" if split else str(int(complete)),
                   PSYCLES_INDEXED_QUAD_PACKING=mode if complete or mode in ("bounds", "delta", "auto") else "0")
        cmd = [str(renderer), "--sms", str(scene), "--camera", "/camera",
               "--backend", args.backend, "--device-index", str(args.device),
               "--width", "96", "--height", "48", "--seed", "0", "--spp", "8",
               "--scheduler", "wavefront-staged", "--queue-size", "8192",
               "--max-bounces", "2", "--vt-mib", "16", "--ooc-mib", "0",
               "--subdivision", "indexed", "--depth-pass", "--aovs", "--out-exr", "film.exr"]
        with (folder / "run.log").open("wb") as log:
            subprocess.run(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        log = (folder / "run.log").read_text(errors="replace")
        assert "Indexed quads complete: meshes=1" in log
        leaves = re.findall(r"Indexed leaf packing: blocks=(\d+) raw_bytes=(\d+) encoded_bytes=(\d+)", log)
        if mode in ("bounds", "all"):
            assert leaves == [("128", "32768", "24576")]
        elif mode in ("delta", "all-delta", "auto", "all-auto"):
            # One header and eight packed leaves per block, four extra
            # uint4 words for each block that needs the uncompressed tail.
            wide = int(re.search(r"Indexed leaf packing: .* wide=(\d+)", log)[1])
            assert 0 <= wide < 128
            size = 128 * 144 + wide * 64
            if mode.endswith("auto"):
                xyz = int(size >= 24576)
                assert f"Indexed leaf pages: xyz={xyz} delta={1 - xyz}" in log
                size = min(24576, size)
            assert leaves == [("128", "32768", str(size))]
        else:
            assert not leaves
        assert "expected=8 pixels=4608 mismatched=0 missing=0 extra=0" in log
        fields = re.findall(r"Indexed vertex packing: field=(\w+) blocks=(\d+) wide=(\d+)", log)
        assert {name for name, _, _ in fields} == {
            "0": set(), "position": {"position"}, "uv": {"uv"}, "1": {"position", "uv"}
        }[vertex]
        for field, blocks, wide in fields:
            assert int(blocks) > int(wide), f"no compact groups for {field}"
        if split:
            frame = re.search(r"Indexed frame packing: .* blocks=(\d+) wide=(\d+) short=(\d+)", log)
            assert frame and int(frame[1]) == 132 and int(frame[2]) + int(frame[3]) <= int(frame[1])
            assert int(re.search(r"frame_bytes=(\d+)", log)[1]) <= 132 * 65 * 12
            assert re.search(r"Indexed frame pages: (xyz=1 split=0|xyz=0 split=1)", log)
        result = film(folder / "film.exr")
        z = result["ViewLayer.Depth.Z"]
        assert np.count_nonzero((z >= 2.5) & (z < 3.5)) > 1500
        red, green, blue = [result["ViewLayer.Combined." + c] for c in "RGB"]
        assert green[24, 71] > .2 and max(red[24, 24], blue[24, 24]) > .2
        if reference is None:
            reference = result
        assert reference.keys() == result.keys()
        # The device test checks decoded words bit for bit. Coverages and
        # the seam must also agree after intersection and shading. A grazing
        # pixel is never allowed to turn from a hit into a miss.
        assert np.array_equal(z < 1e9, reference["ViewLayer.Depth.Z"] < 1e9)
        for name, values in result.items():
            ref = reference[name]
            rtol, atol = 1e-5, 1e-5
            if name.startswith(("ViewLayer.Normal.", "ViewLayer.Albedo.", "ViewLayer.Depth.")):
                rtol, atol = 0., 2e-6
            if name.startswith(("ViewLayer.GlossDir.", "ViewLayer.Combined.")):
                # For this r=.25 GGX lobe, a half-ulp perturbation of N.H
                # near one is amplified by about 4/alpha^2 in the peak.
                rtol = 2 * np.finfo(np.float32).eps / .25**4
                if name.startswith("ViewLayer.Combined."):
                    assert np.sqrt(np.mean((values - ref)**2)) < 5e-6, name
            np.testing.assert_allclose(values, ref, rtol=rtol, atol=atol, err_msg=name)
        print(label, fields, len(result), "channels, max",
              max(np.max(np.abs(result[k] - reference[k])) for k in result), flush=True)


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
