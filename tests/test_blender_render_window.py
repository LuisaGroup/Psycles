"""Render an asymmetric film window through the Blender CLI and check its full-frame coordinates."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess

SCENE = Path(__file__).resolve().parent / "data" / "cycles_holdout_volume"
WIDTH, HEIGHT, SPP = 80, 48, 4
WINDOW = 13, 7, 55, 32


def read_pfm(path: Path, width: int, height: int) -> list[tuple[float, ...]]:
    with path.open("rb") as src:
        assert src.readline() == b"PF\n"
        assert tuple(map(int, src.readline().split())) == (width, height)
        assert float(src.readline()) == -1.0
        row = struct.Struct(f"<{width * 3}f")
        rows = [row.unpack(src.read(row.size)) for _ in range(height)]
        assert not src.read(1)
    return rows[::-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", default="fallback")
    parser.add_argument("--scheduler", default="megakernel")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene = out / "fixture"
    scene.mkdir(exist_ok=True)
    count, encoded = (SCENE / "geometry.txt").read_text().split("\n", 1)
    geometry = bytes.fromhex(encoded)
    assert len(geometry) == int(count)
    (scene / "geometry.bin").write_bytes(geometry)
    (scene / "scene.json").write_bytes((SCENE / "scene.json").read_bytes())

    def render(name: str, *opts: str, expect_error: bool = False) -> str:
        dst = out / f"{name}.ppm"
        cmd = [
            str(args.exe.resolve()), str(scene), str(dst),
            "--backend", args.backend, "--scheduler", args.scheduler,
            "--width", str(WIDTH), "--height", str(HEIGHT), "--spp", str(SPP),
            "--device-index", args.device, "--integrator=path", *opts,
        ]
        env = dict(os.environ, PSYCLES_SAMPLE_AUDIT="1", PSYCLES_OPTIONAL_LIGHT_PASSES="1")
        result = subprocess.run(cmd, env=env, cwd=out, capture_output=True)
        text = (result.stdout + result.stderr).decode(errors="replace")
        (out / f"{name}.log").write_text(text, encoding="utf-8")
        if expect_error:
            assert result.returncode != 0 and "error: --crop" in text, text[-500:]
        else:
            assert result.returncode == 0, text[-500:]
        return text

    for i, invalid in enumerate(("0,0,0,2", "1,1,3", "1,1,1,1,1", "-1,0,1,1",
                                 "80,0,1,1", "1,0,4294967295,1", "0,47,1,2")):
        render(f"invalid{i}", "--crop", invalid, expect_error=True)

    x, y, w, h = WINDOW
    full = render("full")
    crop = render("window", "--crop", ",".join(map(str, WINDOW)), "--combined-only")
    for log, n in ((full, WIDTH * HEIGHT), (crop, w * h)):
        assert f"Film audit: expected={SPP} pixels={n} mismatched=0 missing=0 extra=0" in log
    assert (out / "full-normal.pfm").is_file()
    assert not (out / "window-normal.pfm").exists()
    base = read_pfm(out / "full-combined.pfm", WIDTH, HEIGHT)
    test = read_pfm(out / "window-combined.pfm", w, h)
    ref = [row[3 * x:3 * (x + w)] for row in base[y:y + h]]
    assert max(map(max, ref)) - min(map(min, ref)) > 0.01
    errors = [abs(a - b) for ra, rb in zip(ref, test) for a, b in zip(ra, rb)]
    assert all(map(math.isfinite, errors))
    rmse = math.sqrt(math.fsum(d * d for d in errors) / len(errors))
    print(f"{args.backend}: linear RGB RMSE {rmse:.9g} max {max(errors):.9g}")
    assert rmse < 1e-5 and max(errors) < 1e-4

    # Sample addresses are absolute within the total Sobol sequence, even for
    # a single pixel, a nonzero start and a short final chunk.
    trace, chunks = out / "path.json", out / "chunks.json"
    for path in (trace, chunks):
        path.unlink(missing_ok=True)
    render("probe", "--sample-first", "1", "--sample-count=3", "--trace-x", "39", "--trace-y", "21",
           "--path-trace", str(trace), "--trace-sample", "2", "--sample-chunks", str(chunks),
           "--probe-chunk-size", "2", "--probe-full-frame", "0")
    sample, probe = (json.loads(path.read_text()) for path in (trace, chunks))
    for data in (sample, probe):
        assert (data["pixel_x"], data["pixel_y"]) == (39, 21)
    assert sample["sample"] == 2 and sample["slots"]
    assert probe["total_samples"] == SPP
    assert [(c["sample_first"], c["sample_count"]) for c in probe["chunks"]] == [(1, 2), (3, 1)]
    for chunk in probe["chunks"]:
        assert chunk["passes"] and all(math.isfinite(v) for p in chunk["passes"].values() for v in p)


if __name__ == "__main__":
    main()
