"""Validate the Blender CLI grammar without loading a backend or scene."""

import subprocess
import sys


def check(*options, error=None):
    result = subprocess.run([sys.argv[1], "--help", *options], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace", timeout=30)
    if error is None:
        assert result.returncode == 0 and "--backend" in result.stdout, (options, result.stdout)
    else:
        assert result.returncode != 0 and error in result.stdout, (options, result.stdout)


if __name__ == "__main__":
    check("--backend=vk", "scene", "--width", "40", "out.ppm", "--height=21",
          "--spp", "32", "--progressive-chunk", "4", "--scheduler", "wavefront-graph",
          "--wavefront-frame-capacity", "auto", "--wavefront-execution-block-size", "64",
          "--persistent-worker-count", "32768", "--persistent-block-size", "32",
          "--persistent-fetch-size", "1", "--wavefront-counter-readback-batch-size", "4",
          "--wavefront-counter-readback-pipeline-depth", "2", "--wavefront-graph-selective=1",
          "--wavefront-graph-worker-count=0", "--wavefront-graph-refill-threshold=0",
          "--wavefront-tail-megakernel-threshold", "auto", "--fast-math", "1",
          "--staged-surface-sorting", "1", "--staged-direct-light-queue", "0")
    check("scene", "out.ppm", "vk", "40", "21", "32", error="unexpected argument")
    check("scene", "out.ppm", "--backend", "vk", "40", error="unexpected argument")
    check("--backend", "vk", "--backend=hip", error="single backend")
    check("--spectral-mode", "hero4", error="unknown option")
    for flag, value in (
        ("width", "0"), ("height", "4x"), ("spp", "4294967296"), ("sample-first", "-1"),
        ("sample-count", "0"), ("probe-chunk-size", "0"), ("path-trace", "-"),
        ("wavefront-frame-capacity", "0"), ("wavefront-execution-block-size", "48"),
        ("persistent-block-size", "2048"), ("persistent-fetch-size", "0"),
        ("wavefront-graph-selective", "2"), ("scheduler", "staged"), ("fast-math", "true"),
    ):
        check("--" + flag, value, error="--" + flag + " expects")
    check("--spp", error="--spp expects")
    check("--sample-chunks", "--height", "32", error="--sample-chunks expects")
