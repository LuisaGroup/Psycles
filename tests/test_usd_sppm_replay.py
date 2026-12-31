"""Compare SPPM layers and check photon faults against the active scheduler."""
import argparse
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import OpenImageIO as oiio

from test_usd_sppm_volume import render, scene, screen


def textured_screen(args):
    args.out.mkdir(parents=True, exist_ok=True)
    f = (args.out / "mask.png").resolve()
    a = np.full((2048, 2048, 3), 128, np.uint8)
    a[:, :1024] = 72
    tex = oiio.ImageOutput.create(str(f))
    assert tex.open(str(f), oiio.ImageSpec(2048, 2048, 3, oiio.UINT8))
    assert tex.write_image(a)
    tex.close()
    graph = '''
    def Shader "Coord" {
        uniform token info:id = "UsdPrimvarReader_float2"
        token inputs:varname = "st"
        float2 outputs:result
    }
    def Shader "Texture" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @FILE@
        token inputs:sourceColorSpace = "raw"
        float2 inputs:st.connect = </Screen/Coord.outputs:result>
        float outputs:r
    }
'''
    return screen(1.4).replace('    def Shader "S"', graph.replace("FILE", f.as_posix()) + '    def Shader "S"').replace(
        'float inputs:opacity = 0.5', 'float inputs:opacity.connect = </Screen/Texture.outputs:r>').replace(
        'point3f[] points', 'texCoord2f[] primvars:st = [(0,0),(0,1),(1,0),(1,1)] ( interpolation = "vertex" )\n    point3f[] points')


def stats(log, key):
    rows = re.findall(key + r"=(\{.*\})", log)
    assert rows, key
    return json.loads(rows[-1])


def photon_counts(log):
    # The same random addresses must produce the same complete photons,
    # including through a capacity refill and any number of page faults.
    rows = re.findall(r"SPPM (volume )?iteration=(\d+) emitted=(\d+) through=(\d+) "
                      r"(?:in_medium|receiver_hits)=(\d+) photons=(\d+)", log)
    assert len(rows) == 12, rows
    # One bank per domain, one deposit at most per launched photon.
    for domain, iteration, emitted, through, accepted, stored in rows:
        assert 0 < int(stored) <= int(accepted) <= int(emitted), (domain, iteration, rows)
    return rows


def run(args):
    args.renderer = args.renderer.resolve(strict=True)
    args.out = args.out.resolve()
    os.environ.update(PSYCLES_OOC_ACCEL_INITIAL_RESIDENT="0", PSYCLES_OOC_ACCEL_PIN_AUX="0")
    if args.scheduler == "wavefront-staged":
        os.environ["PSYCLES_DUMP_COROUTINE_FRAME"] = "1"
    # More virtual pages than physical tiles. The transparent textured
    # occluder is between the emitter and the first specular interaction.
    options = dict(width=80, photons=32803, spp=6, volume_depth=0,
                   text=scene() + textured_screen(args))
    ooc = ("--ooc-budget-mb", "32", "--ooc-storage", "memory")
    vt = ("--vt-budget-mb", "8", "--vt-compression", "off",
          "--vt-copy-queue", "direct", "--vt-tile-size", "128")
    resident = render(args, "resident", **options)
    if args.scheduler == "wavefront-staged" and args.backend == "fallback":
        # The camera can stage on the scalar backend. The scheduler keeps
        # the photon loop serial, even for a staged camera request.
        assert "Psycles Coro graph 'path_staged'" in resident[3]
        assert "Psycles subpath 'sppm_photons':" not in resident[3]
    elif args.scheduler == "wavefront-staged":
        program = re.search(r"Psycles subpath 'sppm_photons': subroutines=(\d+) "
                            r"frame_bytes=(\d+) capacity=(\d+)", resident[3])
        assert program, "missing staged SPPM photon program"
        routines, stride, capacity = map(int, program.groups())
        peak = re.search(r"Psycles subpath 'sppm_photons': .*scheduler_peak=(\d+) budget=(\d+)", resident[3])
        assert peak and 0 < int(peak[1]) <= int(peak[2]), "photon scheduler exceeded its budget"
        assert routines >= 2 and stride and 0 < capacity <= 32768 < options["photons"]
        segment = re.search(r"Psycles Coro node 'sppm_photons' domain=0 index=(\d+) "
                            r"name='photon_segment' read=(\d+)", resident[3])
        assert segment and 0 < int(segment[2]) <= stride
        writes = re.findall(r"Psycles Coro edge 'sppm_photons' domain=0 from=\d+ "
                            rf"to={segment[1]} write=(\d+)", resident[3])
        assert writes and all(0 < int(size) <= stride for size in writes)
        connection = re.search(r"Psycles Coro node 'sppm_photons' domain=0 index=(\d+) "
                               r"name='photon_volume_connection' read=(\d+)", resident[3])
        assert connection and segment[1] != connection[1] and 0 < int(connection[2]) <= stride
        assert re.search(rf"Psycles Coro edge 'sppm_photons' domain=0 from={segment[1]} "
                         rf"to={connection[1]} write=[1-9]", resident[3])
    assert min(resident[1].mean(), resident[2].mean()) > .01
    counts = photon_counts(resident[3])
    # Photon sampling uses the same absolute addresses under progressive dispatch.
    batched = render(args, "batched", batch=2, **options)
    assert photon_counts(batched[3]) == counts
    for expected, actual in zip(resident[:3], batched[:3]):
        np.testing.assert_allclose(actual, expected, rtol=5.e-5, atol=2.e-6)
    for name, flags in (("mesh", ooc), ("pages", vt), ("both", ooc + vt)):
        test = render(args, name, extra=flags, **options)
        for expected, actual in zip(resident[:3], test[:3]):
            np.testing.assert_allclose(actual, expected, rtol=5.e-5, atol=2.e-6)
        log = test[3]
        assert photon_counts(log) == counts, (name, counts, photon_counts(log))
        if name != "pages":
            geometry = stats(log, "PSYCLES_OOC_ACCEL_STATS_JSON")
            assert geometry["blas_imports"] > 0
            if args.scheduler == "megakernel":
                # The camera has no geometry replay stage. Its eager setup
                # must load the remaining BLAS before photon tracing starts.
                assert geometry["initial_resident_geometries"] < geometry["total_geometries"]
                assert geometry["blas_imports"] == geometry["total_geometries"]
                assert geometry["evictions"] == 0
        if name == "mesh" and args.scheduler == "megakernel":
            retries = re.findall(r"SPPM (?:volume )?iteration=.*?replays=(\d+)", log)
            assert retries == ["0"] * len(counts), retries
        else:
            assert re.search(r"SPPM iteration=.*replays=[1-9]", log)
        if name != "mesh":
            assert stats(log, "PSYCLES_VT_CACHE_STATS_JSON")["tiles_evicted"] > 0
            assert re.search(r"SPPM volume iteration=.*replays=[1-9]", log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        run(args)
    else:
        with tempfile.TemporaryDirectory(prefix="psycles-replay-") as tmp:
            args.out = Path(tmp)
            run(args)
