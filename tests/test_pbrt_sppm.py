"""Exercise PBRT-v4 environment photons on the native spectral render path.

The environment illuminates a glass box above a diffuse plane. A camera below
the box looks down through a separate, explicit medium boundary. Initializing
a light subpath from the camera's declared vacuum gives zero volume photons.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio


def box(half, z0, z1):
    points = [(x, y, z) for z in (z0, z1)
              for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))]
    sides = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    vertices = " ".join(str(x) for p in points for x in p)
    indices = " ".join(str(i) for a, b, c, d in sides for i in (a, b, c, a, c, d))
    return f'Shape "trianglemesh" "integer indices" [{indices}] "point3 P" [{vertices}]'


def fixture(directory, blocked=False, reversed_interface=False):
    # A finite emitter footprint with no room for a ray to pass by the stop.
    # An odd-sized equal-area source includes a hot centre and a dimmer neighbour.
    sky = np.zeros((17, 17, 3), np.float32)
    sky[7:10, 7:10] = 5.0
    sky[8, 9] = 15.0
    file = directory / "sky.exr"
    output = oiio.ImageOutput.create(str(file))
    assert output.open(str(file), oiio.ImageSpec(17, 17, 3, oiio.FLOAT))
    assert output.write_image(sky)
    assert output.close()
    interface = ('MediumInterface "" "room"\nReverseOrientation' if reversed_interface
                 else 'MediumInterface "room" ""')
    stop = ('AttributeBegin\nMaterial "diffuse" "rgb reflectance" [0 0 0]\n' +
            box(12, 1.3, 1.4) + '\nAttributeEnd') if blocked else ""
    return f"""Film "rgb" "integer xresolution" 48 "integer yresolution" 32 "bool savefp16" false
Sampler "zsobol" "integer pixelsamples" 64
Integrator "volpath" "integer maxdepth" 8
Scale -1 1 1
LookAt 0 0 0.7  0 0 0  0 1 0
Camera "perspective" "float fov" 44
WorldBegin
LightSource "infinite" "string filename" "sky.exr"
AttributeBegin
Material "dielectric" "float eta" 1.5
{box(1.8, 1, 1.2)}
AttributeEnd
AttributeBegin
MakeNamedMedium "room" "string type" "homogeneous" "rgb sigma_a" [.05 .05 .05] "rgb sigma_s" [1 1 1]
{interface}
Material "interface"
{box(1.9, .02, .57)}
AttributeEnd
{stop}
Material "diffuse" "rgb reflectance" [.5 .5 .5]
Shape "trianglemesh" "integer indices" [0 1 2 0 2 3] "point3 P" [-2 -2 0 2 -2 0 2 2 0 -2 2 0]
"""


def render(args, folder, name, *, radius=None, blocked=False, reversed_interface=False, surface_only=False):
    scene = folder / (name + ".pbrt")
    scene.write_text(fixture(folder, blocked, reversed_interface), encoding="utf-8")
    exr = scene.with_suffix(".exr")
    report = scene.with_suffix(".json")
    cmd = [str(Path(args.renderer).resolve()), str(scene), "--backend", args.backend,
           "--device-index", str(args.device), "--scheduler", "wavefront-staged",
           "--spectrum", "xyz3", "--seed", "17", "--spp", str(args.spp),
           "--width", "48", "--height", "32", "--frame-capacity", "65536",
           "--exr", str(exr), "--report", str(report)]
    if radius is not None:
        cmd += ["--sppm-world", "--sppm-photons", str(args.photons),
                "--sppm-radius", ".09", "--sppm-stats"]
        if not surface_only:
            cmd += ["--sppm-volume", "--sppm-volume-radius", str(radius)]
    run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"))
    scene.with_suffix(".log").write_text(run.stdout, encoding="utf-8")
    assert run.returncode == 0, run.stdout[-1500:]
    stats = json.loads(report.read_text(encoding="utf-8"))
    assert stats["complete"] and stats["finite"] and stats["spectrum"] == "xyz3"
    assert stats["min_spp"] == stats["max_spp"] == args.spp
    image = oiio.ImageInput.open(str(exr))
    channels = list(image.spec().channelnames)
    a = image.read_image(format=oiio.FLOAT)
    image.close()
    assert np.isfinite(a).all()
    np.testing.assert_array_equal(a[..., channels.index("ViewLayer.SampleCount.X")], args.spp)
    names = ["Combined"]
    if surface_only:
        names.append("SPPM")
        assert not any("SPPMVolume" in x for x in channels)
    elif radius is not None:
        names.extend(["SPPM", "SPPMVolume"])
        counts = re.findall(r"SPPM volume iteration=(\d+).*?in_medium=(\d+) photons=(\d+) attenuated=(\d+)", run.stdout)
        assert [int(c[0]) for c in counts] == list(range(args.spp))
        if not blocked:
            assert all(sum(int(c[i]) for c in counts) > 0 for i in range(1, 4))
    else:
        assert not any("SPPM" in x for x in channels)
    result = {}
    for layer in names:
        c = [channels.index(f"ViewLayer.{layer}.{key}") for key in "RGB"]
        result[layer] = float((a[..., c] @ [.2126, .7152, .0722]).mean())
    print(name, result, flush=True)
    return result


def check(args, folder):
    pt = render(args, folder, "pt")["Combined"]
    surface = render(args, folder, "surface", radius=.06, surface_only=True)
    mixed = render(args, folder, "mixed", radius=.06)
    flipped = render(args, folder, "flipped", radius=.06, reversed_interface=True)
    blocked = render(args, folder, "blocked", radius=.06, blocked=True)
    assert pt > .01
    assert surface["SPPM"] > .05 * pt
    np.testing.assert_allclose(surface["Combined"], pt, rtol=.15)
    np.testing.assert_allclose(mixed["Combined"], flipped["Combined"], rtol=.015)
    for layer in ("SPPM", "SPPMVolume"):
        assert mixed[layer] > .05 * pt
        assert abs(blocked[layer]) < 1e-6
        np.testing.assert_allclose(mixed[layer], flipped[layer], rtol=.015)
    # Density estimation is biased at finite radii. This test catches missing
    # or doubled contributions. Convergence is measured separately.
    np.testing.assert_allclose(mixed["Combined"], pt, rtol=.15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer")
    parser.add_argument("--backend", default="fallback")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--photons", type=int, default=32768)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    if opts.output:
        opts.output.mkdir(parents=True, exist_ok=False)
        check(opts, opts.output)
    else:
        with tempfile.TemporaryDirectory() as path:
            check(opts, Path(path))
