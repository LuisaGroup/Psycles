"""Verify per-instance medium boundaries and height-mapped, anisotropic photon transport."""
import argparse
import math
from pathlib import Path
import tempfile

import numpy as np
import OpenImageIO as oiio

from test_usd_sppm import fixture, plane
from test_usd_sppm_volume import prism, render, scene


def check_boundaries(args):
    # Separate a light-only segment, a segment visited by both subpaths
    # and a ray starting inside a medium. A distant source is above z=6.
    for side, z in (("light", 6.), ("through", .1), ("inside", 4.5)):
        base = scene(albedo=0., medium=z)
        prefix = base[:base.index('def Material "Mist"')]

        def slab(tag, start, thickness, sigma):
            layer = scene(albedo=0., medium=start)
            layer = layer[layer.index('def Material "Mist"'):]
            layer = layer.replace("densityFloat = 0.5", f"densityFloat = {sigma}")
            return (layer.replace(",1)", f",{thickness})").replace("Mist", tag + "Mist")
                    .replace("Cell", tag + "Cell"))

        reference = None
        for tag, cells in (
            ("one", slab("A", z, 1., 1.)),
            ("coincident", slab("A", z, 1., .5) + slab("B", z, 1., .5)),
            ("touch", slab("A", z, .5, 1.) + slab("B", z + .5, .5, 1.)),
            ("overlap", slab("A", z, .75, 2./3.) + slab("B", z + .25, .75, 2./3.)),
        ):
            # Equal optical depth, including the half before the eye if
            # the camera is embedded. Avoid folding neighboring boundaries.
            _, bed, _, _ = render(args, side + "_" + tag, text=prefix + cells,
                                  volume=False, spp=24, photons=32771, volume_depth=0)
            if reference is None:
                reference = bed.mean()
                assert .05 < reference < .3
            np.testing.assert_allclose(bed.mean(), reference, rtol=.004)
        if side != "inside":
            # Thinner than a fixed world-space origin bias.
            _, bed, _, _ = render(args, side + "_thin", text=prefix + slab("A", z, .0008, 1250.),
                                  volume=False, spp=24, photons=32771, volume_depth=0)
            np.testing.assert_allclose(bed.mean(), reference, rtol=.004)


def bump_strip(folder, scale):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "height.exr"
    if not path.exists():
        x = (np.arange(64, dtype=np.float32) + .5) / 64
        tex = oiio.ImageOutput.create(str(path))
        assert tex.open(str(path), oiio.ImageSpec(64, 8, 3, oiio.FLOAT))
        assert tex.write_image(np.tile(x[None, :, None], (8, 1, 3)))
        tex.close()
    layer = fixture(frontal=True)
    network = f'''
    def Shader "Coords" {{
        uniform token info:id = "UsdPrimvarReader_float2"
        token inputs:varname = "st"
        float2 outputs:result
    }}
    def Shader "Tex" {{
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @{path.as_posix()}@
        token inputs:sourceColorSpace = "raw"
        float2 inputs:st.connect = </Glass/Coords.outputs:result>
        float outputs:r
    }}
    def Shader "Bump" {{
        uniform token info:id = "PxrBump"
        float inputs:inputBump.connect = </Glass/Tex.outputs:r>
        float inputs:scale = {scale}
        normal3f outputs:resultN
    }}
'''
    layer = layer.replace('    token outputs:ri:surface.connect', network + '    token outputs:ri:surface.connect')
    layer = layer.replace('float inputs:glassIor', 'normal3f inputs:bumpNormal.connect = </Glass/Bump.outputs:resultN>\n        float inputs:glassIor')
    strip = plane("Interface", "Glass", 1.5, -.1, .1, hidden=True)
    uv = 'texCoord2f[] primvars:st = [(.1,.1),(.1,.9),(.9,.1),(.9,.9)] ( interpolation = "vertex" )'
    return layer[:layer.index('def Mesh "Interface"')] + strip.replace('point3f[] points', uv + '\n    point3f[] points')


def check_bump(args):
    # Height increases by 0.8 along the 0.2 metre strip. Compare its
    # centroid with Snell's law, and integrated energy with the adjoint
    # shading-normal correction and the Fresnel transmission ratio.
    eta = 1.33
    width = 192
    xx = (np.arange(width) + .5 - width / 2) * 5 * 36 / (52 * width)
    for scale in (0., .1, -.1):
        _, bed, _, _ = render(args, "bump" + str(scale), width=width, photons=32771,
                              spp=48, text=bump_strip(args.out, scale),
                              volume=False, surface_radius=.035)
        p = bed.mean(axis=(0, 2))
        if scale == 0:
            reference = p.sum()
        i = math.atan(scale * 4)
        t = math.asin(math.sin(i) / eta)
        ci, ct = math.cos(i), math.cos(t)
        rs = ((ci - eta * ct) / (ci + eta * ct))**2
        rp = ((eta * ci - ct) / (eta * ci + ct))**2
        transmission = 1 - (rs + rp) * .5
        correction = ci * math.cos(i - t) / ct
        t0 = 1 - ((eta - 1) / (eta + 1))**2
        np.testing.assert_allclose(np.average(xx, weights=p), 1.5 * math.tan(i-t), atol=.004)
        np.testing.assert_allclose(p.sum() / reference, correction * transmission / t0, rtol=.013)


def check_anisotropy(args):
    widths = []
    powers = []
    for name, tangent, strength in (("iso", "(1,0,0)", 0.),
                                    ("along", "(1,0,0)", .7),
                                    ("across", "(0,0,1)", .7)):
        usd = prism(0., .2, strength).replace(
            "float inputs:specular_anisotropy",
            f"vector3f inputs:geometry_tangent = {tangent}\n        float inputs:specular_roughness_anisotropy")
        _, bed, _, _ = render(args, name, width=256, photons=16397, spp=48, text=usd,
                              volume=False, surface_radius=.024)
        p = bed.mean(axis=(0, 2))
        u = np.arange(len(p))
        widths.append(np.sqrt(np.average((u - np.average(u, weights=p))**2, weights=p)))
        powers.append(p.sum())
    print("prism widths", widths, "integrated", powers)
    assert widths[1] > 1.08 * widths[0] and widths[2] < .91 * widths[0]
    np.testing.assert_allclose(powers, powers[0], rtol=.05)


def run(args):
    args.renderer = args.renderer.resolve(strict=True)
    args.out = (args.out or Path(tempfile.mkdtemp(prefix="psycles-interfaces-"))).resolve()
    if args.group in ("all", "interface"):
        check_bump(args)
        check_anisotropy(args)
    if args.group in ("all", "walls"):
        check_boundaries(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--group", choices=("all", "interface", "walls"), default="all")
    run(parser.parse_args())
