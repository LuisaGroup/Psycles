"""Separate specular reflection and transmission with opposing red and cyan cards."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from test_usd_opaque_reflection import read_rgb
from test_usd_sppm import plane


def layer(*, reflection=1., refraction=1., diffuse_t=0., double=True,
          tint=(1., 1., 1.), raw=(.37, .9, .64), gamma=.45454547,
          angle=0., ior=1.33, gain=0., diffuse=(1., 1., 1.)):
    s = f"""#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def Camera "Camera" {{
    float focalLength = 52
    float horizontalAperture = 0.8
    float verticalAperture = 0.4
    float fStop = 0
    float2 clippingRange = (0.001, 100)
    double3 xformOp:translate = (0, 0, 0.05)
    float xformOp:rotateY = {angle}
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateY"]
}}
def DomeLight "Black" {{
    float inputs:intensity = 0
    color3f inputs:color = (0,0,0)
}}
def Material "M" {{
    token outputs:ri:surface.connect = </M/P.outputs:bxdf_out>
    def Shader "Correction" {{
        uniform token info:id = "PxrColorCorrect"
        color3f inputs:gamma = ({gamma}, {gamma}, {gamma})
        color3f inputs:inputRGB = {raw}
        color3f outputs:resultRGB
    }}
    def Shader "P" {{
        uniform token info:id = "PxrSurface"
        float inputs:thinShadow = 0
        float inputs:glassIor = {ior}
        float inputs:glassRoughness = 0.001
        float inputs:reflectionGain = {reflection}
        float inputs:refractionGain = {refraction}
        color3f inputs:refractionColor = {tint}
        float inputs:diffuseGain = {gain}
        color3f inputs:diffuseColor = {diffuse}
        float inputs:diffuseDoubleSided = {int(double)}
        float inputs:diffuseTransmitGain = {diffuse_t}
        color3f inputs:diffuseTransmitColor.connect = </M/Correction.outputs:resultRGB>
        float inputs:specularFaceColor = 0
        token outputs:bxdf_out
    }}
}}
"""
    s += plane("Interface", "M", 0, -10, 10)
    for name, color, z in (("Front", "(1,0,0)", .1), ("Back", "(0,1,1)", -.1)):
        s += f"""def Material "{name}" {{
    token outputs:surface.connect = </{name}/S.outputs:surface>
    def Shader "S" {{
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0,0,0)
        color3f inputs:emissiveColor = {color}
        float inputs:roughness = 1
        float inputs:ior = 1
        token outputs:surface
    }}
}}
"""
        card = plane(name + "Card", name, z, -10, 10)
        if z > 0:
            card = card.replace("[0, 2, 3, 1]", "[1, 3, 2, 0]")
        s += card
    return s


def measure(args, label, **options):
    folder = args.out / label
    folder.mkdir(parents=True)
    usd = folder / "layer.usda"
    usd.write_text(layer(**options), encoding="utf-8")
    image = folder / "combined.exr"
    w, h, spp = 64, 32, 256
    cmd = [str(args.renderer), "--usd", str(usd), "--camera", "/Camera",
           "--backend", args.backend, "--device-index", str(args.device),
           "--scheduler", args.scheduler, "--material-purpose", "full",
           "--width", str(w), "--height", str(h), "--seed", "1", "--spp", str(spp),
           "--wavefront-frame-capacity", "65536", "--max-bounces", "1",
           "--out-exr", str(image), "--spectral-mode", "none"]
    log = folder / "render.log"
    with log.open("wb") as fp:
        subprocess.run(cmd, cwd=folder, stdout=fp, stderr=subprocess.STDOUT,
                       env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"), check=True)
    assert f"expected={spp} pixels={w*h} mismatched=0 missing=0 extra=0" in log.read_text(errors="replace")
    rgb = read_rgb(image, (h, w)).astype(np.float64)
    assert np.isfinite(rgb).all()
    mean = rgb.mean(axis=(0, 1))
    print(label, mean, flush=True)
    return mean


def check_transfer(args):
    # Only the photon sees a camera-hidden interface. The visible case
    # also transmits the view ray so both estimates acquire two factors.
    from test_usd_sppm_volume import scene, render

    opt = dict(width=64, spp=16, photons=32771, volume_depth=0, radius=.19)
    for hide in (True, False):
        src = scene()
        if hide:
            interface = plane("Interface", "Glass", 1.2, -4, 4)
            assert src.count(interface) == 1
            src = src.replace(interface, plane("Interface", "Glass", 1.2, -4, 4, hidden=True))

        def measure_passes(name, t=1., r=1., color=(1., 1., 1.)):
            s = src.replace("refractionGain = 1", f"refractionGain = {t}\n        color3f inputs:refractionColor = {color}")
            s = s.replace("reflectionGain = 1", f"reflectionGain = {r}")
            _, surf, vol, _ = render(args, ("one" if hide else "two") + name, text=s, **opt)
            return np.stack([l.mean((0, 1)) for l in (surf, vol)])

        unit = measure_passes("full")
        assert (unit > .02).all()
        for name, t, r, c in [
            ("half", .5, 1., (1., 1., 1.)),
            ("tint", 1., 1., (.3, .4, .6)),
            ("nospec", 1., 0., (1., 1., 1.)),
            ("black", 0., 1., (1., 1., 1.)),
        ]:
            ratio = measure_passes(name, t, r, c) / unit
            exp = (t * np.array(c))**(1 if hide else 2)
            np.testing.assert_allclose(ratio, np.broadcast_to(exp, ratio.shape),
                                       rtol=.025, atol=.001, err_msg=name)


def run(args):
    args.out = (args.out or Path(tempfile.mkdtemp(prefix="psycles-pxr-"))).resolve()
    args.renderer = args.renderer.resolve(strict=True)
    # The emitter cards have their own specular response. Keep this
    # one-scatter control free of NEE through the thin shadow material.
    observed = {}
    for name, params in [
        ("glass", {}),
        ("grazing", dict(angle=55.)),
        ("noR", dict(reflection=0.)),
        ("partialT", dict(refraction=.25)),
        ("tint", dict(tint=(1., .36, .16))),
        ("ocean", dict(diffuse_t=.4)),
        ("oceanGrazing", dict(angle=55., diffuse_t=.4)),
        ("off", dict(diffuse_t=.4, double=False)),
        ("front", dict(refraction=0., reflection=0., gain=.65)),
        ("partialSheet", dict(refraction=.25, diffuse_t=.4)),
        ("sheet", dict(refraction=0., reflection=0., gain=.65, diffuse_t=.4)),
        ("sheetOff", dict(refraction=0., reflection=0., gain=.65, diffuse_t=.4, double=False)),
        ("onlyT", dict(refraction=0., reflection=0., diffuse_t=.4)),
        ("gamma", dict(refraction=0., reflection=0., diffuse_t=.4, gamma=1.)),
        ("T0", dict(refraction=0., reflection=1.)),
        ("zero", dict(refraction=0., reflection=0.)),
    ]:
        observed[name] = measure(args, name, **params)

    # For an uncoated air-glass interface the red emitter can contribute
    # only through F and the cyan emitter through (1-F). A diffuse sheet
    # integrates each nearly hemispherical emitter to its own albedo.
    def glass(theta):
        i = np.radians(theta)
        ci = np.cos(i)
        ct = np.sqrt(1. - (np.sin(i) / 1.33)**2)
        rs = ((ci - 1.33 * ct) / (ci + 1.33 * ct))**2
        rp = ((1.33 * ci - ct) / (1.33 * ci + ct))**2
        f = .5 * (rs + rp)
        return np.array([f, 1.-f, 1.-f])

    unit = glass(0.)
    ocean55 = glass(55.)
    through = .4 * np.array([0., .9, .64])**2.2
    expected = dict(glass=unit, grazing=ocean55, noR=unit * [0, 1, 1],
                    partialT=unit * [1, .25, .25], partialSheet=unit * [1, .25, .25] + (1. - unit[0]) * through,
                    tint=unit * [1., .36, .16],
                    ocean=unit * [1., 1./1.4, 1./1.4] + (unit[1] / 1.4) * through,
                    oceanGrazing=ocean55 * [1., 1./1.4, 1./1.4] + (ocean55[1] / 1.4) * through,
                    off=unit, front=[.65, 0, 0],
                    sheet=through+[.65, 0, 0], sheetOff=[.65, 0, 0],
                    onlyT=through, gamma=.4*np.array([0., .9, .64]),
                    T0=unit * [1, 0, 0], zero=np.zeros(3))
    for label, target in expected.items():
        np.testing.assert_allclose(observed[label], target, rtol=.012, atol=.002, err_msg=label)
    np.testing.assert_allclose(observed["noR"][0], 0, atol=2.e-5)
    np.testing.assert_allclose(observed["off"], observed["glass"], atol=.002)
    np.testing.assert_allclose(observed["sheetOff"], observed["front"], atol=.002)
    check_transfer(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())
