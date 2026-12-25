"""Linear EXR and energy checks for progressive interface and volume caustics."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import OpenImageIO as oiio

from test_usd_opaque_reflection import read_rgb
from test_usd_sppm import fixture, plane


def layer(image, name):
    img = oiio.ImageInput.open(str(image))
    channels = list(img.spec().channelnames)
    data = img.read_image(format=oiio.FLOAT)
    img.close()
    a = data[..., [channels.index(f"ViewLayer.{name}.{c}") for c in "RGB"]]
    assert np.isfinite(a).all()
    return a.astype(np.float64)


def scene(*, albedo=.8, medium=.1, second=False, both=False, blocker=False, ordinary=False,
          reject=False, bed=True, front=True, **kwargs):
    text = fixture(frontal=front, medium_z=medium, unlinked=ordinary, reject=reject, **kwargs)
    text = text.replace("diffuseColor = (0,0,0)", f"diffuseColor = ({albedo},{albedo},{albedo})")
    if not bed:
        text = text.replace(plane("Bed", "Sand", 0, -10, 10), "")
    if second:
        text += plane("Exit", "Glass", .025 if both else 1.15, -5, 5).replace(
            "faceVertexIndices = [0, 2, 3, 1]", "faceVertexIndices = [1, 3, 2, 0]")
    if blocker:
        text += plane("Stop", "Sand", 1.14, -8, 8, hidden=True)
    return text


def render(args, name, *, text=None, volume=True, regular=False, mode="none", photons=65539,
           spp=12, width=96, batch=0, volume_depth=3, radius=.17, casters="Interface",
           receiver="Bed", surface_radius=.095, extra=(), standalone=False, **options):
    folder = args.out / name
    folder.mkdir(parents=True)
    w, h = width, width // 2
    usd, exr = folder / "scene.usda", folder / "combined.exr"
    usd.write_text(text or scene(ordinary=regular, **options), encoding="utf-8")
    cmd = [str(args.renderer), "--usd", str(usd), "--camera", "/Camera",
           "--backend", args.backend, "--device-index", str(args.device),
           "--scheduler", args.scheduler, "--material-purpose", "full",
           "--width", str(w), "--height", str(h), "--seed", "1", "--spp", str(spp),
           "--wavefront-frame-capacity", "32768", "--max-bounces", "10",
           "--no-refractive-caustics", "--no-reflective-caustics",
           "--out-exr", str(exr), "--spectral-mode", mode, "--include-volumes",
           "--volume-bounces", str(volume_depth),
           "--integrator" if standalone else "--caustics-method", "sppm",
           "--caustics-casters", casters, "--sppm-photons", str(photons),
           "--sppm-radius", str(surface_radius), "--sppm-stats", "--sppm-pass"]
    if receiver:
        cmd += ["--caustics-receivers", receiver]
    if volume:
        cmd += ["--sppm-volume-pass", "--sppm-volume-radius", str(radius)]
    if batch:
        cmd += ["--progress-spp", str(batch)]
    cmd += ["--caustics-lights" if regular else "--photon-only-lights", "Sun", *extra]
    path = folder / "render.log"
    with path.open("wb") as log:
        print(name, flush=True)
        subprocess.run(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, PSYCLES_SAMPLE_AUDIT="1"), check=True)
    log = path.read_text(errors="replace")
    assert f"expected={spp} pixels={w*h} mismatched=0 missing=0 extra=0" in log, name
    rgb = read_rgb(exr, (h, w)).astype(np.float64)
    surf = layer(exr, "SPPM")
    vol = layer(exr, "SPPMVolume") if volume else np.zeros_like(rgb)
    if volume:
        rows = re.findall(r"SPPM volume iteration=(\d+) emitted=(\d+) through=(\d+) in_medium=(\d+) "
                          r"photons=(\d+) attenuated=(\d+) visible_points=(\d+) nonempty=(\d+) "
                          r"merged=(\d+) replays=(\d+)", log)
        assert len(rows) == spp, (name, rows[-3:])
        for i, row in enumerate(rows):
            step, sent, through, medium, stored, att, points, hits, used, retry = map(int, row)
            assert step == i and sent == photons and att <= stored <= medium <= through <= sent, row
            assert hits <= points and hits <= used, row
    if not regular:
        np.testing.assert_allclose(rgb, surf + vol, atol=3e-5, rtol=3e-5)
    print(name, 'combined', rgb.mean((0,1)), 'surface', surf.mean(), 'volume', vol.mean(),
          'residual', np.mean(np.abs(rgb-surf-vol)), flush=True)
    return rgb, surf, vol, log


def prism(abbe=0.,roughness=.001,anisotropy=0.):
    text = fixture(frontal=True)
    mat = f'''def Material "Glass" {{
    token outputs:surface.connect = </Glass/S.outputs:out>
    def Shader "S" {{
        uniform token info:id = "ND_open_pbr_surface_surfaceshader"
        float inputs:specular_ior = 1.5
        float inputs:transmission_weight = 1
        color3f inputs:transmission_color = (1,1,1)
        float inputs:specular_roughness = {roughness}
        float inputs:specular_anisotropy = {anisotropy}
        float inputs:transmission_dispersion_abbe_number = {abbe}
        token outputs:out
    }}
}}
'''
    text=text[:text.index('def Material "Glass"')]+mat+text[text.index('def DistantLight "Sun"'):]
    text=text[:text.index('def Mesh "Interface"')]+plane("Interface","Glass",1.5,-.07,.07,hidden=True)
    assert '(-0.07, -10, 1.5)' in text
    return text.replace('(-0.07, -10, 1.5), (-0.07, 10, 1.5), (0.07, -10, 1.5), (0.07, 10, 1.5)',
                        '(-0.07,-1.2,1.6),(-0.07,1.2,1.6),(0.07,-1.2,1.4),(0.07,1.2,1.4)')


def measure_prism(args,name,mode,abbe,roughness=.001,anisotropy=0.,spp=96):
    width=256
    _, surf, _, _ = render(args,name,text=prism(abbe,roughness,anisotropy),
        volume=False,mode=mode,spp=spp,width=width, photons=16397, surface_radius=.024)
    profile=surf.mean(axis=0)
    xx=(np.arange(width)+.5-width/2)*5*36/(52*width)
    assert np.all(profile.sum(axis=0) > 0)
    mu=(xx[:,None]*profile).sum(axis=0)/profile.sum(axis=0)
    std=np.sqrt((((xx[:,None]-mu)**2)*profile).sum(axis=0)/profile.sum(axis=0))
    print(name,'center',mu,'std',std,flush=True)
    return mu,std,profile


def screen(height):
    screen = '''def Material "Screen" {
    token outputs:surface.connect = </Screen/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0,0,0)
        token inputs:opacityMode = "presence"
        float inputs:opacity = 0.5
        token outputs:surface
    }
}
'''
    return screen + plane('Attenuator', 'Screen', height, -8, 8, hidden=True)


def check_vdb(args, fog):
    # --vdb-dir can be generated by an independent system OpenVDB installation.
    # Its coordinates are deliberately nonzero on all three axes.
    for label in ("uniform", "steps", "sparse"):
        file = (args.vdb_dir / (label + ".vdb")).resolve(strict=True)
        text = scene().split('def Mesh "Cell"')[0].replace('float inputs:densityFloat = 0.5',
            'string inputs:densityFloatPrimVar = "density"') + '''def Volume "Cell" (prepend apiSchemas = ["MaterialBindingAPI"]) {
  rel material:binding = </Mist>
  custom rel field:density = </Cell/density>
  def OpenVDBAsset "density" {
    token fieldDataType = "float"
    token fieldName = "density"
    asset filePath = @FILE@
  }
}
'''.replace('FILE',file.as_posix())
        _, surface, volume, log = render(
            args, label, text=text, volume_depth=0, spp=48, extra=("--volume-grid-max-dim", "0"))
        assert "dims=(128,16,128)" in log
        assert "bounds=[(-4,-1.1,-4)..(4,-0.1,4)]" in log
        if label == "uniform":
            # A scale/translation swap suppresses nearly the entire caustic.
            np.testing.assert_allclose([surface.mean(), volume.mean()], fog, rtol=.045)
        elif label == "steps":
            # Both the camera and the photon cross 1 m of density .15 or .85.
            # Ignore the transition band and oblique edges.
            west, east = np.s_[:, 8:32], np.s_[:, 64:88]
            np.testing.assert_allclose(surface[east].mean() / surface[west].mean(),
                                       math.exp(-2 * (.85 - .15)), rtol=.08)
            assert volume[east].mean() > 1.55 * volume[west].mean()
        else:
            # The central stripe is empty. Indirect paths may still see the sides.
            assert volume.mean() < .23 * fog[1] and surface.mean() > 2.3 * fog[0]


def check_dispersion(args):
    # The prism slope, IOR and camera never change. Decreasing Abbe number
    # bends blue more than red and must conserve integrated power.
    centers = []
    for mode in ("xyz3", "hero4"):
        flat, width, energy = measure_prism(args, mode + "_flat", mode, 0)
        mu, _, dispersed = measure_prism(args, mode + "_dispersion", mode, 12)
        _, spread, rough = measure_prism(args, mode + "_rough", mode, 12, .2, .7)
        assert np.ptp(flat) < .002 and abs(flat.mean() + .603) < .006
        assert mu[0] > mu[1] > mu[2] and .035 < mu[0] - mu[2] < .055
        assert spread.mean() > 1.35 * width.mean()
        np.testing.assert_allclose([dispersed.sum(), rough.sum()], energy.sum(), rtol=.05)
        centers.append(mu)
    np.testing.assert_allclose(centers[0], centers[1], atol=.003)


def check_nested(args):
    # The side faces are deliberately coplanar. The inner pair shares
    # one BSDF. Visiting just the first primitive at each probe distance
    # or merging these objects corrupts the medium membership.
    whole = scene()
    prefix, outer = whole.split('def Material "Mist"', 1)
    outer = 'def Material "Mist"' + outer

    def slab(offset, extent, name):
        layer = outer.replace('Mist', name + 'Mist').replace('Cell', name + 'Cell')
        layer = layer.replace('densityFloat = 0.5', 'densityFloat = 0.25')
        layer = layer.replace('translate = (0,0,0.1)', f'translate = (0,0,{offset})')
        return layer.replace(',1)', f',{extent})')

    core = slab(.2, .8, 'Core')
    inner = slab(.3, .6, 'Inner')
    opts = dict(volume_depth=0, spp=48)
    base = render(args, 'single', text=whole, **opts)
    ref = render(args, 'stack', text=whole + core + inner, **opts)
    # A round trip through both additional slabs. Small deviations
    # from normal incidence come from the finite sun and camera FOV.
    np.testing.assert_allclose(ref[1].mean() / base[1].mean(),
                               math.exp(-2 * .25 * (.8 + .6)), rtol=.02)
    assert ref[2].mean() > .75 * base[2].mean()
    rev = render(args, "stack_reversed", text=prefix + inner + core + outer, **opts)
    tol = dict(atol=1.e-5, rtol=1.e-4)
    for a, b in zip(ref[:3], rev[:3]):
        np.testing.assert_allclose(a, b, **tol)

    # World and instance-space traversal can put the last photon just
    # inside or outside a hard gather radius. Preserve the order check
    # above and verify every such change using measured shell samples.
    stage = whole + core + inner
    separate = render(args, "stack_unmerged", text=stage, extra=("--no-merge",), **opts)
    for a, b in zip(ref[:3], separate[:3]):
        np.testing.assert_allclose(a.mean((0, 1)), b.mean((0, 1)), rtol=2.e-4)
    if all(np.allclose(a, b, **tol) for a, b in zip(ref[:3], separate[:3])):
        return
    # No change to medium membership, storage, or camera visibility.
    def counters(log):
        return re.findall(r"\b(through|in_medium|photons|attenuated|receiver_hits|visible_points)=(\d+)", log)
    assert counters(ref[3]) and counters(ref[3]) == counters(separate[3])
    supported = [np.isclose(a, b, **tol) for a, b in zip(ref[1:3], separate[1:3])]
    for label, scale in (("inner", .99995), ("outer", 1.00005)):
        shell = render(args, "shell_" + label, text=stage, radius=.17 * scale,
                       surface_radius=.095 * scale, **opts)
        # Undo the disk or ball normalization. The photon set is fixed.
        for i, valid in enumerate(supported):
            valid |= np.isclose(shell[i + 1] * scale ** (2 + i), separate[i + 1], **tol)
    for valid in supported:
        np.testing.assert_array_equal(valid, True)


def check_phase(args):
    # Central pixels look along the sunlight, so backscatter has cos=-1.
    # Henyey-Greenstein relative to isotropic is (1-g)/(1+g)^2.
    for g in (0., .5, -.5):
        text = scene(bed=False).replace(
            'float inputs:densityFloat', f'float inputs:anisotropy = {g}\n        float inputs:densityFloat')
        v = render(args, f'phase{g}', text=text, receiver='', spp=48,
                   volume_depth=0, radius=.12)[2]
        center = v[18:30, 36:60, :].mean()
        if g == 0:
            isotropic = center
        else:
            np.testing.assert_allclose(center / isotropic, (1 - g) / (1 + g)**2, rtol=.035)


def run(args):
    args.out = (args.out or Path(tempfile.mkdtemp(prefix="psycles-track-"))).resolve()
    args.renderer = args.renderer.resolve(strict=True)
    if args.group in ("all", "transport", "vdb"):
        _, bed, fog, _ = render(args, "homogeneous", volume_depth=0, spp=48)
        if args.vdb_dir is not None:
            check_vdb(args, [bed.mean(), fog.mean()])
        elif args.group == "vdb":
            raise ValueError("--group vdb needs --vdb-dir")
        else:
            print("No --vdb-dir supplied, heterogeneous cases skipped", flush=True)
    if args.group in ("all", "transport"):
        # A separate map and random stream prevent volume scheduling from
        # perturbing the surface solution, even with different batch boundaries.
        _, flat, _, _ = render(args, "surface_only", volume=False, volume_depth=0, spp=48)
        np.testing.assert_allclose(bed, flat, rtol=8e-5, atol=8e-6)
        _, batched, batched_vol, _ = render(args, "batch", volume_depth=0, spp=48, batch=7)
        np.testing.assert_allclose(batched, bed, rtol=8e-5, atol=8e-6)
        np.testing.assert_allclose(batched_vol, fog, rtol=8e-5, atol=8e-6)
        _, absorbing, dark, _ = render(args, "absorption", albedo=0, spp=24)
        assert .22 < absorbing.mean() < .27
        np.testing.assert_array_equal(dark, 0.)
        for tag, opts in [("unlinked", dict(reject=True)), ("opaque", dict(blocker=True))]:
            image, _, _, _ = render(args, tag, **opts)
            np.testing.assert_array_equal(image, 0.)
        for tag, height, ratio in [("incident", 1.35, .5), ("outgoing", 1.14, .25)]:
            _, s, v, _ = render(args, tag, text=scene() + screen(height), volume_depth=0, spp=32)
            np.testing.assert_allclose([s.mean() / bed.mean(), v.mean() / fog.mean()], ratio, rtol=.04)
        _, s, v, _ = render(args, "interrupted", volume_depth=0, spp=32,
                            text=scene() + plane("Stop", "Sand", .6, -8, 8, hidden=True))
        np.testing.assert_array_equal(s, 0.)
        assert .2 * fog.mean() < v.mean() < .95 * fog.mean()
        for between in (True, False):
            _, s, v, log = render(args, "between" if between else "slab", second=True,
                                  both=between, casters="Interface,Exit", spp=20)
            rows = re.findall(r"reflection_paths=(\d+) multiple_interfaces=(\d+) volume_multiple=(\d+)", log)
            reflected, multiple, v_multiple = np.array(rows, dtype=np.int64).sum(axis=0)
            assert len(rows) == 20 and min(reflected, multiple) > 0
            assert s.mean() > .15 and v.mean() > .045
            if not between:
                assert v_multiple > 0
        # Two interfaces on each subpath. Reducing the transmission limit
        # to two must exclude this connection even if each half fits alone.
        image, _, _, _ = render(args, "limit", second=True, casters="Interface,Exit",
                                volume_depth=0, extra=("--transmission-bounces", "2"))
        np.testing.assert_array_equal(image, 0.)
        _, _, indirect, _ = render(args, "all_scattering_orders", spp=32)
        assert indirect.mean() > 1.35 * fog.mean()

    if args.group in ("all", "stack"):
        check_nested(args)
        check_phase(args)
    if args.group in ("all", "energy"):
        # Normal incidence, no floor, isotropic phase. The integrand is
        # T_glass^2 * E/(4*pi) * albedo*sigma_t*exp(-2*sigma_t*z).
        # The CLI's zero additional bounces leaves the first event active.
        t = 1 - ((1.33 - 1) / (1.33 + 1)) ** 2
        target = .8 * 50000 * math.sin(math.radians(.53 / 2)) ** 2 / 8 * t**2 * (1 - math.exp(-1))
        opts = dict(bed=False, receiver="", volume_depth=0, width=112, spp=64, photons=131101)
        narrow = render(args, "narrow", radius=.065, **opts)[2]
        wide = render(args, "wide", radius=.30, **opts)[2]
        np.testing.assert_allclose(narrow.mean(), target, rtol=.035)
        assert abs(narrow.mean() - target) < abs(wide.mean() - target)
        # Ordinary NEE must not also count the caster-skipping shadow.
        combined, _, ordinary, _ = render(args, "ordinary", regular=True, radius=.065, **opts)
        np.testing.assert_allclose(combined, ordinary, atol=1.e-5, rtol=1.e-5)
        np.testing.assert_allclose(ordinary, narrow, atol=1.e-5, rtol=1.e-5)
        for mode in ("xyz3", "hero4"):
            _, _, spec, _ = render(args, mode, mode=mode, volume_depth=0, bed=False,
                                    receiver="", spp=48)
            np.testing.assert_allclose(spec.mean(), target, rtol=.065)
    if args.group in ("all", "spectral"):
        check_dispersion(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--vdb-dir", type=Path)
    parser.add_argument("--group", default="all", choices=("all", "transport", "energy", "spectral", "vdb", "stack"))
    run(parser.parse_args())
