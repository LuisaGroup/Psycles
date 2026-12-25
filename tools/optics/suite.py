"""Self-contained USD experiments for the native spectral optical cameras.

Each directory is relocatable. Move the complete directory including the
lens files. Deliberately strong aberrations are labeled as studies.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

import studio
import targets


LENSES = {"Cove28": 28, "Orchard50": 50, "Linden85": 85}
SPECTRAL = {
    "base": "",
    "hex": "blades 6 0\n",
    "seven": "blades 7 12\n",
    "tilt": "pose 0 0 0 3\n",
    "shift": "pose 0 4 0 0\n",
    "barrel": "projection -0.13 0.022\n",
    "coma": """mode 3 1 1 1 1320 0 0 0
mode 3 -1 1 -1 1320 0 0 0
""",
    "spherical": "mode 4 0 0 0 2300 0 0 0\n",
    "axial": "mode 2 0 0 0 0 7400 -1180 0\n",
    "lateral": """mode 1 1 1 1 0 3600 0 0
mode 1 -1 1 -1 0 3600 0 0
""",
    "astigmatic": """mode 2 2 2 2 1480 0 0 0
mode 2 -2 2 -2 1480 0 0 0
""",
    "curvature": """mode 2 0 0 0 2200 0 0 0
mode 2 0 2 0 1270.17059 0 0 0
""",
    # A softer study with wavelength and focus terms.
    "portrait": """blades 9 4
mode 4 0 0 0 -535 0 0 112
mode 3 1 1 1 360 0 0 0
mode 3 -1 1 -1 360 0 0 0
mode 2 0 0 0 0 1230 -90 0
mode 2 2 2 2 185 0 0 0
mode 2 -2 2 -2 185 0 0 0
mode 1 1 1 1 0 196 0 0
mode 1 -1 1 -1 0 196 0 0
""",
}


def variant(
    source, target, *, film="pair", transport="direct", pose="", blade="", offset=False, spherical=False
):
    lines = []
    for line in source.read_text(encoding="utf8").splitlines():
        words = line.split()
        if not words or words[0] == "#":
            continue
        if words[0] == "transport":
            line = "transport " + transport
        if words[0] == "coating" and film == "bare":
            continue
        if words[0] == "coating" and film == "single":
            line = f"coating {words[1]} 1 1.38 0 99.63768"
        if words[0] == "coating" and film == "absorbing":
            line = f"coating {words[1]} 1 1.46 0.024 90.0"
        if words[0] in ("asphere", "sphere"):
            if film == "bare":
                words[5] = "-"
            if words[0] == "asphere" and spherical:
                words = ["sphere", *words[1:6]]
            if offset and words[1] == "29.45":
                lines.append("group 29.45 0.16 -0.07 0.10 0.06")
            line = " ".join(words)
        lines.append(line)
    if pose:
        lines.append("pose " + pose)
    if blade:
        lines.append("blades " + blade)
    with target.open("x", encoding="utf8") as out:
        out.write("\n".join(lines) + "\n")


def ramp():
    """Three gratings lie at the exact thin-lens 3 degree tilt conjugates."""
    b = targets.Board()
    v = 2000 / 39
    for x in (8.0, 0.0, -8.0):
        a = np.radians(3.0)
        k = 50.0 / (v * np.cos(a) - x * np.sin(a) - 50.0)
        X, Z = -x * k * 0.001, (1 + k) * v * 0.001
        w = Z * 0.109
        targets.dial(b, X, 0, Z, w)
        for j in (-1, 1):
            for h in range(17):
                c = (0.031, 0.07, 0.12) if h % 2 else (0.44, 1.71, 3.82)
                b.rect(c, X + (h - 8) * w * 0.057, j * 0.91 * w, Z, w * 0.057, w * 0.64)
    b.rect((0.012, 0.021, 0.064), 0, 0, 4.0, 4.0, 3.0)
    return b


def lights():
    """Bright extended emitters for a stray-light stress test."""
    b = targets.Board()
    b.rect((0.00045, 0.00056, 0.00088), 0, 0, 2.9, 4.0, 3.0)
    for j in range(-8, 9):
        b.rect((0.007, 0.009, 0.016), 0.062 * j, 0, 2.72, 0.0011, 0.825)
    for j in range(-5, 6):
        b.rect((0.007, 0.009, 0.016), 0, 0.062 * j, 2.72, 1.15, 0.0011)
    b.disk((18000.0, 8790.0, 2930.0), -0.356, 0.187, 2.3, 0.029, 100)
    b.disk((1400.0, 4390.0, 13200.0), 0.322, -0.089, 2.3, 0.019, 80)
    b.disk((184.0, 2250.0, 1360.0), 0.096, 0.204, 2.3, 0.012, 60)
    return b


def emit(folder, fits=None, tabletop=True):
    folder.mkdir(parents=True)
    lenses = Path(__file__).parent / "lenses"
    meta = {}

    def record(stage, description, **options):
        meta[stage.stem] = dict(note=description, **options)
        # Convert paths relative to the generated asset collection.
        absolute = folder.resolve().as_posix() + "/"
        text = stage.read_text(encoding="utf8").replace("@" + absolute, "@./")
        stage.write_text(text, encoding="utf8")

    def card(subject, lens, focal, study, focus=2.3, stop=None):
        stage = folder / f"{subject.stem}-{lens.stem}.usda"
        targets.eye(stage, subject, lens, focal, focus, stop, gate=(24, 16))
        record(stage, study, focus_m=focus, model=lens.name, stop_mm=stop)

    def make_board(label, b):
        name = folder / (label + ".usda")
        b.save(name)
        return name

    for name, focal in LENSES.items():
        physical = folder / (name + ".lensx")
        shutil.copyfile(lenses / physical.name, physical)
        chart = make_board(f"chart{focal}", targets.chart(focal))
        points = make_board(f"points{focal}", targets.points(focal))
        if focal == 50:
            normal = physical
            chart50, points50 = chart, points
        models = [(physical, "physical")]

        def specialize(suffix, params, label):
            lens = folder / (name + suffix + ".lensx")
            lens.write_text(physical.read_text(encoding="utf8") + "\n" + params + "\n", encoding="utf8")
            models.append((lens, label))

        specialize("Fixed", "traversal unrolled", "unrolled physical traversal")
        if name == "Orchard50":
            specialize(
                "Residual",
                "residual 1.0 35\nmode 4 0 0 0 -2300 185 0 0",
                "physical with enhanced air-side spherical OPD",
            )

        if name != "Orchard50":
            control = folder / (name + "Sphere.lensx")
            variant(physical, control, spherical=True)
            models.append((control, "aspheric terms disabled"))
        if fits is not None:
            dest = folder / (name + "Fit.lensx")
            body = (fits / physical.name).read_text(encoding="utf8")
            body = body.replace("fit " + name + ".pfit", "fit " + dest.stem + ".pfit")
            dest.write_text(body, encoding="utf8")
            shutil.copyfile(fits / physical.with_suffix(".pfit").name, dest.with_suffix(".pfit"))
            models.append((dest, "calibrated approximation"))
            specialize("Guide", f"proposal {dest.stem}.pfit", "exact with calibrated pupil proposal")
        for model, study in models:
            card(chart, model, focal, study)
            card(points, model, focal, study)

    angle = make_board("conjugates", ramp())
    lamps = make_board("beacons", lights())
    for title, properties in [
        ("Decenter", dict(offset=True)),
        ("Tilt", dict(pose="0 0 0 3")),
        ("Shift", dict(pose="0 4 0 0")),
        ("Iris", dict(blade="7 14")),
    ]:
        lens = folder / ("Orchard50" + title + ".lensx")
        variant(normal, lens, **properties)
        card(chart50, lens, 50, "physical " + title)
        card(points50, lens, 50, "physical " + title, stop=7.0 if title == "Iris" else None)
        if title == "Tilt":
            card(angle, lens, 50, "physical tilt; thin-lens target positions", focus=2.0)
    for film in ["bare", "single", "pair", "absorbing"]:
        for arm, how in [
            ("Direct", "direct"),
            ("Ghost", "ghosts 2"),
            ("Mixed", "combined 2 0.125"),
            ("Four", "ghosts 4"),
        ]:
            lens = folder / (film + arm + ".lensx")
            variant(normal, lens, film=film, transport=how)
            card(lamps, lens, 50, f"{film}, {how}")

    for tag, model in SPECTRAL.items():
        name = folder / ("Wave" + tag.title() + ".lensx")
        with name.open("x", encoding="utf8") as file:
            file.write("psycles-optics 1 wavefront\nthin 50 20 20\nwavelength 550\n" + model)
        for subject in (chart50, points50):
            card(subject, name, 50, "illustrative " + tag)
        if tag in ("base", "tilt"):
            card(angle, name, 50, "three conjugate gratings at 3 degrees", focus=2.0)

    for scene, maker, configs in [
        ("arcade", studio.architecture, ["Orchard50", "Orchard50Shift", "WaveBase", "WaveShift"]),
        (
            "lamps",
            studio.night,
            [
                "bareDirect",
                "singleDirect",
                "pairDirect",
                "pairMixed",
                "bareMixed",
                "bareGhost",
                "singleGhost",
                "pairGhost",
                "pairFour",
            ],
        ),
        (
            "orrery",
            studio.still,
            [
                "Orchard50",
                "Orchard50Fit",
                "Orchard50Guide",
                "Orchard50Residual",
                "WavePortrait",
                "bareMixed",
                "pairMixed",
                "pairGhost",
                "singleMixed",
                "bareGhost",
            ],
        ),
    ]:
        if not tabletop and scene in ("orrery", "lamps"):
            continue
        g = studio.Studio()
        p, t, d = maker(g)
        subject = folder / (scene + ".usda")
        g.save(subject)
        for label in configs:
            lens = folder / (label + ".lensx")
            if not lens.is_file():
                if label in ("Orchard50Fit", "Orchard50Guide") and fits is None:
                    continue
                raise ValueError("Missing prescription " + label)
            path = folder / (scene + "-" + label + ".usda")
            studio.camera(path, subject, lens, p, t, distance=d)
            record(path, scene, focus_m=d, model=lens.name)
            if scene == "arcade" and not label.endswith("Shift"):
                # Pitch the whole camera up as a keystone control. The shift
                # entries keep the sensor vertical and the lens axis level.
                path = folder / ("pitch-" + label + ".usda")
                studio.camera(path, subject, lens, p, np.asarray(t) + d * 0.08 * studio.Y, distance=d)
                record(path, "pitched body", focus_m=d, model=lens.name)
        if scene == "orrery":
            for view, (name, mm, eye, target, z) in studio.FRAMING.items():
                for suffix in ("", "Fit"):
                    lens = folder / (name + suffix + ".lensx")
                    if suffix and fits is None:
                        continue
                    # The close wide shot is outside the default focus bank.
                    if suffix and z < 1:
                        continue
                    path = folder / (view + "-" + lens.stem + ".usda")
                    studio.camera(path, subject, lens, eye, target, mm, z)
                    record(path, view, focus_m=z, model=lens.name)
    with (folder / "index.json").open("x", encoding="utf8") as out:
        json.dump(meta, out, indent=2)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fits", type=Path, help="Directory of the three calibrated .lensx files")
    parser.add_argument("--skip-still", action="store_true")
    args = parser.parse_args()
    result = emit(args.output, args.fits, not args.skip_still)
    print(f"{len(result)} USD entry points in {args.output}")
