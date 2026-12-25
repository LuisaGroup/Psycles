"""Three engraved dials on a bench at a known inclination to the sensor.

The engraved faces are at world y=0. Set the thin lens tilt and extension
analytically, then render identical stages with and without lens rotation.
Lengths in this generator are in metres.
"""

import argparse
import json
from math import asin, ceil, cos, degrees, pi, radians, sin, tan
from pathlib import Path
import numpy as np

from studio import Studio, X, Y, Z, camera, palette, star, stripe, unit

DIALS = ((-0.075, -0.203), (0.049, -0.005), (-0.035, 0.133))


def design(beta=radians(28.0), h=0.375, f=0.050):
    """For a lens vertex at height h, choose sin(alpha)=f*cos(beta)/h.

    A surface point in lens-centred coordinates satisfies
    Y=Z*tan(beta)-h/cos(beta). The conjugate plane is
    -sin(alpha)*Y + (cos(alpha)-f/v)*Z=f. Match both coefficients.
    """
    if not 0.0 < beta < pi / 2 or not h > f > 0.0:
        raise ValueError("Invalid camera elevation, vertex height or focal length")
    angle = asin(f * cos(beta) / h)
    v = f / (cos(angle) - sin(angle) * tan(beta))
    if not f < v < 2 * f:
        raise ValueError("Choose a focal length appropriate for the scene")
    focus = f * v / (v - f)
    vertex = np.array([0.0, h, h / tan(beta)])
    back = np.array([0.0, sin(beta), cos(beta)])
    eye = vertex + v * back
    targets = []
    for x, z in DIALS:
        q = np.array([x, -z * sin(beta), h / sin(beta) - z * cos(beta)])
        film = -v * q / q[2]
        conjugate = -f * film / (-np.dot([0.0, -sin(angle), cos(angle)], film) - f)
        if not np.allclose(q, conjugate, atol=1.0e-11, rtol=0):
            raise ArithmeticError("The target is outside the conjugate plane")
        uv = [0.5 - film[0] / 0.024, 0.5 + film[1] / 0.016]
        targets.append(
            dict(
                world_m=[x, 0.0, z],
                sensor_mm=(1000 * film[:2]).tolist(),
                raster=uv,
                axial_m=float(q[2]),
                width=0.058 * v / (q[2] * 0.024),
            )
        )
    return dict(
        angle_x_deg=degrees(angle),
        focal_m=f,
        v_m=v,
        focus_m=focus,
        vertex=vertex.tolist(),
        eye=eye.tolist(),
        beta_deg=degrees(beta),
        targets=targets,
    )


def dial(g, x, z, material, phase):
    # The small relief of the etching stays below 0.1 mm.
    p = x * X + z * Z
    g.rod("Tarnish", p - 0.014 * Y, p - 0.001 * Y, 0.0545, 128)
    g.rod(material, p - 0.0009 * Y, p - 0.00005 * Y, 0.0525, 128)
    g.bezel("Alloy", p - 0.0011 * Y, Y, 0.053, 0.00185, 0.0041)
    for y, r, w in [(-0.010, 0.0546, 0.00053), (-0.007, 0.0547, 0.00053), (0.001, 0.0525, 0.00043)]:
        g.ring("Bright", p + y * Y, Y, r, w)
    for i in range(88):
        a = 2 * pi * i / 88.0
        d = cos(a) * X - sin(a) * Z
        g.rod("Alloy", p + 0.0546 * d - 0.010 * Y, p + 0.0546 * d - 0.007 * Y, 0.00057, 7)
    for i in range(120):
        a = 2 * pi * i / 120.0
        size = 0.006 if i % 10 == 0 else 0.004 if i % 5 == 0 else 0.0019
        stripe(g, "Pearl", p, X, -Z, 0.0495 - 0.5 * size, size, 0.00055 if i % 5 else 0.0008, a)
    for r in [0.031, 0.041, 0.050]:
        g.ring("Alloy", p, Y, r, 0.00029, 112, 6)
    for i in range(12):
        a = (i + phase) * pi / 6
        d = cos(a) * X - sin(a) * Z
        star(g, "Rose" if i % 3 == 0 else "Pearl", p + 0.036 * d, X, -Z, 0.004 if i % 3 == 0 else 0.00245)
    # A radial contrast target with 36 black/white cycles.
    for i in range(72):
        u, v = (i + phase) * pi / 36.0, (i + 1 + phase) * pi / 36.0
        g.tri(
            "Coal" if i % 2 else "Pearl",
            p,
            p + 0.029 * (cos(u) * X - sin(u) * Z),
            p + 0.029 * (cos(v) * X - sin(v) * Z),
        )
    g.rod("Alloy", p + 0.00001 * Y, p + 0.00016 * Y, 0.0032, 32)
    g.sphere("Garnet", p + 0.0001 * Y, 0.00245, 12)


def emit(folder):
    config = design()
    g = Studio()
    palette(g)
    for name, rgb in [
        ("Pearl", (0.83, 0.73, 0.52)),
        ("Coal", (0.008, 0.009, 0.011)),
        ("Rose", (0.72, 0.19, 0.035)),
        ("Wine", (0.13, 0.012, 0.021)),
        ("Teal", (0.006, 0.081, 0.094)),
        ("Lapis", (0.022, 0.036, 0.105)),
        ("Linen", (0.031, 0.052, 0.042)),
        ("Seam", (0.222, 0.132, 0.054)),
    ]:
        g.material(name, rgb, 0.45)
    g.box("Linen", (0, -0.028, 0), (2, 0.028, 2))
    for j, ((x, z), ink) in enumerate(zip(DIALS, ["Lapis", "Wine", "Teal"])):
        dial(g, x, z, ink, j * 0.35)
    for sign in [-1, 1]:
        for t in [0.125, 0.133]:
            g.panel("Seam", sign * t * X - 0.01392 * Y, 0.00024 * X, -0.50 * Z)
        for i in range(164):
            g.panel(
                "Seam", sign * 0.129 * X - 0.01391 * Y + (0.25 - 0.005 * i) * Z, 0.00132 * X, -0.00029 * Z
            )
    # A graticule and graduated scales mark depth in the unwarped model.
    for i in range(-5, 6):
        g.panel("Seam", i * 0.020 * X - 0.01388 * Y, 0.000098 * X, -0.39 * Z)
    for i in range(-12, 18):
        g.panel("Seam", -i * 0.020 * Z - 0.01386 * Y, 0.11 * X, -0.000093 * Z)
    for x, z, a in [(-0.054, -0.036, 0.19), (0.041, -0.151, -0.23), (0.068, 0.102, 0.33)]:
        d = cos(a) * X - sin(a) * Z
        v = -sin(a) * X - cos(a) * Z
        c = x * X + z * Z - 0.01380 * Y
        for j in range(7):
            g.ring("Seam", c, Y, 0.0032 * (j + 1), 0.00012, 84, 5)
        for j in range(8):
            stripe(g, "Seam", c + 0.00013 * Y, d, v, 0.014, 0.015, 0.00036, pi * j / 4.0)
        star(g, "Bright", c + 0.00026 * Y, d, v, 0.014)
    a = np.array([-0.121, -0.0105, 0.159])
    axis = unit(-0.32 * Z + 0.17 * X)
    g.rod("Bakelite", a, a + 0.126 * axis, 0.0034, 28)
    g.rod("Copper", a + 0.126 * axis, a + 0.141 * axis, 0.0017, 16)
    for t in [0.0, 0.006, 0.088, 0.116, 0.122]:
        g.rod("Bright", a + t * axis, a + (t + 0.0015) * axis, 0.00362, 28)
    g.rectlight((-0.272, 0.35, 0.18), (0.0, 0.0, 0.0), 0.30, 0.55, (1.0, 0.735, 0.482), 32.0)
    g.rectlight((0.28, 0.44, -0.22), (0.0, 0.0, 0.0), 0.15, 0.52, (0.43, 0.61, 1.0), 65.0)
    g.rectlight((0.14, 0.55, 0.26), (0.0, 0.0, 0.0), 0.42, 0.38, (1.0, 0.86, 0.72), 9.0)
    folder.mkdir(parents=True)
    stage = folder / "dials.usda"
    g.save(stage)
    for name, rotation in [("Level", 0.0), ("Incline", config["angle_x_deg"])]:
        lens = folder / (name + ".lensx")
        lens.write_text(
            "psycles-optics 1 wavefront\nthin 50 20 20\n" + f"pose 0 0 {rotation:.12g} 0\n",
            encoding="utf8",
        )
        path = folder / (name + ".usda")
        camera(path, stage, lens, config["eye"], [0.0, 0.0, 0.0], 50.0, config["focus_m"], 20.0)
        data = path.read_text(encoding="utf8").replace(lens.resolve().as_posix(), "./" + lens.name)
        path.write_text(data, encoding="utf8")
    (folder / "dials.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    return config


def modulation(image, config):
    """Contrast of the 36-cycle patterns in a linear, undistorted render.

    Chief rays through a common thin lens centre give the same
    projection for either lens tilt. Compare in the engraved coordinates
    to avoid treating perspective changes as changes of angular frequency.
    """
    h, w, c = image.shape
    if c != 3 or 2 * w != 3 * h or w < 360 or not np.isfinite(image).all():
        raise ValueError("Use a finite 3:2 linear RGB image at least 360 pixels wide")
    beta = radians(config["beta_deg"])
    arm = config["vertex"][1] / sin(beta)
    t = config["v_m"]

    def intercept(x, y):
        fx = 0.024 * ((x + 0.5) / w - 0.5)
        fy = 0.016 * ((y + 0.5) / h - 0.5)
        # S=(-fx,fy,-v). The central ray is proportional to -S.
        m = arm / (t + fy / tan(beta))
        return fx * m, fy * m / sin(beta)

    result = []
    for i, target in enumerate(config["targets"]):
        x, _, z = target["world_m"]
        u, v = target["raster"]
        # Include the complete annulus and reject background and engravings.
        margin = ceil(0.72 * w * target["width"]) + 4
        a, b = int(u * w), int(v * h)
        sy = slice(max(0, b - margin), min(h, b + margin + 1))
        sx = slice(max(0, a - margin), min(w, a + margin + 1))
        grid = np.mgrid[sy, sx]
        px, pz = intercept(grid[1], grid[0])
        dx, dz = px - x, pz - z
        radius = np.hypot(dx, dz)
        keep = (radius > 0.014) & (radius < 0.026)
        if keep.sum() < 128:
            raise ValueError("Not enough detector samples across the target")
        theta = np.arctan2(-dz[keep], dx[keep])
        # Fit the aligned fundamental together with a local illumination
        # gradient and quadrature term. The fit retains the sign of contrast.
        phase = 36.0 * theta - i * 0.35 * pi
        cols = np.column_stack(
            [np.ones_like(theta), dx[keep] / 0.026, dz[keep] / 0.026, np.sin(phase), np.cos(phase)]
        )
        luma = image[sy, sx][keep] @ [0.212639, 0.715169, 0.072192]
        coef, _, rank, _ = np.linalg.lstsq(cols, luma, rcond=None)
        if rank != 5 or not coef[0] > 0:
            raise ValueError("Target is unlit or incompletely sampled")
        result.append(
            dict(
                pixels=int(keep.sum()),
                mean_y=float(coef[0]),
                in_phase=float(coef[3] * pi / (4 * coef[0])),
                quadrature=float(coef[4] * pi / (4 * coef[0])),
                radial_rms=float(np.mean((luma - cols @ coef) ** 2) ** 0.5),
            )
        )
    return result


def read_frame(path):
    """Extract scene-linear Combined RGB from a Psycles film."""
    import OpenImageIO as oi

    frame = oi.ImageInput.open(str(path))
    if not frame:
        raise OSError(path)
    try:
        labels = list(frame.spec().channelnames)
        ids = [labels.index("ViewLayer.Combined." + k) for k in "RGB"]
        return frame.read_image("float")[:, :, ids]
    finally:
        frame.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--measure",
        nargs=2,
        type=Path,
        metavar=("LEVEL_EXR", "INCLINE_EXR"),
        help="Measure existing films using the generated dials.json",
    )
    args = parser.parse_args()
    if args.measure:
        meta = json.loads((args.folder / "dials.json").read_text(encoding="utf8"))
        answer = {}
        extent = None
        for label, path in zip(["Level", "Incline"], args.measure):
            image = read_frame(path)
            if extent is not None and extent != image.shape:
                raise ValueError("Use identical raster sizes for the two films")
            extent = image.shape
            answer[label] = modulation(image, meta)
        print(json.dumps(answer, indent=2, allow_nan=False))
    else:
        print(json.dumps(emit(args.folder), indent=2, allow_nan=False))
