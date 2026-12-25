"""CPU-only optical calibration, PSF and fallback JIT regression checks."""

from __future__ import annotations
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

try:
    import numpy as np
except ModuleNotFoundError as e:
    if e.name != "numpy":
        raise
    print("The optical calibration tests need NumPy")
    sys.exit(77)

ROOT = Path(__file__).resolve().parents[1]
OPTICS = ROOT / "tools/optics"
sys.path.insert(0, str(OPTICS))  # Local example modules are not installed.
# ruff: noqa: E402

import audit
import calibration
import diffraction
import fit
import psf
import suite
import measurements
import compare
import incline
import array_meter


def check_array():
    # A displaced spot surrounded by a ramp left the old fixed window.
    # The bright strip on the opposite edge must never enter a slice.
    width = 1056
    u, v = array_meter.nominal(-4, 3, width)
    x0, y0 = u - 45.0, v + 0.75
    y, x = np.mgrid[:704, :1056]
    pixels = 0.01 + x * 1.0e-6 + y * 4.0e-6 + np.exp(-((x + 0.5 - x0) ** 2 + (y + 0.5 - y0) ** 2) / 8.0)
    pixels[:, -20:] = 1.0e4
    q = array_meter.measure(pixels, -4, 3)
    assert q["partial_window"]
    np.testing.assert_allclose([q["x"], q["y"], q["sx"], q["sy"]], [x0, y0, 2, 2], atol=0.01, rtol=0.0)
    with np.testing.assert_raises(ValueError):
        array_meter.measure(np.zeros_like(pixels), 0, 3)
    s = array_meter.points(16384)
    centered = array_meter.oracle(0, 3, s, width)
    np.testing.assert_allclose([centered["x"], centered["y"]], [528.0, 352.0], atol=0.01, rtol=0.0)
    for j in (1, 5):
        assert centered["rms"] < array_meter.oracle(0, j, s, width)["rms"]


def check_readouts():
    # Project an ideal sinusoidal engraving analytically from the tabletop.
    # Contrast should be invariant to the foreshortening at each distance.
    cfg = incline.design()
    rows, cols = np.indices((480, 720), dtype=float)
    x = (cols + 0.5 - 360.0) / 30000.0
    y = (240.0 - rows - 0.5) / 30000.0
    angle = math.radians(cfg["beta_deg"])
    ca, sa = math.cos(angle), math.sin(angle)
    direction_y = ca * y - sa * cfg["v_m"]
    direction_z = -sa * y - ca * cfg["v_m"]
    ray_t = -cfg["vertex"][1] / direction_y
    X, Z = ray_t * x, cfg["vertex"][2] + ray_t * direction_z
    field = np.ones_like(X)
    for i, (cx, cz) in enumerate(incline.DIALS):
        theta = np.arctan2(-(Z - cz), X - cx)
        mask = np.hypot(X - cx, Z - cz) < 0.029
        field[mask] += 0.8 * np.sin(36.0 * theta[mask] - i * 0.35 * math.pi)
    for row in incline.modulation(np.repeat(field[..., None], 3, axis=2), cfg):
        assert abs(row["in_phase"] - 0.2 * math.pi) < 1.0e-10
        assert abs(row["quadrature"]) < 1.0e-10
    # Inconclusive reference corrections must stay signed even if the
    # corrected RMSE and efficiency ratio are undefined.
    a = np.ones((2, 3, 3))
    m = compare.score(a, a, 0.01)
    assert m["adjusted_rmse"] is None and m["corrected_mse"] == -0.01
    assert m["bias"] == 0.0
    try:
        compare.ledger("Film audit: expected=8 pixels=6 mismatched=1 missing=0 extra=1", 3, 2, 8)
    except RuntimeError as exc:
        assert "sample audit" in str(exc)
    else:
        raise AssertionError("Accepted an incomplete film")


def check_wave(tmp):
    calibration.test_basis()
    measurements.test()
    diffraction.test()
    values = psf.test_diffraction()
    print("Airy measurement", values)
    # Vary the physical diameter while keeping the pupil reference fixed.
    lens = tmp / "planar.lensx"
    lens.write_text("psycles-optics 1 wavefront\nthin 50 20 20\n", encoding="utf8")

    def field(stop, depth=2.0):
        return psf.artistic(lens, 2.0, 0.0, 550.0, res=128, pad=3, diameter=stop, depth=depth)

    full, a = field(20.0)
    small, b = field(10.0)
    np.testing.assert_allclose(a["energy"], np.pi * (10.0 / 2000.0) ** 2, rtol=0.005)
    np.testing.assert_allclose(a["energy"] / b["energy"], 4.0, rtol=1.0e-7)
    np.testing.assert_allclose(2 * a["pitch_um"], b["pitch_um"])
    np.testing.assert_allclose(full, small, atol=1.0e-12)
    # Equal and opposite changes in object diopters give conjugate
    # phases. The intensity PSFs on a symmetric pupil must agree.
    near, c = field(10.0, 1.0 / 0.59)
    far, _ = field(10.0, 1.0 / 0.41)
    assert c["opd_step_cycles"] < 0.49 and near.max() < 0.5 * small.max()
    np.testing.assert_allclose(near, far, atol=1.0e-11)
    lens.write_text("psycles-optics 1 wavefront\nthin 50 20 20\nblades 6 0\n", encoding="utf8")
    _, h = field(20.0)
    np.testing.assert_allclose(h["energy"] / a["energy"], 3.0 * np.sin(np.pi / 3) / np.pi, rtol=0.01)


def run_bench(exe, parent, name, lens, *opt, fail=None, edges=False, width=None):
    folder = parent / name
    folder.mkdir()
    cmd = [exe, lens, "fallback", str(math.hypot(24, 16)), *(opt or ("2.3", "1e9")), "4096", "1"]
    if edges or width is not None:
        cmd.extend(["337", "edges" if edges else "rays"])
        if width is not None:
            cmd.append(str(width))
    result = subprocess.run(
        cmd,
        cwd=folder,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=90,
    )
    if fail:
        if result.returncode == 0 or fail not in result.stdout:
            raise AssertionError((cmd, fail, result.stdout[-1200:]))
        return
    if result.returncode:
        raise RuntimeError((cmd, result.stdout[-1200:]))
    record = json.loads((folder / "bench.json").read_text(encoding="utf8"))
    assert record["accepted"] > 0 and record["nonfinite"] == 0
    return record


def check_guide(tmp, probe, bench, model):
    """Evaluate both mixture densities from the physical lens hit."""
    lens = tmp / "guided.lensx"
    original = probe.lens.read_text(encoding="utf8")
    lens.write_text(original + "\nproposal normal.pfit\n", encoding="utf8")
    q = run_bench(bench, tmp, "guide", lens)
    assert q["oracle_count"] == 4096 and q["mismatch"] <= 1 and q["fraction"] > 0.85, q
    sample = np.fromfile(tmp / "guide/sample.f32", "<f4").reshape(-1, 28).astype(float)
    film, nm, uv = sample[:, :2], sample[:, 2], sample[:, 4:6]
    center = probe.trace(2.3, 550.0, 0.0, 0.0, 0.0, 0.0)
    # Derive the full projection envelope independently for a centered
    # spherical rear vertex at distance z from the sensor.
    first = next(x for x in fit.rows(lens) if x.startswith("sphere ")).split()
    z = center[15]
    r = abs(float(first[2]))
    a = 0.5 * float(first[3])
    dz = r - np.sqrt(r * r - a * a)
    scale = z / (z - dz)
    span = (a + 0.0001) * scale + np.abs(film) * (scale - 1.0) + 0.0001
    field = np.linalg.norm(film, axis=1)
    coeff = model.at(1.0 / 2.3, field * 2.0 / model.diagonal, nm)
    unit = film / field[:, None]
    perp = np.column_stack([-unit[:, 1], unit[:, 0]])
    p = 1.0 / 16.0
    broad = uv[:, 0] < p
    theta = uv[:, 1] * (2.0 * np.pi)
    rxy = film * center[18]

    def edge(phi):
        t = (fit.BOUNDARY - 1) * np.abs(phi) / np.pi
        i = np.minimum(np.floor(t).astype(int), fit.BOUNDARY - 2)
        k = np.arange(len(i))
        return center[19] * ((1.0 + i - t) * coeff[k, 3 + i] + (t - i) * coeff[k, 4 + i])

    rmax = edge(np.minimum(theta, 2.0 * np.pi - theta))
    narrow = (
        rxy
        + (unit * np.cos(theta[:, None]) + perp * np.sin(theta[:, None]))
        * (rmax * np.sqrt(np.maximum(0.0, (uv[:, 0] - p) / (1.0 - p))))[:, None]
    )
    wide = span * (2.0 * uv / [p, 1.0] - 1.0)
    expected = np.where(broad[:, None], wide, narrow)
    np.testing.assert_allclose(sample[:, 20:22], expected, atol=1.0e-5)
    delta = expected - rxy
    radius = edge(np.arctan2((delta * perp).sum(1), (delta * unit).sum(1)))
    covers = ~broad | (np.linalg.norm(delta, axis=1) <= radius)
    assert np.sum(broad & covers) > 10 and np.sum(broad & ~covers) > 10
    pdf = np.all(abs(expected) <= span, axis=1) * p / (4.0 * span.prod(1))
    pdf += covers * (1.0 - p) / (np.pi * radius**2)
    np.testing.assert_allclose(sample[:, 22], pdf, rtol=8.0e-6, atol=1.0e-9)
    for i, (line, failure) in enumerate(
        [
            ("pose 0 0 0 3", "unposed"),
            ("blades 6 0", "unposed"),
            ("residual 1 55\nmode 0 0 0 0 0 0 0 0", "unsupported residual"),
        ]
    ):
        lens.write_text(original + "\nproposal normal.pfit\n" + line + "\n", encoding="utf8")
        run_bench(bench, tmp, f"invalidGuide{i}", lens, fail=failure)


def check_plate(tmp, exe, bench):
    lens = tmp / "plate.lensx"
    source = "psycles-optics 1 physical\nfixed\nnominal_focal 50\nplane 40 40 air -\n"
    lens.write_text(
        source + "traversal unrolled\nresidual 5 60\nwavelength 550\n"
        "mode 0 0 0 0 125 0 0 0\nmode 1 1 0 0 1000 240 -5 12\n",
        encoding="utf8",
    )
    probe = calibration.Probe(exe, lens, math.hypot(24, 16))
    nm = np.linspace(360.0, 830.0, 513)
    r = probe.trace(2.3, nm, 1.0, -0.5, 1.0, -0.5, units="mm")
    assert np.all(r[:, 0] == 1.0)
    x = (550.0 / nm) ** 2 - 1
    a = (1000.0 + 240.0 * x - 5.0 * x * x + 12.0 / 2.3) * 1.0e-6
    np.testing.assert_allclose(r[:, 4], 2.0 * a / 30.0, atol=1.0e-12)
    np.testing.assert_allclose(r[:, 5], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(r[:, 8], 45.0 + 0.000125 + 2.0 * a / 30.0, atol=1.0e-12, rtol=0.0)
    if bench:
        q = run_bench(bench, tmp, "slope", lens)
        assert q["mismatch"] == 0 and q["direction_p99"] < 1.0e-6 and q["joint"] > 1000, q
        for i, (bad, msg) in enumerate(
            [
                ("residual 1 55", "requires both"),
                ("mode 0 0 0 0 1 0 0 0", "requires both"),
                ("residual 1 55\nmode 1 1 1 1 1 0 0 0", "field-independent"),
                ("traversal unrolled\ntransport ghosts 2", "loop traversal"),
            ]
        ):
            lens.write_text(source + bad + "\n", encoding="utf8")
            run_bench(bench, tmp, f"plateFail{i}", lens, fail=msg)


def check_calibration(tmp, probe_exe, bench):
    diagonal = math.hypot(24, 16)
    lens = OPTICS / "lenses" / "Orchard50.lensx"
    probe = calibration.Probe(probe_exe, lens, diagonal)
    fitted = tmp / "normal.lensx"
    # Exercise the supported spectral grid. Five colors alias the short-wave
    # dispersion of this double Gauss even with a dense table at runtime.
    m, bank = fit.build(probe, nfield=16)
    m.save(lens, fitted, bank)
    restored = fit.Model.load(fitted)
    np.testing.assert_array_equal(restored.words, m.words)
    t = restored.at(1.0 / 2.3, 0.53, 474.0)
    x, y = np.random.default_rng(287).uniform(-0.67, 0.67, (2, 877))
    slow = restored.evaluate(np.broadcast_to(t, (len(x), len(t))), x, y, 2100.0)
    fast = restored.evaluate(t, x, y, 2100.0)
    for actual, expected in zip(fast, slow):
        np.testing.assert_allclose(actual, expected, atol=2.0e-13, rtol=2.0e-13)
    for score in fit.validate(restored, probe, seed=80676, count=2048):
        assert score["mask_disagreement"] < 0.01 and abs(score["relative_flux"]) < 0.02
        assert score["focus_px_2k"]["p95"] < 0.04, score
    source = probe.trace(2.3, 550.0, 0.0, 0.0, 0.0, 0.0)[1:4]
    assert np.isfinite(source).all()
    reference, p = psf.point(probe, 2.3, 0.14, 550.0, res=128, pad=2)
    predicted, q = psf.point(probe, 2.3, 0.14, 550.0, res=128, pad=2, model=restored)
    assert p["opd_step_cycles"] < 0.49 and q["opd_step_cycles"] < 0.49
    assert np.abs(predicted - reference).sum() * 0.5 < 0.10
    # Keep OPD/throughput and pupil mapping in the same field frame.
    for model, pupil, u in ((None, reference, p), (restored, predicted, q)):
        turned, v = psf.point(probe, 2.3, 0.14, 550.0, res=128, pad=2, model=model, azimuth=math.pi / 2)
        expected = np.roll(np.rot90(pupil, -1), 1, axis=1)
        assert abs(v["energy"] / u["energy"] - 1) < 1.0e-7
        assert np.abs(turned - expected).sum() * 0.5 < 1.0e-6
    if bench is None:
        return
    check_guide(tmp, probe, bench, restored)
    ordinary = run_bench(bench, tmp, "polynomial", fitted)
    assert ordinary["shared_fit_fields"]
    # Adjacent films can span three or more radial cells at coarse pitches.
    # The 3:2 pitch crosses the conservative cutoff between 159 and 160 px.
    for width in (43, 159, 160):
        name = f"pupil-{width}"
        report = run_bench(bench, tmp, name, fitted, edges=True, width=width)
        assert report["shared_fit_fields"] == (width >= 160)
        sample = tmp / name / "sample.f32"
        error = audit.audit(sample, probe, restored, 2.3, width)
        assert error["jit_position_mm"]["p99"] < 2.0e-5, error
        assert error["jit_direction"]["p99"] < 1.0e-6, error
        assert error["jit_power_relative"]["p99"] < 1.0e-5, error
        assert error["jit_delta_position_mm"]["p99"] < 2.0e-5, error
        assert error["jit_delta_direction"]["p99"] < 1.0e-6, error
    metrics = audit.audit(tmp / "polynomial/sample.f32", probe, restored, 2.3)
    assert metrics["jit_power_relative"]["p99"] < 1.0e-5
    assert metrics["jit_position_mm"]["p99"] < 2.0e-5
    assert metrics["jit_direction"]["p99"] < 1.0e-6
    assert metrics["jit_delta_position_mm"]["p99"] < 2.0e-5
    assert metrics["jit_delta_direction"]["p99"] < 1.0e-6
    print("Calibration audit", metrics)
    run_bench(bench, tmp, "aperture", fitted, "2.3", "5", fail="recalibrate")
    run_bench(bench, tmp, "focus", fitted, "0.6", "1e9", fail="outside the calibrated range")
    changed = tmp / "other.lensx"
    changed.write_text(
        fitted.read_text(encoding="utf8").replace("0.00600069867", "0.00610069867"), encoding="utf8"
    )
    run_bench(bench, tmp, "mismatch", changed, fail="prescription mismatch")
    fitted.with_suffix(".pfit").write_bytes(fitted.with_suffix(".pfit").read_bytes()[:64])
    run_bench(bench, tmp, "truncated", fitted, fail="truncated optical fit")


def check_reciprocity(tmp, probe_exe):
    """Reverse illumination and pupil sampling use independent launch planes."""
    rng = np.random.default_rng(5692)

    def check(lens, paths):
        probe = calibration.Probe(probe_exe, lens, math.hypot(24, 16))
        nm = rng.uniform(376.0, 815.0, 512)
        uv = rng.uniform(-0.33, 0.33, (2, len(nm)))
        for path in paths:
            depth = 2350.0
            x, y = 67.0, -31.0
            r = probe.from_source(2.3, nm, depth, x, y, *uv, turns=path)
            wl = nm[r[:, 0] > 0]
            r = r[r[:, 0] > 0]
            assert len(r) > 10, (lens, path)
            px = r[:, 1] + r[:, 4] / r[:, 6] * r[:, 18]
            py = r[:, 2] + r[:, 5] / r[:, 6] * r[:, 18]
            f = probe.trace(2.3, wl, r[:, 1], r[:, 2], px, py, turns=path, units="mm")
            assert np.all(f[:, 0] == 1.0)
            np.testing.assert_allclose(f[:, 7], r[:, 7], atol=1.0e-12, rtol=2.0e-8)
            d = (depth - f[:, 3]) / f[:, 6]
            np.testing.assert_allclose(f[:, 8] + d, r[:, 8], rtol=2.0e-9)
            np.testing.assert_allclose(f[:, 1] + d * f[:, 4], x, atol=2.0e-6)
            np.testing.assert_allclose(f[:, 2] + d * f[:, 5], y, atol=2.0e-6)

    check(ROOT / "tests/fixtures/optics/slab.lensx", [(), (1, 0), (1, 0, 1, 0)])
    check(OPTICS / "lenses/Orchard50.lensx", [(), (10, 9)])
    check(OPTICS / "lenses/Cove28.lensx", [()])
    lens = tmp / "reciprocal.lensx"
    lens.write_text(
        (OPTICS / "lenses/Orchard50.lensx").read_text(encoding="utf8")
        + "\nresidual .75 42\nmode 4 0 0 0 400 60 0 0\n",
        encoding="utf8",
    )
    check(lens, [(), (10, 9)])


def check_source_connection(tmp, exe):
    """Power, wavefront sign, sensor intercept and etendue are separate tests."""
    diag = math.hypot(24.0, 16.0)
    slab = ROOT / "tests/fixtures/optics/slab.lensx"
    g = calibration.Probe(exe, slab, diag)
    point = np.array([4.2, -2.4, 120.0])
    xy = np.array([-0.23, 0.73])
    p = np.array([[0.0, 0.0], [0.07, -0.04], [-0.06, 0.04]])
    data = g.connect(2.3, 550.0, point, xy, *p.T)
    assert np.all(data[:, 0]) and np.max(data[:, 3]) < 2.0e-8
    c = np.sqrt(1.0 - np.sum(p * p, axis=1))
    b = np.sqrt(1.5**2 - np.sum(p * p, axis=1))
    film = point[:2] - (118.0 / c + 2.0 / b)[:, None] * p
    # L + p . (film - phase_origin) for a 2 mm slab in air.
    path = 118.0 * c + 2.0 * b + p @ (point[:2] - xy)
    np.testing.assert_allclose(data[:, 1:3] + xy, film, atol=2.0e-8, rtol=0)
    np.testing.assert_allclose(data[:, 4:7], np.column_stack([p, c]), atol=2.0e-14, rtol=0)
    np.testing.assert_allclose(data[:, 8], path, atol=2.0e-8, rtol=0)
    np.testing.assert_allclose(data[:, 13], 1.0, atol=1.0e-8, rtol=0)
    assert abs(data[0, 7] - 0.96**2) < 2.0e-14
    # The Newton search is allowed to traverse the stop. The accepted path isn't.
    stopped = tmp / "point-stop.lensx"
    stopped.write_text(
        slab.read_text(encoding="utf8").replace("plane 40", "stop 32 4\nplane 40"), encoding="utf8"
    )
    g = calibration.Probe(exe, stopped, diag)
    assert not g.connect(2.3, 550.0, point, xy, 0.0, 0.0)[0]
    assert g.connect(2.3, 550.0, [0.2, -0.7, 120.0], point[:2], 0.0, 0.0)[0]

    # Independent angular finite differences on tilted bundles through
    # dispersive aspheres. The canonical identity also holds off axis.
    focus = 2.3
    for name in ["Cove28", "Orchard50", "Linden85"]:
        g = calibration.Probe(exe, OPTICS / "lenses" / (name + ".lensx"), diag)
        center = np.array([7.5, -4.0])
        axis = g.trace(focus, 550.0, *center, 0.0, 0.0)
        assert axis[0]
        point = axis[1:4] + (focus * 1000 - axis[3]) / axis[6] * axis[4:7]
        d = axis[13:16] - np.r_[center, 0.0]
        step = 6.0e-6
        samples = d[:2] / np.linalg.norm(d) + step * np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
        )
        q = g.connect(focus, 460.0, point, center, *samples.T)
        assert np.all(q[:, 0]) and np.max(q[:, 3]) < 2.0e-8
        grad = (q[1:3] - q[3:]) / (2 * step)
        assert abs(np.linalg.det(grad[:, 4:6]) * q[0, 13] - 1.0) < 1.0e-5
        # The phase gradient in direction-cosine space is the signed film shift.
        np.testing.assert_allclose(grad[:, 8], q[0, 1:3], atol=4.0e-6, rtol=0)


def check_pose(tmp, bench):
    """Probe the actual compiled camera frame under both rotations."""
    diag = math.hypot(24.0, 16.0)
    f, z = 50.0, 2300.0
    tx, ty = np.radians([4.0, -6.0])
    vertex = np.array([1.0, -2.0, f * z / (z - f)])
    # Apply two 3D rotations in sequence, independently of the JIT.
    a = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(tx), -np.sin(tx)], [0.0, np.sin(tx), np.cos(tx)]])
    b = np.array([[np.cos(ty), 0.0, np.sin(ty)], [0.0, 1.0, 0.0], [-np.sin(ty), 0.0, np.cos(ty)]])
    frame = b @ a
    lens = tmp / "pose.lensx"
    lens.write_text("psycles-optics 1 wavefront\nthin 50 20 20\npose 1 -2 4 -6\n", encoding="utf8")
    run_bench(bench, tmp, "compoundTilt", lens)
    query = np.fromfile(tmp / "compoundTilt/sample.f32", "<f4").reshape(-1, 28).astype(float)
    assert (query[:, 11] > 0).all()
    hit = query[:, 8:11] - vertex
    local = hit @ frame
    radius = np.linalg.norm(local[:, :2], axis=1)
    np.testing.assert_allclose(local[:, 2], 0.0, atol=6.0e-6)
    assert radius.max() <= 10.00001 and radius.max() > 9.95
    film = np.column_stack([query[:, :2], np.zeros(len(query))])
    normal = frame[:, 2]

    def norm(v):
        return np.linalg.norm(v, axis=1)

    def direct(film):
        sensor = film - vertex
        s = -sensor @ normal
        d = -f * sensor - (s[:, None] - f) * hit
        return d / norm(d)[:, None]

    delta = hit + vertex - film
    flux = np.pi * 100.0 * delta[:, 2] * (delta @ normal) / norm(delta) ** 4
    np.testing.assert_allclose(query[:, 11], flux, rtol=2.0e-6)
    main = direct(film)
    np.testing.assert_allclose(query[:, 12:15], main, atol=6.0e-7)
    pitch = 3.0 * diag / math.sqrt(13.0) / 4096.0
    angles = np.stack([norm(direct(film - pitch * axis) - main) for axis in np.eye(3)[:2]], axis=1)
    np.testing.assert_array_equal(query[:, 16:20:2], 0.0)
    np.testing.assert_allclose(query[:, 17:20:2], angles, atol=4.0e-7)


def check_translation(tmp, bench, exe):
    """Physical decentration must commute with moving both ends of the test ray."""
    base = OPTICS / "lenses" / "Orchard50.lensx"
    shifted = tmp / "shift.lensx"
    suite.variant(base, shifted, pose="1.25 4 0 0")
    delta = np.array([1.25, 4.0])
    record = run_bench(bench, tmp, "shifted", shifted)
    assert record["joint"] > 1000 and record["mismatch"] <= 1
    q = np.fromfile(tmp / "shifted/sample.f32", "<f4").reshape(-1, 28).astype(float)
    # The JIT samples a point in the global rear plane. Transform the
    # sensor and that point together into the unshifted prescription.
    oracle = calibration.Probe(exe, base, math.hypot(24, 16))
    source = q[:, :2] - delta
    rear = q[:, 20:22] - delta
    ref = oracle.trace(2.3, q[:, 2], *source.T, *rear.T, units="mm")
    valid = ref[:, 0] > 0
    assert np.count_nonzero((q[:, 11] > 0) != valid) <= 1
    valid &= q[:, 11] > 0
    np.testing.assert_allclose(q[valid, 8:10], ref[valid, 20:22] + delta, atol=8.0e-5, rtol=0)
    np.testing.assert_allclose(q[valid, 10], ref[valid, 22], atol=8.0e-5, rtol=0)
    np.testing.assert_allclose(q[valid, 12:15], ref[valid, 4:7], atol=3.0e-6, rtol=0)
    weights = ref[valid, 7] * ref[valid, 16] * q[valid, 23] / q[valid, 22]
    np.testing.assert_allclose(q[valid, 11], weights, atol=3.0e-6, rtol=1.0e-5)
    check_neighbors(exe, shifted, q)


def check_artist(tmp, bench):
    """Check signed double-Zernike coefficients, radial warp and mask on emitted rays."""
    focus = 1.55
    f, ref, radius = 50.0, 12.0, 8.0
    diagonal = math.hypot(24, 16)
    lens = tmp / "portrait.lensx"
    lens.write_text(
        "psycles-optics 1 wavefront\nthin 50 20 24\nblades 7 12\n"
        "wavelength 550\nprojection -0.092 0.048\n" + suite.SPECTRAL["portrait"].split("\n", 1)[1],
        encoding="utf8",
    )
    run_bench(bench, tmp, "portrait", lens, str(focus), "16")
    v = np.fromfile(tmp / "portrait/sample.f32", "<f4").reshape(-1, 28).astype(float)
    hit = v[:, 8:11]
    film = v[:, :2]
    pupil = hit[:, :2]
    z = f * focus * 1000.0 / (focus * 1000.0 - f)
    np.testing.assert_allclose(hit[:, 2], z, atol=4.0e-6)
    angles = np.arange(7) * (2 * math.pi / 7) + math.radians(12)
    normals = np.stack([np.cos(angles), np.sin(angles)])
    live = (pupil @ normals).max(1) <= radius * np.cos(math.pi / 7)
    np.testing.assert_array_equal(live, v[:, 11] > 0)
    delta = np.sum((pupil - film) ** 2, axis=1) + z**2
    expected = live * math.pi * radius**2 * z**2 / delta**2
    np.testing.assert_allclose(v[:, 11], expected, rtol=2.0e-6)
    q = (550.0 / v[:, 2]) ** 2 - 1.0
    _, du, dv = calibration.basis(*(pupil.T / ref), 4)

    def project(film):
        field = -2.0 * film / diagonal
        field_modes = calibration.basis(*field.T, 2)[0]
        r2 = (field**2).sum(axis=1)
        warped = film * (1.0 + r2 * (-0.092 + 0.048 * r2))[:, None]
        d = np.column_stack([-f * warped - (z - f) * pupil, np.full(len(v), f * z)])
        momentum = d[:, :2] / np.linalg.norm(d, axis=1)[:, None]
        for line in lens.read_text(encoding="utf8").splitlines():
            words = line.split()
            if words[0] != "mode":
                continue
            n, m, a, b = map(int, words[1:5])
            t, c, e, g = map(float, words[5:])
            power = (t + c * q + e * q**2 + g / focus) * 1.0e-6 / ref
            i = calibration.modes(4).index((n, m))
            j = calibration.modes(2).index((a, b))
            momentum += np.column_stack([du[:, i], dv[:, i]]) * (power * field_modes[:, j])[:, None]
        return np.column_stack([momentum, np.sqrt(1.0 - (momentum**2).sum(axis=1))])

    main = project(film)
    np.testing.assert_allclose(main, v[:, 12:15], atol=5.0e-7)
    for i, axis in enumerate(np.eye(2)):
        d = np.linalg.norm(project(film - axis * (24.0 / 4096.0)) - main, axis=1)
        np.testing.assert_allclose(v[:, 17 + 2 * i], d * live, atol=4.0e-7)


def check_neighbors(probe_exe, lens, samples):
    """Re-trace three full FP64 rays at a common physical position on the pupil."""
    diag = math.hypot(24.0, 16.0)
    probe = calibration.Probe(probe_exe, lens, diag)
    pitch = 24.0 / 4096.0
    used = 0
    groups = [tuple(int(x) for x in k if x >= 0) for k in np.unique(samples[:, 24:28], axis=0)]
    for path in groups:
        key = np.array([*path, *([-1] * (4 - len(path)))])
        rows = samples[(samples[:, 11] > 0) & (samples[:, 24:28] == key).all(axis=1)].astype(float)
        if not len(rows):
            continue

        # Reconstruct the exact footprint at 4K. This subtraction would
        # lose small origin changes when done with absolute FP32 positions.
        def at(axis):
            xy = rows[:, :2] - pitch * np.asarray(axis)
            return probe.trace(2.3, rows[:, 2], *xy.T, *rows[:, 20:22].T, units="mm", turns=path)

        base = at([0.0, 0.0])
        for j, axis in enumerate(np.eye(2)):
            adjacent = at(axis)
            valid = (base[:, 0] > 0) & (adjacent[:, 0] > 0)
            assert valid.sum() > 0, (path, axis)
            # Differential rays extend through the aperture edge for
            # texture filtering. Compare where both physical rays pass.
            jump = adjacent[valid] - base[valid]
            dp = np.linalg.norm(jump[:, 20:23], axis=1)
            dd = np.linalg.norm(jump[:, 4:7], axis=1)
            np.testing.assert_allclose(rows[valid, 16 + 2 * j], dp, atol=3.0e-6, rtol=0)
            np.testing.assert_allclose(rows[valid, 17 + 2 * j], dd, atol=3.0e-8, rtol=0)
            used += len(dp)
    assert used > 2000, used
    return set(groups)


def check_ghost_offsets(tmp, exe, bench):
    # One known pair also has a four-turn extension. This covers reflection,
    # transmission and the tilted coordinate system with zero optical power.
    slab = ROOT / "tests/fixtures/optics/slab.lensx"
    lens = tmp / "tilted_slab.lensx"
    lens.write_text(slab.read_text(encoding="utf8") + "\npose .75 .8 2.75 -1.8\n", encoding="utf8")
    run_bench(bench, tmp, "slabOffsets", lens)
    q = np.fromfile(tmp / "slabOffsets/sample.f32", "<f4").reshape(-1, 28)
    groups = check_neighbors(exe, lens, q)
    assert groups == {(), (1, 0), (1, 0, 1, 0)}, groups


def check_packet(tmp, exe, bench):
    # Absorption can extinguish the hero while leaving other lanes bright.
    # Trace the same accepted point in FP64 for all four wavelengths, with
    # the exact proposal and inverse discrete mass of this reflection order.
    lens = tmp / "filter.lensx"
    source = (
        "psycles-optics 1 physical\nfixed\nnominal_focal 50\n"
        "glass g constant 1.5\n"
        "extinction g 6 360 .29 460 .14 550 .03 640 .002 740 69 830 69\n"
        "coating ar 2 1.38 0 94 1.68 .01 80\n"
        "plane 40 40 g ar\nplane 42 40 air -\n"
    )
    for label, transport in [("filter", "direct\ntraversal unrolled"), ("bounced", "combined 4 .35")]:
        lens.write_text(source + "transport " + transport + "\n", encoding="utf8")
        run_bench(bench, tmp, label, lens)
        rows = np.fromfile(tmp / label / "sample.f32", "<f4").reshape(-1, 28).astype(float)
        packet = np.fromfile(tmp / label / "packet.f32", "<f4").reshape(-1, 4).astype(float)
        assert len(packet) == len(rows) and np.isfinite(packet).all() and np.all(packet >= 0.0)
        np.testing.assert_allclose(packet[:, 0], rows[:, 11], atol=1.0e-8, rtol=4.0e-6)
        assert np.count_nonzero((packet[:, 0] == 0.0) & (packet[:, 3] > 0.05)) > 200
        probe = calibration.Probe(exe, lens, math.hypot(24.0, 16.0))
        tags = rows[:, 24:28].astype(int)
        kinds = np.unique(tags, axis=0)
        assert len(kinds) == (1 if label == "filter" else 3)
        for tag in kinds:
            ids = np.all(tags == tag, axis=1)
            turns = tuple(int(j) for j in tag if j >= 0)
            q = rows[ids]
            area = q[:, 23] / q[:, 22]
            # The FP64 weight includes cos^4(theta) and the sensor distance.
            for j, nm in enumerate([q[:, 2], 460.0, 550.0, 640.0]):
                ray = probe.trace(2.3, nm, *q[:, :2].T, *q[:, 20:22].T, units="mm", turns=turns)
                expect = area * ray[:, 7] * ray[:, 16]
                np.testing.assert_allclose(packet[ids, j], expect, atol=1.0e-8, rtol=2.0e-4)
    # A chromatic phase term changes geometry even on a fixed-index train.
    lens.write_text(source + "residual 2 42\nmode 1 1 0 0 35 100 0 0\n", encoding="utf8")
    run_bench(bench, tmp, "kick", lens)
    assert not (tmp / "kick/packet.f32").exists()


def check_spectral_bench(tmp, bench, exe):
    src = OPTICS / "lenses" / "Orchard50.lensx"
    for label, lens in [
        ("direct", src),
        ("asphere", src.with_name("Cove28.lensx")),
        ("tele", src.with_name("Linden85.lensx")),
    ]:
        q = run_bench(bench, tmp, label, lens)
        assert q["oracle_count"] == 4096 and q["joint"] > 1300
        assert q["mismatch"] <= 1 and q["direction_p99"] < 2.0e-6
        assert q["weight_rel_p99"] < 1.0e-5
        fixed = tmp / (label + "fixed.lensx")
        fixed.write_text(lens.read_text(encoding="utf8") + "\ntraversal unrolled\n", encoding="utf8")
        u = run_bench(bench, tmp, label + "fixed", fixed)
        assert u["mismatch"] <= 1 and abs(q["accepted"] - u["accepted"]) <= 1, u

        def values(folder):
            return np.fromfile(tmp / folder / "sample.f32", "<f4").reshape(-1, 28)

        a, b = values(label), values(label + "fixed")
        check_neighbors(exe, lens, a)
        check_neighbors(exe, lens, b)
        np.testing.assert_array_equal(a[:, 20:], b[:, 20:])
        ok = (a[:, 11] > 0) & (b[:, 11] > 0)
        np.testing.assert_allclose(a[ok, 8:11], b[ok, 8:11], atol=8.0e-5)
        np.testing.assert_allclose(a[ok, 11:20], b[ok, 11:20], atol=3.0e-6)
    for name in ("Orchard50", "Linden85"):
        r = run_bench(bench, tmp, name + "Edges", src.with_name(name + ".lensx"), edges=True)
        assert r["joint"] > 1300 and r["weight_rel_p99"] < 1.0e-5, r
    for coating in ["pair", "absorbing"]:
        lens = tmp / (coating + ".lensx")
        suite.variant(src, lens, film=coating, transport="ghosts 4")
        q = run_bench(bench, tmp, coating, lens)
        assert q["joint"] > 300 and q["mismatch"] <= 1
        assert abs(q["subset_mean"] / q["reference_mean"] - 1) < 5.0e-4, q
        assert q["weight_rel_p99"] < 0.002, q


if __name__ == "__main__":
    probe = Path(sys.argv[1]).resolve()
    bench = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
    with tempfile.TemporaryDirectory(prefix="psycles-optics-") as folder:
        tmp = Path(folder)
        check_wave(tmp)
        check_readouts()
        check_array()
        check_plate(tmp, probe, bench)
        check_reciprocity(tmp, probe)
        check_source_connection(tmp, probe)
        check_calibration(tmp, probe, bench)
        if bench:
            check_pose(tmp, bench)
            check_translation(tmp, bench, probe)
            check_artist(tmp, bench)
            check_spectral_bench(tmp, bench, probe)
            check_ghost_offsets(tmp, probe, bench)
            check_packet(tmp, probe, bench)
    print("CPU optical calibration and wave checks passed")
