#!/usr/bin/env python3
"""Regenerate compact RGB/dispersion constants from the pinned PBRT-v4 data.

This is a developer utility, not a required build or scene conversion step.
"""
import argparse
import bisect
import re
import subprocess
from pathlib import Path

PIN = "b606ad9939ba076952c99e3a1a3e0a5d10f37fd9"


def interp(table, wavelength):
    xs, ys = table[::2], table[1::2]
    i = bisect.bisect_right(xs, wavelength)
    if i in (0, len(xs)):
        return ys[0 if i == 0 else -1]
    f = (wavelength - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[i - 1] * (1 - f) + ys[i] * f


def rgb_from_xyz(x, y, z):
    return (3.2404542*x - 1.5371385*y - .4985314*z,
            -.969266*x + 1.8760108*y + .041556*z,
            .0556434*x - .2040259*y + 1.0572252*z)


def generate(root):
    sha = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    if sha != PIN:
        raise ValueError(f"Expected {PIN}, found {sha}")
    source = (root / "src/pbrt/util/spectrum.cpp").read_text(encoding="utf-8")
    source = re.sub(r"//[^\n]*", "", source)

    def read(key):
        m = re.search(r"const Float " + re.escape(key) + r"\[[^]]*\]\s*=\s*\{([^}]+)\}", source)
        if not m:
            raise ValueError(key)
        return [float(t.strip().rstrip("f")) for t in m[1].split(",") if t.strip()]

    xyz = [read("CIE_" + name) for name in "XYZ"]

    def triple(t):
        return "{" + ", ".join(f"{v:.8e}f" for v in t) + "}"

    yield f"// Derived estimates from mmp/pbrt-v4 {PIN}."
    yield "// Regenerate with tools/generate_pbrt_color_table.py. See docs/pbrt-v4.md."
    yield "// Metal samples at 610, 550 and 460 nm. Glass fields are nd and Vd."
    yield """#pragma once

#include <psycles/core/math.h>

#include <cstddef>
#include <string_view>

namespace psycles::frontend_pbrt::detail {

struct NamedSpectrum {
    std::string_view name;
    Vec3f value;
    float abbe{};
};"""
    yield "inline constexpr NamedSpectrum named_spectra[] = {"
    for metal in ("Ag", "Al", "Au", "Cu", "CuZn", "MgO", "TiO2"):
        for parameter in ("eta", "k"):
            table = read(metal + "_" + parameter)
            color = triple(interp(table, w) for w in (610., 550., 460.))
            yield f'    {{"metal-{metal}-{parameter}", {color}}},'
    for glass in ("BK7", "BAF10", "FK51A", "LASF9", "F5", "F10", "F11"):
        table = read("Glass" + ("S" if glass in {"F5", "F10", "F11"} else "") + glass + "_eta")
        nf, nd, nc = (interp(table, w) for w in (486.1327, 587.5618, 656.2725))
        yield f'    {{"glass-{glass}", {triple([nd]*3)}, {(nd-1)/(nf-nc):.8e}f}},'
    for name in ("A", "D50", "D65", *(f"F{i}" for i in range(1, 13))):
        table = read("CIE_Illum_" + (name+"00" if name.startswith("D") else name))
        x, y, z = (sum(interp(table, i+360)*w for i, w in enumerate(row)) for row in xyz)
        yield f'    {{"stdillum-{name}", {triple(rgb_from_xyz(x/y, 1., z/y))}}},'
    yield "};"
    yield ""
    yield "// CIE 1931 observer preintegrated with the XYZ to linear sRGB matrix."
    yield "// Derived from pbrt-v4 util/spectrum.cpp, Apache-2.0."
    yield "// Copyright (c) 1998-2020 Matt Pharr, Wenzel Jakob, and Greg Humphreys."
    yield "// One RGB weight per nm from 360 through 830. Preserve signed lobes."
    yield "inline constexpr Vec3f spectrum_rgb_weights[] = {"
    for cmf in zip(*xyz, strict=True):
        yield "    " + triple(v / 106.856895 for v in rgb_from_xyz(*cmf)) + ","
    yield "};"
    yield '\n} // namespace psycles::frontend_pbrt::detail'


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbrt", type=Path)
    args = parser.parse_args()
    dest = Path(__file__).resolve().parents[1] / "src/frontend_pbrt/pbrt_named_colors.h"
    dest.write_bytes(("\n".join(generate(args.pbrt)) + "\n").encode("utf-8"))
