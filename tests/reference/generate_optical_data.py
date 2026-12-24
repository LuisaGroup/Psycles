#!/usr/bin/env python3
"""Regenerate the non-resampled optical tables. Not needed at build or runtime."""
import argparse
import re
import subprocess
from pathlib import Path

PIN = "b606ad9939ba076952c99e3a1a3e0a5d10f37fd9"


def generated(pbrt):
    def source(path):
        # Read the pinned object, so local experiments cannot affect the data.
        return subprocess.check_output(
            ["git", "-C", pbrt, "show", f"{PIN}:{path}"], text=True, encoding="utf-8"
        )

    spectra = re.sub(r"//[^\n]*", "", source("src/pbrt/util/spectrum.cpp"))
    media = source("src/pbrt/media.cpp")
    license_text = source("LICENSE.txt")
    if "Apache License" not in license_text:
        raise ValueError("PBRT redistribution license not found")
    root = Path(__file__).resolve().parents[2]
    license_path = root / "docs/licenses/pbrt-v4.txt"
    license_path.parent.mkdir(exist_ok=True, parents=True)
    license_path.write_bytes(license_text.encode("utf-8"))

    def scalar(s):
        return f"{float(s.strip().rstrip('f')):.9e}f"

    def vector(s):
        return "{" + ", ".join(scalar(x) for x in s.split(",")) + "}"

    yield "// SPDX-License-Identifier: Apache-2.0"
    yield "// PBRT data copyright (c) 1998-2020 Matt Pharr, Wenzel Jakob and Greg Humphreys."
    yield "// PhysLight code copyright (c) 2020 Weta Digital, Ltd."
    yield f"// Derived from mmp/pbrt-v4 {PIN}."
    yield "// Original wavelength/value pairs with constant extension for named spectra."
    yield "// Regenerate with tests/reference/generate_optical_data.py. See docs/licenses/pbrt-v4.txt."
    yield """#pragma once

#include <psycles/core/math.h>

#include <cstddef>
#include <span>
#include <string_view>

namespace psycles::frontend_pbrt::detail::optics {

struct OpticalData {
    std::string_view name;
    std::span<const float> knots;
};
struct ScatteringPreset {
    std::string_view name;
    Vec3f sigma_s, sigma_a;
};"""
    names = {}
    for name in ("Ag", "Al", "Au", "Cu", "CuZn", "MgO", "TiO2"):
        for field in ("eta", "k"):
            names[f"metal-{name}-{field}"] = f"{name}_{field}"
    for name in ("BK7", "BAF10", "FK51A", "LASF9", "F5", "F10", "F11"):
        prefix = "GlassS" if name in {"F5", "F10", "F11"} else "Glass"
        names[f"glass-{name}"] = f"{prefix}{name}_eta"
    for title, key in names.items():
        if f'"{title}"' not in spectra:
            raise ValueError(title)
        match = re.search(r"const Float " + re.escape(key) + r"\[[^]]*\]\s*=\s*\{([^}]+)\}", spectra)
        if not match:
            raise ValueError(key)
        data = [v.strip().rstrip("f") for v in match[1].split(",") if v.strip()]
        if len(data) % 2 or any(float(a) >= float(b) for a,b in zip(data[::2],data[2::2])):
            raise ValueError(f"Invalid wavelength data for {key}")
        if float(data[0]) > 360:
            data[:0] = ["359", data[1]]
        if float(data[-2]) < 830:
            data.extend(["831", data[-1]])
        yield f"inline constexpr float {key}[] = {{"
        for i in range(0,len(data),6):
            yield "    " + ", ".join(scalar(x) for x in data[i:i+6]) + ","
        yield "};"
    yield "inline constexpr OpticalData optical_data[] = {"
    for title, key in names.items():
        yield f'    {{"{title}", {key}}},'
    yield "};"
    presets = media.split("static MeasuredSS SubsurfaceParameterTable[] = {",1)[1].split("};",1)[0]
    entries = re.findall(r'\{"([^"]+)",\s*RGB\(([^)]+)\),\s*RGB\(([^)]+)\)\}',presets)
    if len(entries) != presets.count('{"'):
        raise ValueError("Failed to extract all subsurface presets")
    yield "// Jensen et al. (2001) and Narasimhan et al. (2006)."
    yield "inline constexpr ScatteringPreset scattering_data[] = {"
    for name, scattering, absorption in entries:
        yield f'    {{"{name}", {vector(scattering)}, {vector(absorption)}}},'
    yield "};"
    yield '\n} // namespace psycles::frontend_pbrt::detail::optics'


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pbrt", type=Path)
    args = parser.parse_args()
    output = Path(__file__).resolve().parents[2] / "src/frontend_pbrt/pbrt_optical_data.h"
    output.write_bytes(("\n".join(generated(args.pbrt)) + "\n").encode("utf-8"))
