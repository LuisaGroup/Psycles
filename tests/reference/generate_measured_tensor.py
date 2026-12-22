#!/usr/bin/env python3
"""Deterministic reduced, two-slice and full-azimuth tensors.

These synthetic functions exercise angular addressing. They are designed to
identify lookup or frame errors and do not model a physical material.
"""
import argparse
from math import sin, cos, pi
from pathlib import Path
import struct

from generate_material_charts import HEADER, card


def tensor(path, phi):
    theta = (0., .45, 1.2, pi/2)
    wavelengths = (360., 465., 512., 564., 670., 830.)
    size = 8
    uv = [(i/(size-1), j/(size-1)) for j in range(size) for i in range(size)]
    angles = [(p, t) for p in phi for t in theta]
    shape = [len(phi), len(theta), size, size]
    fields = [
        ("description", [5], b"probe", 1),
        ("jacobian", [1], bytes([1]), 1),
        ("theta_i", [len(theta)], theta, 10),
        ("phi_i", [len(phi)], phi, 10),
        ("wavelengths", [len(wavelengths)], wavelengths, 10),
        ("ndf", [size, size], [1.4-u+.12*sin(2*pi*v) for u,v in uv], 10),
        ("sigma", [size, size], [1+.15*u-.12*cos(2*pi*v) for u,v in uv], 10),
        ("vndf", shape, [1.2-.92*u+.08*cos(p+.23*t+2*pi*v)*u
                         for p,t in angles for u,v in uv], 10),
        ("luminance", shape, [.5+.2*cos(p+2*pi*v)+.1*sin(t+u)
                              for p,t in angles for u,v in uv], 10),
        ("spectra", [len(phi), len(theta), len(wavelengths), size, size],
         [.45+.17*sin(p+t)+.11*cos(2*pi*v)+.13*sin(lambda_nm/90.+u+t)
          for p,t in angles for lambda_nm in wavelengths for u,v in uv], 10),
    ]
    metadata = b"tensor_file\0" + struct.pack("<HI", 1, len(fields))
    offset = len(metadata) + sum(13+len(key)+8*len(dims) for key,dims,*_ in fields)
    payload = bytearray()
    for key, dims, values, kind in fields:
        metadata += struct.pack("<H", len(key)) + key.encode("ascii")
        metadata += struct.pack("<HBQ", len(dims), kind, offset+len(payload))
        metadata += struct.pack("<"+"Q"*len(dims), *dims)
        payload += values if kind == 1 else struct.pack("<"+"f"*len(values), *values)
    assert len(metadata) == offset
    path.write_bytes(metadata + payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    tensor(root / "directional.bsdf", (-pi, -pi/2, 0., pi/2, pi))
    tensor(root / "relative.bsdf", (-pi, pi))
    tensor(root / "sigma.bsdf", (0.,))
    tensor(root / "reduced.bsdf", (-pi/2, 0., pi/2))
    scene = HEADER + 'LightSource "distant" "point3 from" [.3 -.17 -1] "point3 to" [0 0 0] "rgb L" [1 1 1]\n'
    for i in range(8):
        name = ("directional", "directional", "relative", "sigma")[i//2]
        reverse = "ReverseOrientation" if i in (2, 3, 5, 7) else ""
        scene += card(i, f'Rotate {90*(i%2)} 0 0 1\n {reverse}\n Material "measured" "string filename" "{name}.bsdf"')
    (root / "angular.pbrt").write_text(scene, encoding="utf-8")
    reduced = HEADER + card(0, 'Material "measured" "string filename" "reduced.bsdf"')
    (root / "reduced.pbrt").write_text(reduced, encoding="utf-8")


if __name__ == "__main__":
    main()
