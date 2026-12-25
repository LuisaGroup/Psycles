"""Build a static comparison sheet next to or underneath a result manifest.

Only relative local artifacts are linked. PNG previews are already developed
through the desired display transform. No images are modified or re-encoded.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import struct
from urllib.parse import quote


def dimensions(path):
    with path.open("rb") as f:
        header = f.read(24)
    if header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        raise ValueError(f"Expected a PNG at {path}")
    w, h = struct.unpack(">II", header[16:])
    if min(w, h) == 0:
        raise ValueError(f"Empty raster at {path}")
    return w, h


def check_plot(plot):
    x = plot["x"]
    lo, hi = plot["range"]
    if (
        not plot["title"]
        or not plot["unit"]
        or not 2 <= len(x) <= 2048
        or not 1 <= len(plot["series"]) <= 6
    ):
        raise ValueError("Expected labeled optical plot with 2 to 2048 points and up to 6 traces")
    if not lo < hi or not math.isfinite(hi - lo) or not math.isfinite(x[-1] - x[0]):
        raise ValueError("Invalid plot range")
    if not all(a < b for a, b in zip(x, x[1:])):
        raise ValueError("Expected strictly increasing plot samples")
    precision = plot.get("precision", 3)
    if not isinstance(precision, int) or not 0 <= precision <= 8:
        raise ValueError("Expected 0 to 8 decimal places")
    for title, values in plot["series"]:
        if not title or len(values) != len(x) or not all(lo <= y <= hi for y in values):
            raise ValueError("Invalid trace or data outside the display range")


def build(manifest, destination):
    root = manifest.resolve().parent
    directory = destination.resolve().parent
    if not directory.is_relative_to(root) or destination.suffix.lower() != ".html":
        raise ValueError("Write an HTML page under the results root")
    data = json.loads(manifest.read_text(encoding="utf8"))

    def artifact(name, image=False):
        if not name or name.startswith(("/", "\\")) or ":" in name or ".." in Path(name).parts:
            raise ValueError(f"Expected a relative local path, got {name!r}")
        p = (root / name).resolve(strict=True)
        if not p.is_relative_to(root) or not p.is_file() or not p.stat().st_size:
            raise ValueError(f"Unavailable results file {p}")
        relative = Path(os.path.relpath(p, directory)).as_posix()
        url = quote(relative, safe="/")
        return (url, dimensions(p)) if image else url

    slugs = set()
    for pair in data["pairs"]:
        key = pair["id"]
        if not re.fullmatch("[A-Za-z0-9_-]+", key) or key == "measure" or key in slugs:
            raise ValueError(f"Invalid or duplicate key {key}")
        slugs.add(key)
        if any(not pair[k] for k in ("title", "group", "note")):
            raise ValueError(f"Incomplete caption in {key}")
        if "thumb" in pair:
            pair["thumb"], _ = artifact(pair["thumb"], True)
        sizes = []
        for k in ("a", "b"):
            arm = pair[k]
            if not arm["name"]:
                raise ValueError(f"Missing label {key}/{k}")
            path = arm["src"]
            arm["src"], size = artifact(path, True)
            sizes.append(size)
            arm["files"] = {
                label: artifact(file) for label, file in {"PNG": path, **arm.get("files", {})}.items()
            }
        if sizes[0] != sizes[1]:
            raise ValueError(f"Unequal dimensions in {key}: {sizes}")
        for title, x, y, z in pair.get("crops", []):
            if (
                not title
                or not (0 <= x <= 1 and 0 <= y <= 1 and 1 <= z <= 24)
                or not math.isfinite(x + y + z)
            ):
                raise ValueError(f"Invalid crop {key}")
        if any(len(row) != 2 for row in pair.get("rows", [])):
            raise ValueError(f"Expected label/value pairs in {key}")
    if not slugs:
        raise ValueError("An empty viewer would be misleading")
    for report in data.get("reports", []):
        for plot in report.get("plots", []):
            check_plot(plot)
        table = report.get("table", [])
        if table and any(len(row) != len(table[0]) for row in table):
            raise ValueError("Ragged report")
        report["links"] = [[label, artifact(file)] for label, file in report.get("links", [])]
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    marker = "__LENS_DATA__"
    if template.count(marker) != 1:
        raise ValueError("Invalid template")
    html = template.replace(marker, blob.replace("<", r"\u003c"))
    directory.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf8") as f:
        f.write(html)
    return len(slugs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("page", type=Path)
    args = cli.parse_args()
    print(build(args.manifest, args.page), "pairs")
