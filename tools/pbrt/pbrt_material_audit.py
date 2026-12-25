"""Join the PBRT material graph, placement and compiled SVM audits by stable ID.

Input is a renderer output directory with --bindings and
PSYCLES_SVM_BINDING_AUDIT=1. File reads only, apart from the new report.
A graph edge/slot is not a measurement of a texture fetch by any one ray.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def read_records(directory):
    by_kind = defaultdict(dict)
    with (directory / "bindings.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            r = json.loads(line)
            bucket = by_kind[r["kind"]]
            if r["id"] in bucket:
                raise ValueError(f"duplicate {r['kind']} id {r['id']}")
            bucket[r["id"]] = r
    logs = defaultdict(dict)
    regex = re.compile(r"PSYCLES_SVM_(MATERIAL|IMAGE) (.*)")
    with (directory / "run.log").open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            match = regex.search(line)
            if not match:
                continue
            fields = dict(re.findall(r"(\w+)=(\S+)", match[2]))
            key = int(fields["id"])
            old = logs[match[1]].setdefault(key, fields)
            if old != fields:
                raise ValueError(f"conflicting {match[1]} id {key}")
    return by_kind, logs


def zero_product(node):
    # Match the scalar NODE_MATH_MULTIPLY rule in ConstantFolder::fold_math.
    # A default on a linked socket is not its effective value.
    if node["type"] != "psycles.math.cycles":
        return False
    if dict(node["properties"]).get("Operation", {}).get("value") != "MULTIPLY":
        return False
    return any(v["name"] in ("A", "B") and "link" not in v
               and v.get("default", {}).get("value") == 0 for v in node["inputs"])


def reachable(material, *, skip_zero_products=False):
    nodes = {v["id"]: v for v in material["nodes"]}
    pending = [material[k]["node"] for k in ("surface", "volume", "displacement", "surface_normal")
               if k in material]
    visited = set()
    while pending:
        key = pending.pop()
        if key in visited:
            continue
        visited.add(key)
        node = nodes[key]
        yield node
        if skip_zero_products and zero_product(node):
            continue
        pending.extend(v["link"]["node"] for v in node["inputs"] if "link" in v)


def models(material):
    for node in reachable(material):
        if node["type"].startswith("psycles.closure."):
            properties = dict(node["properties"])
            yield properties.get("Model", {}).get("value", node["type"].split(".")[-1])


def join(directory):
    by_kind, logs = read_records(directory)
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    if result["status"] != "finite":
        raise ValueError("require a complete finite audited run")
    errors = []
    notices = []
    names = defaultdict(list)
    materials = {}
    referenced = set()
    uses = Counter()
    model_counts = Counter()
    connections = Counter()
    for idx, mat in by_kind["material"].items():
        names[mat["name"]].append(idx)
        svm = logs["MATERIAL"].get(idx)
        if not svm:
            errors.append(f"no compiled shader for material {idx}")
        item = dict(name=mat["name"], closures=list(models(mat)), images=[], svm=svm,
                    attributes=[], scattering=[], uv=False, terminals={k: v for k, v in mat.items()
                                                        if k in ("surface", "volume", "surface_normal")})
        materials[idx] = item
        model_counts.update(item["closures"])
        live = {n["id"] for n in reachable(mat, skip_zero_products=True)}
        for node in reachable(mat):
            props = {k: v["value"] for k, v in node["properties"]}
            if node["type"] == "psycles.closure.scattering":
                item["scattering"].append(dict(properties=props, inputs=node["inputs"]))
            if node["type"] == "psycles.uv_map":
                item["uv"] = True
            if node["type"] == "psycles.attribute.named":
                item["attributes"].append(props)
            if "Image" not in props:
                continue
            key = props["Image"]
            referenced.add(key)
            img = by_kind["image"].get(key)
            tex = logs["IMAGE"].get(key)
            if not img or img["missing"] or (not tex and node["id"] in live):
                errors.append(f"missing image {key} in material {idx}")
                continue
            source = img["space"]
            space = props.get("ColorSpace", "").lower()
            # Data maps are explicitly non-color and pass through unchanged.
            if space and space != source and (space, source) != ("linear", "data"):
                errors.append(f"image {key} has node={space}, descriptor={source}")
            if not tex:
                # All paths to this image node cross a zero product. Keep the
                # dependency visible even when the compiler omitted its slot.
                item.setdefault("folded_images", []).append(dict(id=key, node=node["id"]))
                continue
            connections[space + "/" + source] += 1
            item["images"].append(dict(id=key, node=node["id"], name=img["name"],
                                       source=source, shader=space, texture_slot=int(tex["texture_slot"]),
                                       sampler=int(tex["sampler"])))
    by_material = defaultdict(list)
    triangles = 0
    for i, instance in by_kind["instance"].items():
        mesh = by_kind["mesh"].get(instance["geometry"])
        if not mesh:
            notices.append(f"nonmesh instance {i} outside triangle binding audit")
            continue
        runs = mesh["slot_runs"] or [[0, mesh["triangles"], 0]]
        slots = mesh["materials"][:]
        for j, replacement in enumerate(instance["overrides"]):
            if replacement:
                slots[j] = replacement
        begin = 0
        used = set()
        for start, end, slot in runs:
            if start != begin or end <= start or slot >= len(slots):
                raise ValueError(f"invalid slot run for instance {i}")
            begin = end
            key = slots[slot]
            if key not in materials:
                errors.append(f"instance {i} missing material {key} on slot {slot}")
                continue
            uses[key] += end-start
            triangles += end-start
            if key in used:
                continue
            used.add(key)
            by_material[key].append((i, instance["geometry"]))
            if materials[key]["uv"] and not mesh["uv"]:
                notices.append(f"instance {i} lacks explicit UV for material {key}")
            if "surface_dpdu" in str(materials[key]["attributes"]) and not any(
                    x[0] == "surface_dpdu" for x in mesh["named_vectors"]):
                notices.append(f"instance {i} lacks named dpdu for material {key}")
        if begin != mesh["triangles"]:
            errors.append(f"incomplete material ranges for instance {i}")
    duplicates = {n: v for n, v in names.items() if len(v) > 1}
    for idx, m in materials.items():
        m["placed_triangles"] = uses[idx]
        m["instance_mesh"] = by_material.get(idx, [])
    stats = result["stats"]
    count = {k: len(v) for k, v in by_kind.items()}
    for kind, expected in (("material", "materials"), ("mesh", "meshes"), ("image", "images")):
        if count.get(kind, 0) != stats[expected]:
            errors.append(f"{kind} count mismatch")
    if not stats["spans"] and len(by_kind["instance"]) != stats["placements"]:
        errors.append("placement count mismatch")
    report = dict(entry=result["frame"]["entry"], spectrum=result.get("kernel_spectrum"),
                  counts=count, triangles=triangles, compiled_materials=len(logs["MATERIAL"]),
                  texture_slots=len(logs["IMAGE"]), graph_images=len(referenced),
                  unused_images=sorted(set(by_kind["image"])-referenced),
                  duplicate_names=duplicates, placed_materials=len(by_material),
                  closure_nodes=dict(model_counts), connections=dict(connections),
                  errors=errors, warnings=notices, materials=materials,
                  vt_cache=result["counters"].get("VT_CACHE", {}))
    return report, by_kind


def read_triangles(path, np):
    """Recognize only the official binary little-endian meshes used in this probe."""
    with path.open("rb") as stream:
        header = []
        for _ in range(64):
            line = stream.readline(256).strip().decode("ascii")
            if line == "end_header":
                break
            if not line.startswith(("comment", "obj_info")):
                header.append(line)
        if header[:2] != ["ply", "format binary_little_endian 1.0"] or \
                not header[2].startswith("element vertex ") or \
                not header[-2].startswith("element face ") or \
                header[-1] not in ("property list uint8 int vertex_indices",
                                   "property list uchar int vertex_indices"):
            raise ValueError("unsupported probe layout")
        cols = [i.split(" ")[-1] for i in header[3:-2] if i.startswith("property float ")]
        if cols[:3] != ["x", "y", "z"] or len(cols) != len(header)-5:
            raise ValueError("unsupported probe fields")
        v = np.fromfile(stream, [(n, "<f4") for n in cols], count=int(header[2].split()[2]))
        f = np.fromfile(stream, [("count", "u1"), ("indices", "<i4", 3)],
                        count=int(header[-2].split()[2]))
        if len(v) != int(header[2].split()[2]) or len(f) != int(header[-2].split()[2]) \
                or stream.read(1) or not (f["count"] == 3).all():
            raise ValueError("nontriangular or truncated mesh")
    return v, f["indices"]


def unit(vector, np):
    return vector / max(np.linalg.norm(vector), 1e-30)


def barycentric(point, normal, ns, transform, v, triangles, np):
    m = np.array(transform).reshape(4, 4).T
    xyz = np.column_stack([v[col] for col in ("x", "y", "z")]) @ m[:3, :3].T + m[:3, 3]
    if (point < xyz.min(0)-0.01).any() or (point > xyz.max(0)+0.01).any():
        return None
    verts = xyz[triangles]
    possible = np.all((point >= verts.min(1)-0.01) & (point <= verts.max(1)+0.01), axis=1)
    candidates = []
    for index in np.nonzero(possible)[0]:
        a, b, c = verts[index]
        e1, e2 = b-a, c-a
        n = np.cross(e1, e2)
        if np.dot(n, n) < 1e-30:
            continue
        uv = np.linalg.lstsq(np.stack((e1, e2), axis=1), point-a, rcond=None)[0]
        w = np.array([1-uv.sum(), *uv])
        if w.min() < -1e-3:
            continue
        error = np.linalg.norm(w @ verts[index] - point)
        entry = dict(triangle=int(index), distance=float(error), barycentrics=w.tolist(),
                     dot_ng=float(unit(n, np) @ normal))
        if {"nx", "ny", "nz"}.issubset(v.dtype.names):
            authored = w @ np.column_stack([v[col][triangles[index]] for col in ("nx", "ny", "nz")])
            world = unit(np.linalg.solve(m[:3, :3].T, authored), np)
            entry["dot_ns"] = float(ns @ world)
        if {"u", "v"}.issubset(v.dtype.names):
            entry["uv"] = (w @ np.column_stack([v[col][triangles[index]] for col in ("u", "v")])).tolist()
        candidates.append(entry)
    return min(candidates, key=lambda x: x["distance"], default=None)


def source_bilinear(img, uv, np):
    """Level zero source oracle for default repeat UV, no derivative or device-mip claim."""
    import OpenImageIO as oiio
    if img["space"] not in ("data", "linear", "srgb"):
        raise ValueError("unsupported color encoding in source probe")
    source = oiio.ImageInput.open(img["source"])
    if not source:
        raise ValueError(img["source"])
    try:
        rgb = source.read_image(0, 0, 0, min(source.spec().nchannels, 3), oiio.FLOAT)
        if rgb is None:
            raise ValueError(f"could not decode {img['source']}")
        h, w = rgb.shape[:2]
        if [w, h] != img["size"]:
            raise ValueError("source probe requires original resolution")
        i, j = uv
        if not img["row0_v0"]:
            j = 1-j
        pos = np.array([i*w, j*h])-0.5
        x, y = np.floor(pos).astype(int)
        u, v = pos-[x, y]
        colors = rgb[[y % h, y % h, (y+1) % h, (y+1) % h],
                     [x % w, (x+1) % w, x % w, (x+1) % w]].astype(float)
        if img["space"] == "srgb":
            colors = np.where(colors <= .04045, colors / 12.92, ((colors+.055)/1.055)**2.4)
        return (np.array([(1-u)*(1-v), u*(1-v), (1-u)*v, u*v]) @ colors).tolist()
    finally:
        source.close()


def compare_hits(report, data, root):
    import numpy as np

    def vector(x):
        return np.fromstring(x.strip("[] "), sep=",")

    candidates = defaultdict(list)
    out = {}
    directory = Path(report["entry"]).parent
    sources = defaultdict(list)
    for path in directory.rglob("*.ply"):
        sources[path.name].append(path)
    for probe in sorted(root.glob("*/record.json")):
        record = json.loads(probe.read_text(encoding="utf-8"))
        if record["status"] or not record["hits"]:
            out[probe.parent.name] = {"status": "no official hit"}
            continue
        hit = record["hits"][0]
        name = hit.get("Named material")
        case = dict(status="unresolved", official=hit, skipped=Counter())
        out[probe.parent.name] = case
        for key, mat in report["materials"].items():
            if name and name == mat["name"]:
                for i, g in mat["instance_mesh"]:
                    candidates[g].append((case, hit, key, i))
    for g, group in candidates.items():
        mesh = data["mesh"][g]
        paths = sources[mesh["name"]]
        if len(paths) != 1 or len(mesh["materials"]) != 1:
            for case, *_ in group:
                case["skipped"]["nonunique or multiple slots"] += 1
            continue
        try:
            v, faces = read_triangles(paths[0], np)
        except ValueError as exc:
            for case, *_ in group:
                case["skipped"][str(exc)] += 1
            continue
        if len(faces) != mesh["triangles"] or len(v) != mesh["positions"]:
            for case, *_ in group:
                case["skipped"]["modified topology"] += 1
            continue
        for case, hit, key, i in group:
            tri = barycentric(vector(hit["p"]), vector(hit["n"]), vector(hit["ns"]),
                              data["instance"][i]["transform"], v, faces, np)
            if tri is None or tri["distance"] >= case.get("matched", {}).get("distance", 0.01):
                continue
            case["matched"] = dict(tri, material_id=key, mesh_id=g, instance_id=i,
                                   source=str(paths[0]))
            case["status"] = "matched" if tri["distance"] < .001 and abs(tri["dot_ng"]) > .999 else "check"
    for case in out.values():
        tri = case.get("matched", {})
        if "uv" not in tri:
            continue
        mat = data["material"][tri["material_id"]]
        nodes = {v["id"]: v for v in reachable(mat)}
        tri["source_bilinear_linear_level0"] = {}
        for node in nodes.values():
            props = dict(node["properties"])
            if node["type"] != "psycles.texture.image" or "Image" not in props:
                continue
            x = next(x for x in node["inputs"] if x["name"] == "Vector")
            source = nodes[x["link"]["node"]]
            if source["type"] == "psycles.convert.point_to_vector":
                source = nodes[source["inputs"][0]["link"]["node"]]
            if source["type"] != "psycles.uv_map" or props["Extension"]["value"] != "REPEAT":
                case["skipped"]["transformed or nonperiodic UV"] += 1
                continue
            key = props["Image"]["value"]
            tri["source_bilinear_linear_level0"][key] = source_bilinear(data["image"][key], tri["uv"], np)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--official-hits", type=Path,
                        help="directory of official pinhole pixel-material record.json files")
    args = parser.parse_args()
    report, data = join(args.directory)
    if args.official_hits:
        report["official_hits"] = compare_hits(report, data, args.official_hits)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    print(args.directory.name, report["counts"], "compiled", report["compiled_materials"],
          "slots", report["texture_slots"], "duplicate groups", len(report["duplicate_names"]),
          "placed", report["placed_materials"], "errors", len(report["errors"]),
          "warnings", len(report["warnings"]))
    print(report["errors"][:3], report["warnings"][:3])
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
