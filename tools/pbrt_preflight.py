"""Conservative admission estimates for the Windows PBRT visual queue.

The estimates decide which jobs to offer to the renderer. They never alter
the render, replace its live residency planner or authorize partial geometry.
All stored inputs, reserves, stage estimates and observed peaks are in MiB.
"""

import csv
import hashlib
import json
import re
from pathlib import Path

MIB = 1 << 20
FRAMES = 1 << 20  # frozen default, LuisaPathTracerOptions::wavefront_frame_capacity


def device_samples(directory):
    path = directory / "linear.vram.csv"
    if not path.is_file():
        return {}
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    valid = [(int(x["local_usage_bytes"])/MIB, int(x["local_budget_bytes"])/MIB)
             for x in rows if int(x["local_budget_bytes"]) > 0]
    if not valid:
        return {}
    return dict(device_start_mib=valid[0][0], device_budget_mib=min(b for _, b in valid),
                device_peak_mib=max(v for v, _ in valid), samples=len(valid))


def world_key(path, dependencies):
    """Identify camera-only variants suitable for resource-size estimation.

    This key is never used to cache an import, render, or validation result.
    The queue separately locks the entire package to a clean Git revision.
    Restrict reuse to small, uncompressed entry files under the same search
    root with no pre-world includes, media or object definitions.
    """
    if path.suffix != ".pbrt" or path.stat().st_size > 512 * 1024 or not dependencies:
        return None
    source = path.read_bytes()
    parts = re.split(rb"(?m)^[ \t]*WorldBegin[ \t]*(?:#[^\n]*)?\r?\n", source)
    if len(parts) != 2:
        return None
    header, world = parts
    words = re.sub(rb'#[^\n]*|"(?:[^"\\\n]|\\.)*"', b" ", header)
    words = re.sub(rb"(?<=\d)[Ee][+-]?\d+", b" ", words)
    allowed = {b"Camera", b"Film", b"Integrator", b"PixelFilter", b"Sampler",
               b"Identity", b"Scale", b"Transform", b"ConcatTransform", b"LookAt"}
    if set(re.findall(rb"[A-Za-z]+", words)) - allowed:
        return None
    others = {Path(p) for p in dependencies}
    if path not in others:
        return None
    others.remove(path)
    assets = "\0".join(sorted(p.as_posix() for p in others)).encode()
    return (path.parent, hashlib.sha256(world).hexdigest(), hashlib.sha256(assets).hexdigest())


def mesh_bound(source, entry, report):
    """Use a matching built world's maximum mesh size for planning only."""
    key = world_key(entry, report.get("dependencies"))
    if not key:
        return None
    fields = ("meshes", "vertices", "triangles", "placements", "definitions",
              "instance_uses", "shapes", "spans", "strands", "materials", "images", "media")
    matches = []
    for name, scene in source["rows"].items():
        other = source["base"] / name
        if other == entry or other.parent != entry.parent:
            continue
        for step in ("build", "smoke"):
            for attempt in scene["attempts"].get(step, []):
                ref = attempt.get("report") or {}
                stats = ref.get("stats", {})
                if not (ref.get("built") and ref.get("load_ok") and ref.get("assets_ok") and
                        stats.get("largest_mesh_triangles") and Path(ref["entry"]) == other):
                    continue
                if any(stats.get(k) != report["stats"].get(k) for k in fields):
                    continue
                if world_key(other, ref.get("dependencies")) != key:
                    continue
                matches.append((stats["largest_mesh_triangles"], name))
    if matches:
        count, name = max(matches)
        return dict(entry=name, world_sha256=key[1], dependency_list_sha256=key[2],
                    largest_mesh_triangles=count)
    return None


def mesh_block_fingerprint(blocks):
    """Exact source shape, placement geometry and primitive maps."""
    h = hashlib.sha256()
    for block in blocks:
        h.update(json.dumps(block, sort_keys=True, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def mesh_block_counts(blocks, limit, spatial):
    """Each source primitive must appear once with the same integer ID."""
    counts, seen = {}, set()
    spans = {}
    for block in blocks:
        shape = block["source_shape"]
        first, count = block["first_triangle"], block["triangles"]
        if (block["geometry"] in seen or not 0 < count <= limit or
                not isinstance(first, int) or first < 0):
            raise ValueError("invalid mesh block")
        seen.add(block["geometry"])
        runs = block.get("source_runs", [])
        if not spatial:
            if runs or first != counts.get(shape, 0):
                raise ValueError("discontinuous mesh blocks")
        elif runs:
            if runs[0] != [0, first]:
                raise ValueError("wrong first source primitive")
            for i, (local, source) in enumerate(runs):
                end = runs[i+1][0] if i+1 < len(runs) else count
                if (not isinstance(local, int) or not isinstance(source, int) or
                        not 0 <= local < end <= count or source < 0 or
                        (i and source <= runs[i-1][1])):
                    raise ValueError("invalid spatial run")
                spans.setdefault(shape, []).append((source, end-local))
        else:
            spans.setdefault(shape, []).append((first, count))
        counts[shape] = counts.get(shape, 0) + count
    for shape, ranges in spans.items():
        cursor = 0
        ranges.sort()
        for start, count in ranges:
            if start != cursor:
                raise ValueError("overlapping or incomplete spatial primitive ranges")
            cursor += count
        if cursor != counts[shape]:
            raise ValueError("incomplete spatial primitive ranges")
    return counts, len(seen)


def partition_evidence(report, split, limit):
    """Use a measured post-partition build for planning, never for rendering."""
    if not split or not all(split.get(k) for k in ("parsed", "assets_ok", "built", "load_ok")):
        raise ValueError("partitioned build and asset evidence required")
    expected, actual = report["stats"], split["stats"]
    if (actual.get("mesh_block_triangles") != limit or not limit or
            actual.get("largest_mesh_triangles", limit + 1) > limit or
            actual.get("source_vertices") != expected.get("vertices")):
        raise ValueError("unmatched mesh-block evidence")
    for key in ("triangles", "shapes", "definitions", "instance_uses", "spans",
                "materials", "authored_materials", "images", "media", "source_lights",
                "area_shapes", "analytic_lights", "infinite_lights"):
        if expected.get(key) != actual.get(key):
            raise ValueError("changed " + key + " after mesh split")
    origin, path = Path(report["entry"]), Path(split["entry"])
    key = world_key(origin, report.get("dependencies"))
    supplied = world_key(path, split.get("dependencies"))
    if origin == path:
        if (not report.get("dependencies") or
                set(split.get("dependencies", [])) != set(report["dependencies"])):
            raise ValueError("changed mesh-block dependencies")
    elif not key or key != supplied:
        raise ValueError("partitioned build from another world")
    blocks = split.get("mesh_blocks", [])
    counts, nblocks = mesh_block_counts(blocks, limit, actual.get("spatial_mesh_blocks", False))
    if (len(counts) != actual.get("split_shapes") or
            actual.get("meshes") != expected.get("meshes") + nblocks - len(counts) or
            (counts and max(counts.values()) != actual.get("source_largest_mesh_triangles")) or
            actual.get("placements", 0) < expected.get("placements", 0)):
        raise ValueError("incomplete mesh partition")
    return dict(inspected_entry=str(path), world_sha256=key[1] if key else None,
                split_shapes=len(counts), max_triangles=limit,
                block_sha256=mesh_block_fingerprint(blocks))


def stage_counts(source, row, split=None, limit=0):
    if row["startup"]:
        return None
    entry = Path(row["entry"])
    stages = source["rows"][entry.relative_to(source["base"]).as_posix()]["attempts"]
    # Builds precede smoke renders. Prefer a complete build report with
    # measured per-mesh counts, when present, over aggregate counts.
    reports = [attempt["report"] for step in ("build", "smoke")
               for attempt in stages.get(step, []) if attempt.get("report") and
               attempt["report"].get("built") and attempt["report"].get("load_ok")]
    if not reports:
        return None
    data = max(reversed(reports), key=lambda x: bool(x["stats"].get("largest_mesh_triangles")))
    if Path(data["entry"]).resolve() != entry.resolve():
        raise ValueError("build report from another scene")
    proof = None
    if limit:
        proof = partition_evidence(data, split, limit)
        data = split
        reports.append(split)
    stats = data["stats"]
    medium = {k: v for k, v in data["features"].items() if k.startswith("Medium ")}
    bound = None if stats.get("largest_mesh_triangles") else mesh_bound(source, entry, data)
    return dict(stats=stats, partition=proof, mesh_bound=bound, medium=medium, subsurface="Material subsurface" in data["features"],
                host_peak_mib=max(r.get("peak_rss_mib") or 0 for r in reports))


def load_reports(path, corpus, revision):
    if not path:
        return {}
    source = json.loads(path.read_text(encoding="utf-8-sig"))
    if source["corpus"] != revision:
        raise ValueError("build evidence from different corpus")
    source["base"] = corpus
    return source


def estimate(row, startup, active, opts):
    """Admit against both measured device budget and independent board limit."""
    measured = startup["device_memory"]
    budget = measured.get("device_budget_mib")
    inventory = row.get("inventory")
    if not budget:
        return dict(ready=False, reason="no live device budget in probe")
    if not inventory:
        return dict(ready=False, reason="missing successful scene build")
    stats = inventory["stats"]
    media = inventory["medium"]
    dense = {"Medium nanovdb", "Medium uniformgrid"} & media.keys()
    if media.keys() - {"Medium homogeneous", "Medium cloud"} - dense:
        return dict(ready=False, reason="unsupported medium upload")
    if dense and not all(stats.get(k) for k in ("volume_grids", "volume_instances",
                                                "volume_payload_bytes", "volume_instance_bytes")):
        return dict(ready=False, reason="missing dense volume payload inventory")
    spans = stats["spans"]
    curve_upload = 0.
    if spans:
        if spans > getattr(opts, "curve_span_limit", 0):
            return dict(ready=False, reason="curve staging outside configured probe range")
        # The PBRT path emits one primitive and four float4 controls per
        # Bezier span. Charge the full scene together, including orientation,
        # build scratch, copy buffers, AABBs, compaction and an allocation
        # margin per geometry. An explicit opt-in is needed on each adapter.
        # Without object definitions the placement count bounds the number
        # of curve objects, even when there is no per-object inventory.
        objects = stats.get("curve_geometries")
        if not objects:
            if stats.get("definitions", 1) or stats.get("instance_uses", 1):
                return dict(ready=False, reason="missing instanced curve allocation inventory")
            objects = stats["placements"]
        curve_upload = spans * 1024 / MIB + objects * 2
    n, v, tri, instances = (stats[k] for k in ("meshes", "vertices", "triangles", "placements"))
    pixels = row["width"] * row["height"]
    # build_and_archive_all caps a batch at 4M triangles but always
    # processes at least one geometry. A larger mesh is built on its own.
    # Use counts after displacement and subdivision, never PLY face counts.
    bound = inventory.get("mesh_bound") or {}
    largest = stats.get("largest_mesh_triangles") or bound.get("largest_mesh_triangles") or tri
    pair = min(tri, largest + stats.get("second_mesh_triangles", largest))
    batch = max(largest, min(4_000_000, pair))
    all_blas = (n * 65536 + tri * 160) / MIB
    bvh = min(opts.ooc_mib, all_blas)
    # Mirror the OOC cache's temporary co-residency ceiling. Growth is
    # opportunistic. Never spend the space pinned BLAS can borrow.
    peak_blas = min(all_blas, max(2 * opts.ooc_mib, opts.ooc_mib + 512))
    temporary = max(96., batch * 240 / MIB)
    # Bound the source vertices/indices/shading flags at full local size,
    # even for bindless auxiliary meshes. Build scratch and temporary BLAS
    # objects are released before uploading post-hit attributes and loading
    # resident BLAS. Count the latter separately at render time.
    source = (v * 16 + tri * 20) / MIB
    post_hit = (v * 32 + tri * 64) / MIB
    supports_map = startup.get("mapped_geometry_supported", False)
    if opts.local_geometry_mib and supports_map:
        # Only count the explicit optional-local limit when this exact
        # adapter demonstrated the mapped table placement code path.
        post_hit = min(post_hit, opts.local_geometry_mib + 384.)
    geometry = source + post_hit
    full_source = source
    limit = getattr(opts, "persistent_mesh_mib", 0)
    if limit:
        if (not inventory.get("partition") or not supports_map or not opts.local_geometry_mib or
                not startup.get("persistent_mesh") or
                startup["persistent_mesh"].get("limit") != limit * MIB or
                not {"persistent_vertices", "persistent_triangles"} <= stats.keys()):
            return dict(ready=False, reason="missing mapped post-split mesh limit evidence")
        # The exact persistent bound is enforced before scene source upload,
        # before archive fallback and before allocating the SVM arrays. Do not
        # subtract BLAS temporary positions or index upload costs from it.
        retained = (32 * stats["persistent_vertices"] + 20 * stats["persistent_triangles"]) / MIB
        if retained + opts.local_geometry_mib > limit:
            return dict(ready=False, reason="retained sources exceed explicit mesh limit")
        geometry = source = float(limit)
        # At most two builds per batch. The explicit source vertices cover
        # unused vertices and disconnected topology in the final mesh block.
        temporary += (2 * stats["largest_mesh_vertices"] * 16 + 12 * batch) / MIB
    placement = (instances * 4096 + n * 65536) / MIB
    # Keep the original admission allowance for an unknown texture set.
    # The child measures the actual layout after all acceleration builds.
    automatic = opts.vt_mib == "auto"
    textures = (1024 if automatic else opts.vt_mib) if stats["images"] else 0
    # A dense field is already expanded in the importer (including
    # NanoVDB). Count all packed floats plus staging and copy margin even
    # when the renderer can share the grid or map its backing store.
    dense_bytes = max(stats.get("volume_payload_bytes", 0), stats.get("volume_instance_bytes", 0))
    # The SVM voxel stream has 32-bit float element offsets and needs room
    # for inline procedural field tables in addition to dense fields.
    if dense_bytes + 4096 * stats.get("volume_grids", 0) >= 4 * 2**32:
        return dict(ready=False, reason="volume voxel stream exceeds safe indexing range")
    # Per instance allow for the full depth-7 octree (2,396,745 nodes of
    # 16 B), 128^3 extrema, and build/copy overhead. Reports predating
    # analytic cloud evaluation reserve separately for the 192^3 bake.
    volume = 3 * dense_bytes / MIB + 160 * stats.get("volume_instances", 0)
    if "volume_grids" not in stats:
        volume += 256 * media.get("Medium cloud", 0)
    # Structural estimate from vram_residency_planner.h plus safety factor
    # for actual shader frame, wavefront sort and transient scratch storage.
    frame_bytes = 512 + 192 + 128
    frame_bytes += 128 * bool(media) + 96 * inventory["subsurface"]
    if opts.spectrum != "rgb":
        frame_bytes += 192 + 48
    frame_mib = 2 * (opts.frame_capacity or FRAMES) * frame_bytes / MIB
    # Full allocation without optional pass elision is 308 bytes per
    # pixel: 18 float4 vectors (beauty, N, albedo, 12 lights, 3 guiding)
    # and 5 scalars. Position/coverage, geometric normal and object ID
    # need 3 additional float4 vectors in a GBuffer request.
    # Include the optional float4 camera-sample response plane even when
    # older reports did not contain the detector metadata.
    film = pixels * (400 if row.get("gbuffer") else 336) / MIB
    shader = max(512., startup["peaks"]["process_vram_mib"], measured["device_peak_mib"])
    fixed = shader + placement + textures + volume + curve_upload + 384.
    upload = fixed + source + temporary
    tracing = fixed + geometry + bvh + film + frame_mib
    required = max(upload, tracing)
    allowance = min(opts.max_vram_mib-active, budget-active-512.,
                    budget-measured["device_start_mib"]-768.)
    # An explicit ceiling opts into elastic VT. Keep a quarter of the
    # remaining slack for unmodelled transient allocations. VT's pool
    # planner still caps each format at its actual virtual page demand.
    ceiling = getattr(opts, "vt_max_mib", 0)
    growth = 0
    if not automatic and textures and ceiling > textures:
        peak = max(upload, tracing + peak_blas - bvh)
        growth = min(ceiling - textures, max(0, int((allowance - peak) * 0.75)))
        textures += growth
        upload += growth
        tracing += growth
        required = max(upload, tracing)
    # Process budget and whole-card PDH have distinct accounting. Requiring
    # both headroom tests is intentionally conservative.
    return dict(ready=allowance >= required,
                reason="" if allowance >= required else "scene admission estimate exceeds live allowance",
                whole_card_mib=active, device_budget_mib=budget, allowance_mib=allowance,
                required_mib=required, upload_mib=upload, tracing_mib=tracing, geometry_mib=geometry,
                temporary_mib=temporary, placement_mib=placement, shader_floor_mib=shader,
                curve_spans=spans, curve_upload_mib=curve_upload,
                source_mib=source, full_source_mib=full_source, persistent_mesh_mib=limit,
                post_hit_mib=post_hit, mapped=bool(opts.local_geometry_mib and supports_map),
                largest_mesh_triangles=largest, largest_build_batch_triangles=batch,
                bvh_mib=bvh, bvh_peak_mib=peak_blas, textures_mib=textures,
                vt_mib="auto" if automatic else opts.vt_mib + growth, vt_growth_mib=growth,
                volume_mib=volume, volume_payload_mib=dense_bytes/MIB,
                frame_bytes=frame_bytes, reserved_frame_mib=frame_mib, film_mib=film,
                largest_mesh_known=bool(stats.get("largest_mesh_triangles")), equivalent_world=bound or None,
                mesh_count=n, vertices=v, triangles=tri, placements=instances,
                host_request_mib=max(opts.start_host_mib, inventory["host_peak_mib"] * 1.4 + opts.reserve_mib + opts.vt_host_mib))
