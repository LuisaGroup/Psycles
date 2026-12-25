"""Guarded PBRT validation on Windows Vulkan. Full frame unless a diagnostic is requested.

The manifest comes from pbrt_corpus.py. Pass --entry for each requested shot in
order. Without --run this only prints the proposed list and checks pins.
Each invocation uses a fresh directory and acquires the shared GPU queue once.
Create yield.request inside that directory to relinquish the lock after the
current frame. No existing render process is interrupted.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes as ct
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from pbrt_corpus import CORPUS, ORACLE, available_mib, child_mib, git, save, vt_budget
from pbrt_preflight import device_samples, estimate, load_reports, stage_counts, mesh_block_fingerprint
from pbrt_cpu_reference import classify, reference


LOCK = r"Local\Psycles.SerialGpuQueue"
MIB = 2**20
RUNTIME = "psycles_render_pbrt_scene.exe"


def current():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def event(dest, status, **details):
    record = dict(utc=current(), pid=os.getpid(), state=status, **details)
    with (dest / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


@contextlib.contextmanager
def exclusive_gpu(dest):
    k = ct.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.restype = ct.c_void_p
    k.CreateMutexW.argtypes = (ct.c_void_p, ct.c_int, ct.c_wchar_p)
    k.WaitForSingleObject.argtypes = (ct.c_void_p, ct.c_uint32)
    k.WaitForSingleObject.restype = ct.c_uint32
    k.ReleaseMutex.argtypes = k.CloseHandle.argtypes = (ct.c_void_p,)
    lock = k.CreateMutexW(None, False, LOCK)
    if not lock:
        raise ct.WinError(ct.get_last_error())
    try:
        event(dest, "queued", mutex=LOCK)
        status = k.WaitForSingleObject(lock, 0xffffffff)
        if status not in (0, 0x80):
            raise ct.WinError(ct.get_last_error())
        try:
            event(dest, "acquired", abandoned=(status == 0x80))
            yield
        finally:
            if not k.ReleaseMutex(lock):
                raise ct.WinError(ct.get_last_error())
            event(dest, "released")
    finally:
        k.CloseHandle(lock)


class _Value(ct.Structure):
    _fields_ = [("status", ct.c_uint32), ("bytes", ct.c_int64)]


class _Counter(ct.Structure):
    _fields_ = [("name", ct.c_wchar_p), ("data", _Value)]


class VideoMemory:
    """Read English PDH counters, with no global changes or helper services."""
    def __init__(self):
        self.pdh = ct.WinDLL("pdh")
        self.query = ct.c_void_p()
        self.counters = {}
        self.buffer = ct.create_string_buffer(2**18)

    def __enter__(self):
        if self.pdh.PdhOpenQueryW(None, 0, ct.byref(self.query)):
            raise RuntimeError("cannot open GPU memory counters")
        for kind in ("Adapter", "Process"):
            counter = ct.c_void_p()
            path = rf"\GPU {kind} Memory(*)\Dedicated Usage"
            if self.pdh.PdhAddEnglishCounterW(self.query, path, 0, ct.byref(counter)):
                self.pdh.PdhCloseQuery(self.query)
                raise RuntimeError("cannot read " + path)
            self.counters[kind] = counter
        return self

    def read(self, kind):
        size, count = ct.c_uint32(len(self.buffer)), ct.c_uint32()
        rc = self.pdh.PdhGetFormattedCounterArrayW(self.counters[kind], 0x400,
                                                   ct.byref(size), ct.byref(count), self.buffer)
        if rc:
            return {}
        counters = ct.cast(self.buffer, ct.POINTER(_Counter))
        return {x.name: x.data.bytes/MIB for x in counters[:count.value]
                if x.name and x.data.status in (0, 1)}

    def sample(self, pid=None):
        if self.pdh.PdhCollectQueryData(self.query):
            return None, None
        adapter = self.read("Adapter")
        used = max(adapter.values(), default=None)
        process = None
        if pid is not None:
            p = self.read("Process")
            process = sum(v for k, v in p.items() if k.startswith(f"pid_{pid}_")) if p else None
        return used, process

    def __exit__(self, *args):
        self.pdh.PdhCloseQuery(self.query)


def live_renders():
    data = subprocess.check_output(["tasklist.exe", "/FO", "CSV", "/NH"],
                                   creationflags=subprocess.CREATE_NO_WINDOW)
    names = ("psycles", "pbrt", "blender", "usdrecord", "husk", "prman", "hdprman", "typhoon")
    return [(item[0], item[1]) for item in csv.reader(data.decode("mbcs", "replace").splitlines())
            if len(item) > 1 and item[0].lower().startswith(names)]


def ready(opts, video, label, row=None, probe=None, accepted=None):
    # Bound the wait inside the queue. A busy card postpones the group, never
    # authorizes competing work or termination of any other program.
    for retry in range(opts.preflight_attempts):
        active, cpu = classify(live_renders(), getattr(opts, "cpu_reference", None))
        ram, commit = available_mib()
        used, _ = video.sample()
        disk = shutil.disk_usage(opts.output).free/MIB
        board_limit = opts.start_vram_mib
        required_host = opts.start_host_mib
        plan = None
        if opts.planning_evidence:
            if label == "device-list" or (row and row["startup"]):
                board_limit = opts.probe_vram_mib
            elif row and probe and used is not None:
                plan = estimate(row, probe, used, opts)
                board_limit = opts.max_vram_mib if plan["ready"] else -1.
                required_host = plan.get("host_request_mib", required_host)
        event(opts.output, "preflight", label=label, active=active, verified_cpu=cpu, free_ram_mib=ram,
              free_commit_mib=commit, whole_card_mib=used, free_disk_mib=disk, plan=plan)
        if not active and used is not None and used <= board_limit and min(
                ram, commit) >= required_host and disk >= opts.disk_mib:
            if plan is not None and accepted is not None:
                accepted.update(plan)
            return True
        if plan and not plan["ready"] and plan.get("allowance_mib", 0) + used < plan.get("required_mib", 1e10):
            # Even a completely idle adapter cannot pass this planning gate.
            return False
        if retry+1 < opts.preflight_attempts:
            time.sleep(10)
    return False


def environment(out, host_mib=2048):
    # Override only this job, never the shell or another run. Do not inherit
    # a different project's scene toggles, aperture or benchmark settings.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PSYCLES_", "LUISA_"))}
    explicit = {
        "LUISA_VULKAN_USE_XIR": "1",
        "LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV": "1",
        "LUISA_VULKAN_DISABLE_DXC": "1",
        "PSYCLES_SAMPLE_AUDIT": "1",
        "PSYCLES_SPECTRUM_AUDIT": "1",
        "PSYCLES_VOLUME_SHADOW_AUDIT": "1",
        "PSYCLES_PRINT_RENDER_UTILIZATION": "1",
        "PSYCLES_VT_CACHE": "1",
        "PSYCLES_VT_STATS": "1",
        "PSYCLES_VT_HOST_CACHE_MB": str(host_mib),
        "PSYCLES_VT_COMPRESSION": "off",
        "PSYCLES_VT_PREPACK_DIR": str(out / "vt"),
        "PSYCLES_OOC_ACCEL": "1",
        "PSYCLES_OOC_ACCEL_STORAGE": "disk",
        "PSYCLES_OOC_ACCEL_DIR": str(out / "blas"),
        "PSYCLES_OOC_ACCEL_BUILD_BATCH": "2",
        "PSYCLES_OOC_ACCEL_STATS": "1",
        "PSYCLES_OOC_HOST_GEOMETRY": "1",
    }
    return {**env, **explicit}, explicit


def verify_runtime(runtime):
    fingerprints = json.loads((runtime / "runtime.json").read_text(encoding="utf-8-sig"))
    pinned = fingerprints["sha256"]
    files = {p.name for p in runtime.iterdir() if p.suffix.lower() in (".dll", ".exe")}
    if not {RUNTIME, "luisa-backend-vk.dll"} <= files or files != set(pinned):
        raise ValueError("missing or unrecorded runtime binaries")
    for filename, digest in pinned.items():
        if hashlib.sha256((runtime / filename).read_bytes()).hexdigest() != digest.lower():
            raise ValueError(f"runtime hash mismatch for {filename}")
    return fingerprints


def adapter(opts):
    command = [str(opts.runtime / RUNTIME), "--list-devices", "vk"]
    listing = subprocess.run(command, cwd=opts.output, env=environment(opts.output)[0],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             timeout=45, creationflags=subprocess.CREATE_NO_WINDOW)
    (opts.output / "devices.log").write_bytes(listing.stdout)
    listing.check_returncode()
    rows = re.findall(r"^vk\[(\d+)\]\s+(.+?)\s*$", listing.stdout.decode(errors="replace"), re.M)
    match = [(int(i), name) for i, name in rows if opts.adapter.lower() in name.lower()]
    if len(match) != 1:
        raise ValueError(f"expected a unique {opts.adapter} adapter, saw {rows}")
    return match[0]


def frames(opts):
    manifest = json.loads((opts.parse / "manifest.json").read_text(encoding="utf-8"))
    if manifest["corpus"] != CORPUS or git(opts.corpus, "rev-parse", "HEAD") != CORPUS:
        raise ValueError("source pin mismatch")
    if git(opts.corpus, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("modified PBRT corpus")
    if len(set(opts.entry)) != len(opts.entry):
        raise ValueError("duplicate entry in visual queue")
    boxes = None
    if opts.diagnostic_windows:
        boxes = json.loads(opts.diagnostic_windows.read_text(encoding="utf-8-sig"))
        if set(boxes) != set(opts.entry):
            raise ValueError("provide one diagnostic pixel window per requested entry")
    rows = []
    if opts.startup:
        test = Path(__file__).resolve().parents[2] / "tests/fixtures/pbrt" / (
            "scattering_resources.pbrt" if opts.material_probe else "resources.pbrt")
        rows.append(dict(label="_startup", entry=str(test.resolve(strict=True)),
                         width=96, height=64, spp=1, depth=4, startup=True, gbuffer=opts.gbuffer or opts.authored_gbuffer))
    for entry in opts.entry:
        if entry not in manifest["entries"]:
            raise ValueError("not a renderable entry " + entry)
        report = opts.parse / "parse" / Path(entry).with_suffix("") / "report.json"
        data = json.loads(report.read_text(encoding="utf-8"))
        if not (data["parsed"] and data["assets_ok"] and data["load_ok"]):
            raise ValueError(f"source did not pass parse/assets {entry}")
        scene = (opts.corpus / entry).resolve(strict=True)
        if scene != Path(data["entry"]).resolve():
            raise ValueError("manifest points at a different package")
        w, h = data["source_width"], data["source_height"]
        scale = opts.long_edge / max(w, h)
        if w <= 0 or h <= 0:
            raise ValueError("invalid authored film dimensions")
        rows.append(dict(label=Path(entry).with_suffix("").as_posix(), entry=str(scene),
                         camera=data["camera"], source_film=data["film"],
                         source_dimensions=[w, h], width=int(w*scale+.5), height=int(h*scale+.5),
                         spp=opts.spp, depth=data["source_depth"], startup=False,
                         gbuffer=opts.gbuffer or (opts.authored_gbuffer and data["film"] == "gbuffer")))
        if opts.diagnostic_max_depth is not None:
            rows[-1]["authored_depth"] = rows[-1]["depth"]
            rows[-1]["depth"] = opts.diagnostic_max_depth
            rows[-1]["diagnostic_depth"] = True
        if boxes is not None:
            box = boxes[entry]
            if not isinstance(box, list) or len(box) != 4 or any(type(x) is not int for x in box):
                raise ValueError("pixel window must contain four integers")
            if not (0 <= box[0] < box[1] <= rows[-1]["width"]
                    and 0 <= box[2] < box[3] <= rows[-1]["height"]):
                raise ValueError("invalid diagnostic bounds " + entry)
            rows[-1]["diagnostic_window"] = box
    if opts.planning_evidence:
        source = load_reports(opts.planning_evidence, opts.corpus, CORPUS)
        split = (json.loads(opts.partition_report.read_text(encoding="utf-8-sig"))
                 if opts.partition_report else None)
        for row in rows:
            row["inventory"] = stage_counts(source, row, split, opts.mesh_block_triangles)
            if opts.mesh_block_triangles and row["inventory"]:
                compact = row["inventory"]["stats"].get("spatial_mesh_blocks", False)
                if compact != opts.spatial_mesh_blocks:
                    raise ValueError("spatial settings differ from post-partition evidence")
    return rows


def counters(text):
    result = {}
    curves = {}
    for line in text.splitlines():
        if "[CURVE] " in line:
            for key, value in re.findall(r"\b([a-z_]+)=(\d+)\b(?!\.)", line.split("[CURVE] ", 1)[1]):
                curves[key] = int(value)
    if curves:
        result["CURVE"] = curves
    for line in text.splitlines():
        for name in ("VT_CACHE", "OOC_ACCEL", "OOC_PART"):
            tag = f"PSYCLES_{name}_STATS_JSON="
            if tag in line:
                result[name] = json.JSONDecoder().raw_decode(line.split(tag, 1)[1].lstrip())[0]
    return result


def check_images(out, row):
    import numpy as np
    import OpenImageIO as oiio
    oiio.attribute("threads", 1)
    stat = {}
    for filename in ("linear.exr", "preview.png"):
        image = oiio.ImageInput.open(str(out / filename))
        if not image:
            raise ValueError("missing or unreadable " + filename)
        try:
            s = image.spec()
            x0, x1, y0, y1 = row.get("diagnostic_window", [0, row["width"], 0, row["height"]])
            full = (s.x, s.y, s.width, s.height) == (0, 0, row["width"], row["height"])
            if not full and (s.x, s.y, s.width, s.height) != (0, 0, x1-x0, y1-y0):
                raise ValueError("wrong image extent")
            names = s.channelnames
            pixels = image.read_image(format=oiio.FLOAT)
        finally:
            image.close()
        if not np.isfinite(pixels).all():
            raise ValueError("nonfinite image")
        if full and "diagnostic_window" in row:
            if filename.endswith("exr"):
                all_count = pixels[:, :, names.index("ViewLayer.SampleCount.X")]
                if np.count_nonzero(all_count) != (x1-x0)*(y1-y0):
                    raise ValueError("unexpected nonempty pixel count for diagnostic")
            pixels = pixels[y0:y1, x0:x1]
        if filename.endswith("exr"):
            count = pixels[:, :, names.index("ViewLayer.SampleCount.X")]
            if not np.all(count == row["spp"]):
                raise ValueError(f"sample count mismatch {count.min()}..{count.max()}")
            stat["sample_count"] = [int(count.min()), int(count.max())]
            if row.get("gbuffer"):
                expected = {"ViewLayer."+name+"."+c for name in ("P","N","Ns") for c in "XYZ"}
                if not expected.issubset(names):
                    raise ValueError(f"missing GBuffer data {expected.difference(names)}")
                coverage = pixels[:,:,names.index("ViewLayer.P.A")]
                if np.any(coverage < -1e-6) or np.any(coverage > 1.000001):
                    raise ValueError("invalid primary surface coverage")
                stat["first_hit_pixels"] = int((coverage > 0.).sum())
                stat["full_coverage_pixels"] = int((coverage >= .999999).sum())
            rgb = pixels[:, :, [names.index("ViewLayer.Combined."+c) for c in "RGB"]]
            stat["linear_mean_rgb"] = rgb.mean((0,1), dtype=np.float64).tolist()
            stat["pixels_negative_channel"] = int(np.any(rgb < 0., axis=2).sum())
            stat["pixels_all_negative"] = int(np.all(rgb < 0., axis=2).sum())
            stat["linear_min"] = float(rgb.min())
            stat["linear_max"] = float(rgb.max())
        else:
            stat["display_mean_rgb"] = pixels[:, :, :3].mean((0,1), dtype=np.float64).tolist()
            stat["display_clipped_fraction"] = float((pixels[:, :, :3] >= 1.).mean())
    if stat["linear_max"] <= 0.:
        raise ValueError("black frame")
    return stat


def monitor(opts, out, row, command, video, env):
    start = time.monotonic()
    peaks = dict(whole_card_mib=0., process_vram_mib=0., rss_mib=0., commit_mib=0.)
    lows = dict(free_ram_mib=1e10, free_commit_mib=1e10)
    reason = None
    with (out / "run.log").open("wb") as log, (out / "memory.csv").open("w", newline="") as stats:
        writer = csv.writer(stats)
        writer.writerow(["elapsed_s", *peaks.keys(), *lows.keys()])
        with subprocess.Popen(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW) as p:
            event(opts.output, "launch", label=row["label"], renderer_pid=p.pid, argv=command)
            while p.poll() is None:
                elapsed = time.monotonic() - start
                used, process = video.sample(p.pid)
                rss, commit = child_mib(p)
                ram, free_commit = available_mib()
                writer.writerow([elapsed, used, process, rss, commit, ram, free_commit])
                stats.flush()
                for key, value in zip(peaks, (used, process, rss, commit)):
                    peaks[key] = max(peaks[key], value or 0.)
                lows["free_ram_mib"] = min(lows["free_ram_mib"], ram)
                lows["free_commit_mib"] = min(lows["free_commit_mib"], free_commit)
                if min(ram, free_commit) < opts.reserve_mib:
                    reason = "host reserve"
                if used is not None and used > opts.max_vram_mib:
                    reason = "dedicated memory reserve"
                if elapsed > opts.timeout:
                    reason = "timeout"
                if reason:
                    # Only stop this child, never an already-running GPU job.
                    p.terminate()
                    p.wait()
                    break
                try:
                    p.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
    return dict(exit=p.returncode, stop=reason, process_s=time.monotonic()-start, peaks=peaks, lows=lows)


def render(opts, row, device, video, plan=None):
    out = opts.output / row["label"]
    out.mkdir(parents=True)
    env, settings = environment(out, opts.vt_host_mib)
    if opts.planning_evidence:
        settings["PSYCLES_VRAM_TRACE"] = "1"
        if (row.get("inventory") or {}).get("stats", {}).get("spans"):
            settings["PSYCLES_CURVE_PROFILE"] = "1"
            settings["PSYCLES_CURVE_PROFILE_LOG2"] = "12"
        if opts.persistent_mesh_mib:
            settings["PSYCLES_OOC_PERSISTENT_MESH_LIMIT_MIB"] = str(opts.persistent_mesh_mib)
            # Demand-paged BLAS from the outset. Do not expand a partial warm
            # cache to all available memory on these explicitly capped jobs.
            settings["PSYCLES_OOC_ACCEL_INITIAL_RESIDENT"] = "0"
        if opts.local_geometry_mib:
            settings["PSYCLES_OOC_LOCAL_GEOMETRY_LIMIT_MIB"] = str(opts.local_geometry_mib)
        env.update(settings)
    command = [str(opts.runtime / RUNTIME), row["entry"], "--backend", "vk", "--device-index", str(device[0]),
               "--scheduler", "wavefront-staged", "--spectrum", opts.spectrum,
               "--width", str(row["width"]), "--height", str(row["height"]),
               "--spp", str(row["spp"]), "--seed", str(opts.seed),
               "--vt-mib", str(plan["vt_mib"] if plan else opts.vt_mib), "--ooc-mib", str(opts.ooc_mib),
               "--exr", str(out / "linear.exr"), "--png", str(out / "preview.png"),
               "--report", str(out / "report.json")]
    # Request the complete film for visual validation, including sources
    # with authored test crop windows.
    box = row.get("diagnostic_window", [0, row["width"], 0, row["height"]])
    command.extend(["--pixelbounds", ",".join(map(str, box))])
    if opts.mesh_block_triangles:
        command.extend(["--mesh-block-triangles", str(opts.mesh_block_triangles)])
        if opts.spatial_mesh_blocks:
            command.append("--spatial-mesh-blocks")
    if row.get("diagnostic_depth"):
        command.extend(["--max-depth", str(row["depth"])])
    if opts.frame_capacity:
        command.extend(["--frame-capacity", str(opts.frame_capacity)])
    if opts.adaptive_capacity:
        command.append("--adaptive-capacity")
    if row["gbuffer"]:
        command.append("--gbuffer")
    if opts.multi_ggx:
        command.append("--multi-ggx")
    if opts.binding_audit:
        settings["PSYCLES_SVM_BINDING_AUDIT"] = "1"
        env.update(settings)
        command.extend(["--bindings", str(out / "bindings.jsonl")])
    data = dict(frame=row, argv=command, environment=settings, device=device, status="started")
    save(out / "settings.json", data)
    try:
        data.update(monitor(opts, out, row, command, video, env))
        data["device_memory"] = device_samples(out)
        if data["exit"] or data["stop"]:
            raise RuntimeError(data["stop"] or f"renderer returned {data['exit']}")
        text = (out / "run.log").read_text(encoding="utf-8", errors="replace")
        if f"Requested vk[{device[0]}] {device[1]}" not in text:
            raise ValueError("selected device was not confirmed")
        data["counters"] = counters(text)
        data["shadow_guard_hits"] = [int(v) for v in re.findall(r"PSYCLES_VOLUME_SHADOW_GUARD_HITS=(\d+)", text)]
        data["kernel_spectrum"] = re.findall(r"PSYCLES_KERNEL_SPECTRUM=(\w+)", text)
        plugin = {"xyz3": "xyz3", "rgb": "srgb", "hero4": "hero_4"}[opts.spectrum]
        if opts.require_spectrum_audit and not data["kernel_spectrum"]:
            raise ValueError("runtime did not report the resolved spectrum plugin")
        if any(mode != plugin for mode in data["kernel_spectrum"]):
            raise ValueError("unexpected kernel spectrum")
        if "PSYCLES_CURVE_PROFILE" in settings:
            profile = data["counters"].get("CURVE", {})
            if (profile.get("segments") != row["inventory"]["stats"]["spans"] or
                    not {"live_buffer_bytes", "max_batch_scratch_requested_bytes",
                         "max_batch_aabb_bytes", "max_batch_copy_bytes"}.issubset(profile)):
                raise ValueError("incomplete curve upload or missing profile telemetry")
        data["mapped_geometry_supported"] = "[ResidencyPlanner] Stage-B SVM placement:" in text
        data["residency"] = [line for line in text.splitlines() if "[ResidencyPlanner]" in line]
        if opts.persistent_mesh_mib:
            samples = re.findall(r"PSYCLES_PERSISTENT_MESH retained=(\d+) tables=(\d+) limit=(\d+)", text)
            if not samples:
                raise ValueError("requested persistent mesh limit was not confirmed by this runtime")
            for retained, tables, limit in samples:
                if (int(limit) != opts.persistent_mesh_mib * MIB or
                        int(retained) + int(tables) > int(limit)):
                    raise ValueError("persistent mesh accounting mismatch")
            data["persistent_mesh"] = dict(retained=int(retained), tables=int(tables), limit=int(limit))
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        if not all(report[k] for k in ("finite", "complete", "load_ok", "built", "parsed", "assets_ok")):
            raise ValueError("missing or partial output")
        if report["spectrum"] != opts.spectrum or report["seed"] != opts.seed:
            raise ValueError("unexpected sampler settings")
        data["illuminant_tables"] = [
            {"slot": int(slot), "profile": int(profile), "offset": int(offset),
             "bytes": int(size), "filter": mode}
            for slot, profile, offset, size, mode in re.findall(
                r"PSYCLES_ILLUMINANT slot=(\d+) profile=(\d+) offset=(\d+) bytes=(\d+) filter=(\w+)", text)]
        data["film_detector"] = {k: report[k] for k in (
            "sensor", "white_balance_kelvin", "sensor_max_component", "sensor_limit_space",
            "sensor_interpolated", "film_exposure", "shutter_samples") if k in report}
        data["multi_ggx"] = report.get("multi_ggx", False)
        if data["multi_ggx"] is not opts.multi_ggx:
            raise ValueError("unexpected PBRT microfacet compensation mode")
        if opts.multi_ggx and "PBRT_MULTI_GGX=1" not in text.splitlines():
            raise ValueError("missing multi-GGX audit")
        if opts.mesh_block_triangles:
            stats = report["stats"]
            if (stats.get("mesh_block_triangles") != opts.mesh_block_triangles or
                    stats.get("spatial_mesh_blocks", False) != opts.spatial_mesh_blocks):
                raise ValueError("requested mesh partition not confirmed")
            if not row["startup"]:
                expected = row["inventory"]["stats"]
                if (mesh_block_fingerprint(report["mesh_blocks"]) !=
                        row["inventory"]["partition"]["block_sha256"]):
                    raise ValueError("changed source primitive map")
                for key in ("source_vertices", "shapes", "mesh_block_triangles", "split_shapes",
                            "triangles", "vertices", "largest_mesh_triangles", "placements",
                            "materials", "images", "media", "spans", "area_shapes"):
                    if stats.get(key) != expected.get(key):
                        raise ValueError("partitioned inventory mismatch for " + key)
        if row.get("diagnostic_depth") and report.get("source_depth") != row["authored_depth"]:
            raise ValueError("authored path depth differs from the inventory")
        if report["window"] != box or report["max_depth"] != row["depth"]:
            raise ValueError("unexpected crop or depth")
        data.update({k: report[k] for k in ("render_s", "compile_s", "load_s", "wall_s", "stats",
                                           "peak_rss_mib", "peak_vram_mib", "approximations", "diagnostics")})
        data["image"] = check_images(out, row)
        data["status"] = "finite"
    except Exception as err:
        data.update(status="blocked" if data.get("stop") else "failed", error=str(err))
    save(out / "result.json", data)
    event(opts.output, data["status"], label=row["label"], result=str(out / "result.json"),
          elapsed_s=data.get("process_s"), render_s=data.get("render_s"), error=data.get("error"))
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("parse", type=Path)
    p.add_argument("runtime", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--entry", action="append", required=True)
    p.add_argument("--startup", action="store_true")
    p.add_argument("--material-probe", action="store_true",
                   help="exercise the physical layered dielectric and conductor during startup")
    p.add_argument("--adapter", required=True)
    p.add_argument("--long-edge", type=int, default=2048)
    p.add_argument("--spp", type=int, default=64)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--diagnostic-max-depth", type=int, default=None,
                   help="override authored bounce depth only in a separate diagnostic run")
    p.add_argument("--diagnostic-windows", type=Path,
                   help="Diagnostic only. JSON mapping each entry to [x0,x1,y0,y1] in source camera framing")
    p.add_argument("--partition-report", type=Path,
                   help="A successful --inspect --mesh-block-triangles report of the same world")
    p.add_argument("--persistent-mesh-mib", type=int, default=0,
                   help="require a measured cap for retained triangle sources and local SVM tables")
    p.add_argument("--spatial-mesh-blocks", action="store_true",
                   help="Use spatial grouping with verified source primitive IDs")
    p.add_argument("--mesh-block-triangles", type=int, default=0,
                   help="Subdivide large post-displacement meshes into bounded triangle buffers")
    p.add_argument("--frame-capacity", type=int, default=0)
    p.add_argument("--adaptive-capacity", action="store_true")
    p.add_argument("--gbuffer", action="store_true")
    p.add_argument("--authored-gbuffer", action="store_true",
                   help="Request diagnostic channels only for GBuffer film entries and startup")
    p.add_argument("--local-geometry-mib", type=int, default=0,
                   help="bound optional local SVM geometry retention in measured mode")
    p.add_argument("--curve-span-limit", type=int, default=0,
                   help="opt in to profiled curve uploads up to this many total spans "
                        "after adapter-specific capacity review (one batch maximum)")
    p.add_argument("--vt-mib", type=vt_budget,
                   help="auto (default) or fixed atlas MiB. --vt-max-mib defaults the base to 1024")
    p.add_argument("--vt-max-mib", type=int, default=0,
                   help="allow per-frame VT growth up to this ceiling in measured mode")
    p.add_argument("--vt-host-mib", type=int, default=2048, help="Uncompressed source decode cache")
    p.add_argument("--ooc-mib", type=int, default=4096)
    p.add_argument("--spectrum", choices=["rgb", "xyz3", "hero4"], default="xyz3")
    p.add_argument("--multi-ggx", action="store_true",
                   help="enable multiple-scattering compensation for bare rough interfaces")
    p.add_argument("--binding-audit", action="store_true",
                   help="record graph, instance and compiled SVM material/image assignments")
    p.add_argument("--require-spectrum-audit", action="store_true",
                   help="require a resolved kernel plugin log from an audit-capable build")
    p.add_argument("--start-vram-mib", type=int, default=2400)
    p.add_argument("--cpu-reference", type=Path,
                   help="allow only verified CPU reference windows from this pinned pbrt.exe")
    p.add_argument("--planning-evidence", type=Path,
                   help="per-scene estimates using a pbrt_report.py JSON and live startup probe")
    p.add_argument("--probe-vram-mib", type=int, default=4608,
                   help="maximum existing board usage for tiny probe in measured mode")
    p.add_argument("--max-vram-mib", type=int, default=15104)
    p.add_argument("--start-host-mib", type=int, default=65536)
    p.add_argument("--reserve-mib", type=int, default=16384)
    p.add_argument("--disk-mib", type=int, default=24576)
    p.add_argument("--preflight-attempts", type=int, default=6)
    p.add_argument("--timeout", type=int, default=5400)
    p.add_argument("--run", action="store_true")
    opts = p.parse_args()
    if opts.vt_mib is None:
        opts.vt_mib = 1024 if opts.vt_max_mib else "auto"
    if not opts.vt_mib or min(opts.spp, opts.long_edge, opts.ooc_mib, opts.timeout,
           opts.start_vram_mib, opts.max_vram_mib, opts.start_host_mib, opts.reserve_mib) <= 0:
        p.error("positive sample, image and budget settings required")
    if opts.vt_max_mib and (not opts.planning_evidence or opts.vt_mib == "auto" or
                            opts.vt_max_mib < opts.vt_mib):
        p.error("--vt-max-mib requires measured mode with a numeric base and must be at least --vt-mib")
    if min(opts.local_geometry_mib, opts.frame_capacity) < 0:
        p.error("negative resource limit")
    if not 0 <= opts.curve_span_limit <= 4_000_000 or (opts.curve_span_limit and not opts.planning_evidence):
        p.error("--curve-span-limit requires measured mode and at most 4M spans")
    if opts.diagnostic_max_depth is not None and not 0 <= opts.diagnostic_max_depth <= 1024:
        p.error("expected a diagnostic depth from 0 through 1024")
    if opts.spatial_mesh_blocks and not opts.mesh_block_triangles:
        p.error("spatial blocks require a nonzero triangle limit")
    if not 0 <= opts.mesh_block_triangles <= 8_000_000:
        p.error("mesh blocks require at most 8M triangles")
    if bool(opts.mesh_block_triangles) != bool(opts.partition_report):
        p.error("--mesh-block-triangles and --partition-report must be provided together")
    if opts.mesh_block_triangles and not opts.planning_evidence:
        p.error("mesh blocks require post-partition planning evidence")
    if (opts.persistent_mesh_mib < 0 or
            (opts.persistent_mesh_mib and not (opts.mesh_block_triangles and opts.local_geometry_mib))):
        p.error("persistent mesh accounting requires partition evidence and a local placement budget")
    if opts.local_geometry_mib and not opts.planning_evidence:
        p.error("--local-geometry-mib requires --planning-evidence")
    if opts.planning_evidence:
        if not opts.startup or not (0 < opts.probe_vram_mib < opts.max_vram_mib):
            p.error("measured mode requires --startup and a conservative probe limit")
        opts.planning_evidence = opts.planning_evidence.resolve(strict=True)
    for key in ("corpus", "parse", "runtime", "output"):
        setattr(opts, key, getattr(opts, key).resolve())
    if opts.output.exists() or opts.output.is_relative_to(opts.corpus):
        p.error("choose a fresh folder outside the corpus")
    if opts.cpu_reference:
        opts.cpu_reference = reference(opts.cpu_reference)
    rows = frames(opts)
    runtime = verify_runtime(opts.runtime)
    if opts.vt_host_mib <= 0:
        p.error("--vt-host-mib must be positive")
    if not opts.run:
        print(json.dumps(rows, indent=2))
        return
    if os.name != "nt":
        p.error("this queue uses Windows GPU telemetry and mutexes")
    opts.output.mkdir(parents=True)
    save(opts.output / "queue.json", dict(corpus=CORPUS, pbrt=ORACLE, runtime=runtime, frames=rows,
                                         options={k: str(v) for k, v in vars(opts).items()}))
    with exclusive_gpu(opts.output), VideoMemory() as video:
        verify_runtime(opts.runtime)
        if not ready(opts, video, "device-list"):
            event(opts.output, "deferred", reason="unsafe preflight")
            return 2
        device = adapter(opts)
        event(opts.output, "device", adapter=device)
        failures = 0
        probe = None
        for row in rows:
            if (opts.output / "yield.request").is_file():
                event(opts.output, "yielded", next_label=row["label"])
                return 4
            plan = {}
            if not ready(opts, video, row["label"], row, probe, plan):
                event(opts.output, "deferred", label=row["label"], reason="unsafe preflight")
                if row["startup"] or not opts.planning_evidence:
                    return 2
                failures += 1
                continue
            data = render(opts, row, device, video, plan)
            if data["status"] != "finite":
                failures += 1
            if row["startup"]:
                probe = data
            startup = data.get("counters", {})
            if row["startup"] and (data["status"] != "finite" or
                                   not startup.get("OOC_ACCEL", {}).get("supported") or
                                   startup.get("VT_CACHE", {}).get("tiles_loaded", 0) < 1 or
                                   startup.get("VT_CACHE", {}).get("total_images", 0) < 1):
                event(opts.output, "deferred", reason="startup did not confirm Vulkan, VT and OOC")
                return 3
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
