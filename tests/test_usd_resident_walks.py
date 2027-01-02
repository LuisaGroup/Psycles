"""Check resident and paged inputs on the same textured plate and audit staged frames."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from test_usd_opaque_reflection import read_rgb
from test_usd_texture_sampling import fixture, secondary_fixture


def stats(log, key):
    entries = re.findall(key + r"=(\{.*\})", log)
    assert entries, key
    return json.loads(entries[-1])


def check_frame(log, label):
    graphs = [part for part in log.split("Psycles Coro graph ")[1:] if part.startswith(f"'{label}'")]
    assert graphs, f"missing frame graph for {label}"
    for graph in graphs:
        header = re.match(rf"'{label}' graph_nodes=(\d+) graph_edges=(\d+) domains=(\d+)", graph)
        assert header, graph[:160]
        total_nodes, total_edges, domains = map(int, header.groups())
        plans = graph.split("Psycles Coro plan ")[1:]
        assert len(plans) == domains > 0
        seen = set()
        count_edges = 0
        for domain, plan in enumerate(plans):
            shape = re.match(rf"'{label}' domain={domain} fields=(\d+) struct_bytes=(\d+) "
                             r"capacity=(\d+) storage_bytes=(\d+) domain_nodes=(\d+) domain_edges=(\d+)", plan)
            assert shape, plan[:160]
            fields, stride, capacity, storage, node_count, edge_count = map(int, shape.groups())
            assert fields and stride and capacity and storage
            tag = rf"'{label}' domain={domain} "
            inputs = re.findall(rf"Coro inputs {tag}supplied=(\d+) \[([0-9,]*)\]", plan)
            nodes = re.findall(rf"Coro node {tag}index=(\d+) name='([^']+)' read=(\d+) "
                               r"\[([0-9,]*)\].*? scheduler_read=(\d+)", plan)
            edges = re.findall(rf"Coro edge {tag}from=(\d+) to=(\d+) write=(\d+) \[([0-9,]*)\]", plan)
            assert len(inputs) == 1 and len(nodes) == node_count and len(edges) == edge_count, shape.group()
            local = {node[0] for node in nodes}
            assert len(local) == node_count and not seen.intersection(local)
            seen.update(local)
            count_edges += len(edges)
            assert all(src in local and dst in local for src, dst, _, _ in edges)
            if domain == 0:
                assert any(node[1] == "intersect_closest" for node in nodes)

            def slots(size, values):
                indices = [int(value) for value in values.split(",") if value]
                assert len(set(indices)) == len(indices)
                assert 0 <= int(size) <= stride and all(i < fields for i in indices)
                assert bool(int(size)) == bool(indices)
                return set(indices)

            # Seed, shared-read, parent link and writeback slots have
            # producers across an await boundary, outside the local CFG.
            written = slots(*inputs[0])
            for _, _, size, values in edges:
                written.update(slots(size, values))
            for index, name, size, values, scheduler_read in nodes:
                read = slots(size, values)
                missing = read - written
                assert not missing, (domain, index, name, "frame fields read but never written", sorted(missing))
                # CoroFrameDesc reserves the logical ID, grid extent and token.
                assert int(scheduler_read) == 4 * len(read.intersection(range(7)))
                if domain == 0 and label == "restir_candidates" and name == "intersect_closest":
                    # The old external 176-byte RestirInitWalkGpu is now in
                    # the frame. Allow one walk and two control words only.
                    walk_bytes = 176
                    assert int(size) - int(scheduler_read) - walk_bytes <= 8, (name, size, values)
        assert len(seen) == total_nodes and count_edges == total_edges, header.group()


def check_surface_tasks(log):
    # The marked commit has no real suspension. Require it to stay in
    # shade_surface even when the independently scheduled child faults.
    assert "name='material_commit'" not in log
    assert re.search(r"Coro spawn 'path_staged' site=\d+ parent=0 takeover=false jobs=1", log)
    assert re.search(r"Coro job 'path_staged' .*name='nee' .*entry_overlap=0 ", log)
    charges = re.findall(r"Coro admission 'path_staged' site=\d+ from=\d+ to=\d+ write=(\d+) "
                         r"child_inputs=(\d+) \[[0-9,]*\] other=(\d+) scheduler=(\d+)", log)
    assert charges
    for total, child, other, reserved in (map(int, entry) for entry in charges):
        assert 0 < child < total and child + other == total and reserved <= other, charges
    nodes = re.findall(r"Coro node 'path_staged' domain=(\d+) index=(\d+) "
                       r"name='(spawn\d+\.join|nee)'", log)
    assert nodes and all((int(domain) > 0) == (label == "nee") for domain, _, label in nodes)
    valid = {(index, name) for _, index, name in nodes}
    jobs = re.findall(r"Wavefront continuation: index=(\d+) token=\d+ "
                      r"name='(spawn\d+\.join|nee)' dispatches=(\d+) executed=(\d+)", log)
    totals = {"join": 0, "nee": 0}
    for index, name, dispatches, executed in jobs:
        assert (index, name) in valid and (not int(executed) or int(dispatches)), jobs
        totals["nee" if name == "nee" else "join"] += int(executed)
    assert totals["join"] == totals["nee"] > 0, totals
    return totals


def run(renderer, backend, root, kinds):
    renderer = renderer.resolve(strict=True)
    bundle = root / "plate"
    # Five distinct tiled EXRs and a missing UDIM with a known fallback.
    fixture(bundle, False)
    env = dict(os.environ, PSYCLES_SVM_BACKEND="bytecode_vm", PSYCLES_SAMPLE_AUDIT="1",
               PSYCLES_OOC_ACCEL_INITIAL_RESIDENT="0", PSYCLES_OOC_ACCEL_PIN_AUX="0")
    vt = ("--vt-budget-mb", "3", "--vt-copy-queue", "direct", "--vt-preflight")
    ooc = ("--ooc-budget-mb", "32", "--ooc-storage", "memory")

    tasks = {}
    light_counts = {}

    def render(kind, label, flags, *, secondary=False, force_split=False, collect=None):
        dst = root / f"{kind}-{label}"
        dst.mkdir()
        output = dst / "combined.exr"
        scene = root / "secondary" if secondary else bundle
        if collect is not None:
            scene = root / "emitter"
        frame = ("--width", "59", "--height", "43", "--crop", "5,7,48,32", "--spectrum", "xyz3") if secondary else (
            "--width", "48", "--height", "32")
        cmd = [renderer, "--usd", scene / "entry.usda", "--camera", "/Camera",
               "--backend", backend, "--scheduler", "wavefront-staged",
               *frame, "--spp", "3", "--seed", "7",
               "--max-bounces", "3", "--pixel-filter", "center", "--integrator", kind,
               "--material-purpose", "full", "--mip-mode", "mip0",
               "--vt-compression", "off", "--wavefront-frame-capacity", "509" if secondary else "4096",
               "--out-exr", output, *flags]
        run_env = dict(env, PSYCLES_DUMP_COROUTINE_FRAME="1") if kind in ("path", "restir_pt") else env
        if secondary:
            run_env = dict(run_env, PSYCLES_OOC_QUEUE_TRACE="1",
                           LUISA_CORO_DISABLE_TASK_FUSION="1" if force_split else "0")
        if collect is not None:
            run_env = dict(run_env, PSYCLES_SURFACE_POST_SUBSTAGE="1",
                           PSYCLES_WAVEFRONT_COLLECT_INTERSECT=str(int(collect)))
        result = subprocess.run(cmd, cwd=dst, env=run_env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=300)
        (dst / "render.log").write_bytes(result.stdout)
        log = result.stdout.decode(errors="replace")
        assert result.returncode == 0, (cmd, log[-1800:])
        assert "expected=3 pixels=1536 mismatched=0 missing=0 extra=0" in log, log[-1800:]
        if kind == "path":
            check_frame(log, "path_staged")
            if collect is not None:
                if "--vt-budget-mb" in flags:
                    visits = re.findall(r"name='shade_light_nee' dispatches=\d+ executed=(\d+)", log)
                    light_counts[label] = sum(map(int, visits))
                    assert light_counts[label] > 0, (label, visits)
                    vt_stats = stats(log, "PSYCLES_VT_CACHE_STATS_JSON")
                    assert vt_stats["fault_frames_total"] > 0, vt_stats
            elif secondary:
                # Eager opaque intersections finish in the visibility region.
                # In this fixture no ray crosses a full hit batch. The only
                # traversal continuations should come from residency waits.
                paged = "--ooc-budget-mb" in flags
                for stage in ("intersect_shadow", "shade_light_nee", "shade_shadow"):
                    node = rf"Coro node 'path_staged'.* name='{stage}'"
                    expected = paged and (stage != "shade_light_nee")
                    assert bool(re.search(node, log)) == expected, (stage, flags)
                intersect = r"name='intersect_shadow' dispatches=\d+ executed=[1-9]"
                assert not re.search(intersect, log), flags
                assert not re.search(r"name='shade_shadow' dispatches=\d+ executed=[1-9]", log)
                if "--parallel-surface-tasks" in flags:
                    assert "parallel_surface_tasks=false" in log
                    assert "Coro spawn 'path_staged'" not in log
                elif force_split:
                    tasks[label] = check_surface_tasks(log)
                else:
                    assert "parallel_surface_tasks=true" in log
                    assert "Coro spawn 'path_staged'" not in log
        elif kind == "restir_pt":
            # This test pairs the scalar fallback with staged GPU backends.
            if backend == "fallback":
                assert "Psycles Coro plan 'restir_candidates'" not in log
            else:
                check_frame(log, "restir_candidates")
        rgb = read_rgb(output, (32, 48))
        if "--vt-budget-mb" in flags:
            info = stats(log, "PSYCLES_VT_CACHE_STATS_JSON")
            assert info["virtual_images"] == 5 and info["images_decoded"] >= 5, info
        if "--ooc-budget-mb" in flags:
            info = stats(log, "PSYCLES_OOC_ACCEL_STATS_JSON")
            assert info["blas_imports"] > 0, info
        return rgb

    for kind in kinds:
        reference = render(kind, "resident", ())
        # The missing tile alone must not mask broken texture bindings.
        assert len(np.unique(reference.reshape(-1, 3), axis=0)) >= 11
        for label, flags in (("textures", vt), ("geometry", ooc), ("both", vt + ooc)):
            actual = render(kind, label, flags)
            print(kind, label, "max abs", np.abs(actual - reference).max(), flush=True)
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1.e-6)

    if "path" in kinds:
        # The regular plate is emissive. This second scene lights a diffuse
        # floor and reads a UDIM only after the first scattering event.
        secondary_fixture(root / "secondary")
        # Keep a physical child as a reference even when the compiled
        # frame plan eliminates admission of the only remaining wide task.
        eager = render("path", "lit", (), secondary=True, force_split=True)
        paging = ("--vt-budget-mb", "3", "--vt-copy-queue", "direct", *ooc)
        paged = render("path", "lit-paged", paging, secondary=True, force_split=True)
        # Serialize absolute samples as a second control. A later sample can
        # otherwise add its emission before an earlier shadow contribution.
        ordered = ("--progress-spp", "1")
        fixed = render("path", "lit-ordered", ordered, secondary=True, force_split=True)
        fixed_paged = render("path", "lit-ordered-paged", ordered + paging, secondary=True, force_split=True)
        for label, extra, reference in (("auto", (), fixed), ("auto-paged", paging, fixed_paged)):
            actual = render("path", label, ordered + extra, secondary=True)
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1.e-6)
        inline = ("--parallel-surface-tasks", "0")
        for label, extra, reference in (("inline", (), fixed), ("inline-paged", paging, fixed_paged)):
            actual = render("path", label, ordered + extra + inline, secondary=True)
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1.e-6)
        assert np.ptp(eager) > 0 and np.min(eager) >= 0
        assert all(counts == tasks["lit"] for counts in tasks.values()), tasks
        print("accepted surface tasks", tasks, "max abs", np.abs(eager - paged).max(), flush=True)
        np.testing.assert_allclose(fixed_paged, fixed, rtol=0, atol=1.e-6)
        # Replaying each pixel's original FP32 atomic contributions in
        # sample-preserving interleavings spans up to five ULPs on this
        # bright fixture. Retain the absolute bound for low magnitudes.
        for actual, reference in ((paged, eager), (paged, fixed_paged), (eager, fixed)):
            assert np.isfinite(actual).all() and np.isfinite(reference).all()
            bright = np.abs(actual - reference) > 1.e-6
            if bright.any():
                np.testing.assert_array_max_ulp(actual[bright], reference[bright], maxulp=5)

        # The emitter above the camera requires a texture lookup during
        # light sampling. A cold miss can suspend a collected continuation.
        secondary_fixture(root / "emitter", emissive=True)
        resident = render("path", "emitter", ordered, secondary=True, collect=False)
        assert np.isfinite(resident).all() and np.ptp(resident) > 0
        uncollected = None
        for collect in (False, True):
            actual = render("path", f"emitter-{int(collect)}", ordered + paging,
                            secondary=True, collect=collect)
            # Residency changes shader specialization. Compare linear color
            # independently from the same-kernel collection control.
            np.testing.assert_allclose(actual, resident, rtol=0, atol=1.e-4)
            if collect:
                np.testing.assert_allclose(actual, uncollected, rtol=0, atol=1.e-6)
            else:
                uncollected = actual
        assert light_counts["emitter-0"] == light_counts["emitter-1"], light_counts
        print("accepted textured emitter samples", light_counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--integrators", nargs="+", default=["restir_pt", "bdpt"])
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True)
        run(args.renderer, args.backend, args.out.resolve(), args.integrators)
    else:
        with tempfile.TemporaryDirectory(prefix="psycles-resident-") as tmp:
            run(args.renderer, args.backend, Path(tmp), args.integrators)
