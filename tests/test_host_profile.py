"""Check real session and benchmark scopes in an enabled or disabled build."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def verify_trace(report, workflow, backend):
    if (report["schema"] != "luisa-host-profiler-report" or report["schema_version"] != 1
            or not report["tracy_available"] or report["dropped_events"] != 0):
        raise AssertionError("Expected a complete trace with the Tracy client loaded")
    zones = report["summary"]["zones"]
    required = {
        "psycles.scene.compile", "psycles.scene.build_shaders", "psycles.scene.upload_geometry",
        "psycles.session.create", "psycles.session.initialize", "psycles.session.initialize_executor",
        "psycles.schedule.build", "psycles.film.clear",
        "psycles.session.render_samples",
        "psycles.session.batch", "psycles.path.render", "psycles.schedule.dispatch",
        "psycles.schedule.megakernel_per_sample", "psycles.session.write_passes",
        "psycles.film.verify_sample_count", "psycles.film.resolve_download", "psycles.film.write_tile",
        "luisa.stream.submit", "luisa.stream.synchronize",
    }
    if workflow:
        required.update({
            "psycles.schedule.megakernel", "psycles.schedule.wavefront",
            "psycles.schedule.wavefront_graph", "psycles.schedule.wavefront_staged",
            "psycles.schedule.state_machine" if backend == "cuda" else "psycles.schedule.persistent",
            "psycles.queue.surface_sort",
            "psycles.queue.direct_light", "psycles.session.path_trace", "psycles.session.film_response",
        })
    else:
        required.update({"psycles.session.reset", "psycles.bench.measure", "psycles.bench.iteration"})
    missing = sorted(name for name in required if not zones.get(name, {}).get("count"))
    if missing:
        raise AssertionError(f"Missing completed zones {missing}")
    renders = zones["psycles.session.render_samples"]["count"]
    if renders < 2 or zones["psycles.session.write_passes"]["count"] != renders:
        raise AssertionError("Each repeated render must reach film output")
    completed = sum(e["ph"] == "i" and e["name"] == "psycles.session.samples_complete"
                    for e in report["traceEvents"])
    if completed != renders:
        raise AssertionError("Each successful render needs one completion mark")
    if not workflow and not any(e["ph"] == "i" and e["name"] == "psycles.bench.iteration"
                                for e in report["traceEvents"]):
        raise AssertionError("Missing benchmark frame mark")


def main(exe, backend, enabled, mode="benchmark"):
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "host.json"
        cmd = [exe, backend]
        if mode == "benchmark":
            bench = Path(tmp) / "bench.json"
            kernel = "path_megakernel_per_sample"
            cmd.extend(["--benchmark", "--kernel", kernel, "--scale", "256", "--warmup", "0",
                        "--batch", "1", "--iterations", "1", "--json", str(bench)])
        subprocess.run(cmd, check=True, env=dict(os.environ, PSYCLES_HOST_PROFILE_JSON=str(trace)))
        if mode == "benchmark":
            row, = json.loads(bench.read_text(encoding="utf-8"))["results"]
            if row["kernel"] != kernel or not row["verified"] or row["correctness"] != "PASS":
                raise AssertionError("The path benchmark did not verify its film")
        if enabled == "1":
            verify_trace(json.loads(trace.read_text(encoding="utf-8")), mode == "workflow", backend)
            if output := os.environ.get("PSYCLES_HOST_PROFILE_JSON"):
                Path(output).write_bytes(trace.read_bytes())
        elif trace.exists():
            raise AssertionError("A disabled build wrote a host profile")


if __name__ == "__main__":
    main(*sys.argv[1:])
