#!/usr/bin/env python3
"""Check Psycles ownership, recording lifetimes and existing project policies."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OWNERS = {"bridge", "compiler", "core", "io", "platform", "render", "scene"}
SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".cu", ".h", ".hh", ".hpp", ".hxx", ".inl", ".mm"}
ROOTS = (Path("include/psycles"), Path("src"))

# Preserve offsets while masking comments, literals and C++ digit separators.
# Include operands and recording labels are examined only at real code sites.
TRIVIA = re.compile(
    r"//(?:\\\n|[^\n])*|/\*[\s\S]*?\*/"
    r'|(?:u8|[uUL])?R"(?P<delim>[^ ()\\\t\r\n]{0,16})\([\s\S]*?\)(?P=delim)"'
    r'|(?:u8|[uUL])?"(?:\\[\s\S]|[^"\\\n])*"'
    r"|(?<![\w])(?:u8|[uUL])?'(?:\\[\s\S]|[^'\\\n])+'"
    r"|(?<=\w)'(?=\w)")
NAME = re.compile(r"\b(?:(?:\w+_)?(?:cycles|luisa|CYCLES)_\w+|(?:Cycles|Luisa)[A-Z]\w*)\b")
INCLUDE = re.compile(r'(?m)^[ \t]*#[ \t]*include[ \t]*[<"]([^">\n]+)[">]')
CORE_DEVICE = re.compile(r"\b(?:luisa\s*::|LUISA_(?:STRUCT|ASSERT|WARNING|ERROR)\b)")
LEGACY_NAMESPACE = re.compile(
    r"\b(?:namespace\s+|psycles\s*::\s*)(?:frontend_\w+|cycles_\w+|luisa_backend)\b")
SCHEDULER_OWNERSHIP = re.compile(
    r"\b(?:GraphWavefront|Wavefront|StateMachine|Fused|PersistentThreads)CoroScheduler\b"
    r"|::\s*quote_device_memory\s*\(")
# Per-path work belongs in the recorded continuation. Backend extensions
# own residency and ordering and can only be bound by the schedule layer.
SIDE_WORK = re.compile(
    r"\b(?:WavefrontCoroAuxiliaryWork|register_auxiliary_work|service_aux_misses)\b")
BIND_STAGE = re.compile(r"\b(?:register_extension_handler|register_extension_handlers)\s*\(")
OLD_TASK_API = re.compile(
    r"\$(?:spawn|jobs?|spawn_with_name|job_with_name)\b"
    r"|\b(?:spawn_|job_)\s*\(|\.\s*job\s*\(")
TASK_SCOPE = re.compile(r"\$await\s*\(|\bawait_\s*\(")
TASK_START = re.compile(r"\$async\s*\(|\basync_\s*\(|\.\s*async\s*\(")
FROZEN_ENV = re.compile(
    r"\b(?:thread_local|static)\s+[^;(){}=]+\s*(?:=|\{)\s*"
    r"(?:\[\s*\][^{;]*\{)?[^;}]*\b(?:getenv|_dupenv_s)\s*\(")
LABEL = re.compile(r'\bset_name\s*\(\s*"((?:cycles|luisa)[._][^"\n]*)"')
QUALIFIERS = r"(?:(?:inline|const|constexpr|constinit|thread_local|volatile)\s+)*"
STORAGE = re.compile(
    rf"\b(?:static|thread_local)\s+{QUALIFIERS}(?:"
    r"(?:[\w:]*Callable(?:\s*<[^;{}]*>)?|std::(?:unordered_)?map\s*<[^;{}]*>"
    r"|std::(?:optional|unique_ptr|shared_ptr)\s*<[^;{}]*Callable[^;{}]*>)"
    rf"\s*{QUALIFIERS}[*&]*\s*\w+\s*(?=[={{;])"
    r"|auto\s*[*&]*\s*\w+\s*(?:=|\{)\s*"
    r"(?:std::make_(?:unique|shared)\s*<\s*)?[\w:]*(?:Callable|record_once|record_variant)\b)")
FORWARD = re.compile(r"(?m)^[ \t]*#[ \t]*(?:pragma[ \t]+once\b|include\b[^\n]*)")


@dataclass(frozen=True, order=True)
class Finding:
    path: str
    line: int
    column: int
    rule: str
    message: str


def mask(match: re.Match) -> str:
    return re.sub(r"[^\n]", " ", match[0])


def scan(path: Path, source: str) -> list[Finding]:
    """Check a single source. Its path is relative to the repository root."""
    prefix = next((base for base in ROOTS if path.is_relative_to(base)), None)
    if prefix is None or path.suffix not in SUFFIXES:
        return []
    rel = path.relative_to(prefix)
    if not rel.parts or rel.parts[0] not in OWNERS:
        return []
    findings = []

    def report(offset: int, rule: str, message: str) -> None:
        line = 1 + source.count("\n", 0, offset)
        column = offset - source.rfind("\n", 0, offset)
        findings.append(Finding(path.as_posix(), line, column, rule, message))

    code = TRIVIA.sub(mask, source)
    includes = [m for m in INCLUDE.finditer(source)
                if code[source.index("#", m.start(), m.end())] == "#"]
    # A header operand may contain third-party names. Keep it for dependency
    # checks, and skip it when checking identifiers.
    chunks = []
    start = 0
    for match in includes:
        chunks.append(code[start:match.start(1)])
        chunks.append(" " * len(match[1]))
        start = match.end(1)
    code = "".join(chunks) + code[start:]
    if path != Path("src/render/schedule/coro/scheduler_factory.h"):
        for match in SCHEDULER_OWNERSHIP.finditer(code):
            report(match.start(), "scheduler-factory",
                   "Resolve scheduler types, construction and memory quotes through scheduler_factory.h")
    if rel.parts[0] == "render":
        for match in SIDE_WORK.finditer(code):
            report(match.start(), "side-work",
                   "Record per-path work as suspendable tasks and use the shared replay stages")
        if rel.parts[:2] != ("render", "schedule"):
            for match in BIND_STAGE.finditer(code):
                report(match.start(), "stage-owner",
                       "Bind backend extensions in render/schedule")
    for match in OLD_TASK_API.finditer(code):
        report(match.start(), "task-api", "Use $await with named $async tasks or dsl::await_ and dsl::async_")
    for match in TASK_SCOPE.finditer(code):
        if match[0].startswith("await_") and re.match(r"\s*\)", source[match.end():]):
            continue
        report(match.start(), "task-group", "The group is anonymous. Use $await { ... } or dsl::await_()")
    for match in TASK_START.finditer(code):
        if re.match(r'\s*(?:""\s*)?[,)]', source[match.end():]):
            report(match.start(), "task-name", "Give the task a nonempty recording-time name")
    for match in LEGACY_NAMESPACE.finditer(code):
        report(match.start(), "legacy-namespace", "Use the current owner namespace")
    if rel.parts[0] == "bridge":
        return findings  # The adapter must be able to name its external format.
    if NAME.search(path.stem):
        report(0, "owner-name", "Use a short filename within its owning module")
    for match in NAME.finditer(code):
        report(match.start(), "owner-name", f"Name {match[0]} by its role in {rel.parts[0]}")
    for match in LABEL.finditer(source):
        if code.startswith("set_name", match.start()):
            report(match.start(1), "recording-name", f"Remove the historical prefix from {match[1]}")
    if rel.parts[0] == "compiler":
        for match in TRIVIA.finditer(source):
            if not match[0].startswith("/") and "cycles.synthetic." in match[0]:
                report(match.start(), "lowered-node", "Use a private lowered_node tag")
    if rel.parts[0] in {"compiler", "platform", "render"} or rel.parts[:2] == ("core", "device"):
        for match in FROZEN_ENV.finditer(code):
            report(match.start(), "recording-storage", "Read options for the current session")
        for match in STORAGE.finditer(code):
            report(match.start(), "recording-storage",
                   "Own recorded callables and caches within the recording or session")
    if rel.parts[0] == "core":
        if rel.parts[:2] == ("core", "device"):
            if path.stem.startswith("device_") or path.stem.endswith("_device"):
                report(0, "device-name", "core/device already identifies device code")
        else:
            for match in CORE_DEVICE.finditer(code):
                report(match.start(), "device-core", "Move Luisa-specific code into core/device")
            for match in includes:
                name = match[1].replace("\\", "/")
                if name.startswith(("luisa/", "psycles/core/device/", "device/")):
                    report(match.start(1), "device-core", "Portable core cannot include a device header")
    if path.suffix in {".h", ".hpp", ".hh", ".hxx"}:
        body = FORWARD.sub("", code).strip()
        guard = re.fullmatch(
            r"#\s*ifndef\s+(\w+)\s*#\s*define\s+\1\s*#\s*endif", body)
        if len(includes) == 1 and (guard or not body):
            report(includes[0].start(), "forwarding-header", "Include the declaring header directly")
    return findings


def sources(paths: list[Path]) -> list[Path]:
    files = set()
    for path in paths or [ROOT / base / owner for base in ROOTS for owner in OWNERS]:
        resolved = (ROOT / path).resolve()
        if not resolved.is_relative_to(ROOT) or not resolved.exists():
            raise ValueError(f"Expected a path in this checkout: {path}")
        rel = resolved.relative_to(ROOT)
        if not any(rel.is_relative_to(base / owner) for base in ROOTS for owner in OWNERS):
            raise ValueError(f"Expected an engine or host module under src or include/psycles: {path}")
        entries = resolved.rglob("*") if resolved.is_dir() else [resolved]
        for entry in entries:
            if entry.suffix in SUFFIXES and entry.is_file():
                if not entry.resolve().is_relative_to(ROOT):
                    raise ValueError(f"Source resolves outside the checkout: {entry}")
                files.add(entry.relative_to(ROOT))
    if not files:
        raise ValueError("No C++ sources selected")
    return sorted(files)


def run_check(rule: str, path: str, command: list[str]) -> list[Finding]:
    try:
        process = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, errors="replace")
    except OSError as error:
        return [Finding(path, 1, 1, rule, str(error))]
    if process.returncode:
        return [Finding(path, 1, 1, rule, process.stdout.strip() or f"Exit {process.returncode}")]
    return []


def project_checks(build: Path | None, config: str) -> list[Finding]:
    findings = []
    for rule, script in (
        ("size", "tools/check_source_size.py"),
        ("ownership", "tests/test_host_layers.py"),
        ("shader-policy", "tests/test_luisa_shader_performance_policy.py"),
        ("path-schema", "tests/test_cycles_path_trace_schema.py"),
        ("binding-oracle", "tests/test_cycles_binding_oracle.py"),
        ("lint-rules", "tests/test_lint.py"),
    ):
        findings.extend(run_check(rule, script, [sys.executable, "-B", str(ROOT / script)]))
    if build is not None:
        cache = build / "CMakeCache.txt"
        lines = cache.read_text(encoding="utf-8").splitlines() if cache.is_file() else []
        source = next((Path(line.split("=", 1)[1]) for line in lines
                       if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL=")), None)
        if not source or source.resolve() != ROOT:
            findings.append(Finding(str(cache), 1, 1, "link-graph",
                                    "Use a CMake build configured from this checkout"))
        else:
            findings.extend(run_check("link-graph", "tests/test_link_graph.py", [
                "ctest", "--test-dir", str(build.resolve()), "-C", config,
                "--output-on-failure", "--no-tests=error", "-R", r"^psycles\.link_graph$"]))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="Module sources relative to the checkout")
    parser.add_argument("--source-only", action="store_true",
                        help="Only check local C++ rules. Omit whole-project policies.")
    parser.add_argument("--build", type=Path, help="Also verify this configured CMake link graph")
    parser.add_argument("--config", default="Release", help="Build configuration for --build")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args()
    if args.source_only and args.build:
        parser.error("--build requires project checks")
    try:
        paths = sources(args.paths)
        findings = [item for path in paths
                    for item in scan(path, (ROOT / path).read_text(encoding="utf-8"))]
        if not args.source_only:
            findings.extend(project_checks(args.build, args.config))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    findings.sort()
    if args.format == "json":
        print(json.dumps({"files": len(paths), "findings": [asdict(f) for f in findings]}))
    else:
        for item in findings:
            print(f"{item.path}:{item.line}:{item.column}: [{item.rule}] {item.message}")
        print(f"Checked {len(paths)} C++ files, {len(findings)} findings")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
