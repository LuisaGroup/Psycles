# SPDX-License-Identifier: Apache-2.0
"""Check one pinned CPU-only PBRT executable during Windows GPU handoffs.

All lookups fail closed. Other processes, command forms and renderers are
still blockers. The exception only changes the process-name check. Live
board usage, RAM, commit, scratch storage and queue ownership remain required.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


# Local CPU reference built from the unmodified b606ad9939ba076952c99e3a1a3e0a5d10f37fd9 tree.
REFERENCE_SHA256 = "2ad814a03fd9000c33558333f481f41cd643b1e0e690add3af43b8ab19da67e9"


def reference(path):
    path = Path(path).resolve(strict=True)
    if (path.name.casefold() != "pbrt.exe" or
            hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA256):
        raise ValueError("the specified program is not the verified PBRT CPU reference")
    return path


def validate(argv, executable, observed, pid):
    """Require the complete known CPU argv. The scene is supplied on stdin."""
    if (not argv or not executable or Path(observed) != executable or
            Path(argv[0]) != executable or len(argv) != 11 or not pid.isdecimal()):
        return None
    names = argv[1::2]
    if len(set(names)) != 5 or set(names) != {
            "--nthreads", "--seed", "--spp", "--outfile", "--pixelbounds"}:
        return None
    opts = dict(zip(names, argv[2::2]))
    for key, lo, hi in (("--nthreads", 1, 3), ("--seed", 0, 2147483647), ("--spp", 1, 4096)):
        v = opts[key]
        if not re.fullmatch("[0-9]{1,10}", v) or not lo <= int(v) <= hi:
            return None
    dest = Path(opts["--outfile"])
    if not dest.is_absolute() or dest.suffix.lower() != ".exr":
        return None
    if not re.fullmatch(r"[0-9]{1,6}(,[0-9]{1,6}){3}", opts["--pixelbounds"]):
        return None
    x0, x1, y0, y1 = map(int, opts["--pixelbounds"].split(","))
    if not 0 < x1 - x0 <= 256 or not 0 < y1 - y0 <= 256:
        return None
    return dict(pid=int(pid), sha256=REFERENCE_SHA256, threads=int(opts["--nthreads"]),
                seed=int(opts["--seed"]), spp=int(opts["--spp"]), bounds=[x0, x1, y0, y1])


def command_line(text):
    argc = ct.c_int()
    parse = ct.WinDLL("shell32").CommandLineToArgvW
    parse.restype = ct.POINTER(ct.c_wchar_p)
    parse.argtypes = (ct.c_wchar_p, ct.POINTER(ct.c_int))
    free = ct.WinDLL("kernel32").LocalFree
    free.argtypes = (ct.c_void_p,)
    free.restype = ct.c_void_p
    values = parse(text, ct.byref(argc))
    if not values:
        raise ValueError("command line unavailable")
    try:
        return list(values[:argc.value])
    finally:
        free(values)


def windows_process(pid):
    if not re.fullmatch("[0-9]{1,10}", pid):
        raise ValueError("invalid process id")
    script = ("$ErrorActionPreference='Stop';"
              "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8;"
              f"Get-CimInstance Win32_Process -Filter \"ProcessId={pid} AND Name='pbrt.exe'\""
              " | Select-Object ProcessId,ExecutablePath,CommandLine | ConvertTo-Json -Compress")
    ps = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    raw = subprocess.check_output(
        [str(ps), "-NoProfile", "-NonInteractive", "-Command", script],
        creationflags=subprocess.CREATE_NO_WINDOW, timeout=5, stderr=subprocess.DEVNULL)
    p = json.loads(raw.decode("utf-8-sig"))
    if str(p["ProcessId"]) != pid or not p["CommandLine"] or not p["ExecutablePath"]:
        raise ValueError("process identity unavailable")
    return p["ExecutablePath"], command_line(p["CommandLine"])


def classify(processes, exe, inspect=windows_process):
    active, cpu = [], []
    for name, pid in processes:
        verified = None
        if exe and name.casefold() == "pbrt.exe":
            try:
                actual, argv = inspect(pid)
                verified = validate(argv, reference(exe), actual, pid)
            except (KeyError, ValueError, TypeError, OSError, subprocess.SubprocessError):
                pass  # A missing/unreadable/replaced process is never exempted.
        if verified:
            cpu.append(verified)
        else:
            active.append((name, pid))
    return active, cpu
