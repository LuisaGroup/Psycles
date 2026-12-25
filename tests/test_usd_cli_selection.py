"""Check argument conflicts before device selection or scene loading."""

import subprocess
import sys


def reject(message, *options):
    proc = subprocess.run([sys.argv[1], *options], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", timeout=30)
    if proc.returncode == 0 or message not in proc.stdout:
        raise AssertionError((options, proc.returncode, proc.stdout))


if __name__ == "__main__":
    reject("Unknown option: --legacy-ptex-lod", "--legacy-ptex-lod")
    reject("Invalid --mip-mode", "--mip-mode", "aniso")
    reject("Invalid --vt-copy-queue", "--vt-copy-queue", "stage")
    reject("Unknown option: --debug-foliage-color", "--debug-foliage-color", "1,0,0")
    reject("Specify --debug-material-match", "--debug-material-color", "1,0,0")
    reject("Unknown option: --box-filter", "--box-filter")
    reject("Unknown option: --spectral-mode", "--spectral-mode", "hero4")
    for old in ("none", "hero4", "hero8"):
        reject("Unknown spectrum plugin", "--spectrum", old)
    reject("Use --integrator sppm", "--caustics-method", "sppm")
    reject("--sppm-pass requires --integrator sppm", "--integrator", "path", "--sppm-pass")
    reject("Volume caustics require SPPM", "--integrator", "path", "--sppm-volume", "--include-volumes")
    for method in ("sms", "mnee"):
        reject("SPPM cannot be combined", "--integrator", "sppm", "--caustics-method", method)
        reject("SPPM cannot be combined", "--caustics-method", method, "--integrator", "sppm")
