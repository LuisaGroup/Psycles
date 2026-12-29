"""Check argument conflicts and standalone USDA camera model selection."""

from pathlib import Path
import subprocess
import sys
import tempfile


def reject(message, *options):
    proc = subprocess.run([sys.argv[1], *options], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", timeout=30)
    if proc.returncode == 0 or message not in proc.stdout:
        raise AssertionError((options, proc.returncode, proc.stdout))


def check_usda_authored_camera_models():
    pinhole_usda = """#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Camera "Eye" (
    prepend apiSchemas = ["OmniLensDistortionOpenCvPinholeAPI"]
) {
    uniform token omni:lensdistortion:model = "opencvPinhole"
    int2 omni:lensdistortion:opencvPinhole:imageSize = (640, 480)
    float omni:lensdistortion:opencvPinhole:fx = 500
    float omni:lensdistortion:opencvPinhole:fy = 500
    float omni:lensdistortion:opencvPinhole:k1 = -0.15
}
"""
    fisheye_usda = """#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Camera "Eye" (
    prepend apiSchemas = ["OmniLensDistortionOpenCvFisheyeAPI"]
) {
    int2 omni:lensdistortion:opencvFisheye:imageSize = (640, 480)
    float omni:lensdistortion:opencvFisheye:fx = 300
    float omni:lensdistortion:opencvFisheye:fy = 300
    float omni:lensdistortion:opencvFisheye:k1 = 0.05
}
"""
    with tempfile.TemporaryDirectory(prefix="psycles-usd-cli-") as tmp:
        pinhole = Path(tmp) / "pinhole.usda"
        fisheye = Path(tmp) / "fisheye.usda"
        pinhole.write_text(pinhole_usda)
        fisheye.write_text(fisheye_usda)

        # --ooc-storage __probe__ exits cleanly right after stage load & camera logging,
        # without requiring a GPU device.
        reject(
            "PSYCLES_CAMERA_MODEL opencv_pinhole image_size=640x480 fx=500 fy=500 cx=319.5 cy=239.5",
            "--usd", str(pinhole), "--camera-model", "authored", "--ooc-storage", "__probe__",
        )
        reject(
            "PSYCLES_CAMERA_MODEL equidistant image_size=640x480 fx=300 fy=300 cx=319.5 cy=239.5",
            "--usd", str(fisheye), "--camera-model", "authored", "--ooc-storage", "__probe__",
        )
        # Default --camera-model standard must not emit authored OpenCV model logging.
        proc = subprocess.run(
            [sys.argv[1], "--usd", str(pinhole), "--ooc-storage", "__probe__"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=30,
        )
        if proc.returncode == 0 or "PSYCLES_CAMERA_MODEL" in proc.stdout:
            raise AssertionError(("expected standard camera opt-out", proc.returncode, proc.stdout))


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
    check_usda_authored_camera_models()
