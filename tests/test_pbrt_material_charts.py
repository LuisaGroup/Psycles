"""Exercise the generated PBRT texture and angular charts without a scene corpus."""

from pathlib import Path
import subprocess
import sys
import tempfile


def main(executable: Path) -> None:
    tests = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="psycles-pbrt-") as directory:
        root = Path(directory)
        maps, tensors = root / "maps", root / "tensors"
        for script, output in (("generate_material_charts.py", maps),
                               ("generate_measured_tensor.py", tensors)):
            subprocess.run([sys.executable, "-B", tests / "reference" / script, output], check=True)
        subprocess.run([executable, tests / "fixtures/pbrt/materials", maps, tensors], check=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
