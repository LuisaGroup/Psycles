"""Optional fixtures for test_usd_sppm_volume.py using the upstream OpenVDB writer."""
import argparse
from pathlib import Path

import numpy as np
import openvdb as vdb


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for label in ("uniform", "steps", "sparse"):
        density = np.full((128, 128, 16), .5, dtype=np.float32)
        if label == "steps":
            density[:64] = .15
            density[64:] = .85
        if label == "sparse":
            density[32:96] = 0
        grid = vdb.FloatGrid()
        grid.name = "density"
        grid.gridClass = vdb.GridClass.FOG_VOLUME
        grid.copyFromArray(density)
        transform = vdb.createLinearTransform(voxelSize=1 / 16)
        origin = (-4 + 1 / 32, -4 + 1 / 32, .1 + 1 / 32)
        transform.postTranslate(origin)
        grid.transform = transform
        path = folder / (label + ".vdb")
        if path.exists():
            raise FileExistsError(path)
        vdb.write(str(path), grids=[grid])
        check = vdb.read(str(path), "density")
        np.testing.assert_allclose(check.transform.indexToWorld((0, 0, 0)), origin)
        assert check.activeVoxelCount() == np.count_nonzero(density)
        print(path, check.evalActiveVoxelBoundingBox(), check.evalMinMax())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    generate(parser.parse_args().folder)
