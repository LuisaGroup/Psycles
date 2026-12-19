"""Trace shared fog boundaries beyond the first word of a visitation mask."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from test_usd_sppm_volume import render, scene


def check_masks(args):
    # The rays can be in at most two media at once. The intervening,
    # disjoint boxes separate the two identical instances in the TLAS.
    # They use the same material and topology as the two active ones.
    for side, z in (("incident", 6.), ("camera", 4.5), ("both", .1)):
        stage = scene(albedo=0., medium=z)
        reference = stage.replace("densityFloat = 0.5", "densityFloat = 1.0")
        head, box = stage.split('def Mesh "Cell"', 1)
        opt = dict(volume=False, spp=12, width=48, photons=16411, volume_depth=0)
        _, base, _, _ = render(args, side + "_single", text=reference, **opt)
        assert .05 < base.mean() < .3
        for count in (2, 33, 65):
            boxes = []
            for i in range(count):
                x = 0 if i in (0, count - 1) else 20 * i
                inst = box.replace(f"translate = (0,0,{z})", f"translate = ({x},0,{z})")
                assert not x or inst != box
                boxes.append(f'def Mesh "Fog{i:03}"' + inst)
            _, value, _, log = render(args, f"{side}_{count}", text=head + "".join(boxes), **opt)
            assert f"emitted_instances={count + 2} " in log
            np.testing.assert_allclose(value.mean(), base.mean(), rtol=.004)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renderer", type=Path)
    parser.add_argument("--backend", default="vk")
    parser.add_argument("--scheduler", default="wavefront-staged")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    opts.out = (opts.out or Path(tempfile.mkdtemp(prefix="psycles-fog-"))).resolve()
    opts.renderer = opts.renderer.resolve(strict=True)
    check_masks(opts)
