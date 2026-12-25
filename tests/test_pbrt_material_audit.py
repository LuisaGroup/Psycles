"""A folded texture is still an authored dependency, even without an SVM slot."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/pbrt"))
from pbrt_material_audit import join


def link(name, node):
    return {"name": name, "link": {"node": node, "socket": "Value"}}


class ZeroProductAudit(unittest.TestCase):
    def scene(self, *, value=0.0, operand="B", operation="MULTIPLY", shared=False,
              missing=False, dynamic=False, given=True, texture_slot=False, other_map=False):
        literal = {"name": operand, "default": {"type": 3, "value": value}}
        if dynamic:
            literal.update(link(operand, 3))
        image = dict(id=2, type="psycles.texture.image", inputs=[],
                     properties=[["Image", {"value": 7}], ["ColorSpace", {"value": "sRGB"}]])
        nodes = [
            dict(id=0, type="psycles.closure.scattering", properties=[], inputs=[link("AlphaU", 1)]),
            dict(id=1, type="psycles.math.cycles", properties=[["Operation", {"value": operation}]],
                 inputs=[literal, link("A" if operand == "B" else "B", 2)]),
            image, dict(id=3, type="psycles.attribute.named", properties=[], inputs=[])]
        if shared:
            nodes[0]["inputs"].append(link("IOR", 2))
        if other_map:
            nodes.append(dict(image, id=4))
            nodes[0]["inputs"].append(link("Reflectance", 4))
        rows = [dict(kind="material", id=1, name="m", nodes=nodes, surface={"node": 0})]
        if given:
            rows.append(dict(kind="image", id=7, name="a.png", space="srgb", missing=missing))
        stats = dict(meshes=0, placements=0, images=int(given), materials=1, spans=0)
        run = dict(status="finite", counters={}, stats=stats, frame=dict(entry="micro.pbrt"))
        log = "PSYCLES_SVM_MATERIAL id=1 shader=0 surface=true\n"
        if texture_slot:
            log += "PSYCLES_SVM_IMAGE id=7 texture_slot=5 sampler=1\n"
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            (d / "bindings.jsonl").write_text("".join(json.dumps(v) + "\n" for v in rows))
            (d / "result.json").write_text(json.dumps(run))
            (d / "run.log").write_text(log)
            return join(d)[0]

    def test_either_operand(self):
        for operand in ("A", "B"):
            r = self.scene(operand=operand)
            self.assertEqual(r["errors"], [])
            self.assertEqual(r["materials"][1]["folded_images"], [{"id": 7, "node": 2}])
            self.assertEqual((r["graph_images"], r["texture_slots"]), (1, 0))

    def test_slot_still_required_for_live_uses(self):
        for options in (dict(value=1.e-8), dict(shared=True), dict(other_map=True),
                        dict(operation="ADD"), dict(operand="C"), dict(dynamic=True)):
            with self.subTest(options=options):
                self.assertIn("missing image 7 in material 1", self.scene(**options)["errors"])

    def test_missing_asset_remains_an_error(self):
        for options in (dict(missing=True), dict(given=False)):
            self.assertIn("missing image 7 in material 1", self.scene(**options)["errors"])

    def test_uploaded_image_keeps_its_slot(self):
        r = self.scene(texture_slot=True)
        self.assertFalse(r["errors"])
        self.assertEqual(r["materials"][1]["images"][0]["texture_slot"], 5)


if __name__ == "__main__":
    unittest.main()
