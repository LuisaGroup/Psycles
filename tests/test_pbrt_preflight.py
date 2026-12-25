"""Synthetic invariants for the visual queue; these tests never acquire a device."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/pbrt'))
from pbrt_preflight import (estimate, world_key, mesh_bound, partition_evidence,
                            mesh_block_counts, mesh_block_fingerprint)
from pbrt_visual import counters, vt_budget


class Admission(unittest.TestCase):
    def setUp(self):
        self.opts = SimpleNamespace(max_vram_mib=15104, vt_mib=1024, vt_host_mib=4096,
                                    ooc_mib=4096, local_geometry_mib=256, frame_capacity=262144,
                                    spectrum='rgb', reserve_mib=16384, start_host_mib=65536)
        self.startup = dict(peaks=dict(process_vram_mib=600),
                            device_memory=dict(device_budget_mib=15360, device_start_mib=72,
                                               device_peak_mib=768), mapped_geometry_supported=True)
        self.stats = dict(placements=2, meshes=1, triangles=20, vertices=30, spans=0,
                          definitions=0, instance_uses=0, images=1)
        self.row = dict(width=2048, height=1536, inventory=dict(stats=self.stats,
                         medium={}, subsurface=False, host_peak_mib=1000))

    def plan(self, used=4000):
        return estimate(self.row, self.startup, used, self.opts)

    def test_automatic_texture_budget_reaches_renderer(self):
        baseline = self.plan()
        self.assertEqual(vt_budget("256"), 256)
        self.opts.vt_mib = vt_budget("auto")
        auto = self.plan()
        self.assertEqual(auto["ready"], baseline["ready"])
        self.assertEqual(auto["required_mib"], baseline["required_mib"])
        self.assertEqual(auto["vt_mib"], "auto")
        self.assertEqual(auto["vt_growth_mib"], 0)
        self.stats["images"] = 0
        self.assertEqual(self.plan()["textures_mib"], 0)

    def test_texture_growth_is_opt_in_and_bounded(self):
        base = self.plan()
        self.assertEqual(base["vt_mib"], 1024)
        self.assertEqual(base["vt_growth_mib"], 0)
        self.opts.vt_max_mib = 4096
        full = self.plan()
        self.assertEqual(full["vt_mib"], 4096)
        for key in ("required_mib", "tracing_mib", "upload_mib", "textures_mib"):
            self.assertEqual(full[key] - base[key], 3072)
        self.stats["images"] = 0
        empty = self.plan()
        self.assertEqual(empty["textures_mib"], 0)
        self.assertEqual(empty["vt_growth_mib"], 0)

    def test_texture_growth_leaves_blas_overcommit_and_transients(self):
        self.opts.vt_max_mib = 16384
        self.opts.ooc_mib = 512
        self.stats.update(vertices=4_000_000, triangles=8_000_000, largest_mesh_triangles=100_000)
        p = self.plan()
        self.assertTrue(p["ready"])
        self.assertEqual((p["bvh_mib"], p["bvh_peak_mib"]), (512, 1024))
        self.assertGreater(p["vt_growth_mib"], 0)
        self.assertLess(p["tracing_mib"] + 512, p["allowance_mib"])
        # Only enough for base residency. Decline growth, even if the
        # soft budget alone would have left space for more texture tiles.
        used = int(4000 + p["allowance_mib"] - p["tracing_mib"] + p["vt_growth_mib"] - 256)
        small = self.plan(used)
        self.assertTrue(small["ready"])
        self.assertEqual(small["vt_growth_mib"], 0)
        failed = self.plan(used + 1024)
        self.assertFalse(failed["ready"])
        self.assertEqual(failed["vt_growth_mib"], 0)

    def test_persistent_sources(self):
        self.opts.spectrum = "xyz3"
        self.stats.update(vertices=225_000_000, triangles=288_000_000,
                          largest_mesh_vertices=3_000_000,
                          largest_mesh_triangles=4_000_000,
                          second_mesh_triangles=4_000_000,
                          persistent_vertices=2_000_000, persistent_triangles=1_000_000)
        self.assertFalse(self.plan()['ready'])
        self.opts.persistent_mesh_mib = 1024
        self.assertFalse(self.plan()['ready'])
        self.row["inventory"]["partition"] = {"inspected_entry": "world-a"}
        self.startup["persistent_mesh"] = {"limit": 1024 * 2**20}
        p = self.plan()
        self.assertTrue(p["ready"])
        self.assertGreater(p["full_source_mib"], 8000)
        self.assertEqual(p["geometry_mib"], 1024)
        self.assertGreater(p["temporary_mib"], 4_000_000 * 240 / 2**20)
        self.startup["mapped_geometry_supported"] = False
        self.assertFalse(self.plan()['ready'])
        self.startup["mapped_geometry_supported"] = True
        self.stats.update(persistent_vertices=225_000_000)
        self.assertFalse(self.plan()['ready'])

    def test_partition_matches_world_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, other = root/'one.pbrt', root/'other.pbrt'
            world = 'WorldBegin\nInclude "mesh.pbrt"\n'
            first.write_text('Camera "perspective"\n' + world)
            other.write_text('Film "gbuffer"\n' + world)
            report = dict(stats=self.stats, dependencies=[str(other), str(root/'mesh.pbrt')],
                          entry=str(other))
            observed = dict(self.stats, mesh_block_triangles=16, source_vertices=30,
                            largest_mesh_triangles=16, source_largest_mesh_triangles=20,
                            split_shapes=1, meshes=2, placements=4)
            split = dict(stats=observed, entry=str(first), parsed=True, assets_ok=True, built=True,
                         load_ok=True, dependencies=[str(first), str(root/'mesh.pbrt')],
                         mesh_blocks=[dict(source_shape=1, geometry=1, first_triangle=0, triangles=16),
                                      dict(source_shape=1, geometry=2, first_triangle=16, triangles=4)])
            self.assertEqual(partition_evidence(report, split, 16)["split_shapes"], 1)
            with self.assertRaises(ValueError):
                partition_evidence(report, split, 17)
            split["mesh_blocks"][-1]["first_triangle"] -= 1
            with self.assertRaises(ValueError):
                partition_evidence(report, split, 16)
            split["mesh_blocks"][-1]["first_triangle"] += 1
            other.write_text(world + 'Shape "sphere"\n')
            with self.assertRaises(ValueError):
                partition_evidence(report, split, 16)

    def test_spatial_block_coverage(self):
        blocks = [dict(source_shape=3, geometry=1, first_triangle=0, triangles=4,
                       source_runs=[[0, 0], [2, 4]]),
                  dict(source_shape=3, geometry=2, first_triangle=2, triangles=4,
                       source_runs=[[0, 2], [2, 6]])]
        self.assertEqual(mesh_block_counts(blocks, 4, True), ({3: 8}, 2))
        with self.assertRaises(ValueError):
            mesh_block_counts(blocks, 4, False)
        original = mesh_block_fingerprint(blocks)
        for bad in ([2, 5], [1, 6], [4, 6], [2, 1], [2, 6.5]):
            blocks[1]["source_runs"][1] = bad
            with self.assertRaises(ValueError):
                mesh_block_counts(blocks, 4, True)
            self.assertNotEqual(mesh_block_fingerprint(blocks), original)

    def test_curves(self):
        no_curves = self.plan()
        self.assertTrue(no_curves['ready'])
        self.stats['spans'] = 1_100_000
        self.assertFalse(self.plan()['ready'])
        self.opts.curve_span_limit = self.stats['spans']
        curves = self.plan()
        self.assertTrue(curves['ready'])
        self.assertEqual(curves['curve_upload_mib'], 1_100_000 / 1024 + 4)
        self.assertEqual(curves['required_mib'] - no_curves['required_mib'], curves['curve_upload_mib'])
        self.assertFalse(self.plan(13000)['ready'])
        self.stats['spans'] += 1
        self.assertFalse(self.plan()['ready'])
        self.stats['spans'] -= 1
        self.stats['definitions'] = 1
        self.assertFalse(self.plan()['ready'])

    def test_volume_budget(self):
        self.row['inventory']['medium'] = {"Medium nanovdb": 1}
        self.assertFalse(self.plan()['ready'])
        self.stats.update(volume_grids=1, volume_instances=2,
                          volume_payload_bytes=1 << 29, volume_instance_bytes=1 << 30)
        self.assertTrue(self.plan()['ready'])
        self.assertEqual(self.plan()['volume_payload_mib'], 1024.)
        self.assertEqual(self.plan()['volume_mib'], 3 * 1024 + 2 * 160)
        self.assertFalse(self.plan(11500)['ready'])
        self.stats['volume_instance_bytes'] = 4 * 2**32
        self.assertFalse(self.plan()['ready'])
        self.assertIn('indexing', self.plan()['reason'])

    def test_equivalent_world(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left, right = root/'left.pbrt', root/'right.pbrt'
            body = 'WorldBegin\nInclude "geometry.pbrt"\n'
            left.write_text('LookAt 1 0 0 0 0 0 -4.37113883e-08 1 0\nCamera "perspective"\n'+body)
            right.write_text('Film "gbuffer"\nIdentity\nCamera "perspective"\n'+body)
            deps = [root/'geometry.pbrt']
            key = world_key(left, [left, *deps])
            self.assertIsNotNone(key)
            self.assertEqual(key, world_key(right, [*deps, right]))
            self.assertNotEqual(key, world_key(right, [right]))
            report = dict(entry=left, dependencies=[left, *deps], stats=self.stats)
            ref = dict(entry=right, dependencies=[right, *deps], built=True, load_ok=True,
                       assets_ok=True, stats=dict(self.stats, largest_mesh_triangles=13))
            source = dict(base=root, rows={right.name: dict(attempts=dict(build=[dict(report=ref)]))})
            self.assertEqual(mesh_bound(source, left, report)['largest_mesh_triangles'], 13)
            ref['stats']['triangles'] += 1
            self.assertIsNone(mesh_bound(source, left, report))
            ref['stats']['triangles'] -= 1
            right.write_text('Include "before.pbrt"\n'+body)
            self.assertIsNone(mesh_bound(source, left, report))
            right.write_text('Camera "perspective"\n'+body+'Shape "sphere"\n')
            self.assertIsNone(mesh_bound(source, left, report))

    def test_unverified(self):
        self.startup['device_memory'] = {}
        self.assertFalse(self.plan()['ready'])
        del self.row['inventory']
        self.assertFalse(self.plan()['ready'])

    def test_curve_profile(self):
        log = ("[CURVE] bounds=control geoms=1 curves=251 keys=1004 segments=251 aabb_surface_sum=32.1\n"
               "[CURVE] blas_measured=1 compacted=1 live_buffer_bytes=29184 "
               "max_batch_scratch_requested_bytes=9876 max_batch_aabb_bytes=6024 max_batch_copy_bytes=88\n"
               'PSYCLES_VT_CACHE_STATS_JSON={"tiles_loaded":2}\n')
        result = counters(log)
        self.assertEqual(result["CURVE"]["segments"], 251)
        self.assertEqual(result["CURVE"]["live_buffer_bytes"], 29184)
        self.assertEqual(result["CURVE"]["max_batch_scratch_requested_bytes"], 9876)
        self.assertEqual(result["CURVE"]["max_batch_aabb_bytes"], 6024)
        self.assertNotIn("aabb_surface_sum", result["CURVE"])
        self.assertEqual(result["VT_CACHE"]["tiles_loaded"], 2)


if __name__ == "__main__":
    unittest.main()
