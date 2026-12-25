"""Smoke test for src/bridge/capi/psycles_core.py and DirectMaterialBuilder via CAPI."""

from __future__ import annotations

import math
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src/bridge/capi"))

import psycles_core as pc  # noqa: E402


def main() -> int:
    runtime_dir = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else (
        REPO_ROOT.parent / "build_main" / "bin"
    )
    backends = sys.argv[2:] if len(sys.argv) > 2 else ["fallback", "dx"]

    capi = pc.load_capi(runtime_dir / pc._default_capi_filename())
    assert capi.psycles_core_capi_version() == pc.PSYCLES_CORE_CAPI_VERSION

    for backend in backends:
        with pc.CoreEngine(runtime_dir, backend=backend, capi_lib=capi) as eng:
            with eng.create_scene_builder() as sb:
                m_pbr = sb.materials.pbr(
                    "FloorPBR", base_color=(0.7, 0.7, 0.7), roughness=0.45
                )
                m_cond = sb.materials.conductor(
                    "GoldWedge",
                    base_color=(0.95, 0.77, 0.37),
                    edge_tint=(0.99, 0.98, 0.75),
                    roughness=0.15,
                )
                m_glass = sb.materials.dispersive_glass(
                    "CrownGlass", color=(0.98, 0.99, 1.0), roughness=0.02, ior=1.52, abbe_number=28.0
                )
                m_film = sb.materials.thin_film(
                    "Iridescent", film_thickness_nm=480.0, film_ior=1.38
                )
                m_sss = sb.materials.random_walk_sss(
                    "Marble", color=(0.85, 0.55, 0.45), scale=0.02
                )
                m_vol = sb.materials.principled_volume("Fog", density=0.5)
                materials = (m_pbr, m_cond, m_glass, m_film, m_sss, m_vol)
                assert all(x > 0 for x in materials)
                assert len(set(materials)) == len(materials), "builders reused a material ID"
                sb.materials.background((0.05, 0.06, 0.08), 1.0)

                floor_mesh = sb.add_mesh(
                    "Floor",
                    positions_xyz=[-2.0, 0.0, -2.0, 2.0, 0.0, -2.0, 2.0, 0.0, 2.0, -2.0, 0.0, 2.0],
                    triangles_u32=[0, 1, 2, 0, 2, 3],
                    material_ids=[m_cond],
                )
                sb.add_instance("FloorInst", floor_mesh)
                sb.add_point_light("Key", (0.0, -2.2, 1.4), (1.0, 0.95, 0.88), 320.0, 0.25)
                sb.set_camera([
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, -1.0, 0.0, 0.0,
                    0.0, -3.0, 0.0, 1.0,
                ])

                with sb.compile(eng) as scene:
                    with scene.create_session(
                        eng, 32, 32, spectrum_model=pc.SPECTRUM_XYZ3
                    ) as sess:
                        w, h, rgba = sess.render(samples=4)
                        assert w == 32 and h == 32 and len(rgba) == 32 * 32 * 4
                        for v in rgba:
                            assert math.isfinite(v)
                        mean_rgb = [
                            sum(rgba[i * 4 + c] for i in range(w * h)) / (w * h)
                            for c in range(3)
                        ]
                        print(f"[PASS] python DirectMaterialBuilder ({backend}): mean_rgb={mean_rgb}")
                        assert mean_rgb[0] > 0.05 and mean_rgb[0] > mean_rgb[2]

    capi.psycles_core_shutdown_runtime()
    print("[ALL PYTHON DIRECT MATERIAL BUILDER TESTS PASSED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
