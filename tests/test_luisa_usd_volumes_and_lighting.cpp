#include "usd_import_fixture.h"

namespace psycles::test_support::usd_import {

#ifdef PSYCLES_HAS_OPENUSD
void exercise_volumes_and_lighting(
    const fs::path &tmp_dir, Engine &renderer,
    bool scalar_cpu) {
    // Test F: Heterogeneous 3D dense_float32 voxel volume (`ATTR_ELEMENT_VOXEL` +
    // `PrincipledVolume`) renders spatially varying turquoise scatter vs empty half,
    // and OpenVDB `deepWaterVolume.vdb` loads when present.
    {
        const fs::path vol_usda = tmp_dir / "test_dense_volume.usda";
        {
            std::ofstream out(vol_usda);
            out << "#usda 1.0\n"
                   "(\n"
                   "    defaultPrim = \"World\"\n"
                   "    metersPerUnit = 1.0\n"
                   "    upAxis = \"Y\"\n"
                   ")\n"
                   "def Xform \"World\"\n"
                   "{\n"
                   "    def DomeLight \"Env\"\n"
                   "    {\n"
                   "        color3f inputs:color = (1.0, 1.0, 1.0)\n"
                   "        float inputs:intensity = 1.2\n"
                   "    }\n"
                   "    def Camera \"MainCam\"\n"
                   "    {\n"
                   "        float focalLength = 35.0\n"
                   "        float horizontalAperture = 24.0\n"
                   "        float2 clippingRange = (0.1, 100.0)\n"
                   "        double3 xformOp:translate = (0, 0, 5.0)\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
                   "    }\n"
                   "    def Material \"WaterVolMat\"\n"
                   "    {\n"
                   "        token outputs:ri:surface.connect = </World/WaterVolMat/PxrVol.outputs:bxdf_out>\n"
                   "        def Shader \"PxrVol\"\n"
                   "        {\n"
                   "            uniform token info:id = \"PxrVolume\"\n"
                   "            string inputs:densityFloatPrimVar = \"density\"\n"
                   "            color3f inputs:diffuseColor = (0.15, 0.90, 0.85)\n"
                   "            token outputs:bxdf_out\n"
                   "        }\n"
                   "    }\n"
                   "    def Mesh \"Backdrop\"\n"
                   "    {\n"
                   "        point3f[] points = [(-5, -5, -2), (5, -5, -2), (5, 5, -2), (-5, 5, -2)]\n"
                   "        int[] faceVertexCounts = [4]\n"
                   "        int[] faceVertexIndices = [0, 1, 2, 3]\n"
                   "    }\n"
                   "    def Mesh \"MatKeeper\" (prepend apiSchemas = [\"MaterialBindingAPI\"])\n"
                   "    {\n"
                   "        rel material:binding = </World/WaterVolMat>\n"
                   "        point3f[] points = [(100, 100, 100), (100.01, 100, 100), (100, 100.01, 100)]\n"
                   "        int[] faceVertexCounts = [3]\n"
                   "        int[] faceVertexIndices = [0, 1, 2]\n"
                   "    }\n"
                   "}\n";
        }

        UsdSceneSession vusd;
        const auto vres = vusd.load_usd_file(
            vol_usda, UsdLoadOptions{.camera_name = "MainCam"});
        expect(vres.ok, "Test F base scene load failed");
        const auto vol_mat = vusd.find_material("/World/WaterVolMat");
        expect(vol_mat.has_value(), "Test F missing WaterVolMat");

        SceneDatabase vdb = vusd.database();
        SceneDelta vdelta;
        vdelta.base_revision = vdb.snapshot().revision;
        TriangleMeshDesc vbox;
        vbox.name = "DenseVoxelCube";
        vbox.positions = {
            {-1.5f, -1.0f, -1.0f}, {1.5f, -1.0f, -1.0f}, {1.5f, 1.0f, -1.0f}, {-1.5f, 1.0f, -1.0f},
            {-1.5f, -1.0f,  1.0f}, {1.5f, -1.0f,  1.0f}, {1.5f, 1.0f,  1.0f}, {-1.5f, 1.0f,  1.0f}};
        vbox.triangles = {
            {0u, 3u, 2u}, {0u, 2u, 1u},
            {4u, 5u, 6u}, {4u, 6u, 7u},
            {0u, 1u, 5u}, {0u, 5u, 4u},
            {1u, 2u, 6u}, {1u, 6u, 5u},
            {2u, 3u, 7u}, {2u, 7u, 6u},
            {3u, 0u, 4u}, {3u, 4u, 7u}};
        vbox.material_slots = {*vol_mat};
        vbox.triangle_material_slots.assign(12u, 0u);
        vbox.triangle_smooth.assign(12u, 0u);

        VolumeGridDesc vgrid;
        vgrid.name = "density";
        vgrid.format = VolumeGridFormat::dense_float32;
        vgrid.channels = 1u;
        vgrid.bounds_min = {-1.5f, -1.0f, -1.0f};
        vgrid.bounds_max = {1.5f, 1.0f, 1.0f};
        const std::uint32_t dx = 8u, dy = 8u, dz = 8u;
        vgrid.payload.resize(16u + static_cast<std::size_t>(dx) * dy * dz * sizeof(float));
        const std::uint32_t hdr[4] = {dx, dy, dz, 0u};
        std::memcpy(vgrid.payload.data(), hdr, 16u);
        std::vector<float> vals(static_cast<std::size_t>(dx) * dy * dz, 0.0f);
        for (std::uint32_t z = 0u; z < dz; ++z) {
            for (std::uint32_t y = 0u; y < dy; ++y) {
                for (std::uint32_t x = 0u; x < dx; ++x) {
                    vals[(z * dy + y) * dx + x] = (x >= 5u) ? 4.0f : 0.0f;
                }
            }
        }
        std::memcpy(vgrid.payload.data() + 16u, vals.data(), vals.size() * sizeof(float));
        vbox.volume_grids.push_back(std::move(vgrid));

        const GeometryId vgid{900001u};
        const InstanceId viid{900002u};
        vdelta.emplace<UpsertGeometry>(vgid, std::move(vbox));
        vdelta.emplace<UpsertInstance>(viid, InstanceDesc{.name = "DenseVolInst", .geometry = vgid});
        expect(vdb.apply(vdelta).committed, "Test F failed applying volume grid delta");

        auto vcomp = renderer.compile_scene(vdb.snapshot());
        expect(vcomp.ok() && vcomp.scene != nullptr, "Test F volume compile failed");
        RenderSettings vrset{
            .full_extent = {.width = 64u, .height = 64u},
            .seed = 23u,
            .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
        auto vsess = renderer.create_session(*vcomp.scene, vrset);
        expect(vsess != nullptr, "Test F create_session failed");
        const auto vfr = render_frame(*vsess, vrset, 16u);
        {
            auto owned = renderer.compile_owned_scene(
                std::make_shared<SceneSnapshot>(vdb.snapshot()), vrset);
            expect(owned.ok() && owned.scene, "Test F one-shot grid compile failed");
            auto session = renderer.create_session(*owned.scene, vrset);
            expect(session != nullptr, "Test F one-shot grid session failed");
            const auto frame = render_frame(*session, vrset, 16u);
            expect(rgb_max_abs_diff(vfr, frame) <= 2.e-6,
                   "Test F one-shot upload changed the dense medium");
        }

        double left_r = 0.0, left_g = 0.0, left_b = 0.0;
        double right_r = 0.0, right_g = 0.0, right_b = 0.0;
        std::size_t left_n = 0u, right_n = 0u;
        for (std::uint32_t y = 24u; y < 40u; ++y) {
            for (std::uint32_t x = 20u; x < 28u; ++x) {
                const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 4u;
                left_r += vfr[idx + 0u];
                left_g += vfr[idx + 1u];
                left_b += vfr[idx + 2u];
                ++left_n;
            }
            for (std::uint32_t x = 40u; x < 48u; ++x) {
                const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 4u;
                right_r += vfr[idx + 0u];
                right_g += vfr[idx + 1u];
                right_b += vfr[idx + 2u];
                ++right_n;
            }
        }
        left_r /= left_n; left_g /= left_n; left_b /= left_n;
        right_r /= right_n; right_g /= right_n; right_b /= right_n;
        expect(left_r > right_r + 0.05 && right_g > right_r * 1.4 && right_b > right_r * 1.3,
               "Test F expected empty left half and turquoise right volume half; got left=(" +
                   std::to_string(left_r) + "," + std::to_string(left_g) + "," + std::to_string(left_b) +
                   ") right=(" + std::to_string(right_r) + "," + std::to_string(right_g) + "," +
                   std::to_string(right_b) + ")");

        const auto *vdb_path = std::getenv("PSYCLES_TEST_MOANA_VDB");
        if (scalar_cpu && vdb_path && *vdb_path) {
            const auto moana_vdb_file = fs::absolute(vdb_path);
            expect(fs::is_regular_file(moana_vdb_file), "Invalid PSYCLES_TEST_MOANA_VDB path");
            const fs::path ovdb_usda = tmp_dir / "test_moana_vdb_wrap.usda";
            {
                std::ofstream out(ovdb_usda);
                out << "#usda 1.0\n"
                       "(\n"
                       "    defaultPrim = \"World\"\n"
                       "    metersPerUnit = 0.0254\n"
                       "    upAxis = \"Y\"\n"
                       ")\n"
                       "def Xform \"World\" {\n"
                       "    def Camera \"MainCam\" {\n"
                       "        float focalLength = 35\n"
                       "        double3 xformOp:translate = (0, 500, 1000)\n"
                       "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
                       "    }\n"
                       "    def Material \"DeepMat\" {\n"
                       "        token outputs:ri:surface.connect = </World/DeepMat/PxrVol.outputs:bxdf_out>\n"
                       "        def Shader \"PxrVol\" {\n"
                       "            uniform token info:id = \"PxrVolume\"\n"
                       "            string inputs:densityFloatPrimVar = \"density\"\n"
                       "            color3f inputs:diffuseColor = (0.62222, 1.0, 0.91056)\n"
                       "            token outputs:bxdf_out\n"
                       "        }\n"
                       "    }\n"
                       "    def Volume \"deepWaterVolume\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {\n"
                       "        rel material:binding = </World/DeepMat>\n"
                       "        custom rel field:density = </World/deepWaterVolume/density>\n"
                       "        def OpenVDBAsset \"density\" {\n"
                       "            token fieldDataType = \"float\"\n"
                       "            token fieldName = \"density\"\n"
                       "            asset filePath = @" << moana_vdb_file.generic_string() << "@\n"
                       "        }\n"
                       "    }\n"
                       "}\n";
            }
            UsdSceneSession mvdb;
            const auto mvres = mvdb.load_usd_file(
                ovdb_usda,
                UsdLoadOptions{.include_volumes = true, .camera_name = "MainCam"});
            expect(mvres.ok, "Test F Moana deepWaterVolume wrap load failed");
            expect(mvres.stats.logical_volumes == 1u && mvres.stats.skipped_volumes == 0u,
                   "Test F expected 1 loaded volume with 0 skipped");
            bool found_dense_grid = false;
            for (const auto &[gid, gm] : mvdb.snapshot().geometries) {
                static_cast<void>(gid);
                if (!gm.volume_grids.empty()) {
                    const auto &g = gm.volume_grids[0];
                    expect(g.format == VolumeGridFormat::dense_float32 &&
                           g.payload.size() > 16u &&
                           g.bounds_min.z < -5.0f && g.bounds_max.z < 0.0f,
                           "Test F unexpected deepWaterVolume dense grid bounds/format");
                    std::uint32_t ghdr[4]{};
                    std::memcpy(ghdr, g.payload.data(), 16u);
                    expect(ghdr[0] == 512u && ghdr[1] >= 118u && ghdr[1] <= 122u && ghdr[2] == 41u,
                           "Test F unexpected deepWaterVolume dims=(" + std::to_string(ghdr[0]) +
                               "," + std::to_string(ghdr[1]) + "," + std::to_string(ghdr[2]) + ")");
                    found_dense_grid = true;
                }
            }
            expect(found_dense_grid, "Test F missing dense VolumeGridDesc on deepWaterVolume");
        }
    }

    // Test G: timeSamples-only PointInstancer + prototype mesh points recovery & reconciliation.
    {
        const fs::path ts_usda = tmp_dir / "test_timesamples_only_pi.usda";
        const fs::path ts_json = tmp_dir / "test_g_reconcile.json";
        {
            std::ofstream out(ts_usda);
            out << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def Scope "Looks"
    {
        def Material "MatTS"
        {
            token outputs:surface.connect = </World/Looks/MatTS/PBR.outputs:surface>
            def Shader "PBR"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.85, 0.35, 0.12)
                float inputs:roughness = 0.4
                token outputs:surface
            }
        }
    }

    def Camera "MainCam"
    {
        float focalLength = 24.0
        float horizontalAperture = 24.0
        float verticalAperture = 24.0
        float2 clippingRange = (0.1, 100.0)
        double3 xformOp:translate = (0, 0, 8.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def DomeLight "Env"
    {
        color3f inputs:color = (0.7, 0.72, 0.75)
        float inputs:intensity = 1.0
    }

    def PointInstancer "TimePI"
    {
        rel prototypes = [</World/TimePI/Protos/Quad>]
        int[] protoIndices.timeSamples = {
            1: [0, 0, 0, 0],
        }
        point3f[] positions.timeSamples = {
            1: [(-1.5, -0.6, 0.0), (-0.5, 0.6, 0.0), (0.5, -0.6, 0.0), (1.5, 0.6, 0.0)],
        }
        quath[] orientations.timeSamples = {
            1: [(1, 0, 0, 0), (0.9659258, 0, 0.258819, 0), (0.9659258, 0, -0.258819, 0), (1, 0, 0, 0)],
        }
        float3[] scales.timeSamples = {
            1: [(1, 1, 1), (1.1, 1.1, 1.1), (-1, 1, 1), (0.95, 1.15, 1)],
        }

        def Scope "Protos"
        {
            def Mesh "Quad" (
                prepend apiSchemas = ["MaterialBindingAPI"]
            )
            {
                rel material:binding = </World/Looks/MatTS>
                point3f[] points.timeSamples = {
                    1: [(-0.45, -0.45, 0), (0.45, -0.45, 0), (0.45, 0.45, 0), (-0.45, 0.45, 0)],
                }
                int[] faceVertexCounts = [4]
                int[] faceVertexIndices = [0, 1, 2, 3]
            }
        }
    }
}
)usda";
        }

        UsdSceneSession ts_usd;
        const UsdLoadOptions ts_opts{
            .include_point_instancers = true,
            .merge_static_meshes = false,
            .camera_name = "MainCam",
            .pi_spatial_batch = false,
            .reconcile_json_path = ts_json.string()};
        const auto ts_res = ts_usd.load_usd_file(ts_usda, ts_opts);
        expect(ts_res.ok, "Test G timeSamples-only load failed");
        expect(ts_res.stats.emitted_pi_instances == 4ull &&
                   ts_res.stats.skipped_empty_proto_instances == 0ull &&
                   ts_res.stats.skipped_invalid_proto_index_instances == 0ull,
               "Test G instance recovery mismatch: emitted=" +
                   std::to_string(ts_res.stats.emitted_pi_instances));

        auto ts_comp = renderer.compile_scene(ts_usd.snapshot());
        expect(ts_comp.ok() && ts_comp.scene != nullptr, "Test G compile failed");
        RenderSettings ts_rset{
            .full_extent = {.width = 32u, .height = 32u},
            .seed = 9u,
            .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
        auto ts_sess = renderer.create_session(*ts_comp.scene, ts_rset);
        expect(ts_sess != nullptr, "Test G create_session failed");
        const auto ts_frame = render_frame(*ts_sess, ts_rset, 8u);
        expect(mean_lum(ts_frame) > 0.05, "Test G rendered unexpectedly dark");

        std::string ts_diag;
        expect(verify_usd_reconciliation(ts_usda, ts_json, ts_opts, &ts_diag),
               "Test G verify_usd_reconciliation failed: " + ts_diag);
    }

    // Test H: Nested PI + invisibleIds reconciliation positive & negative checks.
    {
        const fs::path h_usda = tmp_dir / "test_reconcile_nested.usda";
        const fs::path h_json = tmp_dir / "test_h_reconcile.json";
        {
            std::ofstream out(h_usda);
            out << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def Scope "Looks"
    {
        def Material "MatLeaf"
        {
            token outputs:surface.connect = </World/Looks/MatLeaf/PBR.outputs:surface>
            def Shader "PBR"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.18, 0.72, 0.25)
                float inputs:roughness = 0.5
                token outputs:surface
            }
        }
    }

    def Camera "MainCam"
    {
        float focalLength = 24.0
        float horizontalAperture = 24.0
        float verticalAperture = 24.0
        float2 clippingRange = (0.1, 100.0)
        double3 xformOp:translate = (0, 0, 12.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def DomeLight "Env"
    {
        color3f inputs:color = (0.5, 0.55, 0.6)
        float inputs:intensity = 1.0
    }

    def Xform "CurveCopyA" (
        instanceable = true
        prepend references = </CurveAsset>
    ) {}

    def Xform "CurveCopyB" (
        instanceable = true
        prepend references = </CurveAsset>
    ) {}

    def PointInstancer "OuterTrees"
    {
        rel prototypes = [</World/OuterTrees/Protos/TreeProto>]
        int[] protoIndices = [0, 0, 0, 0, 0]
        int64[] invisibleIds = [1]
        point3f[] positions = [(-3.0, 0, 0), (99.0, 99.0, 0), (-1.0, 0, 0), (1.0, 0, 0), (3.0, 0, 0)]

        def Scope "Protos"
        {
            def Xform "TreeProto"
            {
                def Mesh "Trunk" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                )
                {
                    rel material:binding = </World/Looks/MatLeaf>
                    point3f[] points = [(-0.15, -0.5, 0), (0.15, -0.5, 0), (0.15, 0.5, 0), (-0.15, 0.5, 0)]
                    int[] faceVertexCounts = [4]
                    int[] faceVertexIndices = [0, 1, 2, 3]
                }

                def PointInstancer "LeafPI"
                {
                    rel prototypes = [</World/OuterTrees/Protos/TreeProto/LeafPI/LeafProtos/Leaf>]
                    int[] protoIndices = [0, 0, 0, 0]
                    int64[] invisibleIds = [2]
                    point3f[] positions = [(-0.4, 0.6, 0), (0.0, 0.8, 0), (50.0, 50.0, 0), (0.4, 0.6, 0)]

                    def Scope "LeafProtos"
                    {
                        def Mesh "Leaf" (
                            prepend apiSchemas = ["MaterialBindingAPI"]
                        )
                        {
                            rel material:binding = </World/Looks/MatLeaf>
                            point3f[] points = [(0, 0, 0), (0.3, 0, 0), (0.3, 0.3, 0), (0, 0.3, 0)]
                            int[] faceVertexCounts = [4]
                            int[] faceVertexIndices = [0, 1, 2, 3]
                        }
                    }
                }
            }
        }
    }
}
)usda";
        }

        // Both native instances attach the same two stored strands.
        {
            std::ofstream out(h_usda, std::ios::app);
            out << R"usda(
class Xform "CurveAsset"
{
    def BasisCurves "Strands"
    {
        uniform token type = "cubic"
        uniform token basis = "bspline"
        uniform token wrap = "nonperiodic"
        int[] curveVertexCounts = [4, 4]
        point3f[] points = [(0,0,0), (0,1,0), (0,2,0), (0,3,0),
                            (1,0,0), (1,1,0), (1,2,0), (1,3,0)]
        float[] widths = [1.0] (interpolation = "constant")
        float[] primvars:widths = [0.125, 0.25] (interpolation = "uniform")
        int[] primvars:widths:indices = [1, 0]
    }
}
)usda";
        }
        UsdSceneSession h_usd;
        const UsdLoadOptions h_opts{
            .include_point_instancers = true,
            .include_curves = true,
            .merge_static_meshes = false,
            .camera_name = "MainCam",
            .pi_spatial_batch = false,
            .reconcile_json_path = h_json.string(),
            .lossless_pi_partition = true,
            .pi_partition_threshold = 1ull,
            .pi_partition_max_cells = 8u,
            .pi_partition_max_insts_per_cell = 4u};
        const auto h_res = h_usd.load_usd_file(h_usda, h_opts);
        expect(h_res.ok, "Test H load failed");
        expect(h_res.stats.logical_curves == 4ull && h_res.stats.emitted_curves == 2ull &&
                   h_usd.snapshot().curve_geometries.size() == 1u,
               "Test H expected four curve strand placements sharing two stored strands");
        {
            const auto &keys = h_usd.snapshot().curve_geometries.begin()->second.keys;
            expect(keys.size() == 8u && keys[0].w == 0.125f && keys[3].w == 0.125f &&
                       keys[4].w == 0.0625f && keys[7].w == 0.0625f,
                   "Test H indexed uniform primvars:widths must override widths");
        }
        expect(h_res.stats.partitioned_pi_instances == 16ull &&
                   h_res.stats.renderer_culled_pi_instances == 0ull &&
                   h_res.stats.renderer_capped_pi_instances == 0ull &&
                   h_res.stats.geometry_substitutions == 0ull,
               "Test H unexpected partitioned/loss counts: part=" +
                   std::to_string(h_res.stats.partitioned_pi_instances));

        std::string h_diag;
        expect(verify_usd_reconciliation(h_usda, h_json, h_opts, &h_diag),
               "Test H positive verify_usd_reconciliation failed: " + h_diag);

        std::string raw_json;
        {
            std::ifstream ifs(h_json, std::ios::binary);
            expect(static_cast<bool>(ifs), "Test H failed opening reconcile JSON");
            raw_json.assign(std::istreambuf_iterator<char>(ifs),
                            std::istreambuf_iterator<char>());
        }

        {
            const auto schema = raw_json.find("psycles.usd_reconcile.v2");
            const auto chunks = raw_json.find("\"curve_chunks_by_prim\"");
            const auto next = raw_json.find("\"point_instancers\"", chunks);
            expect(schema != std::string::npos && chunks != std::string::npos && next != std::string::npos,
                   "Test H missing v2 curve fields");
            const fs::path invalid_path = tmp_dir / "test_h_invalid_curves.json";
            auto reject = [&](const std::string &payload, const std::string &reason) {
                { std::ofstream ofs(invalid_path); ofs << payload; }
                std::string diag;
                expect(!verify_usd_reconciliation(h_usda, invalid_path, h_opts, &diag) &&
                           diag.find(reason) != std::string::npos,
                       "Test H expected rejection for " + reason + ", got " + diag);
            };
            auto older = raw_json;
            older.replace(schema, std::string{"psycles.usd_reconcile.v2"}.size(), "psycles.usd_reconcile.v1");
            reject(older, "Expected psycles.usd_reconcile.v2");
            reject(older.erase(chunks, next - chunks), "Expected psycles.usd_reconcile.v2");
            reject(std::string{raw_json}.erase(chunks, next - chunks), "curve_chunks_by_prim");
            const std::string stored = "\"emitted_curves\": 2";
            const auto field = raw_json.find(stored);
            expect(field != std::string::npos, "Test H expected two stored strands");
            auto fewer = raw_json;
            fewer[field + stored.size() - 1] = '1';
            reject(fewer, "Stored curve strand mismatch");
        }
        {
            std::string missing_strands = raw_json;
            const std::string attachment = "\"/World/CurveCopyB/Strands\": {";
            const auto start = missing_strands.find(attachment);
            expect(start != std::string::npos, "Test H missing native curve attachment");
            const auto data = start + attachment.size();
            missing_strands.erase(data, missing_strands.find('}', data) - data);
            const fs::path missing_path = tmp_dir / "test_h_missing_curve_attachment.json";
            { std::ofstream ofs(missing_path); ofs << missing_strands; }
            std::string diag;
            expect(!verify_usd_reconciliation(h_usda, missing_path, h_opts, &diag) &&
                       diag.find("Curve strand mismatch at /World/CurveCopyB/Strands") != std::string::npos,
                   "Test H expected rejection of a missing native curve attachment");
        }

        {
            std::string bad_count = raw_json;
            const std::string needle = "\"nested_pi_active\": 12";
            const std::size_t p = bad_count.find(needle);
            expect(p != std::string::npos, "Test H missing expected nested_pi_active field");
            bad_count.replace(p, needle.size(), "\"nested_pi_active\": 11");
            const fs::path bad_count_path = tmp_dir / "test_h_bad_count.json";
            {
                std::ofstream ofs(bad_count_path, std::ios::binary);
                ofs << bad_count;
            }
            std::string neg_diag;
            expect(!verify_usd_reconciliation(h_usda, bad_count_path, h_opts, &neg_diag),
                   "Test H tampered count unexpectedly passed reconciliation");
        }

        {
            std::string bad_hex = raw_json;
            const std::string needle = "\"nested_pi_sum128\": \"";
            const std::size_t p = bad_hex.find(needle);
            expect(p != std::string::npos, "Test H missing expected nested_pi_sum128 field");
            const std::size_t hex_pos = p + needle.size();
            expect(hex_pos < bad_hex.size(), "Test H truncated nested_pi_sum128");
            bad_hex[hex_pos] = (bad_hex[hex_pos] == '0') ? '1' : '0';
            const fs::path bad_hex_path = tmp_dir / "test_h_bad_hex.json";
            {
                std::ofstream ofs(bad_hex_path, std::ios::binary);
                ofs << bad_hex;
            }
            std::string neg_diag;
            expect(!verify_usd_reconciliation(h_usda, bad_hex_path, h_opts, &neg_diag),
                   "Test H tampered 128-bit checksum unexpectedly passed reconciliation");
        }
    }
}
#endif

} // namespace psycles::test_support::usd_import
