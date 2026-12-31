#include "usd_import_fixture.h"

#include <memory>
#include <utility>

namespace psycles::test_support::usd_import {

#ifdef PSYCLES_HAS_OPENUSD
void exercise_partition_parity(
    const fs::path &tmp_dir, luisa::compute::Device &device,
    const EngineConfig &options, const std::string &backend, bool has_static_tlas) {
    const fs::path part_usda = tmp_dir / "test_ooc_partition_parity.usda";
    {
        std::ofstream out(part_usda);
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
        def Material "MatBackdrop"
        {
            token outputs:surface.connect = </World/Looks/MatBackdrop/PBR.outputs:surface>
            def Shader "PBR"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.72, 0.72, 0.72)
                float inputs:roughness = 0.85
                token outputs:surface
            }
        }

        def Material "MatGlass"
        {
            token outputs:surface.connect = </World/Looks/MatGlass/OpenPBR.outputs:out>
            def Shader "OpenPBR"
            {
                uniform token info:id = "ND_open_pbr_surface_surfaceshader"
                float inputs:transmission_weight = 1.0
                color3f inputs:transmission_color = (0.98, 0.99, 1.0)
                float inputs:specular_ior = 1.45
                float inputs:specular_roughness = 0.0
            }
        }

        def Material "MatProto"
        {
            float inputs:alpha = 1
            float inputs:specularTransmission = 0
            token outputs:ri:surface.connect = </World/Looks/MatProto/PBR.outputs:bxdf_out>
            def Shader "PBR"
            {
                uniform token info:id = "PxrDisneyBsdf"
                color3f inputs:baseColor = (0.8, 0.4, 0.2)
                float inputs:opacity.connect = </World/Looks/MatProto.inputs:alpha>
                float inputs:specTrans.connect = </World/Looks/MatProto.inputs:specularTransmission>
                float inputs:roughness = 0.35
                token outputs:bxdf_out
            }
        }
    }

    def Camera "MainCam"
    {
        float focalLength = 24.0
        float horizontalAperture = 24.0
        float verticalAperture = 24.0
        float2 clippingRange = (0.1, 200.0)
        double3 xformOp:translate = (0, 0, 12.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def DomeLight "Env"
    {
        color3f inputs:color = (0.35, 0.40, 0.45)
        float inputs:intensity = 0.08
    }

    def SphereLight "OffFrustumBulb"
    {
        color3f inputs:color = (1.0, 0.96, 0.88)
        float inputs:intensity = 520.0
        float inputs:radius = 0.8
        double3 xformOp:translate = (14.0, 0.5, 1.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Mesh "Backdrop" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </World/Looks/MatBackdrop>
        point3f[] points = [(-5.5, -4.5, -2.0), (5.5, -4.5, -2.0), (5.5, 4.5, -2.0), (-5.5, 4.5, -2.0)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
    }

    def Mesh "GlassPane" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </World/Looks/MatGlass>
        point3f[] points = [(1.4, -3.4, 2.2), (4.2, -3.4, 2.2), (4.2, -0.6, 2.2), (1.4, -0.6, 2.2)]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
    }

    def PointInstancer "CardsPI"
    {
        rel prototypes = [</World/CardsPI/Protos/Card>]
        int[] protoIndices = [
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0
        ]
        point3f[] positions = [
            # Cluster A (visible left, pairs & negative scale)
            (-3.6, -1.8, 0.4), (-3.5, -1.7, 0.8), (-2.5, -1.8, 0.4),
            (-3.6,  1.2, 0.4), (-2.5,  1.2, 0.4), (-2.6,  1.3, 0.9),
            # Cluster B (visible right-bottom, refracted through GlassPane)
            (1.9, -2.6, 0.2), (2.8, -2.6, 0.3), (3.6, -2.6, 0.2),
            (1.9, -1.4, 0.3), (2.8, -1.4, 0.2), (3.6, -1.4, 0.3),
            # Cluster C (visible right-top)
            (1.9,  1.4, 0.3), (2.8,  1.4, 0.4), (3.6,  1.4, 0.3),
            (1.9,  2.6, 0.4), (2.8,  2.6, 0.3), (3.6,  2.6, 0.4),
            # Cluster D (off-frustum x=7.5 shadow blocker for y_usd > 0)
            (7.5,  1.1, 0.2), (7.5,  1.1, 1.2), (7.5,  1.1, 2.2),
            (7.5,  2.2, 0.2), (7.5,  2.2, 1.2), (7.5,  2.2, 2.2)
        ]
        quath[] orientations = [
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (1, 0, 0, 0), (1, 0, 0, 0), (1, 0, 0, 0),
            (0.70710678, 0, 0.70710678, 0), (0.70710678, 0, 0.70710678, 0), (0.70710678, 0, 0.70710678, 0),
            (0.70710678, 0, 0.70710678, 0), (0.70710678, 0, 0.70710678, 0), (0.70710678, 0, 0.70710678, 0)
        ]
        float3[] scales = [
            (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (-1.0, 1.0, 1.0),
            (1.8, 1.8, 1.8), (1.8, 1.8, 1.8), (1.8, 1.8, 1.8),
            (1.8, 1.8, 1.8), (1.8, 1.8, 1.8), (1.8, 1.8, 1.8)
        ]

        def Scope "Protos"
        {
            def Mesh "Card" (
                prepend apiSchemas = ["MaterialBindingAPI"]
            )
            {
                rel material:binding = </World/Looks/MatProto>
                point3f[] points = [(-0.42, -0.42, 0.0), (0.42, -0.42, 0.0), (0.42, 0.42, 0.0), (-0.42, 0.42, 0.0)]
                int[] faceVertexCounts = [4]
                int[] faceVertexIndices = [0, 1, 2, 3]
            }
        }
    }
}
)usda";
    }

    UsdSceneSession unpart_usd;
    UsdSceneSession part_usd;
    const UsdLoadOptions base_part_opts{
        .include_point_instancers = true,
        .merge_static_meshes = false,
        .camera_name = "MainCam",
        .pi_spatial_batch = false,
        .lossless_pi_partition = false};
    UsdLoadOptions part_opts = base_part_opts;
    part_opts.lossless_pi_partition = true;
    part_opts.pi_partition_threshold = 4ull;
    part_opts.pi_partition_max_cells = 16u;
    part_opts.pi_partition_max_insts_per_cell = 4u;

    const auto unp_res = unpart_usd.load_usd_file(part_usda, base_part_opts);
    // Reconcile the coarse control independently of the page layout.
    const auto coarse_manifest = tmp_dir / "coarse_reconcile.json";
    part_opts.reconcile_json_path = coarse_manifest.string();
    const auto prt_res = part_usd.load_usd_file(part_usda, part_opts);
    expect(unp_res.ok && prt_res.ok, "Test I load failed");
    expect(unp_res.stats.emitted_pi_instances == 24ull &&
               prt_res.stats.partitioned_pi_instances == 24ull &&
               prt_res.stats.partitioned_cells >= 4ull,
           "Test I partition setup mismatch: cells=" +
               std::to_string(prt_res.stats.partitioned_cells));

    {
        std::string diagnostic;
        const bool reconciled = verify_usd_reconciliation(part_usda, coarse_manifest, part_opts, &diagnostic);
        expect(reconciled, "Coarse occurrence reconciliation failed: " + diagnostic);
        part_opts.reconcile_json_path.clear();
        std::cout << "[PASS] coarse placement reconciliation (" << backend
                  << "): records=" << prt_res.stats.partitioned_pi_instances << '\n';
    }

    // GroundCover connects a unit material-interface alpha to PxrDisneyBsdf.
    // The two controls must stay on the primary TLAS for transparent shadows.
    auto check_unpartitioned_alpha = [&](const char *name, const char *material_override) {
        const auto layer = tmp_dir / name;
        {
            std::ofstream out(layer);
            out << "#usda 1.0\n( subLayers = [@test_ooc_partition_parity.usda@] )\n"
                   "over \"World\" {\n over \"Looks\" {\n  over \"MatProto\" {\n"
                << material_override << "\n  }\n }\n}\n";
        }
        UsdSceneSession alpha_usd;
        const auto result = alpha_usd.load_usd_file(layer, part_opts);
        expect(result.ok && result.stats.partitioned_pi_instances == 0ull &&
                   result.stats.emitted_pi_instances == 24ull,
               std::string{"Test I transparent-shadow control failed for "} + name);
    };
    check_unpartitioned_alpha("fractional_alpha.usda", "float inputs:alpha = 0.5");
    check_unpartitioned_alpha("textured_alpha.usda", R"usda(
                over "PBR" {
                    float inputs:opacity.connect = </World/Looks/MatProto/Tex.outputs:r>
                }
                def Shader "Tex" {
                    uniform token info:id = "UsdUVTexture"
                    asset inputs:file = @./sky_env.ppm@
                    float outputs:r
                })usda");
    std::cout << "[PASS] partition_material_eligibility: opaque_interface=24 "
                 "fractional_primary=24 textured_primary=24\n";

    // A single unsplit cell retains USD traversal order. Splitting it must
    // preserve the placement identified by each ID used for shading.
    {
        UsdLoadOptions single_cell_opts = part_opts;
        single_cell_opts.pi_partition_max_cells = 1u;
        single_cell_opts.pi_partition_max_insts_per_cell = 24u;
        UsdSceneSession single_cell_usd;
        const auto single_res = single_cell_usd.load_usd_file(part_usda, single_cell_opts);
        expect(single_res.ok && single_res.stats.partitioned_cells == 1ull,
               "Test I failed to load the single-cell reference");
        const auto single = single_cell_usd.database().snapshot().partitioned_instances;
        const auto split = part_usd.database().snapshot().partitioned_instances;
        expect(single && split && single->records.size() == 24u &&
                   single->records.size() == split->records.size(),
               "Test I repartition changed the number of placements");
        std::set<std::uint32_t> seen_ids;
        for (const auto &rec : split->records) {
            expect(rec.global_id < single->records.size() &&
                       seen_ids.insert(rec.global_id).second,
                   "Test I invalid or duplicated placement ID");
            const auto &ref = single->records[rec.global_id];
            expect(ref.global_id == rec.global_id && ref.template_index == rec.template_index &&
                       ref.transform_3x4 == rec.transform_3x4,
                   "Test I repartition changed placement for ID " + std::to_string(rec.global_id));
        }
    }

    // Exercise multiple worker blocks, signed authored IDs, masking
    // across block boundaries, tied coarse splits and small subpages.
    // Geometry stays on the CPU. The render fixture below is unchanged.
    {
        const auto layer = tmp_dir / "partition_worker_blocks.usda";
        constexpr std::uint32_t active = 32768u;
        {
            std::ofstream out(layer);
            out << "#usda 1.0\n(\n metersPerUnit = 1.0\n upAxis = \"Y\"\n"
                   " subLayers = [@test_ooc_partition_parity.usda@]\n)\n"
                   "over \"World\" {\n over \"CardsPI\" {\n"
                   " quath[] orientations = []\n float3[] scales = []\n"
                   " int64[] invisibleIds = [-1, -4098]\n int[] protoIndices = [";
            for (auto i = 0u; i < active + 2u; ++i) out << (i ? ",0" : "0");
            out << "]\n int64[] ids = [";
            for (auto i = 0u; i < active + 2u; ++i) out << (i ? ",-" : "-") << (i + 1u);
            out << "]\n point3f[] positions = [";
            for (auto i = 0u; i < active + 2u; ++i)
                out << (i ? ",(" : "(") << i << ",0,0)";
            out << "]\n }\n}\n";
        }
        auto opts = part_opts;
        opts.pi_partition_max_insts_per_cell = 4096u;
        opts.pi_partition_page_records = 512u;
        UsdSceneSession many;
        const auto loaded = many.load_usd_file(layer, opts);
        expect(loaded.ok && loaded.stats.authored_masked_pi_instances == 2u &&
                   loaded.stats.partitioned_pi_instances == active &&
                   loaded.stats.partitioned_cells >= active / opts.pi_partition_page_records,
               "Test I parallel placement setup changed counts");
        const auto pages = many.database().snapshot().partitioned_instances;
        expect(pages && pages->records.size() == active, "Test I parallel missing records");
        std::vector<bool> seen(active);
        for (const auto &rec : pages->records) {
            const auto gid = rec.global_id;
            expect(gid < active && !seen[gid], "Test I parallel duplicated placement");
            seen[gid] = true;
            const auto index = gid + (gid < 4096u ? 1u : 2u);
            expect(rec.transform_3x4[3] == static_cast<float>(index),
                   "Test I masked transform changed across worker blocks");
        }
        const auto masked = tmp_dir / "partition_all_masked.usda";
        {
            std::ofstream out(masked);
            out << "#usda 1.0\n( subLayers = [@test_ooc_partition_parity.usda@] )\n"
                   "over \"World\" {\n over \"CardsPI\" {\n int64[] invisibleIds = [";
            for (auto i = 0u; i < 24u; ++i) out << (i ? "," : "") << i;
            out << "]\n }\n}\n";
        }
        UsdSceneSession empty;
        const auto zero = empty.load_usd_file(masked, opts);
        expect(zero.ok && zero.stats.authored_masked_pi_instances == 24u &&
                   zero.stats.partitioned_pi_instances == 0u && zero.stats.emitted_pi_instances == 0u,
               "Test I fully masked instancer lost mask accounting");
        std::cout << "[PASS] partition_worker_blocks active=" << active << " masked=2 all_masked=24\n";
    }
    const auto proto_mat_id = unpart_usd.find_material("/World/Looks/MatProto");
    const auto part_mat_id = part_usd.find_material("/World/Looks/MatProto");
    expect(proto_mat_id.has_value() && part_mat_id.has_value() &&
               *proto_mat_id == *part_mat_id,
           "Test I MatProto lookup failed");

    auto apply_parity_a_delta = [&](SceneDatabase &db) {
        ShaderGraph mg;
        const auto tc = mg.add_node(psycles::compiler::node_type::texture_coordinate, "tc");
        const auto p2v = mg.add_node(psycles::compiler::node_type::point_to_vector, "p2v");
        const auto oi = mg.add_node(psycles::compiler::node_type::object_info, "oi");
        const auto vm_s = mg.add_node(psycles::compiler::node_type::vector_math, "scale_loc");
        const auto vm_b = mg.add_node(psycles::compiler::node_type::vector_math, "bias");
        const auto vm_a = mg.add_node(psycles::compiler::node_type::vector_math, "add");
        const auto v2c = mg.add_node(psycles::compiler::node_type::vector_to_color, "v2c");
        const auto bsdf = mg.add_node(psycles::compiler::node_type::principled_bsdf, "bsdf");
        expect(mg.set_property(vm_s, "Operation", SocketValue::string("SCALE")) &&
                   mg.set_input(vm_s, "Scale", SocketValue::floating(0.08f)) &&
                   mg.set_property(vm_b, "Operation", SocketValue::string("ADD")) &&
                   mg.set_input(vm_b, "B", SocketValue::vector({0.55f, 0.55f, 0.55f})) &&
                   mg.set_property(vm_a, "Operation", SocketValue::string("ADD")) &&
                   mg.set_input(bsdf, "Roughness", SocketValue::floating(0.35f)),
               "Test I Parity A graph setup failed");
        expect(mg.connect({tc, "Object"}, p2v, "Point") &&
                   mg.connect({oi, "Location"}, vm_s, "A") &&
                   mg.connect({vm_s, "Vector"}, vm_b, "A") &&
                   mg.connect({p2v, "Vector"}, vm_a, "A") &&
                   mg.connect({vm_b, "Vector"}, vm_a, "B") &&
                   mg.connect({vm_a, "Vector"}, v2c, "Vector") &&
                   mg.connect({v2c, "Color"}, bsdf, "BaseColor"),
               "Test I Parity A graph wiring failed");
        mg.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});

        ShaderGraph vg;
        const auto vs = vg.add_node(psycles::compiler::node_type::volume_scatter, "scatter");
        expect(vg.set_input(vs, "Color", SocketValue::color({0.25f, 0.90f, 0.85f})) &&
                   vg.set_input(vs, "Density", SocketValue::floating(0.60f)),
               "Test I volume_scatter setup failed");
        vg.set_root(ShaderDomain::volume, OutputRef{vs, "Volume"});

        TriangleMeshDesc vbox;
        vbox.name = "HomogeneousScatterBox";
        // Core coordinates: x=[-0.8, 1.2], y=[-2.5, -0.5] (z_usd=[0.5, 2.5]), z=[-1.5, 2.5] (y_usd=[-1.5, 2.5])
        vbox.positions = {
            {-0.8f, -2.5f, -1.5f}, {1.2f, -2.5f, -1.5f}, {1.2f, -0.5f, -1.5f}, {-0.8f, -0.5f, -1.5f},
            {-0.8f, -2.5f,  2.5f}, {1.2f, -2.5f,  2.5f}, {1.2f, -0.5f,  2.5f}, {-0.8f, -0.5f,  2.5f}};
        vbox.triangles = {
            {0u, 3u, 2u}, {0u, 2u, 1u},
            {4u, 5u, 6u}, {4u, 6u, 7u},
            {0u, 1u, 5u}, {0u, 5u, 4u},
            {1u, 2u, 6u}, {1u, 6u, 5u},
            {2u, 3u, 7u}, {2u, 7u, 6u},
            {3u, 0u, 4u}, {3u, 4u, 7u}};
        const MaterialId vmat_id{950001u};
        const GeometryId vgeom_id{950002u};
        const InstanceId vinst_id{950003u};
        vbox.material_slots = {vmat_id};
        vbox.triangle_material_slots.assign(12u, 0u);
        vbox.triangle_smooth.assign(12u, 0u);

        SceneDelta d;
        d.base_revision = db.snapshot().revision;
        d.emplace<UpsertMaterial>(*proto_mat_id, MaterialDesc{.name = "MatProto_Obj", .shader = std::move(mg)});
        d.emplace<UpsertMaterial>(vmat_id, MaterialDesc{.name = "MatVolScatter", .shader = std::move(vg)});
        d.emplace<UpsertGeometry>(vgeom_id, std::move(vbox));
        d.emplace<UpsertInstance>(vinst_id, InstanceDesc{.name = "VolScatterBoxInst", .geometry = vgeom_id});
        expect(db.apply(d).committed, "Test I Parity A delta apply failed");
    };

    SceneDatabase db_unpart_a = unpart_usd.database();
    SceneDatabase db_part_a = part_usd.database();
    apply_parity_a_delta(db_unpart_a);
    apply_parity_a_delta(db_part_a);

    EngineConfig opts_unpart = options;
    opts_unpart.scheduler = PathScheduler::wavefront_staged;
    opts_unpart.ooc_instance_partition.enabled = true;
    opts_unpart.ooc_instance_partition.max_resident_slots = 8u;
    opts_unpart.ooc_instance_partition.report_stats = true;

    EngineConfig opts_part_s1 = opts_unpart;
    opts_part_s1.ooc_instance_partition.max_resident_slots = 1u;

    Engine backend_unpart{
        luisa::compute::Device{device.impl_shared()}, opts_unpart};
    Engine backend_part_s1{
        luisa::compute::Device{device.impl_shared()}, opts_part_s1};

    RenderSettings rset_a{
        .full_extent = {.width = 64u, .height = 64u},
        .seed = 31u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};

    auto comp_unpart_a = backend_unpart.compile_scene(db_unpart_a.snapshot());
    auto owner = std::make_shared<SceneSnapshot>(db_part_a.snapshot());
    std::weak_ptr<const SceneSnapshot> lifetime = owner;
    auto comp_part_a = backend_part_s1.compile_owned_scene(std::move(owner), rset_a);
    expect(lifetime.expired(), "Partition compile retained the input snapshot");
    expect(!backend_part_s1.compile_owned_scene(nullptr, {}).ok(),
           "An empty source must not compile");
    expect(comp_unpart_a.ok() && comp_unpart_a.scene != nullptr &&
               comp_part_a.ok() && comp_part_a.scene != nullptr,
           "Test I Parity A compile failed");

    auto sess_unpart_a = backend_unpart.create_session(*comp_unpart_a.scene, rset_a);
    auto sess_part_a = backend_part_s1.create_session(*comp_part_a.scene, rset_a);
    expect(sess_unpart_a != nullptr && sess_part_a != nullptr,
           "Test I Parity A create_session failed");

    const auto img_unpart_a = render_frame(*sess_unpart_a, rset_a, 16u);
    const auto img_part_a = render_frame(*sess_part_a, rset_a, 16u);

    if (const char *dump_dir_env = std::getenv("PSYCLES_TEST_I_DUMP_DIR");
        dump_dir_env != nullptr && dump_dir_env[0] != '\0') {
        const fs::path dump_dir{dump_dir_env};
        std::error_code dump_ec;
        fs::create_directories(dump_dir, dump_ec);
        const psycles::io::PassImage unpart_img{
            .pass = rset_a.passes[0],
            .extent = rset_a.full_extent,
            .channels = 4u,
            .pixels = img_unpart_a};
        const psycles::io::PassImage part_img{
            .pass = rset_a.passes[0],
            .extent = rset_a.full_extent,
            .channels = 4u,
            .pixels = img_part_a};
        const psycles::io::PpmWriteOptions ppm_opts{
            .exposure_stops = 0.0f,
            .apply_aces_tonemap = true,
            .apply_srgb_transfer = true};
        expect(psycles::io::write_pfm(
                   unpart_img, dump_dir / "parity_a_unpartitioned_post_self_excl_fix.pfm") &&
                   psycles::io::write_ppm(
                       unpart_img, dump_dir / "parity_a_unpartitioned_post_self_excl_fix.ppm", ppm_opts) &&
                   psycles::io::write_pfm(
                       part_img, dump_dir / "parity_a_partitioned_slots1_post_self_excl_fix.pfm") &&
                   psycles::io::write_ppm(
                       part_img, dump_dir / "parity_a_partitioned_slots1_post_self_excl_fix.ppm", ppm_opts),
               "Test I Parity A failed writing pre-assertion dumps to " + dump_dir.string());
        const double pre_rmse = rgb_rmse(img_unpart_a, img_part_a);
        const double pre_mad = mean_abs_diff(img_unpart_a, img_part_a);
        const double pre_max = rgb_max_abs_diff(img_unpart_a, img_part_a);
        std::cout << "[Test I Parity A Dump][post_self_excl_fix_20261211] dir=" << dump_dir.string()
                  << " rmse=" << pre_rmse << " mad=" << pre_mad << " max=" << pre_max << std::endl;
    }

    const auto s1_stats = compiled_scene_ooc_partition_stats_json(*comp_part_a.scene);
    expect(s1_stats.has_value(), "Test I missing OocInstancePartition stats JSON");
    const auto stats_cells = parse_json_u64_field(*s1_stats, "cells");
    const auto stats_loads = parse_json_u64_field(*s1_stats, "loads");
    const auto stats_evictions = parse_json_u64_field(*s1_stats, "evictions");
    expect(stats_cells >= 4ull && stats_loads >= 4ull && stats_evictions > 0ull,
           "Test I forced eviction failed: stats=" + *s1_stats);

    // Verify measurable volume scatter + off-frustum blocker shadow contrast across top vs bottom halves of VolBox.
    double vol_bot_g = 0.0, vol_top_g = 0.0;
    std::size_t vol_bot_n = 0u, vol_top_n = 0u;
    for (std::uint32_t x = 30u; x <= 34u; ++x) {
        for (std::uint32_t y = 20u; y <= 25u; ++y) {
            const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 4u;
            vol_top_g += img_part_a[idx + 1u];
            ++vol_top_n;
        }
        for (std::uint32_t y = 38u; y <= 43u; ++y) {
            const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 4u;
            vol_bot_g += img_part_a[idx + 1u];
            ++vol_bot_n;
        }
    }
    vol_top_g /= static_cast<double>(vol_top_n);
    vol_bot_g /= static_cast<double>(vol_bot_n);
    expect(std::abs(vol_bot_g - vol_top_g) > 0.02,
           "Test I expected measurable off-frustum blocker shadow contrast on volume/backdrop; top=" +
               std::to_string(vol_top_g) + " bot=" + std::to_string(vol_bot_g));

    const double parity_a_rmse = rgb_rmse(img_unpart_a, img_part_a);
    const double parity_a_mad = mean_abs_diff(img_unpart_a, img_part_a);
    const double parity_a_max = rgb_max_abs_diff(img_unpart_a, img_part_a);
    if (parity_a_rmse >= 1.0e-3) {
        struct PixDiff {
            double err;
            std::uint32_t x;
            std::uint32_t y;
        };
        std::vector<PixDiff> diffs;
        diffs.reserve(64u * 64u);
        for (std::uint32_t py = 0u; py < 64u; ++py) {
            for (std::uint32_t px = 0u; px < 64u; ++px) {
                const std::size_t idx = (static_cast<std::size_t>(py) * 64u + px) * 4u;
                const double e =
                    std::abs(static_cast<double>(img_unpart_a[idx + 0u]) - img_part_a[idx + 0u]) +
                    std::abs(static_cast<double>(img_unpart_a[idx + 1u]) - img_part_a[idx + 1u]) +
                    std::abs(static_cast<double>(img_unpart_a[idx + 2u]) - img_part_a[idx + 2u]);
                diffs.push_back({e, px, py});
            }
        }
        std::partial_sort(diffs.begin(), diffs.begin() + 5, diffs.end(),
                          [](const PixDiff &a, const PixDiff &b) { return a.err > b.err; });
        for (int k = 0; k < 5; ++k) {
            const std::size_t idx = (static_cast<std::size_t>(diffs[k].y) * 64u + diffs[k].x) * 4u;
            std::cerr << "  worst[" << k << "] (" << diffs[k].x << "," << diffs[k].y
                      << ") unpart=(" << img_unpart_a[idx] << "," << img_unpart_a[idx + 1] << "," << img_unpart_a[idx + 2]
                      << ") part=(" << img_part_a[idx] << "," << img_part_a[idx + 1] << "," << img_part_a[idx + 2] << ")\n";
        }
    }
    {
        // With MainCam at z=12 and aperture/focalLength=1, the right
        // edge at these cards is x<6.3. Change only their shadow bit,
        // keeping placement IDs, cell bounds, camera and samples fixed.
        auto control = db_part_a.snapshot();
        auto partitions = std::make_shared<InstancedPartitionSet>(*control.partitioned_instances);
        expect(partitions->templates.size() == 1u, "Test I expected a single card prototype");
        auto no_shadow = partitions->templates.front();
        expect((no_shadow.ray_visibility & visibility_bit(RayVisibility::shadow)) != 0u,
               "Test I card prototype must cast shadows");
        no_shadow.ray_visibility &= ~visibility_bit(RayVisibility::shadow);
        partitions->templates.push_back(no_shadow);
        std::size_t off_camera_cards = 0u;
        for (auto &card : partitions->records) {
            if (card.transform_3x4[3] > 7.0f) {
                card.template_index = 1u;
                ++off_camera_cards;
            }
        }
        expect(off_camera_cards == 6u, "Test I expected all six off-camera shadow blockers");
        control.partitioned_instances = std::move(partitions);
        auto compiled = backend_part_s1.compile_scene(control);
        expect(compiled.ok() && compiled.scene != nullptr, "Test I off-camera control compile failed");
        auto session = backend_part_s1.create_session(*compiled.scene, rset_a);
        expect(session != nullptr, "Test I off-camera control session failed");
        const auto unshadowed = render_frame(*session, rset_a, 16u);
        std::size_t brightened_pixels = 0u;
        double max_green_gain = 0.0;
        for (std::size_t i = 1u; i < unshadowed.size(); i += 4u) {
            const double gain = static_cast<double>(unshadowed[i]) - img_part_a[i];
            max_green_gain = std::max(max_green_gain, gain);
            if (gain > 0.01) {
                ++brightened_pixels;
            }
        }
        expect(brightened_pixels >= 4u,
               "Test I off-camera shadow control failed: brightened_pixels=" +
                   std::to_string(brightened_pixels) + " max_green_gain=" + std::to_string(max_green_gain));
        std::cout << "[PASS] off_camera_partition_shadows (" << backend << "): blockers=" << off_camera_cards
                  << " brightened_pixels=" << brightened_pixels << " max_green_gain=" << max_green_gain
                  << '\n';
    }

    // Parity B: Object Info -> Random, partitioned slots=1 vs slots=16 (all 16 cells eager).
    SceneDatabase db_part_b = part_usd.database();
    const auto apply_random_material = [&](SceneDatabase &db) {
        ShaderGraph rg;
        const auto oi = rg.add_node(psycles::compiler::node_type::object_info, "oi");
        const auto s2c = rg.add_node(psycles::compiler::node_type::scalar_to_color, "s2c");
        const auto em = rg.add_node(psycles::compiler::node_type::emission, "em");
        expect(rg.set_input(em, "Strength", SocketValue::floating(1.0f)) &&
                   rg.connect({oi, "Random"}, s2c, "Value") &&
                   rg.connect({s2c, "Color"}, em, "Color"),
               "Test I Parity B graph setup failed");
        rg.set_root(ShaderDomain::surface, OutputRef{em, "Closure"});

        SceneDelta d;
        d.base_revision = db.snapshot().revision;
        d.emplace<UpsertMaterial>(*part_mat_id, MaterialDesc{.name = "MatProto_Rand", .shader = std::move(rg)});
        expect(db.apply(d).committed, "Test I Parity B delta apply failed");
    };
    apply_random_material(db_part_b);

    EngineConfig opts_part_s16 = opts_unpart;
    opts_part_s16.ooc_instance_partition.max_resident_slots = 16u;
    Engine backend_part_s16{
        luisa::compute::Device{device.impl_shared()}, opts_part_s16};
    auto comp_b_s1 = backend_part_s1.compile_scene(db_part_b.snapshot());
    auto comp_b_s16 = backend_part_s16.compile_scene(db_part_b.snapshot());
    expect(comp_b_s1.ok() && comp_b_s1.scene != nullptr &&
               comp_b_s16.ok() && comp_b_s16.scene != nullptr,
           "Test I Parity B compile failed");
    RenderSettings rset_b{
        .full_extent = {.width = 64u, .height = 64u},
        .seed = 31u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
    auto sess_b_s1 = backend_part_s1.create_session(*comp_b_s1.scene, rset_b);
    auto sess_b_s16 = backend_part_s16.create_session(*comp_b_s16.scene, rset_b);
    expect(sess_b_s1 != nullptr && sess_b_s16 != nullptr,
           "Test I Parity B create_session failed");

    const auto img_b_s1 = render_frame(*sess_b_s1, rset_b, 8u);
    const auto img_b_s16 = render_frame(*sess_b_s16, rset_b, 8u);
    if (const char *directory = std::getenv("PSYCLES_TEST_I_DUMP_DIR"); directory && directory[0]) {
        const auto write_random = [&](const auto &pixels, const char *name) {
            const psycles::io::PassImage image{.pass = rset_b.passes[0], .extent = rset_b.full_extent,
                                               .channels = 4u, .pixels = pixels};
            return psycles::io::write_pfm(image, fs::path{directory} / name);
        };
        expect(write_random(img_b_s1, "parity_b_slots1.pfm") &&
                   write_random(img_b_s16, "parity_b_slots16.pfm"), "Test I Parity B image export failed");
    }
    const auto b_s1_stats = compiled_scene_ooc_partition_stats_json(*comp_b_s1.scene);
    const auto b_s16_stats = compiled_scene_ooc_partition_stats_json(*comp_b_s16.scene);
    expect(b_s1_stats.has_value() && b_s16_stats.has_value(),
           "Test I Parity B missing stats JSON");
    expect(parse_json_u64_field(*b_s1_stats, "cells") == 16ull &&
               parse_json_u64_field(*b_s1_stats, "active_slots") == 1ull &&
               parse_json_u64_field(*b_s1_stats, "evictions") > 0ull &&
               parse_json_u64_field(*b_s16_stats, "cells") == 16ull &&
               parse_json_u64_field(*b_s16_stats, "active_slots") == 16ull &&
               parse_json_u64_field(*b_s16_stats, "loads") == 16ull &&
               parse_json_u64_field(*b_s16_stats, "evictions") == 0ull,
           "Test I Parity B unexpected eviction behavior: s1=" + *b_s1_stats +
               " s16=" + *b_s16_stats);

    const double parity_b_max = rgb_max_abs_diff(img_b_s1, img_b_s16);
    expect(parity_b_max < 1.0e-5,
           "Test I Parity B slots=1 vs slots=16 max_abs_diff=" +
               std::to_string(parity_b_max));

    std::set<int> distinct_r;
    for (std::uint32_t y = 10u; y < 54u; ++y) {
        for (std::uint32_t x = 6u; x < 58u; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 4u;
            const float r = img_b_s16[idx + 0u];
            const float g = img_b_s16[idx + 1u];
            const float b = img_b_s16[idx + 2u];
            if (r > 0.05f && std::abs(r - g) < 1e-3f && std::abs(r - b) < 1e-3f) {
                distinct_r.insert(static_cast<int>(std::lround(r * 200.0f)));
            }
        }
    }
    expect(distinct_r.size() >= 4u,
           "Test I Parity B expected >=4 distinct ObjectInfo.Random levels across instances, got " +
               std::to_string(distinct_r.size()));

    // Exercise the same page cursor with both native and portable residency.
    {
        // Place the coarse split between the visible left and right clusters.
        // Page identifiers can be permuted independently of record ranges.
        const auto expanded_path = tmp_dir / "test_partition_subpages.usda";
        {
            std::ofstream out(expanded_path);
            out << "#usda 1.0\n( subLayers = [@test_ooc_partition_parity.usda@] )\n"
                << "over \"World\" {\n def PointInstancer \"ZZFar\" {\n"
                << " rel prototypes = [</World/CardsPI/Protos/Card>]\n int[] protoIndices = [";
            for (unsigned i = 0; i < 33256; ++i) out << (i ? ",0" : "0");
            out << "]\n point3f[] positions = [";
            for (unsigned i = 0; i < 33256; ++i) {
                const auto x = (i < 16634u ? -100000 : 100000) + static_cast<int>(i);
                out << (i ? ",(" : "(") << x << ",0,0)";
            }
            out << "]\n }\n}\n";
        }
        auto subpage_options = part_opts;
        subpage_options.pi_partition_max_cells = 2u;
        subpage_options.pi_partition_max_insts_per_cell = 20000u;
        subpage_options.pi_partition_page_records = 128u;
        const auto manifest = tmp_dir / "subpages_reconcile.json";
        subpage_options.reconcile_json_path = manifest.string();
        UsdSceneSession paged_source, eager_source;
        const auto paged_result = paged_source.load_usd_file(expanded_path, subpage_options);
        if (!paged_result.ok) {
            for (const auto &message : paged_result.diagnostics) { std::cerr << message << '\n'; }
        }
        expect(paged_result.ok, "Subpage USD import failed");
        const auto eager_result = eager_source.load_usd_file(expanded_path, base_part_opts);
        if (!eager_result.ok) {
            for (const auto &message : eager_result.diagnostics) { std::cerr << message << '\n'; }
        }
        expect(eager_result.ok, "Subpage eager control import failed");
        std::string diagnostic;
        expect(verify_usd_reconciliation(expanded_path, manifest, subpage_options, &diagnostic),
               "Subpage occurrence reconciliation failed: " + diagnostic);
        auto spatial = std::make_shared<InstancedPartitionSet>(*paged_source.snapshot().partitioned_instances);
        expect(spatial->cells.size() >= 260u && spatial->records.size() == 33280u &&
                   spatial->coarse_max_records == 16640u &&
                   std::all_of(spatial->cells.begin(), spatial->cells.end(), [](const auto &cell) {
                       return cell.record_count > 0u && cell.record_count <= 128u;
                   }), "Subpage fixture did not split as requested");
        for (auto target : {255u, 256u}) {
            const auto match = std::find_if(spatial->cells.begin(), spatial->cells.end(), [&](const auto &page) {
                const auto first = spatial->records.begin() + page.first_record;
                return std::any_of(first, first + page.record_count, [&](const auto &record) {
                    const auto x = record.transform_3x4[3];
                    return target == 255u ? x > -5.0f && x < 0.0f : x > 0.0f && x < 5.0f;
                });
            });
            expect(match != spatial->cells.end() &&
                       (target == 255u || match != spatial->cells.begin() + 255u),
                   "Subpage fixture needs a different page for each visible cluster");
            std::iter_swap(spatial->cells.begin() + target, match);
        }
        auto expanded_eager = eager_source.database();
        auto expanded_paged = paged_source.database();
        apply_parity_a_delta(expanded_eager);
        apply_parity_a_delta(expanded_paged);
        const auto *host_mode = std::getenv("PSYCLES_OOC_PART_HOST_AS");
        const auto *host_limit = std::getenv("PSYCLES_OOC_PART_HOST_LIMIT_MIB");
        const bool force_fallback = host_limit && std::string_view{host_limit} == "0";
        const bool mapped_as = has_static_tlas && host_mode && std::string_view{host_mode} == "1" && !force_fallback;
        auto run_subpages = [&](Engine &rt, const SceneSnapshot &snapshot,
                                std::uint32_t expected_banks = 1u) {
            auto compiled = rt.compile_scene(snapshot);
            expect(compiled.ok() && compiled.scene, "Subpage scene compilation failed");
            auto session = rt.create_session(*compiled.scene, rset_a);
            expect(session != nullptr, "Subpage session creation failed");
            auto pixels = render_frame(*session, rset_a, 16u);
            if (snapshot.partitioned_instances) {
                const auto stats = compiled_scene_ooc_partition_stats_json(*compiled.scene);
                expect(stats && parse_json_u64_field(*stats, "cells") == spatial->cells.size(),
                       "Subpage fixture lost pages");
                if (mapped_as) {
                    expect(parse_json_u64_field(*stats, "host_as_bytes") > 0u &&
                           parse_json_u64_field(*stats, "host_hit_record_bytes") == spatial->records.size() * 64ull &&
                           parse_json_u64_field(*stats, "loads") == spatial->cells.size() &&
                           parse_json_u64_field(*stats, "instances_uploaded") == spatial->records.size() &&
                           parse_json_u64_field(*stats, "evictions") == 0u,
                           "Mapped TLAS failed full placement residency");
                } else {
                    expect(parse_json_u64_field(*stats, "host_as_bytes") == 0u &&
                           parse_json_u64_field(*stats, "host_hit_record_bytes") == 0u &&
                           parse_json_u64_field(*stats, "active_slots") < spatial->cells.size() &&
                           parse_json_u64_field(*stats, "evictions") > 0u,
                           "Subpage fixture did not use dynamic paging with forced evictions");
                }
                expect(parse_json_u64_field(*stats, "physical_banks") == expected_banks,
                       "Unexpected number of subpage banks");
                const auto reserved = parse_json_u64_field(*stats, "reserved_bytes");
                if (mapped_as || reserved > 0u) {
                    expect(reserved > 0u && reserved <= parse_json_u64_field(*stats, "coarse_budget_bytes"),
                           "Subpage fixture exceeded its original bank budget");
                } else {
                    const auto capacity = parse_json_u64_field(*stats, "portable_record_capacity");
                    expect(reserved == 0u && capacity > 0u && capacity <= 128ull * expected_banks &&
                           parse_json_u64_field(*stats, "active_slots") == expected_banks &&
                           parse_json_u64_field(*stats, "peak_slot_instances") <= 128u &&
                           parse_json_u64_field(*stats, "loads") > expected_banks,
                           "Portable subpages must stay within the requested slot and record limits");
                }
            }
            return pixels;
        };
        const auto expanded_reference = run_subpages(backend_unpart, expanded_eager.snapshot());
        auto expanded_snapshot = expanded_paged.snapshot();
        expanded_snapshot.partitioned_instances = spatial;
        const auto expanded_pixels = run_subpages(backend_part_s1, expanded_snapshot);
        if (mapped_as) {
            const auto two_banks = run_subpages(backend_part_s16, expanded_snapshot, 2u);
            expect(two_banks.size() == expanded_reference.size() &&
                   std::all_of(two_banks.begin(), two_banks.end(), [](float f) { return std::isfinite(f); }) &&
                   rgb_rmse(expanded_reference, two_banks) < 1.0e-3 &&
                   rgb_max_abs_diff(expanded_reference, two_banks) < 0.04,
                   "Two mapped TLAS banks changed subpage visibility");
            std::cout << "[PASS] mapped subpages: two banks, 4096 finite pairs, RMSE="
                      << rgb_rmse(expanded_reference, two_banks) << '\n';
        }
        if (const char *directory = std::getenv("PSYCLES_TEST_I_DUMP_DIR"); directory && directory[0]) {
            const auto save_expanded = [&](const auto &pixels, const char *name) {
                const psycles::io::PassImage image{.pass = rset_a.passes[0], .extent = rset_a.full_extent,
                                                   .channels = 4u, .pixels = pixels};
                return psycles::io::write_pfm(image, fs::path{directory} / name);
            };
            expect(save_expanded(expanded_reference, "subpages_eager.pfm") &&
                   save_expanded(expanded_pixels, "subpages_partitioned.pfm"), "Subpage image export failed");
        }
        const auto expanded_error = rgb_rmse(expanded_reference, expanded_pixels);
        const auto expanded_max = rgb_max_abs_diff(expanded_reference, expanded_pixels);
        const auto finite = [](float f) { return std::isfinite(f); };
        expect(expanded_pixels.size() == 4096u * 4u &&
                   std::all_of(expanded_pixels.begin(), expanded_pixels.end(), finite) &&
                   std::all_of(expanded_reference.begin(), expanded_reference.end(), finite) &&
                   expanded_error < 1.0e-3 && expanded_max < 0.04,
               "Subpage closest/shadow/volume parity failed: RMSE=" + std::to_string(expanded_error) +
                   " max=" + std::to_string(expanded_max));
        std::cout << "[PASS] spatial subpages: " << spatial->cells.size()
                  << " pages, boundary 255/256, 4096 finite pairs, "
                  << (mapped_as ? "host TLAS RMSE=" : "forced eviction RMSE=")
                  << expanded_error << " max=" << expanded_max << '\n';

        auto coarse_options = subpage_options;
        coarse_options.pi_partition_page_records = 0u;
        coarse_options.reconcile_json_path.clear();
        UsdSceneSession coarse_source;
        expect(coarse_source.load_usd_file(expanded_path, coarse_options).ok &&
                   coarse_source.snapshot().partitioned_instances->cells.size() == 2u,
               "Coarse identity control import failed");
        const auto coarse_set = coarse_source.snapshot().partitioned_instances;
        std::vector<const PartitionedInstanceRecord *> by_gid(coarse_set->records.size(), nullptr);
        for (const auto &record : coarse_set->records) {
            expect(record.global_id < by_gid.size() && !by_gid[record.global_id], "Duplicate coarse ID");
            by_gid[record.global_id] = &record;
        }
        for (const auto &record : spatial->records) {
            const auto *other = by_gid.at(record.global_id);
            expect(other && other->template_index == record.template_index &&
                       other->transform_3x4 == record.transform_3x4, "Subpage changed authored GID/transform");
            by_gid[record.global_id] = nullptr;
        }
        enum class IdentityProbe { full, first_surface, separate_off_camera };
        auto identity_pixels = [&](Engine &rt, SceneDatabase db, bool use_boundary_pages,
                                   IdentityProbe probe = IdentityProbe::full) {
            apply_random_material(db);
            auto snapshot = db.snapshot();
            if (use_boundary_pages) { snapshot.partitioned_instances = spatial; }
            if (probe == IdentityProbe::first_surface) {
                // Make every surface terminate at its first emission. A zero bounce
                // limit alone still lets the glass/receiver issue secondary rays.
                for (auto &[id, material] : snapshot.materials) {
                    if (id == *part_mat_id || snapshot.world_shader == id) { continue; }
                    ShaderGraph graph;
                    const auto emission = graph.add_node(psycles::compiler::node_type::emission, "first_surface");
                    expect(graph.set_input(emission, "Strength", SocketValue::floating(0.0f)),
                           "First-surface probe emission setup failed");
                    graph.set_root(ShaderDomain::surface, OutputRef{emission, "Closure"});
                    material.shader = std::move(graph);
                }
            }
            if (probe == IdentityProbe::separate_off_camera) {
                // Attribution control for the six partially overlapping, coplanar
                // off-camera emitters in this synthetic scene.
                auto control = std::make_shared<InstancedPartitionSet>(*snapshot.partitioned_instances);
                unsigned moved = 0;
                const float unit = paged_source.stage_space().meters_per_unit;
                for (auto &page : control->cells) {
                    float max_shift = 0.0f;
                    for (unsigned i = 0; i != page.record_count; ++i) {
                        auto &record = control->records[page.first_record + i];
                        if (record.global_id >= 18u && record.global_id <= 23u) {
                            expect(std::abs(record.transform_3x4[3] - 7.5f * unit) < 1.e-4f * unit,
                                   "Coplanar diagnostic selected the wrong emitter");
                            const float shift = unit * 0.02f * (1u + record.global_id - 18u);
                            record.transform_3x4[3] += shift;
                            max_shift = std::max(max_shift, shift);
                            ++moved;
                        }
                    }
                    page.bounds_max.x += max_shift;
                }
                expect(moved == 6u, "Coplanar diagnostic requires six emitters");
                snapshot.partitioned_instances = std::move(control);
            }
            auto compiled = rt.compile_scene(snapshot);
            expect(compiled.ok() && compiled.scene, "Subpage identity control compile failed");
            auto session = rt.create_session(*compiled.scene, rset_b);
            expect(session != nullptr, "Subpage identity control session failed");
            return render_frame(*session, rset_b, 8u);
        };
        const auto coarse_ids = identity_pixels(backend_part_s16, coarse_source.database(), false);
        const auto paged_ids = identity_pixels(backend_part_s1, paged_source.database(), true);
        const auto id_error = rgb_max_abs_diff(coarse_ids, paged_ids);
        if (id_error >= 1.0e-5) {
            unsigned different = 0u;
            for (unsigned i = 0; i < 4096u; ++i) {
                if (std::abs(coarse_ids[i*4u] - paged_ids[i*4u]) > 1.0e-5f && ++different <= 12u) {
                    std::cerr << "Subpage random (" << i%64u << ',' << i/64u << ") red "
                              << coarse_ids[i*4u] << " vs " << paged_ids[i*4u] << '\n';
                }
            }
            const auto coarse_camera = identity_pixels(backend_part_s16, coarse_source.database(), false, IdentityProbe::first_surface);
            const auto paged_camera = identity_pixels(backend_part_s1, paged_source.database(), true, IdentityProbe::first_surface);
            std::cerr << "Subpage random RGB max first surface " << rgb_max_abs_diff(coarse_camera, paged_camera)
                      << ", full-transport changed red pixels " << different << '\n';
            const auto coarse_split = identity_pixels(backend_part_s16, coarse_source.database(), false, IdentityProbe::separate_off_camera);
            const auto paged_split = identity_pixels(backend_part_s1, paged_source.database(), true, IdentityProbe::separate_off_camera);
            std::cerr << "Subpage random RGB max with separated off-camera emitters "
                      << rgb_max_abs_diff(coarse_split, paged_split) << '\n';
        }
        expect(std::all_of(coarse_ids.begin(), coarse_ids.end(), finite) &&
                   std::all_of(paged_ids.begin(), paged_ids.end(), finite) && id_error < 1.0e-5,
               "Object Info Random changed across the subpage boundary: " + std::to_string(id_error));
        std::cout << "[PASS] subpage placement identity: coarse vs streamed RGB max=" << id_error << '\n';
    }

    std::cout << "[Test I Parity B] slots1=" << *b_s1_stats << " slots16=" << *b_s16_stats
              << " finite_pixel_pairs=" << img_b_s1.size() / 4u
              << " rgb_max_abs_diff=" << parity_b_max << " distinct_rand=" << distinct_r.size() << '\n';
    expect(parity_a_rmse < 1.0e-3,
           "Test I Parity A (Unpartitioned vs slots=1) RMSE exceeded threshold: rmse=" +
               std::to_string(parity_a_rmse) + " mad=" + std::to_string(parity_a_mad) +
               " max=" + std::to_string(parity_a_max));
    std::cout << "[PASS] ooc_instance_partition_parity (" << backend << "): cells=" << stats_cells
              << " loads=" << stats_loads << " evictions=" << stats_evictions
              << " parityA_rmse=" << parity_a_rmse
              << " parityA_max=" << parity_a_max
              << " parityB_max=" << parity_b_max
              << " distinct_rand=" << distinct_r.size() << "\n";
}
#endif

} // namespace psycles::test_support::usd_import
