#include "usd_frontend_fixture.h"

namespace psycles::test_support::usd_import {

#ifdef PSYCLES_HAS_OPENUSD
void exercise_primvars_and_instances(
    const fs::path &tmp_dir, LuisaPathTracerBackend &renderer) {
    // Test A: Shading normals (indexed faceVarying primvars:normals) + hard cube edges under
    // non-uniform mirror transform scale = (-2, 1, 0.5) (det < 0), both merged and unmerged.
    {
        const fs::path norm_usda = tmp_dir / "normals_mirror_test.usda";
        {
            std::ofstream nf(norm_usda);
            nf << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def DomeLight "Env"
    {
        color3f inputs:color = (0.5, 0.5, 0.5)
        float inputs:intensity = 1.0
    }

    def Camera "MainCam"
    {
        float focalLength = 35.0
        float horizontalAperture = 36.0
        float verticalAperture = 36.0
        float2 clippingRange = (0.1, 100.0)
        double3 xformOp:translate = (0, 0, 5.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Mesh "SmoothIndexedGrid"
    {
        uniform token subdivisionScheme = "none"
        double3 xformOp:translate = (-1.0, 0, 0)
        float3 xformOp:scale = (-2.0, 1.0, 0.5)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [
            (-0.35, -0.35, 0.0), (0.35, -0.35, 0.0), (0.35, 0.35, 0.0), (-0.35, 0.35, 0.0)
        ]
        normal3f[] primvars:normals = [
            (0.4, 0.4, 1.0), (-0.4, -0.4, 1.0), (-0.4, 0.4, 1.0), (0.4, -0.4, 1.0)
        ] (
            interpolation = "faceVarying"
        )
        int[] primvars:normals:indices = [1, 3, 0, 2]
    }

    def Mesh "HardMirroredCube"
    {
        uniform token subdivisionScheme = "none"
        double3 xformOp:translate = (1.0, 0, 0)
        float3 xformOp:scale = (-2.0, 1.0, 0.5)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 3, 2, 1,
            4, 5, 6, 7,
            0, 1, 5, 4,
            1, 2, 6, 5,
            2, 3, 7, 6,
            3, 0, 4, 7
        ]
        point3f[] points = [
            (-0.35, -0.35, -0.35), (0.35, -0.35, -0.35), (0.35, 0.35, -0.35), (-0.35, 0.35, -0.35),
            (-0.35, -0.35,  0.35), (0.35, -0.35,  0.35), (0.35, 0.35,  0.35), (-0.35, 0.35,  0.35)
        ]
        normal3f[] primvars:normals = [
            (0, 0, -1), (0, 0, -1), (0, 0, -1), (0, 0, -1),
            (0, 0,  1), (0, 0,  1), (0, 0,  1), (0, 0,  1),
            (0, -1, 0), (0, -1, 0), (0, -1, 0), (0, -1, 0),
            (1,  0, 0), (1,  0, 0), (1,  0, 0), (1,  0, 0),
            (0,  1, 0), (0,  1, 0), (0,  1, 0), (0,  1, 0),
            (-1, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0)
        ] (
            interpolation = "faceVarying"
        )
    }
}
)usda";
        }

        for (const bool merge_flag : {false, true}) {
            UsdSceneSession nusd;
            UsdLoadOptions nopts;
            nopts.merge_static_meshes = merge_flag;
            nopts.camera_name = "MainCam";
            nopts.subdiv_level = 0;
            const auto nres = nusd.load_usd_file(norm_usda, nopts);
            expect(nres.ok, "normals_mirror_test load failed");
            auto ncompiled = renderer.compile_scene(nusd.snapshot());
            expect(ncompiled.ok() && ncompiled.scene != nullptr,
                   "normals_mirror_test compile failed");
            RenderSettings nset{
                .full_extent = {.width = 64u, .height = 64u},
                .seed = 11u,
                .pixel_filter = PixelFilter::box,
                .filter_width = 1.0f,
                .passes = {
                    PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u},
                    PassRequest{.kind = PassKind::normal, .name = "Normal", .channels = 3u},
                    PassRequest{.kind = PassKind::geometric_normal, .name = "GeometricNormal", .channels = 3u}}};
            auto nsess = renderer.create_session(*ncompiled.scene, nset);
            expect(nsess != nullptr, "normals_mirror_test session failed");
            psycles::io::MemoryOutputSink nsink;
            expect(nsess->render_samples(
                       SampleRange{.first = 0u, .count = 16u, .offset = 0u, .total = 16u},
                       nsink),
                   "normals_mirror_test render failed");
            const auto *nrm_p = nsink.find(PassKind::normal);
            const auto *gnrm_p = nsink.find(PassKind::geometric_normal);
            expect(nrm_p != nullptr && gnrm_p != nullptr,
                   "normals_mirror_test missing Normal/GeometricNormal passes");
            double smooth_diff_sum = 0.0;
            std::size_t smooth_hits = 0u;
            double left_nx_sum = 0.0, right_nx_sum = 0.0;
            std::size_t left_hits = 0u, right_hits = 0u;
            double cube_diff_max = 0.0;
            std::size_t cube_hits = 0u;
            for (std::uint32_t y = 29u; y <= 34u; ++y) {
                for (std::uint32_t x = 13u; x <= 26u; ++x) {
                    const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 3u;
                    const float gx = gnrm_p->pixels[idx + 0u];
                    const float gy = gnrm_p->pixels[idx + 1u];
                    const float gz = gnrm_p->pixels[idx + 2u];
                    const float nx = nrm_p->pixels[idx + 0u];
                    const float ny = nrm_p->pixels[idx + 1u];
                    const float nz = nrm_p->pixels[idx + 2u];
                    expect(std::isfinite(gx) && std::isfinite(nx), "nonfinite normal pixel");
                    const float g2 = gx * gx + gy * gy + gz * gz;
                    const float n2 = nx * nx + ny * ny + nz * nz;
                    expect(g2 > 0.9f && n2 > 0.9f, "smooth grid interior missed geometry");
                    expect(gy < -0.95f && (nx * gx + ny * gy + nz * gz) > 0.5f,
                           "smooth grid outward/winding normal inconsistent with camera");
                    const double dn = std::sqrt(
                        (nx - gx) * (nx - gx) + (ny - gy) * (ny - gy) + (nz - gz) * (nz - gz));
                    smooth_diff_sum += dn;
                    ++smooth_hits;
                    if (x <= 18u) { left_nx_sum += nx; ++left_hits; }
                    if (x >= 21u) { right_nx_sum += nx; ++right_hits; }
                }
                for (std::uint32_t x = 38u; x <= 49u; ++x) {
                    const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 3u;
                    const float gx = gnrm_p->pixels[idx + 0u];
                    const float gy = gnrm_p->pixels[idx + 1u];
                    const float gz = gnrm_p->pixels[idx + 2u];
                    const float nx = nrm_p->pixels[idx + 0u];
                    const float ny = nrm_p->pixels[idx + 1u];
                    const float nz = nrm_p->pixels[idx + 2u];
                    const float g2 = gx * gx + gy * gy + gz * gz;
                    const float n2 = nx * nx + ny * ny + nz * nz;
                    expect(g2 > 0.9f && n2 > 0.9f, "hard cube interior missed geometry");
                    expect(gy < -0.95f && ny < -0.95f,
                           "hard cube outward normal flipped under negative scale");
                    const double dn = std::sqrt(
                        (nx - gx) * (nx - gx) + (ny - gy) * (ny - gy) + (nz - gz) * (nz - gz));
                    cube_diff_max = std::max(cube_diff_max, dn);
                    ++cube_hits;
                }
            }
            expect(smooth_hits >= 40u && cube_hits >= 40u, "insufficient interior test hits");
            expect(smooth_diff_sum / static_cast<double>(smooth_hits) > 0.05,
                   "indexed smooth shading normals did not diverge from Ng");
            // Under scale.x = -2, left side has x_local > 0 -> M^{-T} gives negative Nx; right side positive Nx.
            expect(left_hits > 0u && right_hits > 0u &&
                       (left_nx_sum / static_cast<double>(left_hits)) < -0.04 &&
                       (right_nx_sum / static_cast<double>(right_hits)) > 0.04,
                   "smooth shading normals failed (M^-1)^T inverse-transpose mirror check");
            expect(cube_diff_max < 1.0e-3,
                   "hard-edged cube did not preserve flat N == Ng");
        }
    }

    // Test B: Catmull-Clark subdiv level=2 with creases + Ptex face/UV + scheme=none isolation.
    {
        const fs::path cc_usda = tmp_dir / "catmull_clark_test.usda";
        {
            std::ofstream cf(cc_usda);
            cf << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def DomeLight "Env"
    {
        color3f inputs:color = (0.5, 0.5, 0.5)
        float inputs:intensity = 1.0
    }

    def Camera "MainCam"
    {
        float focalLength = 35.0
        float horizontalAperture = 36.0
        float verticalAperture = 36.0
        float2 clippingRange = (0.1, 100.0)
        double3 xformOp:translate = (0, 0, 5.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def Mesh "SmoothCreasedCube"
    {
        uniform token subdivisionScheme = "catmullClark"
        uniform token interpolateBoundary = "edgeAndCorner"
        double3 xformOp:translate = (-0.9, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 3, 2, 1,
            4, 5, 6, 7,
            0, 1, 5, 4,
            1, 2, 6, 5,
            2, 3, 7, 6,
            3, 0, 4, 7
        ]
        int[] creaseIndices = [0, 3, 2, 1, 0]
        int[] creaseLengths = [5]
        float[] creaseSharpnesses = [10.0]
        point3f[] points = [
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
            (-0.5, -0.5,  0.5), (0.5, -0.5,  0.5), (0.5, 0.5,  0.5), (-0.5, 0.5,  0.5)
        ]
    }

    def Mesh "NoneCube"
    {
        uniform token subdivisionScheme = "none"
        double3 xformOp:translate = (0.9, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 3, 2, 1,
            4, 5, 6, 7,
            0, 1, 5, 4,
            1, 2, 6, 5,
            2, 3, 7, 6,
            3, 0, 4, 7
        ]
        point3f[] points = [
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
            (-0.5, -0.5,  0.5), (0.5, -0.5,  0.5), (0.5, 0.5,  0.5), (-0.5, 0.5,  0.5)
        ]
    }
}
)usda";
        }
        UsdSceneSession cc_usd;
        UsdLoadOptions cc_opts;
        cc_opts.merge_static_meshes = false;
        cc_opts.camera_name = "MainCam";
        cc_opts.subdiv_level = 2;
        const auto cc_res = cc_usd.load_usd_file(cc_usda, cc_opts);
        expect(cc_res.ok, "catmull_clark_test load failed");
        const auto &cc_snap = cc_usd.snapshot();

        const auto none_iid = cc_usd.find_instance("/World/NoneCube");
        const auto cc_iid = cc_usd.find_instance("/World/SmoothCreasedCube");
        expect(none_iid.has_value() && cc_iid.has_value(), "missing Test B instances");
        const auto &none_mesh = cc_snap.geometries.at(cc_snap.instances.at(*none_iid).geometry);
        const auto &cc_mesh = cc_snap.geometries.at(cc_snap.instances.at(*cc_iid).geometry);

        expect(none_mesh.triangles.size() == 12u, "NoneCube must remain 12 tris");
        expect(cc_mesh.triangles.size() == 192u, "SmoothCreasedCube level=2 expected 192 tris");
        expect(cc_mesh.normals.values.size() == 192u * 3u, "SmoothCreasedCube missing corner normals");
        expect(cc_mesh.triangle_ptex_face_id.size() == 192u, "missing triangle_ptex_face_id");
        expect(cc_mesh.ptex_uv.values.size() == 192u * 3u, "missing ptex_uv corners");

        std::array<std::uint32_t, 6u> per_face_tris{};
        std::array<psycles::Vec2f, 6u> min_uv{
            psycles::Vec2f{2.f, 2.f}, psycles::Vec2f{2.f, 2.f}, psycles::Vec2f{2.f, 2.f},
            psycles::Vec2f{2.f, 2.f}, psycles::Vec2f{2.f, 2.f}, psycles::Vec2f{2.f, 2.f}};
        std::array<psycles::Vec2f, 6u> max_uv{
            psycles::Vec2f{-1.f, -1.f}, psycles::Vec2f{-1.f, -1.f}, psycles::Vec2f{-1.f, -1.f},
            psycles::Vec2f{-1.f, -1.f}, psycles::Vec2f{-1.f, -1.f}, psycles::Vec2f{-1.f, -1.f}};
        std::size_t creased_back_flat = 0u;
        std::size_t uncreased_front_smooth = 0u;
        for (std::size_t ti = 0u; ti < 192u; ++ti) {
            const std::uint32_t pid = cc_mesh.triangle_ptex_face_id[ti];
            expect(pid < 6u, "unexpected ptex face id >= 6");
            ++per_face_tris[pid];
            for (std::size_t k = 0u; k < 3u; ++k) {
                const psycles::Vec2f uv = cc_mesh.ptex_uv.values[ti * 3u + k];
                expect(uv.x >= -1e-5f && uv.x <= 1.0f + 1e-5f &&
                           uv.y >= -1e-5f && uv.y <= 1.0f + 1e-5f,
                       "ptex_uv out of [0,1]^2");
                min_uv[pid].x = std::min(min_uv[pid].x, uv.x);
                min_uv[pid].y = std::min(min_uv[pid].y, uv.y);
                max_uv[pid].x = std::max(max_uv[pid].x, uv.x);
                max_uv[pid].y = std::max(max_uv[pid].y, uv.y);
            }
            if (pid == 0u) {
                expect(cc_mesh.triangle_smooth[ti] == 0u,
                       "creased back face (pid=0) should preserve flat normals across crease");
                ++creased_back_flat;
            } else if (pid == 1u) {
                if (cc_mesh.triangle_smooth[ti] == 1u) {
                    ++uncreased_front_smooth;
                }
            }
        }
        for (std::size_t f = 0u; f < 6u; ++f) {
            expect(per_face_tris[f] == 32u, "expected 32 tris per subdivided quad face");
            expect(std::abs(min_uv[f].x) < 1e-5f && std::abs(min_uv[f].y) < 1e-5f &&
                       std::abs(max_uv[f].x - 1.0f) < 1e-5f && std::abs(max_uv[f].y - 1.0f) < 1e-5f,
                   "subdivided Ptex UV bounds did not cover [0,1]^2");
        }
        expect(creased_back_flat == 32u && uncreased_front_smooth == 32u,
               "creased face flatness vs uncreased face smoothness mismatch");

        auto cc_compiled = renderer.compile_scene(cc_snap);
        expect(cc_compiled.ok() && cc_compiled.scene != nullptr,
               "catmull_clark_test compile failed");
        RenderSettings cc_rset{
            .full_extent = {.width = 64u, .height = 64u},
            .seed = 17u,
            .pixel_filter = PixelFilter::box,
            .filter_width = 1.0f,
            .passes = {
                PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u},
                PassRequest{.kind = PassKind::normal, .name = "Normal", .channels = 3u},
                PassRequest{.kind = PassKind::geometric_normal, .name = "GeometricNormal", .channels = 3u}}};
        auto cc_sess = renderer.create_session(*cc_compiled.scene, cc_rset);
        expect(cc_sess != nullptr, "catmull_clark_test session failed");
        psycles::io::MemoryOutputSink cc_sink;
        expect(cc_sess->render_samples(
                   SampleRange{.first = 0u, .count = 16u, .offset = 0u, .total = 16u},
                   cc_sink),
               "catmull_clark_test render failed");
        const auto *cc_n = cc_sink.find(PassKind::normal);
        const auto *cc_g = cc_sink.find(PassKind::geometric_normal);
        expect(cc_n != nullptr && cc_g != nullptr,
               "catmull_clark_test missing normal passes");
        double cc_diff_sum = 0.0;
        std::size_t cc_hits = 0u;
        double none_diff_max = 0.0;
        std::size_t none_hits = 0u;
        for (std::uint32_t y = 26u; y <= 38u; ++y) {
            for (std::uint32_t x = 16u; x <= 26u; ++x) {
                const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 3u;
                const float gx = cc_g->pixels[idx + 0u];
                const float gy = cc_g->pixels[idx + 1u];
                const float gz = cc_g->pixels[idx + 2u];
                if (gx * gx + gy * gy + gz * gz > 0.5f) {
                    const float nx = cc_n->pixels[idx + 0u];
                    const float ny = cc_n->pixels[idx + 1u];
                    const float nz = cc_n->pixels[idx + 2u];
                    cc_diff_sum += std::sqrt(
                        (nx - gx) * (nx - gx) + (ny - gy) * (ny - gy) + (nz - gz) * (nz - gz));
                    ++cc_hits;
                }
            }
            for (std::uint32_t x = 38u; x <= 48u; ++x) {
                const std::size_t idx = (static_cast<std::size_t>(y) * 64u + x) * 3u;
                const float gx = cc_g->pixels[idx + 0u];
                const float gy = cc_g->pixels[idx + 1u];
                const float gz = cc_g->pixels[idx + 2u];
                if (gx * gx + gy * gy + gz * gz > 0.5f) {
                    const float nx = cc_n->pixels[idx + 0u];
                    const float ny = cc_n->pixels[idx + 1u];
                    const float nz = cc_n->pixels[idx + 2u];
                    none_diff_max = std::max(
                        none_diff_max,
                        std::sqrt(static_cast<double>(
                            (nx - gx) * (nx - gx) + (ny - gy) * (ny - gy) + (nz - gz) * (nz - gz))));
                    ++none_hits;
                }
            }
        }
        expect(cc_hits >= 40u && none_hits >= 40u, "insufficient Test B cube hits");
        expect(cc_diff_sum / static_cast<double>(cc_hits) > 0.05,
               "Catmull-Clark SmoothCreasedCube front face did not produce smooth limit normals");
        expect(none_diff_max < 1.0e-3, "NoneCube unexpectedly smoothed normals");
    }

    // F4 Test C: OpenUSD PointInstancer (quath, invisibleIds, 2-mesh Xform prototype,
    // nested PI) + cubic bspline nonperiodic BasisCurves + TLAS limit enforcement.
    {
        const fs::path pi_usda = tmp_dir / "pi_curves_foliage_test.usda";
        {
            std::ofstream pf(pi_usda);
            pf << R"usda(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 1.0
)

def Xform "World"
{
    def Scope "Looks"
    {
        def Material "MatRed"
        {
            token outputs:surface.connect = </World/Looks/MatRed/Surf.outputs:surface>
            def Shader "Surf"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.85, 0.15, 0.1)
                float inputs:roughness = 0.5
                token outputs:surface
            }
        }
        def Material "MatBlue"
        {
            token outputs:surface.connect = </World/Looks/MatBlue/Surf.outputs:surface>
            def Shader "Surf"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.1, 0.25, 0.9)
                float inputs:roughness = 0.5
                token outputs:surface
            }
        }
        def Material "MatGreen"
        {
            token outputs:surface.connect = </World/Looks/MatGreen/Surf.outputs:surface>
            def Shader "Surf"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.15, 0.75, 0.2)
                float inputs:roughness = 0.6
                token outputs:surface
            }
        }
    }

    def Camera "MainCam"
    {
        float focalLength = 35.0
        float horizontalAperture = 36.0
        float verticalAperture = 36.0
        float2 clippingRange = (0.1, 200.0)
        double3 xformOp:translate = (0, 0, 12.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }

    def DomeLight "Env"
    {
        color3f inputs:color = (0.45, 0.5, 0.55)
        float inputs:intensity = 1.0
    }

    def PointInstancer "MainPI"
    {
        rel prototypes = [
            </World/MainPI/Prototypes/TwoMeshProto>,
            </World/MainPI/Prototypes/NestedParentProto>
        ]
        int[] protoIndices = [0, 1, 0, 0]
        int64[] invisibleIds = [2]
        point3f[] positions = [
            (1.0, 2.0, 3.0),
            (-2.0, 0.0, 1.0),
            (99.0, 99.0, 99.0),
            (0.0, 0.5, -1.0)
        ]
        # index 0: +90 deg around +Y (w=0.7071, x=0, y=0.7071, z=0) -> +X maps to (0,0,-1) USD = (0,+1,0) core
        quath[] orientations = [
            (0.70710678, 0, 0.70710678, 0),
            (1, 0, 0, 0),
            (1, 0, 0, 0),
            (1, 0, 0, 0)
        ]

        def Scope "Prototypes"
        {
            def Xform "TwoMeshProto"
            {
                def Mesh "PartA" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                )
                {
                    rel material:binding = </World/Looks/MatRed>
                    point3f[] points = [(0, 0, 0), (0.6, 0, 0), (0, 0.6, 0)]
                    int[] faceVertexCounts = [3]
                    int[] faceVertexIndices = [0, 1, 2]
                }
                def Mesh "PartB" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                )
                {
                    rel material:binding = </World/Looks/MatBlue>
                    double3 xformOp:translate = (0.7, 0, 0)
                    uniform token[] xformOpOrder = ["xformOp:translate"]
                    point3f[] points = [(0, 0, 0), (0.6, 0, 0), (0, 0.6, 0)]
                    int[] faceVertexCounts = [3]
                    int[] faceVertexIndices = [0, 1, 2]
                }
            }

            def Xform "NestedParentProto"
            {
                def Mesh "Trunk" (
                    prepend apiSchemas = ["MaterialBindingAPI"]
                )
                {
                    rel material:binding = </World/Looks/MatRed>
                    point3f[] points = [(-0.2, 0, 0), (0.2, 0, 0), (0, 1.2, 0)]
                    int[] faceVertexCounts = [3]
                    int[] faceVertexIndices = [0, 1, 2]
                }
                def PointInstancer "LeafPI"
                {
                    rel prototypes = [</World/MainPI/Prototypes/NestedParentProto/LeafPI/Protos/Leaf>]
                    int[] protoIndices = [0, 0]
                    point3f[] positions = [(-0.3, 1.0, 0.0), (0.3, 1.0, 0.0)]
                    def Scope "Protos"
                    {
                        def Mesh "Leaf" (
                            prepend apiSchemas = ["MaterialBindingAPI"]
                        )
                        {
                            rel material:binding = </World/Looks/MatGreen>
                            point3f[] points = [(0, 0, 0), (0.3, 0, 0), (0, 0.3, 0)]
                            int[] faceVertexCounts = [3]
                            int[] faceVertexIndices = [0, 1, 2]
                        }
                    }
                }
            }
        }
    }

    def BasisCurves "TestStrand" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        rel material:binding = </World/Looks/MatGreen>
        uniform token type = "cubic"
        uniform token basis = "bspline"
        uniform token wrap = "nonperiodic"
        int[] curveVertexCounts = [6]
        point3f[] points = [
            (-1.5, -1.0, 0.0), (-0.9, -0.5, 0.0), (-0.3, 0.2, 0.0),
            (0.3, 0.2, 0.0), (0.9, -0.5, 0.0), (1.5, -1.0, 0.0)
        ]
        float[] widths = [0.2, 0.3, 0.4, 0.4, 0.000002, 0] (
            interpolation = "vertex"
        )
        texCoord2f[] primvars:st = [(0,0), (1.25,0.75), (2.5,0.25)] (
            interpolation = "vertex"
        )
        int[] primvars:st:indices = [2, 0, 1, 1, 0, 2]
        texCoord2f[] primvars:knots = [(1,0), (2,0), (3,0), (4,0)] (
            interpolation = "varying"
        )
        texCoord2f[] primvars:root = [(0.125,0.5)] (interpolation = "uniform")
        texCoord2f primvars:base = (2.5,1.5) (interpolation = "constant")
        texCoord2f[] primvars:padded = [
            (0,0), (1,0), (2,0), (3,0), (4,0), (5,0),
            (0,0), (0,0), (0,0), (0,0), (0,0), (0,0)
        ] (interpolation = "vertex")
        texCoord2f[] primvars:invalid = [
            (0,0), (1,0), (2,0), (3,0), (4,0), (5,0),
            (0,0), (0,0), (0,0), (0,0), (0,0), (1,0)
        ] (interpolation = "vertex")
    }
}
)usda";
        }

        // 1. Default flags (PI and curves off): 0 curves, 0 PI instances, existing counts skipped.
        {
            UsdSceneSession off_usd;
            const UsdLoadOptions opts_off{.merge_static_meshes = false, .camera_name = "MainCam"};
            const auto res_off = off_usd.load_usd_file(pi_usda, opts_off);
            expect(res_off.ok, "Test C flags-off load failed");
            const auto &soff = off_usd.snapshot();
            expect(soff.curve_geometries.empty() && soff.geometries.empty() && soff.instances.empty(),
                   "Test C flags-off must not emit PI or BasisCurves");
            expect(res_off.stats.skipped_point_instancers == 1u &&
                       res_off.stats.skipped_curves == 1u &&
                       res_off.stats.emitted_pi_instances == 0u &&
                       res_off.stats.emitted_curves == 0u,
                   "Test C flags-off stats mismatch");
        }

        // 2. Include PointInstancers and BasisCurves:
        // Arithmetic:
        // - BasisCurves "TestStrand": 1 curve geometry, 1 instance.
        // - MainPI has 4 raw indices [0, 1, 0, 0] and invisibleIds=[2] -> 3 unmasked outer instances:
        //   - index 0 -> TwoMeshProto (2 child meshes merged into 1 2-slot geometry) -> 1 instance
        //   - index 1 -> NestedParentProto (1 Trunk mesh + LeafPI with 2 Leaf instances) -> 1 + 2 = 3 instances
        //   - index 3 -> TwoMeshProto -> 1 instance
        // - Total PI instances = 1 + 3 + 1 = 5; total instances = 1 + 5 = 6.
        // - Unique geometries = TestStrand(1) + TwoMeshProto(1) + Trunk(1) + Leaf(1) = 4.
        {
            UsdSceneSession on_usd;
            const UsdLoadOptions opts_on{
                .include_point_instancers = true,
                .include_curves = true,
                .merge_static_meshes = false,
                .camera_name = "MainCam",
                .pi_spatial_batch = false};
            const auto res_on = on_usd.load_usd_file(pi_usda, opts_on);
            expect(res_on.ok, "Test C flags-on load failed");
            const auto &son = on_usd.snapshot();

            expect(res_on.stats.emitted_pi_instances == 5u &&
                       res_on.stats.emitted_curves == 1u &&
                       res_on.stats.emitted_curve_geometries == 1u &&
                       res_on.stats.emitted_geometries == 4u &&
                       son.curve_geometries.size() == 1u &&
                       son.geometries.size() == 3u &&
                       son.instances.size() == 6u,
                   "Test C counts mismatch: got instances=" + std::to_string(son.instances.size()) +
                       " pi=" + std::to_string(res_on.stats.emitted_pi_instances) +
                       " geoms=" + std::to_string(son.geometries.size()));

            const auto &cgeom = son.curve_geometries.begin()->second;
            expect(cgeom.basis == CurveBasis::bspline && cgeom.keys.size() == 6u,
                   "Test C BasisCurves basis/key count mismatch");
            expect(std::abs(cgeom.keys[0].w - 0.1f) < 1.0e-4f &&
                       std::abs(cgeom.keys[2].w - 0.2f) < 1.0e-4f &&
                       std::abs(cgeom.keys[4].w - 1.0e-6f) < 1.0e-12f &&
                       cgeom.keys[5].w == 0.0f,
                   "Test C BasisCurves width/2 radius mismatch");
            const auto &st = cgeom.key_uv_layers.at("st");
            expect(cgeom.default_uv_layer == "st" &&
                       st.interpolation == CurveKeyUvLayer::Interpolation::basis &&
                       st.values.size() == 6u && st.values[0].x == 2.5f &&
                       st.values[1].x == 0.0f && st.values[2].y == 0.75f,
                   "Test C indexed vertex UVs lost basis, order or UDIM address");
            const auto &knots = cgeom.key_uv_layers.at("knots");
            expect(knots.interpolation == CurveKeyUvLayer::Interpolation::linear &&
                       knots.values.size() == 6u && knots.values[0].x == 1.0f &&
                       knots.values[1].x == 1.0f && knots.values[4].x == 4.0f &&
                       knots.values[5].x == 4.0f &&
                       cgeom.uv_layers.at("root")[0].x == 0.125f &&
                       cgeom.uv_layers.at("base")[0].y == 1.5f,
                   "Test C varying, uniform or constant curve UVs changed domain");
            expect(cgeom.key_uv_layers.at("padded").values.size() == 6u &&
                       cgeom.key_uv_layers.at("padded").values.back().x == 5.0f &&
                       !cgeom.key_uv_layers.contains("invalid"),
                   "Test C accept only zero-padded excess vertex blocks");
            const auto reported = [&](std::string_view text) {
                return std::any_of(res_on.diagnostics.begin(), res_on.diagnostics.end(),
                                   [text](const auto &d) {
                                       return d.find(text) != std::string::npos;
                                   });
            };
            expect(reported("extra zero values ignored") &&
                       reported("primvars:invalid has 12 UVs, expected 6"),
                   "Test C nonconforming curve UVs require diagnostics");

            bool found_two_slot_merged = false;
            GeometryId two_mesh_gid{};
            std::string diag_msg;
            for (const auto &[gid, mg] : son.geometries) {
                diag_msg += " [gid=" + std::to_string(gid.value) +
                            " slots=" + std::to_string(mg.material_slots.size()) +
                            " tris=" + std::to_string(mg.triangles.size()) + "]";
                if (mg.material_slots.size() == 2u && mg.triangles.size() == 2u) {
                    found_two_slot_merged = true;
                    two_mesh_gid = gid;
                }
            }
            for (const auto &d : res_on.diagnostics) {
                diag_msg += " | diag: " + d;
            }
            expect(found_two_slot_merged,
                   "Test C 2-mesh Xform prototype did not merge into 1 2-slot geometry:" +
                       diag_msg);

            bool found_masked_99 = false;
            bool found_rot_inst0 = false;
            for (const auto &[iid, inst] : son.instances) {
                static_cast<void>(iid);
                const float tx = inst.transform.elements[12u];
                const float ty = inst.transform.elements[13u];
                const float tz = inst.transform.elements[14u];
                if (std::abs(tx - 99.0f) < 0.5f &&
                    std::abs(ty + 99.0f) < 0.5f &&
                    std::abs(tz - 99.0f) < 0.5f) {
                    found_masked_99 = true;
                }
                // Core Y-up->Z-up of (1, 2, 3) is (x, -z, y) = (1, -3, 2), and +Y 90deg sends +X to (0, 1, 0) in core.
                if (inst.geometry == two_mesh_gid &&
                    std::abs(tx - 1.0f) < 5.0e-3f &&
                    std::abs(ty + 3.0f) < 5.0e-3f &&
                    std::abs(tz - 2.0f) < 5.0e-3f) {
                    const float ax = inst.transform.elements[0u];
                    const float ay = inst.transform.elements[1u];
                    const float az = inst.transform.elements[2u];
                    expect(std::abs(ax) < 5.0e-3f &&
                               std::abs(ay - 1.0f) < 5.0e-3f &&
                               std::abs(az) < 5.0e-3f,
                           "Test C quath rotation axis mismatch: got=(" +
                               std::to_string(ax) + "," + std::to_string(ay) + "," +
                               std::to_string(az) + ")");
                    found_rot_inst0 = true;
                }
            }
            expect(!found_masked_99, "Test C invisibleIds=[2] was not masked");
            expect(found_rot_inst0, "Test C translated/rotated instance 0 missing");

            auto ccomp = renderer.compile_scene(son);
            expect(ccomp.ok() && ccomp.scene != nullptr, "Test C compile failed");
            RenderSettings crset{
                .full_extent = {.width = 32u, .height = 32u},
                .seed = 42u,
                .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
            auto csess = renderer.create_session(*ccomp.scene, crset);
            expect(csess != nullptr, "Test C create_session failed");
            const auto cframe = render_frame(*csess, crset, 4u);
            expect(mean_lum(cframe) > 1.0e-4, "Test C render output unexpectedly black");
        }

        // 3. Hard TLAS limit enforcement:
        {
            UsdSceneSession lim_usd;
            const UsdLoadOptions opts_lim{
                .include_point_instancers = true,
                .include_curves = true,
                .camera_name = "MainCam",
                .pi_spatial_batch = false,
                .tlas_instance_limit = 3u};
            const auto res_lim = lim_usd.load_usd_file(pi_usda, opts_lim);
            expect(!res_lim.ok && !res_lim.diagnostics.empty(),
                   "Test C tlas_instance_limit=3 should fail");
            bool has_lim_msg = false;
            for (const auto &d : res_lim.diagnostics) {
                if (d.find("TLAS instance limit exceeded: 6 > 3") != std::string::npos) {
                    has_lim_msg = true;
                }
            }
            expect(has_lim_msg, "Test C missing expected TLAS limit diagnostic");
        }
    }

    // Test D: Nested PointInstancer prototype baking (68 instances -> 4 instances + render parity).
    {
        const fs::path nested_usda = tmp_dir / "test_pi_nested_bake.usda";
        {
            std::ofstream out(nested_usda);
            out << "#usda 1.0\n"
                   "(\n"
                   "    defaultPrim = \"World\"\n"
                   "    metersPerUnit = 1.0\n"
                   "    upAxis = \"Y\"\n"
                   ")\n"
                   "def Xform \"World\"\n"
                   "{\n"
                   "    def Scope \"Looks\"\n"
                   "    {\n"
                   "        def Material \"MatWood\"\n"
                   "        {\n"
                   "            token outputs:surface.connect = </World/Looks/MatWood/PBR.outputs:surface>\n"
                   "            def Shader \"PBR\"\n"
                   "            {\n"
                   "                uniform token info:id = \"UsdPreviewSurface\"\n"
                   "                color3f inputs:diffuseColor = (0.45, 0.22, 0.10)\n"
                   "                float inputs:roughness = 0.7\n"
                   "                token outputs:surface\n"
                   "            }\n"
                   "        }\n"
                   "        def Material \"MatLeaf\"\n"
                   "        {\n"
                   "            token outputs:surface.connect = </World/Looks/MatLeaf/PBR.outputs:surface>\n"
                   "            def Shader \"PBR\"\n"
                   "            {\n"
                   "                uniform token info:id = \"UsdPreviewSurface\"\n"
                   "                color3f inputs:diffuseColor = (0.12, 0.72, 0.20)\n"
                   "                float inputs:roughness = 0.5\n"
                   "                token outputs:surface\n"
                   "            }\n"
                   "        }\n"
                   "    }\n"
                   "    def Camera \"MainCam\"\n"
                   "    {\n"
                   "        float focalLength = 24.0\n"
                   "        float horizontalAperture = 24.0\n"
                   "        float2 clippingRange = (0.1, 100.0)\n"
                   "        double3 xformOp:translate = (0, 0, 10.0)\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
                   "    }\n"
                   "    def DomeLight \"Env\"\n"
                   "    {\n"
                   "        color3f inputs:color = (0.6, 0.65, 0.7)\n"
                   "        float inputs:intensity = 1.0\n"
                   "    }\n"
                   "    def PointInstancer \"OuterTrees\"\n"
                   "    {\n"
                   "        rel prototypes = [</World/OuterTrees/Protos/TreeProto>]\n"
                   "        int[] protoIndices = [0, 0, 0, 0]\n"
                   "        point3f[] positions = [(-2.0, -1.2, 0.0), (2.0, -1.2, 0.0), (-2.0, 1.2, 0.0), (2.0, 1.2, 0.0)]\n"
                   "        def Scope \"Protos\"\n"
                   "        {\n"
                   "            def Xform \"TreeProto\"\n"
                   "            {\n"
                   "                def Mesh \"Trunk\" (prepend apiSchemas = [\"MaterialBindingAPI\"])\n"
                   "                {\n"
                   "                    rel material:binding = </World/Looks/MatWood>\n"
                   "                    point3f[] points = [(-0.2, -0.6, 0), (0.2, -0.6, 0), (0.2, 0.6, 0), (-0.2, 0.6, 0)]\n"
                   "                    int[] faceVertexCounts = [4]\n"
                   "                    int[] faceVertexIndices = [0, 1, 2, 3]\n"
                   "                }\n"
                   "                def PointInstancer \"BranchLeaves\"\n"
                   "                {\n"
                   "                    rel prototypes = [</World/OuterTrees/Protos/TreeProto/BranchLeaves/LeafProtos/Leaf>]\n"
                   "                    int[] protoIndices = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]\n"
                   "                    int64[] invisibleIds = [16]\n"
                   "                    point3f[] positions = [\n"
                   "                        (-0.8, 0.5, 0.0), (-0.4, 0.5, 0.1), (0.0, 0.5, -0.1), (0.4, 0.5, 0.0),\n"
                   "                        (-0.8, 0.8, 0.1), (-0.4, 0.8, 0.0), (0.0, 0.8, 0.1), (0.4, 0.8, -0.1),\n"
                   "                        (-0.6, 1.1, -0.1), (-0.2, 1.1, 0.1), (0.2, 1.1, 0.0), (0.6, 1.1, 0.1),\n"
                   "                        (-0.5, 1.3, 0.0), (-0.1, 1.3, 0.1), (0.3, 1.3, -0.1), (0.7, 1.3, 0.0),\n"
                   "                        (50.0, 50.0, 0.0)\n"
                   "                    ]\n"
                   "                    def Scope \"LeafProtos\"\n"
                   "                    {\n"
                   "                        def Mesh \"Leaf\" (prepend apiSchemas = [\"MaterialBindingAPI\"])\n"
                   "                        {\n"
                   "                            rel material:binding = </World/Looks/MatLeaf>\n"
                   "                            point3f[] points = [(0, 0, 0), (0.35, 0, 0), (0.35, 0.35, 0), (0, 0.35, 0)]\n"
                   "                            int[] faceVertexCounts = [4]\n"
                   "                            int[] faceVertexIndices = [0, 1, 2, 3]\n"
                   "                        }\n"
                   "                    }\n"
                   "                }\n"
                   "            }\n"
                   "        }\n"
                   "    }\n"
                   "}\n";
        }

        auto eval_nested = [&](bool bake_enabled, std::uint64_t expected_instances) -> double {
            UsdSceneSession usd;
            const UsdLoadOptions lopts{
                .include_point_instancers = true,
                .camera_name = "MainCam",
                .pi_spatial_batch = bake_enabled};
            const auto lres = usd.load_usd_file(nested_usda, lopts);
            expect(lres.ok,
                   "Test D load failed (" + std::string(bake_enabled ? "baked" : "unbaked") + ")");
            expect(lres.stats.emitted_instances == expected_instances,
                   "Test D emitted_instances mismatch: expected=" +
                       std::to_string(expected_instances) + " got=" +
                       std::to_string(lres.stats.emitted_instances));
            const auto &scn = usd.snapshot();
            expect(scn.instances.size() == expected_instances,
                   "Test D snapshot instance count mismatch");
            auto comp = renderer.compile_scene(scn);
            expect(comp.ok() && comp.scene != nullptr, "Test D compile failed");
            RenderSettings rset{
                .full_extent = {.width = 64u, .height = 64u},
                .seed = 42u,
                .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
            auto sess = renderer.create_session(*comp.scene, rset);
            expect(sess != nullptr, "Test D create_session failed");
            const auto fr = render_frame(*sess, rset, 8u);
            return mean_lum(fr);
        };
        const double lum_unbaked = eval_nested(false, 68ull);
        const double lum_baked = eval_nested(true, 4ull);
        expect(lum_unbaked > 0.05 && std::abs(lum_baked - lum_unbaked) < 1.0e-4,
               "Test D baked vs unbaked lum mismatch: unbaked=" +
                   std::to_string(lum_unbaked) + " baked=" + std::to_string(lum_baked));
    }

    // Test E: Spatial patch batching + negative-scale mirrored winding parity (300 instances -> <=4 patches).
    {
        const fs::path batch_usda = tmp_dir / "test_pi_spatial_batch.usda";
        {
            std::ofstream out(batch_usda);
            out << "#usda 1.0\n"
                   "(\n"
                   "    defaultPrim = \"World\"\n"
                   "    metersPerUnit = 1.0\n"
                   "    upAxis = \"Y\"\n"
                   ")\n"
                   "def Xform \"World\"\n"
                   "{\n"
                   "    def Scope \"Looks\"\n"
                   "    {\n"
                   "        def Material \"MatBlade\"\n"
                   "        {\n"
                   "            token outputs:surface.connect = </World/Looks/MatBlade/PBR.outputs:surface>\n"
                   "            def Shader \"PBR\"\n"
                   "            {\n"
                   "                uniform token info:id = \"UsdPreviewSurface\"\n"
                   "                color3f inputs:diffuseColor = (0.20, 0.72, 0.28)\n"
                   "                float inputs:roughness = 0.55\n"
                   "                token outputs:surface\n"
                   "            }\n"
                   "        }\n"
                   "    }\n"
                   "    def Camera \"MainCam\"\n"
                   "    {\n"
                   "        float focalLength = 24.0\n"
                   "        float horizontalAperture = 24.0\n"
                   "        float2 clippingRange = (0.1, 100.0)\n"
                   "        double3 xformOp:translate = (0, 0, 12.0)\n"
                   "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
                   "    }\n"
                   "    def DomeLight \"Env\"\n"
                   "    {\n"
                   "        color3f inputs:color = (0.55, 0.60, 0.65)\n"
                   "        float inputs:intensity = 1.0\n"
                   "    }\n"
                   "    def PointInstancer \"GrassPI\"\n"
                   "    {\n"
                   "        rel prototypes = [</World/GrassPI/Protos/Blade>]\n";
            out << "        int[] protoIndices = [";
            for (int k = 0; k < 300; ++k) {
                out << (k > 0 ? ", " : "") << "0";
            }
            out << "]\n        point3f[] positions = [";
            for (int r = 0; r < 15; ++r) {
                for (int c = 0; c < 20; ++c) {
                    const int k = r * 20 + c;
                    const double px = -4.2 + 0.44 * static_cast<double>(c);
                    const double py = -3.0 + 0.42 * static_cast<double>(r);
                    out << (k > 0 ? ", " : "") << "(" << px << ", " << py << ", 0.0)";
                }
            }
            out << "]\n        float3[] scales = [";
            for (int k = 0; k < 300; ++k) {
                const double sx = (k % 2 == 0) ? -1.0 : 1.0;
                out << (k > 0 ? ", " : "") << "(" << sx << ", 1.0, 1.0)";
            }
            out << "]\n"
                   "        def Scope \"Protos\"\n"
                   "        {\n"
                   "            def Mesh \"Blade\" (prepend apiSchemas = [\"MaterialBindingAPI\"])\n"
                   "            {\n"
                   "                rel material:binding = </World/Looks/MatBlade>\n"
                   "                point3f[] points = [(-0.15, -0.15, 0), (0.15, -0.15, 0), (0.15, 0.15, 0), (-0.15, 0.15, 0)]\n"
                   "                normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1), (0, 0, 1)] (interpolation = \"vertex\")\n"
                   "                int[] faceVertexCounts = [4]\n"
                   "                int[] faceVertexIndices = [0, 1, 2, 3]\n"
                   "            }\n"
                   "        }\n"
                   "    }\n"
                   "}\n";
        }

        auto eval_batch = [&](bool batch_enabled) -> std::pair<std::uint64_t, double> {
            UsdSceneSession usd;
            const UsdLoadOptions lopts{
                .include_point_instancers = true,
                .camera_name = "MainCam",
                .pi_spatial_batch = batch_enabled,
                .pi_patch_target_tris = 180u};
            const auto lres = usd.load_usd_file(batch_usda, lopts);
            expect(lres.ok,
                   "Test E load failed (" + std::string(batch_enabled ? "batched" : "unbatched") + ")");
            const auto &scn = usd.snapshot();
            auto comp = renderer.compile_scene(scn);
            expect(comp.ok() && comp.scene != nullptr, "Test E compile failed");
            RenderSettings rset{
                .full_extent = {.width = 64u, .height = 64u},
                .seed = 17u,
                .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
            auto sess = renderer.create_session(*comp.scene, rset);
            expect(sess != nullptr, "Test E create_session failed");
            const auto fr = render_frame(*sess, rset, 8u);
            return {lres.stats.emitted_instances, mean_lum(fr)};
        };
        const auto [inst_unbatched, lum_unbatched] = eval_batch(false);
        const auto [inst_batched, lum_batched] = eval_batch(true);
        expect(inst_unbatched == 300ull,
               "Test E expected 300 unbatched instances, got=" + std::to_string(inst_unbatched));
        expect(inst_batched >= 1ull && inst_batched <= 4ull,
               "Test E expected <=4 spatial patches, got=" + std::to_string(inst_batched));
        expect(lum_unbatched > 0.05 && std::abs(lum_batched - lum_unbatched) < 1.0e-4,
               "Test E batched vs unbatched lum mismatch: unbatched=" +
                   std::to_string(lum_unbatched) + " batched=" + std::to_string(lum_batched));
    }
}
#endif

} // namespace psycles::test_support::usd_import
