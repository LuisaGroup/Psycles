#include "usd_frontend_fixture.h"

namespace psycles::test_support::usd_import {

#ifdef PSYCLES_HAS_OPENUSD
void check_cylinder_light(const std::filesystem::path &dir) {
    const auto path = dir / "cylinder.usda";
    std::ofstream file(path);
    file << R"(#usda 1.0
(defaultPrim = "Stage")
def Xform "Stage" {
    def Camera "Eye" {}
    def CylinderLight "Lamp" {
        float inputs:length = 3
        float inputs:radius = 0.5
        float inputs:intensity = 2
        float inputs:exposure = 1
        bool inputs:normalize = 1
        bool treatAsLine = 1
        float3 xformOp:scale = (2, -1, 3)
        uniform token[] xformOpOrder = ["xformOp:scale"]
    }
}
)";
    file.close();
    expect(file.good(), "failed to write cylinder light fixture");
    UsdSceneSession session;
    UsdLoadOptions options;
    expect(session.load_usd_file(path, options).ok, "cylinder light fixture import");
    const auto &lights = session.snapshot().lights;
    expect(lights.size() == 1u, "expected one finite cylinder");
    const auto &lamp = lights.begin()->second;
    // OpenUSD default metersPerUnit = 0.01 scales area-normalized power by 1e-4.
    expect(lamp.type == psycles::scene::LightType::cylinder &&
           lamp.size == 3.0f && lamp.size_y == 0.5f && lamp.normalize &&
           std::abs(lamp.power - 12.5663706f * 1.0e-4f) < 1.0e-8f,
           "finite cylinder must retain authored length, radius and exposure");
}


void check_default_mesh_uv(const std::filesystem::path &dir) {
    const auto path = dir / "default_mesh_uv.usda";
    {
        std::ofstream file(path);
        file << "#usda 1.0\n(defaultPrim = \"Stage\")\ndef Xform \"Stage\" {\n    def Camera \"Eye\" {}\n";
        for (int i = 0; i < 6; ++i) {
            file << "    def Mesh \"Card" << i << "\" {\n"
                 << R"usda(        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        float2[] primvars:flow = [(4,0), (5,0), (5,1), (4,1)] (interpolation = "vertex")
)usda";
            if (i != 5) {
                const char *name = i == 2 ? "atlas" : "map1";
                file << "        texCoord2f[] primvars:" << name
                     << " = [(0,0), (1,0), (1,1), (0,1)] (interpolation = \""
                     << (i == 2 ? "vertex" : "faceVarying") << "\")\n"
                     << "        int[] primvars:" << name << ":indices = "
                     << (i == 1 ? "[0, 1, 2, 3]\n" : "[2, 3, 0, 1]\n");
            }
            if (i == 3 || i == 4) {
                file << "        texCoord2f[] primvars:" << (i == 3 ? "st" : "other")
                     << " = [(2,0), (3,0), (3,1), (2,1)] (interpolation = \"vertex\")\n";
            }
            file << "    }\n";
        }
        file << "}\n";
    }
    UsdLoadOptions opts;
    opts.merge_static_meshes = false;
    opts.share_identical_meshes = true;
    UsdSceneSession session;
    expect(session.load_usd_file(path, opts).ok, "failed to import default UV sets");
    for (int i = 0; i < 6; ++i) {
        const auto id = session.find_instance("/Stage/Card" + std::to_string(i));
        expect(id.has_value(), "missing UV test mesh");
        const auto &scene = session.snapshot();
        const auto &mesh = scene.geometries.at(scene.instances.at(*id).geometry);
        const auto &uv = mesh.uv.values;
        if (i >= 4) {
            expect(uv.empty(), "ambiguous or non-texture primvar became a default UV set");
        } else {
            const float u = i == 3 ? 2.f : (i == 1 ? 0.f : 1.f);
            const float v = i == 3 || i == 1 ? 0.f : 1.f;
            expect(uv.size() == (i < 2 ? 6u : 4u) && uv[0].x == u && uv[0].y == v &&
                       mesh.uv_layers.at("st").values.size() == uv.size(),
                   "lost indexed UVs, st precedence or distinct UVs on shared meshes");
        }
    }
    std::cout << "[PASS] default_mesh_uv\n";
}

void check_share_identical_meshes(const std::filesystem::path &dir) {
    // 1. Unmerged static meshes: Card0 authors ptexFaceOffset = 17, whereas
    // Card1..Card7 omit it, yielding 2 distinct payloads across 8 placements.
    const auto path = dir / "share_cards.usda";
    constexpr unsigned count = 8u;
    {
        std::ofstream file(path);
        file << "#usda 1.0\n(defaultPrim = \"Stage\")\ndef Xform \"Stage\" {\n    def Camera \"Eye\" {}\n";
        for (unsigned i = 0; i < count; ++i) {
            file << "    def Mesh \"Card" << i << "\" {\n"
                 << R"usda(        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (1,1), (0,1)] (
            interpolation = "faceVarying"
        )
)usda";
            if (i == 0u) { file << "        int primvars:ptexFaceOffset = 17\n"; }
            file << "    }\n";
        }
        file << "}\n";
    }
    UsdLoadOptions opts;
    opts.merge_static_meshes = false;
    opts.enable_ptex_textures = true;
    UsdSceneSession session;
    expect(session.load_usd_file(path, opts).ok && session.snapshot().geometries.size() == count &&
               session.snapshot().instances.size() == count,
           "baseline unmerged import failed");
    auto reuse = opts;
    reuse.share_identical_meshes = true;
    UsdSceneSession shared;
    const auto imported = shared.load_usd_file(path, reuse);
    expect(imported.ok && shared.snapshot().geometries.size() == 2u &&
               shared.snapshot().instances.size() == count &&
               imported.stats.logical_triangles == count * 2u &&
               imported.stats.emitted_triangles == 4u,
           "sharing lost logical placements or aliased distinct Ptex metadata");
    for (unsigned i = 0; i < count; ++i) {
        const auto name = "/Stage/Card" + std::to_string(i);
        const auto id = session.find_instance(name);
        expect(id && shared.find_instance(name) == id, "sharing changed placement IDs");
        const auto gid = shared.snapshot().instances.at(*id).geometry;
        const auto &mesh = shared.snapshot().geometries.at(gid);
        expect(mesh.triangle_ptex_face_id ==
                   std::vector<std::uint32_t>{i == 0u ? 17u : 0u, i == 0u ? 17u : 0u},
               "sharing lost per-geometry Ptex metadata");
    }

    // 2. Identical PointInstancer prototypes reuse one GeometryId.
    const auto duplicates = dir / "repeated_prototypes.usda";
    {
        std::ofstream pi(duplicates);
        pi << R"usda(#usda 1.0
(defaultPrim = "Stage")
def Xform "Stage" {
    def Camera "Eye" {}
    def PointInstancer "Scatter" {
        rel prototypes = [</Stage/Scatter/First>, </Stage/Scatter/Second>]
        int[] protoIndices = [0, 1, 0, 1]
        point3f[] positions = [(-1, 0, 1), (2, 0, 0), (3, 1, 1), (5, 3, 0)]
)usda";
        for (const char *name : {"First", "Second"}) {
            pi << "        def Mesh \"" << name << "\" {\n";
            pi << R"usda(            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0,0,0), (1,0,0), (1,1,0)]
        }
)usda";
        }
        pi << "    }\n}\n";
    }
    opts.include_point_instancers = true;
    opts.pi_spatial_batch = false;
    UsdSceneSession regular_pi, shared_pi;
    const auto pi_import = regular_pi.load_usd_file(duplicates, opts);
    opts.share_identical_meshes = true;
    const auto pi_shared = shared_pi.load_usd_file(duplicates, opts);
    expect(pi_import.ok && pi_shared.ok && pi_import.stats.emitted_pi_instances == 4u &&
               pi_shared.stats.emitted_pi_instances == 4u &&
               regular_pi.snapshot().geometries.size() == 2u &&
               shared_pi.snapshot().geometries.size() == 1u,
           "sharing changed prototype count or placements");
    auto merged_opts = opts;
    merged_opts.merge_static_meshes = true;
    UsdSceneSession merged_pi;
    const auto merged = merged_pi.load_usd_file(duplicates, merged_opts);
    expect(merged.ok && merged.stats.emitted_pi_instances == 4u &&
               merged_pi.snapshot().geometries.size() == 1u,
           "world-space merging disabled identical prototype reuse");
    for (const auto &[id, placement] : regular_pi.snapshot().instances) {
        const auto &other = shared_pi.snapshot().instances.at(id);
        const auto &combined = merged_pi.snapshot().instances.at(id);
        expect(placement.transform.elements == other.transform.elements &&
                   placement.visibility_mask == other.visibility_mask &&
                   placement.transform.elements == combined.transform.elements &&
                   placement.visibility_mask == combined.visibility_mask,
               "prototype reuse changed transform or visibility");
    }

    // 3. Same positions and material, reversed index winding: bucket collision must not collapse.
    const auto distinct = dir / "different_winding.usda";
    {
        std::ifstream input{duplicates};
        std::string usd{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
        const auto index = usd.rfind("[0, 1, 2]");
        expect(index != std::string::npos, "missing prototype topology in fixture");
        usd.replace(index, 9u, "[0, 2, 1]");
        std::ofstream{distinct} << usd;
    }
    UsdSceneSession distinct_pi;
    const auto different = distinct_pi.load_usd_file(distinct, merged_opts);
    expect(different.ok && different.stats.emitted_pi_instances == 4u &&
               distinct_pi.snapshot().geometries.size() == 2u,
           "prototype reuse collapsed different winding topology");
    std::cout << "[PASS] share_identical_meshes\n";
}

void check_render_purposes(const std::filesystem::path &dir) {
    for (const bool authored : {false, true}) {
        const auto path = dir / (authored ? "selected.usda" : "purposes.usda");
        const auto receipt = dir / (authored ? "selected.json" : "purposes.json");
        {
            std::ofstream file(path);
            file << "#usda 1.0\n";
            if (authored) file << "( renderSettingsPrimPath = \"/Settings\" )\n";
            file << R"usda(
def RenderSettings "Settings" {
    uniform token[] includedPurposes = ["proxy", "render"]
}
class Mesh "Card" {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    uniform token subdivisionScheme = "none"
}
def Xform "Stage" {
    def Camera "Camera" {}
    def Mesh "Base" (inherits = </Card>) {}
    def Xform "ProxyParent" {
        uniform token purpose = "proxy"
        def Mesh "Inherited" (inherits = </Card>) {}
        def Mesh "Full" (inherits = </Card>) {
            uniform token purpose = "render"
        }
        def Mesh "Reset" (inherits = </Card>) {
            uniform token purpose = "default"
        }
    }
    def Xform "Guide" {
        uniform token purpose = "guide"
        def Mesh "Omit" (inherits = </Card>) {}
        def Mesh "Override" (inherits = </Card>) {
            uniform token purpose = "render"
        }
    }
    def PointInstancer "Copies" {
        uniform token purpose = "render"
        rel prototypes = [</Stage/Copies/Prototype>]
        int[] protoIndices = [0, 0]
        point3f[] positions = [(0,0,0), (2,0,0)]
        def Xform "Prototype" {
            def Mesh "Used" (inherits = </Card>) {}
            def Xform "Other" {
                uniform token purpose = "proxy"
                def Mesh "Low" (inherits = </Card>) {}
            }
        }
    }
    def PointInstancer "Hidden" {
        uniform token purpose = "guide"
        rel prototypes = [</Stage/Hidden/Shape>]
        int[] protoIndices = [0]
        point3f[] positions = [(5,5,0)]
        def Mesh "Shape" (inherits = </Card>) {
            uniform token purpose = "render"
        }
    }
}
)usda";
            expect(file.good(), "could not write geometry purpose fixture");
        }
        UsdLoadOptions opts;
        opts.include_point_instancers = true;
        opts.merge_static_meshes = false;
        opts.pi_spatial_batch = false;
        opts.reconcile_json_path = receipt.string();
        UsdSceneSession scene;
        const auto result = scene.load_usd_file(path, opts);
        expect(result.ok, "could not import render purposes");
        expect(scene.find_instance("/Stage/Base").has_value() == !authored &&
               scene.find_instance("/Stage/ProxyParent/Inherited").has_value() == authored &&
               scene.find_instance("/Stage/ProxyParent/Full").has_value() &&
               scene.find_instance("/Stage/ProxyParent/Reset").has_value() == !authored &&
               scene.find_instance("/Stage/Guide/Override").has_value() &&
               !scene.find_instance("/Stage/Guide/Omit") &&
               !scene.find_instance("/Stage/Hidden/Shape"),
               "inherited or overridden geometry purpose was ignored");
        expect(result.stats.emitted_pi_instances == 2u,
               "wrong number of selected point placements");
        std::string error;
        expect(verify_usd_reconciliation(path, receipt, opts, &error),
               "render purpose identity reconciliation failed: " + error);
    }
}

void check_basis_curve_domains(const std::filesystem::path &dir) {
    const auto path = dir / "default_basis.usda";
    constexpr auto source = R"usda(#usda 1.0
def Camera "Camera" {}
def BasisCurves "Fiber" {
    point3f[] points = [(0,0,0),(1,1,0),(2,1,0),(3,0,0),(4,1,0),(5,1,0),(6,0,0),
                        (0,1,1),(1,0,1),(2,0,1),(3,1,1)]
    int[] curveVertexCounts = [7,4]
    float[] widths = [1] (interpolation = "constant")
    float[] primvars:widths = [0.00001,0.08,0,0.04] (interpolation = "varying")
    int[] primvars:widths:indices = [2,1,0,3,2]
    texCoord2f[] primvars:st = [(1,1),(0,0),(.5,0)] (interpolation = "varying")
    int[] primvars:st:indices = [1,2,0,0,1]
    texCoord2f[] primvars:detail = [(0,0),(1,0),(2,0),(3,0),(4,0),(5,0),(6,0),
                                    (7,0),(8,0),(9,0),(10,0)] (interpolation = "vertex")
    normal3f[] primvars:normals = [(0,0,1),(0,1,0)] (interpolation = "varying")
    int[] primvars:normals:indices = [0,0,1,1,0]
}
)usda";
    std::ofstream{path} << source;
    const auto verify = [](const UsdSceneSession &session, const UsdLoadResult &r) {
        expect(r.ok && r.stats.emitted_curves == 2u && r.stats.emitted_curve_geometries == 1u &&
               session.snapshot().curve_geometries.size() == 1u, "Bezier curve import");
        const auto &g = session.snapshot().curve_geometries.begin()->second;
        expect(g.basis == CurveBasis::bezier_spans && g.shape == CurveShape::ribbon &&
               g.curve_first_key == std::vector<std::uint32_t>({0u, 8u}) &&
               g.keys.size() == 12u && g.orientation_normals.size() == 12u &&
               g.linear_normals && g.linear_radii, "Bezier varying topology");
        const auto &st = g.key_uv_layers.at("st");
        const auto &detail = g.key_uv_layers.at("detail");
        expect(st.interpolation == CurveKeyUvLayer::Interpolation::linear &&
               detail.interpolation == CurveKeyUvLayer::Interpolation::basis,
               "knot and vertex UV interpolation");
        constexpr float indices[]{1,0,3,2,4,3,6,5,8,7,10,9};
        for (std::size_t i = 0; i < g.keys.size(); ++i) {
            expect(detail.values.at(i).x == indices[i], "Bezier key UV order");
        }
        expect(g.keys[1].w == 0.f && g.keys[2].w == .04f && g.keys[5].w == .04f &&
               g.keys[6].w == .000005f && g.keys[9].w == .02f && g.keys[10].w == 0.f,
               "width precedence, shared knot, fine radius and zero tip");
        expect(st.values.at(2).x == .5f && st.values.at(5).x == .5f &&
               st.values.at(6).x == 1.f && st.values.at(9).x == 1.f &&
               st.values.at(10).x == 0.f && g.orientation_normals[5].z == 1.f &&
               g.orientation_normals[6].y == 1.f && g.orientation_normals[10].z == 1.f,
               "varying primvar cursor across spans and strands");
    };
    UsdSceneSession session;
    verify(session, session.load_usda_string(source));
    verify(session, session.load_usda_file(path));
    UsdLoadOptions options;
    options.include_curves = true;
    options.merge_static_meshes = false;
    options.reconcile_json_path = (dir / "default_basis.json").string();
    const auto full = session.load_usd_file(path, options);
    verify(session, full);
    expect(full.stats.logical_curves == 2, "Bezier source strand count");
    options.reconcile_json_path.clear();

    // A periodic span closes within its own strand. A second curve in the
    // same primitive detects both endpoint leakage and a drifting knot cursor.
    constexpr auto closed = R"usda(#usda 1.0
def Camera "Camera" {}
def BasisCurves "Loops" {
    uniform token wrap = "periodic"
    int[] curveVertexCounts = [6,3]
    point3f[] points = [(0,0,0),(1,1,0),(2,1,0),(3,0,0),(4,-1,0),(5,-1,0),
                        (6,1,1),(7,0,1),(8,0,1)]
    float[] widths = [0.02,0.04,0.06] (interpolation = "varying")
    texCoord2f[] primvars:st = [(0,0),(1,0),(.5,0)] (interpolation = "varying")
    int[] primvars:st:indices = [0,2,1]
    normal3f[] normals = [(0,0,1),(0,1,0),(0,0,1)] (interpolation = "varying")
}
)usda";
    const auto check_closed = [&](const UsdLoadResult &r) {
        expect(r.ok && r.stats.emitted_curves == 2u, "periodic Bezier strand count");
        const auto &g = session.snapshot().curve_geometries.begin()->second;
        expect(g.curve_first_key == std::vector<std::uint32_t>({0u, 8u}) &&
                   g.keys.size() == 12u, "periodic Bezier span count");
        constexpr float source_index[]{1,0,3,2,4,3,0,5,7,6,6,8};
        const auto &st = g.key_uv_layers.at("st").values;
        for (std::size_t i = 0; i < g.keys.size(); ++i) {
            expect(g.keys[i].x == source_index[i], "periodic Bezier controls");
        }
        expect(g.keys[6].w == .01f && g.keys[9].w == .03f && g.keys[10].w == .03f &&
                   st.at(1).x == 0.f && st.at(2).x == .5f && st.at(6).x == 0.f &&
                   st.at(9).x == 1.f && st.at(10).x == 1.f &&
                   g.orientation_normals.at(5).y == 1.f && g.orientation_normals.at(6).z == 1.f,
               "periodic varying closure");
    };
    std::ofstream{path} << closed;
    check_closed(session.load_usda_string(closed));
    check_closed(session.load_usda_file(path));
    check_closed(session.load_usd_file(path, options));

    // The minimum pinned strand has only two keys. A second strand
    // checks that phantom endpoints never consume the next source value.
    for (const auto *basis : {"bspline", "catmullRom"}) {
        std::string pinned = R"usda(#usda 1.0
def Camera "Camera" {}
def BasisCurves "Pinned" {
    uniform token type = "cubic"
    uniform token basis = "BASIS"
    uniform token wrap = "pinned"
    int[] curveVertexCounts = [2,3]
    point3f[] points = [(0,0,0),(1,1,.5),(10,0,0),(11,2,1),(14,1,2)]
    float[] widths = [.25,0,.5,.25,.125] (interpolation = "varying")
    texCoord2f[] primvars:st = [(0,0),(.5,0),(1,0)] (interpolation = "varying")
    int[] primvars:st:indices = [2,0,0,1,2]
    normal3f[] normals = [(0,1,0),(0,0,1),(1,0,0),(0,1,0),(0,0,1)] (interpolation = "vertex")
}
)usda";
        pinned.replace(pinned.find("BASIS"), 5u, basis);
        const auto check_pinned = [&](const UsdLoadResult &r) {
            expect(r.ok && r.stats.emitted_curves == 2u, "pinned cubic strand count");
            const auto &g = session.snapshot().curve_geometries.begin()->second;
            expect(g.curve_first_key == std::vector<std::uint32_t>({0u, 4u}) &&
                   g.keys.size() == 9u, "pinned strand topology");
            constexpr float x[]{-1, 0, 1, 2, 9, 10, 11, 14, 17};
            constexpr float radii[]{.125f, .125f, 0, 0, .25f, .25f, .125f, .0625f, .0625f};
            constexpr float u[]{1, 1, 0, 0, 0, 0, .5f, 1, 1};
            const auto &st = g.key_uv_layers.at("st").values;
            for (std::size_t i = 0u; i < g.keys.size(); ++i) {
                expect(g.keys[i].x == x[i] && g.keys[i].w == radii[i] && st.at(i).x == u[i],
                       "pinned endpoint position, radius or indexed knot");
            }
            expect(g.keys[0].y == -1.f && g.keys[0].z == -.5f &&
                   g.keys[8].y == 0.f && g.keys[8].z == 3.f &&
                   g.orientation_normals.at(3).z == 1.f && g.orientation_normals.at(4).x == 1.f,
                   "pinned endpoints crossed a strand or extrapolated a normal");
        };
        std::ofstream{path} << pinned;
        check_pinned(session.load_usda_string(pinned));
        check_pinned(session.load_usda_file(path));
        check_pinned(session.load_usd_file(path, options));
    }

    constexpr auto short_curve = R"usda(#usda 1.0
def Camera "Camera" {}
def BasisCurves "Mixed" {
    uniform token basis = "bspline"
    int[] curveVertexCounts = [3,4]
    point3f[] points = [(0,0,0),(1,1,0),(2,1,0),(3,0,0),(4,1,0),(5,1,0),(6,0,0)]
    float[] widths = [1,0.04,0] (interpolation = "varying")
    float2[] primvars:st = [(1,0),(0,0),(.5,0)] (interpolation = "varying")
}
)usda";
    std::ofstream{path} << short_curve;
    const auto check_short = [&](const UsdLoadResult &r) {
        expect(r.ok && r.stats.emitted_curves == 1u, "valid strand after a short entry");
        const auto &g = session.snapshot().curve_geometries.begin()->second;
        expect(g.keys.size() == 4u && g.keys[1].w == .02f && g.keys[2].w == 0.f &&
               g.shape == CurveShape::thick && g.key_uv_layers.at("st").values.at(2).x == .5f,
               "the short entry shifted varying widths or UVs");
    };
    check_short(session.load_usda_string(short_curve));
    check_short(session.load_usd_file(path, options));

    const auto malformed = [&](std::string_view old, std::string_view replacement) {
        std::string text{source};
        text.replace(text.find(old), old.size(), replacement);
        std::ofstream{path} << text;
        expect(!session.load_usda_string(text).ok, "invalid lightweight curve accepted");
        const auto r = session.load_usd_file(path, options);
        expect(r.stats.emitted_curves == 0 && r.stats.unsupported_curves == 2,
               "invalid full curve accepted");
    };
    malformed("[7,4]", "[5,6]");
    malformed("[2,1,0,3,2]", "[2,1,0,3]");
    malformed("[2,1,0,3,2]", "[2,1,0,3,9]");
    malformed("[0.00001,0.08", "[0.00001,-0.08");
    std::cout << "[PASS] default Bezier and curve interpolation domains\n";
}

void check_cubic_nurbs(const std::filesystem::path &dir) {
    const auto path = dir / "clamped.usda";
    const auto manifest = dir / "clamped.json";
    {
        std::ofstream file(path);
        file << R"usda(#usda 1.0
def Xform "Stage" {
    def Camera "Camera" {}
    def NurbsCurves "Strands" {
        int[] curveVertexCounts = [4, 5, 7]
        int[] order = [4, 4, 4]
        double[] knots = [0,0,0,0,1,1,1,1, 0,0,0,0,0.5,1,1,1,1, 2,2,2,2,3.6,4.4,5.2,6,6,6,6]
        double2[] ranges = [(0,1),(0,1),(2,6)]
        point3f[] points = [(0,1,0),(1,5,1),(2,1,2),(3,9,1),
                            (0,2,0),(1,7,1),(2,-5,1),(3,1,3),(4,3,0),
                            (0,2,1),(1,4,0),(2,-7,0),(3,5,1),(4,-1,0),(5,6,1),(6,4,0)]
        float[] widths = [0.00012] ( interpolation = "constant" )
        texCoord2f[] primvars:st = [(0,1),(1,5),(2,1),(3,9),
                                    (0,2),(1,7),(2,-5),(3,1),(4,3),
                                    (0,2),(1,4),(2,-7),(3,5),(4,-1),(5,6),(6,4)] (interpolation="vertex")
    }
}
)usda";
    }
    UsdSceneSession scene;
    UsdLoadOptions opt;
    opt.include_curves = true;
    opt.pi_spatial_batch = false;
    opt.merge_static_meshes = false;
    opt.reconcile_json_path = manifest.string();
    const auto result = scene.load_usd_file(path, opt);
    expect(result.ok && result.stats.logical_curves == 3u && result.stats.emitted_curves == 3u &&
           scene.snapshot().curve_geometries.size() == 1u, "clamped NURBS strand count");
    const auto &g = scene.snapshot().curve_geometries.begin()->second;
    expect(g.basis == CurveBasis::bspline_spans && g.keys.size() == 28 &&
           g.curve_first_key == std::vector<std::uint32_t>({0,4,12}), "ribbon topology");
    const auto &uv = g.key_uv_layers.at("st");
    expect(uv.values.size() == g.keys.size(), "NURBS UV control count mismatch");
    for (std::size_t i = 0; i < g.keys.size(); ++i) {
        expect(uv.values[i].x == g.keys[i].x && uv.values[i].y == g.keys[i].y,
               "NURBS vertex attributes do not follow knot insertion");
    }
    const std::vector<std::vector<double>> controls{{1,5,1,9},{2,7,-5,1,3},{2,4,-7,5,-1,6,4}};
    for (std::size_t c = 0; c < controls.size(); ++c) {
        const int spans = static_cast<int>(controls[c].size()) - 3;
        auto knot = [&](int j) {
            const double uneven[]{0., .4, .6, .8, 1.};
            const int i = std::clamp(j-3, 0, spans);
            return c == 2 ? uneven[i] : static_cast<double>(i) / spans;
        };
        for (int b = 0; b < spans; ++b) {
            const auto *k = g.keys.data() + g.curve_first_key[c] + b*4;
            for (int step = 0; step <= 16; ++step) {
                const auto t = step / 16.;
                const auto s = 1.-t;
                double v[4];
                for (int j = 0; j < 4; ++j) v[j] = controls[c][b+j];
                for (int r = 1; r <= 3; ++r) {
                    for (int j = 3; j >= r; --j) {
                        const auto lo = knot(b+j), hi = knot(b+j+4-r);
                        const auto u = knot(b+3) * (1.-t) + knot(b+4) * t;
                        const auto f = (u-lo)/(hi-lo);
                        v[j] = v[j-1]*(1.-f) + v[j]*f;
                    }
                }
                const auto y = (k[0].y*s*s*s + k[1].y*(4.-6*t*t+3*t*t*t) +
                                k[2].y*(4.-6*s*s+3*s*s*s) + k[3].y*t*t*t) / 6.;
                expect(std::abs(y-v[3]) < 1.e-6, "NURBS span or endpoint changed");
            }
        }
    }
    for (const auto &key : g.keys) expect(std::abs(key.w - .00006f) < 1.e-10f, "thin width changed");
    std::string error;
    const bool verified = verify_usd_reconciliation(path, manifest, opt, &error);
    expect(verified, "NURBS count mismatch: " + error);
    // Rational weights are not polynomial. Never silently sample them as a
    // non-rational curve just because their knots happen to be uniform.
    {
        std::ofstream file(dir / "rational.usda");
        file << R"usda(#usda 1.0
def Camera "Camera" {}
def NurbsCurves "Unsupported" {
    int[] curveVertexCounts = [4]
    int[] order = [4]
    double[] knots = [0,0,0,0,1,1,1,1]
    double[] pointWeights = [1,2,2,1]
    point3f[] points = [(0,0,0),(0,1,0),(1,1,0),(1,0,0)]
}
)usda";
    }
    opt.reconcile_json_path.clear();
    const auto rejected = scene.load_usd_file(dir / "rational.usda", opt);
    expect(rejected.stats.emitted_curves == 0 && rejected.stats.unsupported_curves == 1,
           "rational span silently converted to a polynomial");
}
#endif

} // namespace psycles::test_support::usd_import
