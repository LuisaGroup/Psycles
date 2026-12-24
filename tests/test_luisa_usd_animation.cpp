#include "usd_frontend_fixture.h"

namespace psycles::test_support::usd_import {

#ifdef PSYCLES_HAS_OPENUSD
void check_strict_and_pre_subdiv(const std::filesystem::path &dir) {
    // 1. Pre-subdivision cage deduplication merges identical Catmull-Clark meshes into 1 geometry.
    const auto dup_path = dir / "pre_subdiv_dedup.usda";
    {
        std::ofstream f(dup_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "Mat" {
    token outputs:surface.connect = </Mat/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.3, 0.6, 0.4)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
)";
        for (int i = 0; i < 4; ++i) {
            f << "    def Mesh \"Quad" << i << "\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {\n"
              << R"usda(        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        rel material:binding = </Mat>
)usda"
              << "        double3 xformOp:translate = (" << (i * 3) << ", 0, 0)\n"
              << "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
        }
        f << "}\n";
        expect(f.good(), "failed to write pre-subdiv dedup fixture");
    }
    UsdSceneSession dedup_sess;
    UsdLoadOptions dedup_opts;
    dedup_opts.merge_static_meshes = false;
    dedup_opts.share_identical_meshes = true;
    dedup_opts.subdiv_level = 2;
    dedup_opts.strict = true;
    const auto dedup_res = dedup_sess.load_usd_file(dup_path, dedup_opts);
    expect(dedup_res.ok &&
               dedup_res.stats.emitted_geometries == 1u &&
               dedup_res.stats.emitted_instances == 4u &&
               dedup_sess.snapshot().geometries.begin()->second.triangles.size() == 32u,
           "pre-subdiv cage deduplication must subdivide once and share across 4 placements");

    // 2. Strict mode rejects unbound fallback, unknown shaders, and missing textures while non-strict loads.
    const auto fallback_path = dir / "strict_fallbacks.usda";
    {
        std::ofstream f(fallback_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "Unbound" {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    }
}
)";
    }
    {
        UsdSceneSession s_nonstrict, s_strict;
        expect(s_nonstrict.load_usd_file(fallback_path, {.strict = false}).ok,
               "non-strict mode should permit unbound fallback");
        expect(!s_strict.load_usd_file(fallback_path, {.strict = true}).ok,
               "strict mode must reject unbound fallback");
    }
    const auto miss_tex_path = dir / "strict_missing_tex.usda";
    {
        std::ofstream f(miss_tex_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "BadTexMat" {
    token outputs:surface.connect = </BadTexMat/Surf.outputs:surface>
    def Shader "Tex" {
        uniform token info:id = "UsdUVTexture"
        asset inputs:file = @./definitely_missing_texture.png@
        color3f inputs:fallback = (0.5, 0.2, 0.1)
        color3f outputs:rgb
    }
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor.connect = </BadTexMat/Tex.outputs:rgb>
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "M" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        rel material:binding = </BadTexMat>
    }
}
)";
    }
    {
        UsdSceneSession s_nonstrict, s_strict;
        expect(s_nonstrict.load_usd_file(miss_tex_path, {.strict = false}).ok,
               "non-strict mode should fall back on missing UsdUVTexture");
        expect(!s_strict.load_usd_file(miss_tex_path, {.strict = true}).ok,
               "strict mode must reject missing UsdUVTexture");
    }

    // A typed blank implementation must not erase valid sibling inputs.
    {
        const auto path = dir / "preview_empty_implementation.usda";
        std::ofstream{path} << R"(#usda 1.0
def Camera "Eye" {}
def Material "Partial" {
    token outputs:surface.connect = </Partial/Surface.outputs:surface>
    def Shader "Empty" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:sourceAsset = @@
        float outputs:result
        normal3f outputs:n
    }
    def Shader "Surface" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.21, 0.34, 0.81)
        float inputs:metallic = 0.25
        float inputs:metallic.connect = </Partial/Empty.outputs:result>
        normal3f inputs:normal.connect = </Partial/Empty.outputs:n>
        token outputs:surface
    }
}
def Mesh "Panel" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    rel material:binding = </Partial>
}
)";
        UsdSceneSession regular, strict;
        const auto result = regular.load_usd_file(path, {.strict = false});
        const auto id = regular.find_material("/Partial");
        expect(result.ok && id.has_value(), "empty optional input replaced the whole material");
        bool kept = false;
        for (const auto &n : regular.snapshot().materials.at(*id).shader.nodes()) {
            if (n.type != psycles::compiler::node_type::principled_bsdf) continue;
            const auto c = std::get<psycles::Vec3f>(n.inputs.at("BaseColor").value->value);
            const auto m = std::get<float>(n.inputs.at("Metallic").value->value);
            kept = std::abs(c.z - .81f) < 1e-5f && std::abs(m - .25f) < 1e-5f;
        }
        expect(kept, "failed to preserve color or authored fallback input");
        expect(std::count_if(result.diagnostics.begin(), result.diagnostics.end(),
                             [](const auto &s) { return s.find("empty sourceAsset") != std::string::npos; }) == 2,
               "unimplemented PreviewSurface sources went unreported");
        expect(!strict.load_usd_file(path, {.strict = true}).ok,
               "strict mode must still reject empty shader implementations");
        std::cout << "[PASS] optional USD input recovery and strict rejection\n";
    }

    // Unbound export swatches and varying display primvars. Two equal
    // cages using the same shader must retain their distinct corner data.
    {
        const auto path = dir / "unbound_display_mesh.usda";
        std::ofstream stream{path};
        stream << R"(#usda 1.0
def Camera "Eye" {}
def Mesh "Swatch" {
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
    uniform token subdivisionScheme = "none"
    color3f[] primvars:displayColor = [(1,0,0), (0.25,0.5,0.125)] (interpolation="vertex")
    int[] primvars:displayColor:indices = [1,1,1]
    float[] primvars:displayOpacity = [0.625] (interpolation="constant")
}
)";
        for (const auto *name : {"First", "Second"}) {
            stream << "def Mesh \"" << name << R"(" {
    int[] faceVertexCounts = [3, 3]
    int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
    point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
    uniform token subdivisionScheme = "none"
    color3f[] primvars:displayColor = [(1,0,0), (0,1,0)] (interpolation="uniform")
    int[] primvars:displayColor:indices = )" << (name[0] == 'F' ? "[0,1]" : "[1,0]") << R"(
    float[] primvars:displayOpacity = [0.25, 0.75] (interpolation="faceVarying")
    int[] primvars:displayOpacity:indices = [0,0,0,1,1,1]
}
)";
        }
        stream.close();
        UsdSceneSession scene;
        const auto loaded = scene.load_usd_file(path, {.merge_static_meshes = false,
                                                      .share_identical_meshes = true});
        expect(loaded.ok, "display swatch fixture did not load");
        const auto &snap = scene.snapshot();
        const auto &mesh = [&](const char *name) -> const TriangleMeshDesc & {
            const auto iid = scene.find_instance(name);
            expect(iid.has_value(), "display swatch placement missing");
            return snap.geometries.at(snap.instances.at(*iid).geometry);
        };
        const auto &shader = snap.materials.at(mesh("/Swatch").material_slots[0]).shader;
        const auto &inputs = shader.nodes().front().inputs;
        const auto rgb = std::get<psycles::Vec3f>(inputs.at("BaseColor").value->value);
        expect(rgb.x == .25f && rgb.y == .5f && rgb.z == .125f &&
                   std::get<float>(inputs.at("Alpha").value->value) == .625f,
               "indexed mesh swatch or opacity lost");
        const auto &first = mesh("/First").color_attributes.at("displayColor").values;
        const auto &second = mesh("/Second").color_attributes.at("displayColor").values;
        expect(first.size() == 6u && second.size() == 6u &&
                   first[0].x == 1.f && first[3].y == 1.f &&
                   second[0].y == 1.f && second[3].x == 1.f &&
                   first[0].w == .25f && second[3].w == .75f,
               "mesh sharing aliased display primvars or dropped opacity");
        UsdSceneSession merged;
        expect(merged.load_usd_file(path, {.merge_static_meshes = true,
                                          .share_identical_meshes = false}).ok,
               "failed to merge display-color mesh");
        std::size_t colored = 0;
        for (const auto &[id, g] : merged.snapshot().geometries) {
            if (const auto it = g.color_attributes.find("displayColor"); it != g.color_attributes.end()) {
                expect(it->second.values.size() == g.triangles.size() * 3u,
                       "merged display-color attribute lost alignment");
                for (const auto &v : it->second.values) {
                    if (v.w == .25f || v.w == .75f) ++colored;
                }
            }
        }
        expect(colored == 12u, "merge dropped varying display color");
        std::cout << "[PASS] unbound mesh displayColor and displayOpacity\n";
    }

    // 3. Default merge_static_meshes=true + share_identical_meshes=true shares duplicate cages and merges singletons.
    const auto mixed_path = dir / "pre_subdiv_merge_mixed.usda";
    {
        std::ofstream f(mixed_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "Mat" {
    token outputs:surface.connect = </Mat/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.3, 0.6, 0.4)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {
        double3 xformOp:translate = (4, 0.5, 10)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
)";
        for (int i = 0; i < 3; ++i) {
            f << "    def Mesh \"DupQuad" << i << "\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {\n"
              << R"usda(        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        rel material:binding = </Mat>
)usda"
              << "        double3 xformOp:translate = (" << (i * 3) << ", 0, 0)\n"
              << "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
        }
        f << R"usda(    def Mesh "SingletonTri" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        rel material:binding = </Mat>
        double3 xformOp:translate = (12, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}
)usda";
    }
    {
        UsdSceneSession merged_sess;
        UsdLoadOptions mopts;
        mopts.merge_static_meshes = true;
        mopts.share_identical_meshes = true;
        mopts.subdiv_level = 2;
        mopts.strict = true;
        const auto mres = merged_sess.load_usd_file(mixed_path, mopts);
        expect(mres.ok &&
                   mres.stats.emitted_geometries == 2u &&
                   mres.stats.emitted_instances == 4u,
               "merge_static_meshes=true + share_identical_meshes=true must deduplicate repeats and merge singletons");
    }

#ifdef PSYCLES_USD_WITH_OPENSUBDIV
    // 4. Adaptive subdivision works together with pre-subdivision cage deduplication.
    {
        const auto adap_path = dir / "pre_subdiv_adaptive.usda";
        std::ofstream f(adap_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "Mat" {
    token outputs:surface.connect = </Mat/Surf.outputs:surface>
    def Shader "Surf" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.3, 0.6, 0.4)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {
        double3 xformOp:translate = (4, 0.5, 6)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
)";
        for (int i = 0; i < 4; ++i) {
            f << "    def Mesh \"Quad" << i << "\" (prepend apiSchemas = [\"MaterialBindingAPI\"]) {\n"
              << R"usda(        uniform token subdivisionScheme = "catmullClark"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        rel material:binding = </Mat>
)usda"
              << "        double3 xformOp:translate = (" << (i * 2) << ", 0, 0)\n"
              << "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n    }\n";
        }
        f << "}\n";
        f.close();
        UsdSceneSession adap_sess;
        UsdLoadOptions aopts;
        aopts.merge_static_meshes = false;
        aopts.share_identical_meshes = true;
        aopts.adaptive_subdivision = true;
        aopts.film_width = 128u;
        aopts.film_height = 128u;
        aopts.subdiv_level = -1;
        aopts.strict = true;
        const auto ares = adap_sess.load_usd_file(adap_path, aopts);
        expect(ares.ok &&
                   ares.stats.emitted_geometries == 1u &&
                   ares.stats.emitted_instances == 4u &&
                   ares.stats.emitted_triangles > 8u,
               "adaptive pre-subdiv deduplication must tessellate once and share across placements");
    }
#endif

    // 5. Strict mode rejects incomplete face partition and unknown shader IDs.
    {
        const auto part_path = dir / "strict_incomplete_partition.usda";
        std::ofstream f(part_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "MatA" {
    token outputs:surface.connect = </MatA/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.8, 0.2, 0.2)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "TwoFaces" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3, 3]
        int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
        point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
        uniform token subsetFamily:materialBind:familyType = "partition"
        rel material:binding = </MatA>
        def GeomSubset "OnlyFirst" (prepend apiSchemas = ["MaterialBindingAPI"]) {
            uniform token elementType = "face"
            uniform token familyName = "materialBind"
            int[] indices = [0]
            rel material:binding = </MatA>
        }
    }
}
)";
        f.close();
        UsdSceneSession s_non, s_strict;
        expect(s_non.load_usd_file(part_path, {.strict = false}).ok,
               "non-strict mode should permit incomplete face partition");
        expect(!s_strict.load_usd_file(part_path, {.strict = true}).ok,
               "strict mode must reject incomplete face partition");
    }
    {
        const auto unk_path = dir / "strict_unknown_shader.usda";
        std::ofstream f(unk_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "UnkMat" {
    token outputs:surface.connect = </UnkMat/Mystery.outputs:surface>
    def Shader "Mystery" {
        uniform token info:id = "NonExistentShaderXYZ"
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "M" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        rel material:binding = </UnkMat>
    }
}
)";
        f.close();
        UsdSceneSession s_non, s_strict;
        expect(s_non.load_usd_file(unk_path, {.strict = false}).ok,
               "non-strict mode should tolerate unknown shader ID");
        const auto sres = s_strict.load_usd_file(unk_path, {.strict = true});
        expect(!sres.ok &&
                   sres.stats.unknown_shader_ids.size() == 1u &&
                   sres.stats.unknown_shader_ids[0] == "NonExistentShaderXYZ",
               "strict mode must reject and report unknown shader ID");
    }
    std::cout << "[PASS] USD pre-subdiv cage deduplication and strict fallback checks\n";
}

void check_authored_uniform_iterations(const std::filesystem::path &dir) {
    const auto path = dir / "authored_uniform_iterations.usda";
    {
        std::ofstream f(path);
        f << R"(#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 0.01
)
def Xform "World" {
    def Camera "Eye" {
        double3 xformOp:translate = (0, 0, 10)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "Inherited" {
        int primvars:arnold:subdiv_iterations = 2
        def Mesh "Fine" {
            uniform token subdivisionScheme = "catmullClark"
            token primvars:arnold:subdiv_type = "catclark"
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0,1,2,3]
            point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
        }
        def Mesh "Coarse" {
            uniform token subdivisionScheme = "catmullClark"
            uchar primvars:arnold:subdiv_iterations = 1
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0,1,2,3]
            point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
        }
        def Mesh "Poly" {
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0,1,2,3]
            point3f[] points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0)]
        }
    }
}
)";
    }
    const auto check = [&](int level, bool merge, std::size_t count) {
        UsdSceneSession session;
        UsdLoadOptions opts;
        opts.subdiv_level = level;
        opts.merge_static_meshes = merge;
        opts.share_identical_meshes = true;
        const auto load = session.load_usd_file(path, opts);
        expect(load.ok && load.stats.emitted_instances != 0u, "iteration fixture failed to load");
        std::size_t tris = 0;
        for (const auto &[id, instance] : session.snapshot().instances) {
            tris += session.snapshot().geometries.at(instance.geometry).triangles.size();
        }
        expect(tris == count, "iteration, scheme, merge or explicit override mismatch");
    };
    for (const auto merge : {false, true}) {
        check(-1, merge, 32u + 8u + 2u);
        check(0, merge, 6u);
        check(1, merge, 8u + 8u + 2u);
    }
    std::cout << "[PASS] authored uniform subdivision iterations\n";
}

void check_pi_two_tier_dedup_and_lod(const std::filesystem::path &dir) {
    // 1. Two prototypes with identical child cage mesh deduplicate into 1 GeometryId.
    const auto dedup_path = dir / "pi_two_tier_dedup.usda";
    {
        std::ofstream f(dedup_path);
        f << R"(#usda 1.0
(defaultPrim = "World")
def Material "Mat" {
    token outputs:surface.connect = </Mat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.4, 0.5, 0.6)
        token outputs:surface
    }
}
def Xform "World" {
    def Camera "Eye" {
        double3 xformOp:translate = (0, 0, 5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "Protos" {
        token visibility = "invisible"
        def Xform "ProtoA" {
            def Mesh "CubeA" (prepend apiSchemas = ["MaterialBindingAPI"]) {
                uniform token subdivisionScheme = "catmullClark"
                int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
                int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 1,5,6,2, 2,6,7,3, 3,7,4,0]
                point3f[] points = [(-0.5,-0.5,-0.5),(0.5,-0.5,-0.5),(0.5,0.5,-0.5),(-0.5,0.5,-0.5),(-0.5,-0.5,0.5),(0.5,-0.5,0.5),(0.5,0.5,0.5),(-0.5,0.5,0.5)]
                rel material:binding = </Mat>
            }
        }
        def Xform "ProtoB" {
            def Mesh "CubeB" (prepend apiSchemas = ["MaterialBindingAPI"]) {
                uniform token subdivisionScheme = "catmullClark"
                int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
                int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 1,5,6,2, 2,6,7,3, 3,7,4,0]
                point3f[] points = [(-0.5,-0.5,-0.5),(0.5,-0.5,-0.5),(0.5,0.5,-0.5),(-0.5,0.5,-0.5),(-0.5,-0.5,0.5),(0.5,-0.5,0.5),(0.5,0.5,0.5),(-0.5,0.5,0.5)]
                rel material:binding = </Mat>
            }
        }
    }
    def PointInstancer "Scatter" {
        rel prototypes = [</World/Protos/ProtoA>, </World/Protos/ProtoB>]
        int[] protoIndices = [0, 1]
        point3f[] positions = [(-2, 0, 0), (2, 0, 0)]
    }
}
)";
    }
    {
        UsdSceneSession sess;
        UsdLoadOptions opts;
        opts.include_point_instancers = true;
        opts.merge_static_meshes = false;
        opts.share_identical_meshes = true;
        opts.subdiv_level = 1;
        opts.strict = true;
        const auto res = sess.load_usd_file(dedup_path, opts);
        expect(res.ok &&
                   res.stats.emitted_geometries == 1u &&
                   res.stats.emitted_instances == 2u,
               "two disjoint PI prototypes with identical child cage must share 1 GeometryId");
    }

    // The shared cage cannot be reused across different authored prototype levels.
    {
        std::ifstream f(dedup_path);
        std::string text{std::istreambuf_iterator<char>{f}, std::istreambuf_iterator<char>{}};
        for (const auto &[name, level] : {std::pair{"CubeA", "1"}, std::pair{"CubeB", "2"}}) {
            text.insert(text.find("uniform token subdivisionScheme", text.find(name)),
                        std::string{"uchar primvars:arnold:subdiv_iterations = "} + level + "\n");
        }
        const auto authored = dir / "pi_authored_iterations.usda";
        std::ofstream{authored} << text;
        UsdSceneSession sess;
        UsdLoadOptions opts;
        opts.include_point_instancers = true;
        opts.merge_static_meshes = false;
        opts.share_identical_meshes = true;
        opts.subdiv_level = -1;
        const auto result = sess.load_usd_file(authored, opts);
        expect(result.ok && result.stats.emitted_geometries == 2u &&
                   result.stats.emitted_instances == 2u &&
                   result.stats.emitted_triangles == 48u + 192u,
               "PI prototypes with different iteration counts shared the same LOD");
    }

    // 2. Camera-based uniform Catmull-Clark LOD subdivides near PI higher than far PI.
    const auto lod_path = dir / "pi_near_far_lod.usda";
    {
        std::ofstream f(lod_path);
        f << R"(#usda 1.0
(defaultPrim = "World")
def Material "Mat" {
    token outputs:surface.connect = </Mat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.4, 0.5, 0.6)
        token outputs:surface
    }
}
def Xform "World" {
    def Camera "Eye" {
        float focalLength = 35
        float horizontalAperture = 36
        float verticalAperture = 20.25
        double3 xformOp:translate = (0, 0, 5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "Protos" {
        token visibility = "invisible"
        def Xform "CubeProto" {
            def Mesh "Cube" (prepend apiSchemas = ["MaterialBindingAPI"]) {
                uniform token subdivisionScheme = "catmullClark"
                int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
                int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 1,5,6,2, 2,6,7,3, 3,7,4,0]
                point3f[] points = [(-0.5,-0.5,-0.5),(0.5,-0.5,-0.5),(0.5,0.5,-0.5),(-0.5,0.5,-0.5),(-0.5,-0.5,0.5),(0.5,-0.5,0.5),(0.5,0.5,0.5),(-0.5,0.5,0.5)]
                rel material:binding = </Mat>
            }
        }
    }
    def PointInstancer "PI_Near" {
        rel prototypes = [</World/Protos/CubeProto>]
        int[] protoIndices = [0]
        point3f[] positions = [(0, 0, 1)]
    }
    def PointInstancer "PI_Far" {
        rel prototypes = [</World/Protos/CubeProto>]
        int[] protoIndices = [0]
        point3f[] positions = [(0, 0, -800)]
    }
}
)";
    }
    {
        UsdSceneSession sess;
        UsdLoadOptions opts;
        opts.include_point_instancers = true;
        opts.merge_static_meshes = false;
        opts.share_identical_meshes = true;
        opts.subdiv_level = -1;
        opts.film_width = 1920u;
        opts.film_height = 1080u;
        opts.strict = true;
        const auto res = sess.load_usd_file(lod_path, opts);
        expect(res.ok &&
                   res.stats.emitted_geometries == 2u &&
                   res.stats.emitted_instances == 2u,
               "near vs far PI placements should produce coarse and fine prototype LODs");
        std::vector<std::size_t> tri_counts;
        for (const auto &[gid, geom] : sess.snapshot().geometries) {
            static_cast<void>(gid);
            tri_counts.push_back(geom.triangles.size());
        }
        std::sort(tri_counts.begin(), tri_counts.end());
        expect(tri_counts.size() == 2u && tri_counts[0] == 12u && tri_counts[1] > tri_counts[0],
               "near PI prototype must have strictly more triangles than far PI prototype");
    }
    std::cout << "[PASS] PI two-tier dedup and camera uniform LOD checks\n";
}

void check_camera_visibility_and_ptex_cli(
    const std::filesystem::path &dir,
    const char *argv0) {
    const auto cam_path = dir / "camera_visibility.usda";
    {
        std::ofstream f(cam_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Xform "Stage" {
    def Camera "HiddenLeafCam" {
        token visibility = "invisible"
    }
    def Xform "HiddenParent" {
        token visibility = "invisible"
        def Camera "ChildCam" {}
    }
}
)";
    }
    {
        UsdSceneSession sess;
        UsdLoadOptions opts;
        opts.camera_name = "/Stage/HiddenLeafCam";
        const auto res = sess.load_usd_file(cam_path, opts);
        expect(res.ok &&
                   sess.find_camera("/Stage/HiddenLeafCam").has_value() &&
                   !sess.find_camera("/Stage/HiddenParent/ChildCam").has_value(),
               "invisible leaf UsdGeomCamera must load while camera under invisible parent stays pruned");
    }

    const auto exe_dir = std::filesystem::weakly_canonical(std::filesystem::path(argv0)).parent_path();
#ifdef _WIN32
    const auto cli_exe = exe_dir / "psycles_render_usd_scene.exe";
#else
    const auto cli_exe = exe_dir / "psycles_render_usd_scene";
#endif
    if (std::filesystem::exists(cli_exe)) {
        const auto tri_path = dir / "ptex_cli_load_only.usda";
        std::ofstream f(tri_path);
        f << R"(#usda 1.0
(defaultPrim = "Stage")
def Material "Mat" {
    token outputs:surface.connect = </Mat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.5, 0.5, 0.5)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "Tri" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        rel material:binding = </Mat>
    }
}
)";
        f.close();
#ifdef _WIN32
        const std::string cmd =
            "\"\"" + cli_exe.string() + "\" --usd \"" + tri_path.string() +
            "\" --enable-ptex --load-only >nul 2>&1\"";
#else
        const std::string cmd =
            "\"" + cli_exe.string() + "\" --usd \"" + tri_path.string() +
            "\" --enable-ptex --load-only >/dev/null 2>&1";
#endif
        const int rc = std::system(cmd.c_str());
        expect(rc == 0,
               "psycles_render_usd_scene --enable-ptex --load-only failed without --vt-budget-mb");
    }
    std::cout << "[PASS] USD camera visibility and --enable-ptex CLI decoupling\n";
}

void check_usd_same_scene_animation(
    const std::filesystem::path &dir,
    luisa::compute::Device &device,
    const std::string &backend) {
    const auto anim_path = dir / "same_scene_anim.usda";
    {
        std::ofstream f(anim_path);
        f << R"(#usda 1.0
(
    defaultPrim = "Stage"
    upAxis = "Y"
    startTimeCode = 0
    endTimeCode = 2
    timeCodesPerSecond = 24
    framesPerSecond = 24
)
def Material "Mat" {
    token outputs:surface.connect = </Mat/S.outputs:surface>
    def Shader "S" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.85, 0.25, 0.2)
        token outputs:surface
    }
}
def Xform "Stage" {
    def Camera "Cam" {
        float focalLength = 35
        float horizontalAperture = 36
        float verticalAperture = 36
        double3 xformOp:translate.timeSamples = {
            0: (0, 0, 5),
            1: (1.2, 0, 5),
            2: (1.2, 0.8, 5),
        }
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def RectLight "Key" {
        float inputs:width = 6
        float inputs:height = 6
        color3f inputs:color = (1, 1, 1)
        float inputs:intensity.timeSamples = {
            0: 4.0,
            1: 4.0,
            2: 20.0,
        }
        double3 xformOp:translate = (0, 2, 6)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "Mover" {
        double3 xformOp:translate.timeSamples = {
            0: (-0.8, 0, 0),
            1: (0.8, 0, 0),
            2: (0.8, 0, 0),
        }
        uniform token[] xformOpOrder = ["xformOp:translate"]
        def Mesh "Box" (prepend apiSchemas = ["MaterialBindingAPI"]) {
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
            int[] faceVertexIndices = [0,1,2,3, 4,7,6,5, 0,4,5,1, 1,5,6,2, 2,6,7,3, 3,7,4,0]
            point3f[] points = [(-0.8,-0.8,-0.8),(0.8,-0.8,-0.8),(0.8,0.8,-0.8),(-0.8,0.8,-0.8),(-0.8,-0.8,0.8),(0.8,-0.8,0.8),(0.8,0.8,0.8),(-0.8,0.8,0.8)]
            rel material:binding = </Mat>
        }
    }
}
)";
    }

    UsdSceneSession usd;
    UsdLoadOptions load_opts;
    load_opts.time_code = 0.0;
    load_opts.retain_stage_for_animation = true;
    load_opts.merge_static_meshes = true;
    load_opts.share_identical_meshes = true;
    const auto load_res = usd.load_usd_file(anim_path, load_opts);
    expect(load_res.ok &&
               load_res.timing.has_time_range &&
               load_res.timing.start_time_code == 0.0 &&
               load_res.timing.end_time_code == 2.0,
           "failed to load animated USD scene");

    LuisaPathTracerOptions options;
    const auto execution = psycles::platform::execution_policy(device);
    options.scheduler = execution.is_cpu()
                            ? LuisaPathScheduler::megakernel
                            : LuisaPathScheduler::wavefront_staged;
    LuisaPathTracerBackend renderer{
        luisa::compute::Device{device.impl_shared()}, options};

    RenderSettings settings{
        .full_extent = {.width = 32u, .height = 32u},
        .seed = 101u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{
            .kind = PassKind::combined,
            .name = "Combined",
            .channels = 4u}}};

    auto compiled = renderer.compile_scene(usd.snapshot(), settings);
    expect(compiled.ok() && compiled.scene != nullptr,
           "initial compile_scene failed in same_scene_animation");
    const auto initial_blas = compiled.scene->blas_build_count();

    auto session = renderer.create_session(*compiled.scene, settings);
    expect(session != nullptr, "create_session failed in same_scene_animation");
    const auto f0 = render_frame(*session, settings, 8u);
    expect(session->executor_build_count() == 1u, "expected 1 executor build on frame 0");

    const auto cam_id = usd.snapshot().active_camera.value();

    const auto revision = usd.snapshot().revision;
    const auto *storage = usd.snapshot().geometries.begin()->second.positions.data();
    const auto upd1 = usd.advance_frame(1.0, compiled.scene.get());
    expect(upd1.delta.base_revision == revision &&
               usd.snapshot().geometries.begin()->second.positions.data() == storage,
           "animation must retain static geometry storage");
    expect(upd1.committed && upd1.compiled_result &&
               upd1.compiled_result->updated &&
               upd1.compiled_result->tlas_rebuilt &&
               !upd1.compiled_result->blas_rebuilt &&
               !upd1.compiled_result->materials_rebuilt &&
               compiled.scene->blas_build_count() == initial_blas,
           "frame 1 advance must use fast path without BLAS or material rebuild");
    settings.seed = 102u;
    expect(session->update_camera(usd.snapshot().cameras.at(cam_id), settings),
           "update_camera failed at frame 1");
    const auto f1 = render_frame(*session, settings, 8u);
    expect(session->executor_build_count() == 1u &&
               compiled.scene->blas_build_count() == initial_blas &&
               mean_abs_diff(f0, f1) > 1.0e-3,
           "frame 1 render must differ from frame 0 with 1 executor build");

    const auto upd2 = usd.advance_frame(2.0, compiled.scene.get());
    expect(upd2.committed && upd2.compiled_result &&
               upd2.compiled_result->updated &&
               upd2.compiled_result->lights_rebuilt &&
               !upd2.compiled_result->blas_rebuilt &&
               !upd2.compiled_result->tlas_rebuilt &&
               compiled.scene->blas_build_count() == initial_blas,
           "frame 2 advance must update light and camera without BLAS/TLAS rebuild");
    settings.seed = 103u;
    expect(session->update_camera(usd.snapshot().cameras.at(cam_id), settings),
           "update_camera failed at frame 2");
    const auto f2 = render_frame(*session, settings, 8u);
    expect(session->executor_build_count() == 1u &&
               compiled.scene->blas_build_count() == initial_blas &&
               mean_abs_diff(f1, f2) > 1.0e-3,
           "frame 2 render must differ from frame 1 with 1 executor build");

    const auto last_revision = usd.snapshot().revision;
    expect(upd2.compiled_result->new_revision == last_revision &&
               usd.snapshot().geometries.begin()->second.positions.data() == storage,
           "camera and light animation must preserve mesh storage and revision coherence");
    const auto repeat = usd.advance_frame(2.0, compiled.scene.get());
    expect(repeat.delta.commands.empty() && usd.snapshot().revision == last_revision &&
               usd.snapshot().geometries.begin()->second.positions.data() == storage,
           "advancing to the same time must not republish geometry or bump the revision");
    std::cout << "[PASS] usd_same_scene_animation (" << backend
              << ") blas=" << compiled.scene->blas_build_count()
              << " exec=" << session->executor_build_count() << '\n';
}

void check_usd_lux_area_normalization(const std::filesystem::path &dir) {
    const auto usda = dir / "cm_lights.usda";
    {
        std::ofstream ofs(usda);
        ofs << R"(#usda 1.0
(
    defaultPrim = "World"
    upAxis = "Y"
    metersPerUnit = 0.01
)
def Xform "World"
{
    def Camera "Eye" {}
    def RectLight "NormRect"
    {
        float inputs:intensity = 100
        float inputs:width = 2
        float inputs:height = 2
        bool inputs:normalize = true
    }
    def RectLight "UnnormRect"
    {
        float inputs:intensity = 100
        float inputs:width = 2
        float inputs:height = 2
        bool inputs:normalize = false
    }
    def SphereLight "NormSphere"
    {
        float inputs:intensity = 100
        float inputs:radius = 3
        bool inputs:normalize = true
    }
    def DistantLight "NormDistant"
    {
        float inputs:intensity = 5
        float inputs:angle = 0.53
        bool inputs:normalize = true
    }
}
)";
    }
    UsdSceneSession session;
    const auto loaded = session.load_usd_file(usda, UsdLoadOptions{});
    expect(loaded.ok, "check_usd_lux_area_normalization stage load failed");
    const auto &snap = session.snapshot();
    constexpr float kPi = 3.14159265358979323846f;
    bool seen_norm_rect = false, seen_unnorm_rect = false;
    bool seen_norm_sphere = false, seen_norm_distant = false;
    for (const auto &[lid, l] : snap.lights) {
        (void)lid;
        if (l.name == "NormRect") {
            seen_norm_rect = true;
            expect(std::abs(l.power - 100.0f * kPi * 1.0e-4f) < 1.0e-5f,
                   "NormRect power mismatch: " + std::to_string(l.power));
        } else if (l.name == "UnnormRect") {
            seen_unnorm_rect = true;
            expect(std::abs(l.power - 100.0f * kPi) < 1.0e-3f,
                   "UnnormRect power mismatch: " + std::to_string(l.power));
        } else if (l.name == "NormSphere") {
            seen_norm_sphere = true;
            expect(std::abs(l.power - 100.0f * kPi * 1.0e-4f) < 1.0e-5f,
                   "NormSphere power mismatch: " + std::to_string(l.power));
            expect(std::abs(l.size - 0.03f) < 1.0e-6f && l.is_sphere,
                   "NormSphere radius/sphere mismatch");
        } else if (l.name == "NormDistant") {
            seen_norm_distant = true;
            expect(std::abs(l.power - 5.0f) < 1.0e-5f,
                   "NormDistant power mismatch: " + std::to_string(l.power));
        }
    }
    expect(seen_norm_rect && seen_unnorm_rect && seen_norm_sphere && seen_norm_distant,
           "check_usd_lux_area_normalization missing expected lights");
    std::cout << "[PASS] check_usd_lux_area_normalization\n";
}
#endif

} // namespace psycles::test_support::usd_import
