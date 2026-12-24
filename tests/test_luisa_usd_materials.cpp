#include "usd_frontend_fixture.h"

namespace psycles::test_support::usd_import {

#ifdef PSYCLES_HAS_OPENUSD
void check_materialx_surface_context(const std::filesystem::path &dir) {
    const auto path = dir / "materialx_terminal.usda";
    std::ofstream file(path);
    file << R"usda(#usda 1.0
def Material "Glass" {
    token outputs:mtlx:surface.connect = </Glass/Graph.outputs:surface>
    bool inputs:sheet = true
    def NodeGraph "Graph" {
        token outputs:surface.connect = </Glass/Graph/Pbr.outputs:out>
        bool inputs:thin.connect = </Glass.inputs:sheet>
        def Shader "Pbr" {
            uniform token info:id = "ND_open_pbr_surface_surfaceshader"
            bool inputs:geometry_thin_walled = false
            bool inputs:geometry_thin_walled.connect = </Glass/Graph.inputs:thin>
            float inputs:geometry_opacity = 0.625
            float inputs:transmission_weight = 1
            color3f inputs:transmission_color = (0.5, 1, 0.05)
            token outputs:out
        }
    }
}
def Material "Dual" {
    token outputs:surface.connect = </Dual/Preview.outputs:surface>
    token outputs:mtlx:surface.connect = </Dual/Standard.outputs:out>
    def Shader "Preview" {
        uniform token info:id = "UsdPreviewSurface"
        float inputs:roughness = 0.75
        token outputs:surface
    }
    def Shader "Standard" {
        uniform token info:id = "ND_standard_surface_surfaceshader"
        float inputs:specular_roughness = 0.25
        token outputs:out
    }
}
def Mesh "A" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Glass>
    point3f[] points = [(0,0,0),(1,0,0),(0,1,0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
    uniform token subdivisionScheme = "none"
}
def Mesh "B" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    rel material:binding = </Dual>
    point3f[] points = [(2,0,0),(3,0,0),(2,1,0)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0,1,2]
    uniform token subdivisionScheme = "none"
}
)usda";
    file.close();
    expect(file.good(), "failed to write composed MaterialX stage");
    for (const auto purpose : {UsdMaterialPurpose::all, UsdMaterialPurpose::full,
                               UsdMaterialPurpose::preview}) {
        UsdLoadOptions opts;
        opts.strict = true;
        opts.material_purpose = purpose;
        UsdSceneSession session;
        expect(session.load_usd_file(path, opts).ok, "failed to load the mtlx terminal");
        const auto root = [&](const char *name) {
            const auto id = session.find_material(name);
            expect(id.has_value(), "missing MaterialX binding");
            const auto &graph = session.snapshot().materials.at(*id).shader;
            const auto *node = graph.find(graph.root(ShaderDomain::surface)->node);
            expect(node && node->type == psycles::compiler::node_type::principled_bsdf,
                   "expected a lowered surface");
            return node;
        };
        const auto *glass = root("/Glass");
        expect(std::get<bool>(glass->inputs.at("ThinWall").value->value) &&
                   std::get<float>(glass->inputs.at("Alpha").value->value) == .625f &&
                   std::get<float>(glass->inputs.at("TransmissionWeight").value->value) == 1.f,
               "MaterialX graph lost its interface override, coverage or transmission");
        const auto *dual = root("/Dual");
        const float expected = purpose == UsdMaterialPurpose::preview ? .75f : .25f;
        expect(std::get<float>(dual->inputs.at("Roughness").value->value) == expected,
               "MaterialX and universal surface precedence");
    }
    std::cout << "[PASS] composed MaterialX surface terminals\n";
}

void check_mdl_and_mtlx_ingestion(
    const std::filesystem::path &dir,
    luisa::compute::Device *compile_device) {
    const auto tex_dir = dir / "mdl_mtlx_tex";
    std::filesystem::create_directories(tex_dir);
    {
        std::ofstream pf(tex_dir / "hero.1001.ppm", std::ios::binary);
        pf << "P6\n1 1\n255\n\xff\x80\x20";
    }
    const auto mdl_file = dir / "Hero_MDL.mdl";
    {
        std::ofstream mf(mdl_file);
        mf << R"(mdl 1.4;
import ::OmniPBR::OmniPBR;
export material Textured(*) = OmniPBR::OmniPBR(
    reflection_roughness_constant: 0.5f,
    reflection_roughness_texture_influence: 1.f,
    reflectionroughness_texture: texture_2d("./mdl_mtlx_tex/hero.<UDIM>.ppm" /* tag 3 */, ::tex::gamma_linear),
    metallic_constant: 0.25f,
    metallic_texture_influence: 1.f,
    metallic_texture: texture_2d("./mdl_mtlx_tex/hero.<UDIM>.ppm", ::tex::gamma_linear),
    bump_factor: 1.f,
    normalmap_texture: texture_2d("./mdl_mtlx_tex/hero.<UDIM>.ppm", ::tex::gamma_linear));
export material Hero_MDL_Extra(*) = OmniPBR::OmniPBR(
    reflection_roughness_constant: float(0.62),
    reflection_roughness_texture_influence: 0.f);
export material Hero_MDL(*)
 = OmniPBR::OmniPBR(
    diffuse_color_constant: color(0.2f, 0.2f, 0.2f),
    diffuse_texture: texture_2d("./mdl_mtlx_tex/hero.<UDIM>.ppm" /* tag 1 */, ::tex::gamma_srgb),
    reflection_roughness_constant: 0.35f,
    reflection_roughness_texture_influence: 0.f,
    metallic_constant: 0.25f,
    metallic_texture_influence: 0.f,
    bump_factor: 1.f);
)";
    }
    const auto mtlx_file = dir / "sample.mtlx";
    {
        std::ofstream xf(mtlx_file);
        xf << R"(<?xml version="1.0"?>
<materialx version="1.39" colorspace="lin_rec709">
  <geompropvalue name="st" type="vector2">
    <input name="geomprop" type="string" value="st" />
  </geompropvalue>
  <image name="BaseCol" type="color3">
    <input name="file" type="filename" colorspace="srgb_tx" value="./mdl_mtlx_tex/hero.<UDIM>.ppm" />
    <input name="texcoord" type="vector2" nodename="st" />
  </image>
  <colorcorrect name="CC" type="color3">
    <input name="in" type="color3" nodename="BaseCol" />
    <input name="contrast" type="float" value="1.2" />
    <input name="gamma" type="float" value="1.5" />
  </colorcorrect>
  <extract name="Ch0" type="float">
    <input name="in" type="color3" nodename="CC" />
  </extract>
  <invert name="Inv0" type="float">
    <input name="in" type="float" nodename="Ch0" />
  </invert>
  <combine3 name="NVec" type="vector3">
    <input name="in1" type="float" nodename="Ch0" />
    <input name="in2" type="float" nodename="Inv0" />
    <input name="in3" type="float" value="1.0" />
  </combine3>
  <normalmap name="NMap" type="vector3">
    <input name="in" type="vector3" nodename="NVec" />
  </normalmap>
  <ramp4 name="R4" type="float">
    <input name="texcoord" type="vector2" nodename="st" />
    <input name="valuebl" type="float" value="0.2" />
    <input name="valuebr" type="float" value="0.4" />
    <input name="valuetl" type="float" value="0.6" />
    <input name="valuetr" type="float" value="0.8" />
  </ramp4>
  <remap name="Rem" type="color3">
    <input name="in" type="color3" nodename="BaseCol" />
    <input name="inlow" type="color3" value="0.1, 0.1, 0.1" />
    <input name="outhigh" type="color3" value="2, 2, 2" />
  </remap>
  <extract name="Sss" type="float">
    <input name="in" type="color3" nodename="Rem" />
  </extract>
  <multiply name="ScaleRoughness" type="float">
    <input name="in1" type="float" nodename="R4" />
    <input name="in2" type="float" value="0.5" />
  </multiply>
  <constant name="Opacity" type="float">
    <input name="value" type="float" value="0.75" />
  </constant>
  <open_pbr_surface name="Surf" type="surfaceshader">
    <input name="geometry_opacity" type="float" nodename="Opacity" />
    <input name="base_color" type="color3" nodename="CC" />
    <input name="emission_luminance" type="float" value="3" />
    <input name="specular_roughness" type="float" nodename="ScaleRoughness" />
    <input name="subsurface_weight" type="float" nodename="Sss" />
    <input name="subsurface_color" type="color3" value="0.3, 0.5, 0.7" />
    <input name="geometry_normal" type="vector3" nodename="NMap" />
  </open_pbr_surface>
  <surfacematerial name="MtlxMat" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="Surf" />
  </surfacematerial>
</materialx>
)";
    }
    const auto usda_file = dir / "mdl_mtlx_stage.usda";
    {
        std::ofstream f(usda_file);
        f << R"usd(#usda 1.0
(defaultPrim = "Stage")
def Material "DefaultTextures" {
    asset inputs:unassigned
    token outputs:mdl:surface.connect = </DefaultTextures/Surface.outputs:out>
    def Shader "Surface" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @./Hero_MDL.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "Textured"
        asset inputs:reflectionroughness_texture
        asset inputs:metallic_texture.connect = </DefaultTextures.inputs:unassigned>
        asset inputs:normalmap_texture
        token outputs:out
    }
}
def Material "OverriddenTextures" {
    asset inputs:map = @./mdl_mtlx_tex/hero.1001.ppm@
    token outputs:mdl:surface.connect = </OverriddenTextures/Surface.outputs:out>
    def Shader "Surface" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @./Hero_MDL.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "Textured"
        asset inputs:reflectionroughness_texture.connect = </OverriddenTextures.inputs:map>
        float inputs:metallic_texture_influence = 0
        asset inputs:normalmap_texture = @@
        token outputs:out
    }
}
def Material "SecondPreset" {
    token outputs:mdl:surface.connect = </SecondPreset/MdlShader.outputs:out>
    def Shader "MdlShader" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @./Hero_MDL.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "Hero_MDL_Extra(float,float)"
        token outputs:out
    }
}
def Material "MdlMat" {
    token outputs:mdl:surface.connect = </MdlMat/MdlShader.outputs:out>
    token outputs:surface.connect = </MdlMat/Preview.outputs:surface>
    def Shader "MdlShader" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @./Hero_MDL.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "Hero_MDL"
        float inputs:reflection_roughness_constant
        token outputs:out
    }
    def Shader "Preview" {
        uniform token info:id = "UsdPreviewSurface"
        color3f inputs:diffuseColor = (0.1, 0.1, 0.1)
        token outputs:surface
    }
}
def Material "GlassMat" {
    token outputs:mdl:surface.connect = </GlassMat/GlassShader.outputs:out>
    def Shader "GlassShader" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @OmniGlass.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "OmniGlass"
        float inputs:glass_ior = 1.52
        bool inputs:thin_walled = 1
        asset inputs:glass_color_texture = @./mdl_mtlx_tex/hero.1001.ppm@ (colorSpace = "RAW")
        asset inputs:reflection_color_texture = @./mdl_mtlx_tex/hero.1001.ppm@ (colorSpace = "sRGB")
        token outputs:out
    }
}
def Material "MtlxMat" (prepend references = @./sample.mtlx@) {
    over "NodeGraphs" {
        over "Opacity" {
            float inputs:value = 0.5
        }
    }
    over "Opacity" {
        float inputs:value = 0.25
    }
    over "Surf" {
        float inputs:coat_weight = 0.75
        float inputs:emission_luminance = 1
        bool inputs:geometry_thin_walled = true
        float inputs:transmission_weight = 0.25
        float inputs:transmission_weight.connect = </MtlxMat/Missing.outputs:out>
    }
}
def Material "InlineMaps" {
    token outputs:mtlx:surface.connect = </InlineMaps/Surface.outputs:out>
    def Shader "Surface" {
        uniform token info:id = "ND_open_pbr_surface_surfaceshader"
        color3f inputs:base_color.connect = </InlineMaps/Base.outputs:out>
        color3f inputs:emission_color.connect = </InlineMaps/Mask.outputs:out>
        float inputs:emission_luminance = 1
        token outputs:out
    }
    def Shader "Base" {
        uniform token info:id = "ND_image_color3"
        asset inputs:file = @./mdl_mtlx_tex/hero.1001.ppm@ (colorSpace = "sRGB")
        color3f outputs:out
    }
    def Shader "Mask" {
        uniform token info:id = "ND_image_color3"
        asset inputs:file = @./mdl_mtlx_tex/hero.1001.ppm@ (colorSpace = "raw")
        color3f outputs:out
    }
}
def Material "OtherMtlx" (
    prepend references = @./sample.mtlx@</MaterialX/Materials/MtlxMat>
) {
    float inputs:emission_luminance = 0.125
    bool inputs:geometry_thin_walled = false
    over "Surf" {
        bool inputs:geometry_thin_walled = true
    }
}
def Material "EnvMat" {
    token outputs:mdl:surface.connect = </EnvMat/EnvShader.outputs:out>
    def Shader "EnvShader" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @OmniProject_Environment.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "OmniProject_Environment_SuperResolution"
        asset inputs:skydome_map = @./mdl_mtlx_tex/hero.1001.ppm@
        float inputs:exposure = 1.0
        token outputs:out
    }
}
def Material "MdlBlendMat" {
    token outputs:mdl:surface.connect = </MdlBlendMat/Surf.outputs:out>
    def Shader "Surf" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
        color3f inputs:diffuse_color_constant = (0.1, 0.2, 0.9)
        color3f inputs:diffuse_color_constant.connect = </MdlBlendMat/Blend.outputs:color>
        token outputs:out
    }
    def NodeGraph "FileTex" {
        asset inputs:texture = @./mdl_mtlx_tex/hero.1001.ppm@
        color3f outputs:color.connect = </MdlBlendMat/FileTex/CC.outputs:out>
        def Shader "Tex" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @nvidia/core_definitions.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "file_texture(texture_2d,::base::mono_mode,float,float,float2,float2,float,bool,int,bool)"
            asset inputs:texture.connect = </MdlBlendMat/FileTex.inputs:texture>
            token outputs:out
        }
        def Shader "CC" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @nvidia/aux_definitions.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "construct_color(::base::texture_return)"
            token inputs:a.connect = </MdlBlendMat/FileTex/Tex.outputs:out>
            color3f outputs:out
        }
    }
    def Shader "TriTex" {
        uniform token info:implementationSource = "sourceAsset"
        uniform asset info:mdl:sourceAsset = @nvidia/core_definitions.mdl@
        uniform token info:mdl:sourceAsset:subIdentifier = "triplanar_file_texture"
        asset inputs:texture_1 = @./mdl_mtlx_tex/hero.1001.ppm@
        float inputs:blend_range = 0.5
        float2 inputs:scaling_1 = (0.01, 0.01)
        token outputs:out
    }
    def NodeGraph "Blend" {
        color3f inputs:color_1.connect = </MdlBlendMat/FileTex.outputs:color>
        color3f inputs:color_2.connect = </MdlBlendMat/TriTex.outputs:out>
        int inputs:mode = 2
        float inputs:weight = 0.6
        color3f outputs:color.connect = </MdlBlendMat/Blend/CC.outputs:out>
        def Shader "Op" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @nvidia/core_definitions.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "blend_colors(color,color,::base::color_layer_mode,float,bool)"
            color3f inputs:color_1.connect = </MdlBlendMat/Blend.inputs:color_1>
            color3f inputs:color_2.connect = </MdlBlendMat/Blend.inputs:color_2>
            int inputs:mode.connect = </MdlBlendMat/Blend.inputs:mode>
            float inputs:weight.connect = </MdlBlendMat/Blend.inputs:weight>
            token outputs:out
        }
        def Shader "CC" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @nvidia/aux_definitions.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "construct_color(::base::texture_return)"
            token inputs:a.connect = </MdlBlendMat/Blend/Op.outputs:out>
            color3f outputs:out
        }
    }
}
def Xform "Stage" {
    def Camera "Eye" {}
    def Mesh "M1" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </MdlMat>
    }
    def Mesh "M2" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(2,0,0), (3,0,0), (2,1,0)]
        rel material:binding = </GlassMat>
    }
    def Mesh "M3" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(4,0,0), (5,0,0), (4,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </MtlxMat>
    }
    def Mesh "Other" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(-6,0,0), (-5,0,0), (-6,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </OtherMtlx>
    }
    def Mesh "M4" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(6,0,0), (7,0,0), (6,1,0)]
        rel material:binding = </EnvMat>
    }
    def Mesh "M5" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(8,0,0), (9,0,0), (8,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </MdlBlendMat>
    }
    def Mesh "MDefaultTextures" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(10,0,0), (11,0,0), (10,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </DefaultTextures>
    }
    def Mesh "MOverriddenTextures" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(12,0,0), (13,0,0), (12,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </OverriddenTextures>
    }
    def Mesh "InlineMesh" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(14,0,0), (15,0,0), (14,1,0)]
        texCoord2f[] primvars:st = [(0,0), (1,0), (0,1)] (interpolation = "faceVarying")
        rel material:binding = </InlineMaps>
    }
    def Mesh "SecondPresetMesh" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(-2,0,0), (-1,0,0), (-2,1,0)]
        rel material:binding = </SecondPreset>
    }
}
)usd";
        expect(f.good(), "failed to write mdl/mtlx stage fixture");
    }
    UsdSceneSession session;
    UsdLoadOptions opts;
    opts.strict = true;
    const auto res = session.load_usd_file(usda_file, opts);
    for (const auto &d : res.diagnostics) { std::cout << "  diag: " << d << "\n"; }
    expect(res.ok && res.stats.unknown_shader_ids.empty() && res.stats.emitted_images >= 1u,
           "MDL wrapper + OmniGlass + referenced .mtlx must load under strict mode");
    const auto glass_id = session.find_material("/GlassMat");
    expect(glass_id.has_value(), "missing OmniGlass material");
    const auto &gshader = session.snapshot().materials.at(*glass_id).shader;
    bool found_glass_pbr = false;
    for (const auto &n : gshader.nodes()) {
        if (n.type == psycles::compiler::node_type::principled_bsdf) {
            const float tw = std::get<float>(n.inputs.at("TransmissionWeight").value->value);
            const float ior = std::get<float>(n.inputs.at("IOR").value->value);
            const bool thin = std::get<bool>(n.inputs.at("ThinWall").value->value);
            found_glass_pbr = (tw == 1.0f && std::abs(ior - 1.52f) < 1e-4f && thin);
        }
    }
    expect(found_glass_pbr, "OmniGlass must lower to transmissive thin-walled Principled BSDF");
    const auto *gp = gshader.find(gshader.root(psycles::scene::ShaderDomain::surface)->node);
    const auto glass_color_id = [&](const char *socket, const char *color_space) {
        const auto &source = gp->inputs.at(socket).source;
        expect(source.has_value(), "glass color map connection missing");
        const auto *tex = gshader.find(source->node);
        expect(tex && tex->type == psycles::compiler::node_type::image_texture &&
                   std::get<std::string>(tex->properties.at("ColorSpace").value) == color_space,
               "MDL asset colorSpace metadata did not reach image sampling");
        return std::get<std::uint64_t>(tex->properties.at("Image").value);
    };
    expect(glass_color_id("TransmissionTint", "Non-Color") !=
               glass_color_id("SpecularTint", "sRGB"),
           "raw and sRGB references to a shared texture must retain separate decode identities");
    const auto preset_roughness = [&](const UsdSceneSession &source, const char *name) {
        const auto id = source.find_material(name);
        expect(id.has_value(), "missing preset in multi-export MDL file");
        const auto &graph = source.snapshot().materials.at(*id).shader;
        const auto *shader = graph.find(graph.root(psycles::scene::ShaderDomain::surface)->node);
        return std::get<float>(shader->inputs.at("Roughness").value->value);
    };
    expect(std::abs(preset_roughness(session, "/MdlMat") - .35f) < 1.e-6f &&
               std::abs(preset_roughness(session, "/SecondPreset") - .62f) < 1.e-6f,
           "MDL export selection and cache must use the full subidentifier name");
    const auto check_maps = [&](const char *path, bool inherit) {
        const auto id = session.find_material(path);
        expect(id.has_value(), "MDL preset material missing");
        const auto &graph = session.snapshot().materials.at(*id).shader;
        const auto *pbr = graph.find(graph.root(psycles::scene::ShaderDomain::surface)->node);
        const auto &rough = pbr->inputs.at("Roughness").source;
        expect(rough.has_value() && rough->socket == "R", "roughness map lost its data channel");
        const auto *split = graph.find(rough->node);
        const auto &rgb = split->inputs.at("Color").source;
        expect(rgb.has_value(), "roughness map disconnected");
        const auto *map = graph.find(rgb->node);
        const auto tex = std::get<std::uint64_t>(map->properties.at("Image").value);
        const auto &image = session.snapshot().images.at(psycles::scene::ImageId{tex});
        expect(std::get<std::string>(map->properties.at("ColorSpace").value) == "Non-Color" &&
                   image.udim.has_value() == inherit, "preset UDIM or connected USD asset was ignored");
        if (inherit) {
            const auto &missing = image.udim->missing_value;
            expect(missing && missing->x == 0.f && missing->y == 0.f &&
                       missing->z == 0.f && missing->w == 0.f,
                   "missing MDL UV tiles must return zero in every channel");
        }
        const auto &metal = pbr->inputs.at("Metallic");
        expect(metal.source.has_value() == inherit, "MDL metallic map or explicit zero influence lost");
        if (!inherit) {
            expect(std::abs(std::get<float>(metal.value->value) - .25f) < 1.e-6f,
                   "zero texture influence did not select the authored constant");
        }
        const auto normal = pbr->inputs.find("Normal");
        expect((normal != pbr->inputs.end() && normal->second.source.has_value()) == inherit,
               "normal map default must survive an unvalued input but respect an explicit empty asset");
    };
    check_maps("/DefaultTextures", true);
    check_maps("/OverriddenTextures", false);
    // Surface values, generated Material interfaces and the cached XML
    // graph must remain independent across two references to one document.
    const auto check_mtlx = [&](const UsdSceneSession &source, const char *path,
                                bool first, float source_opacity) {
        const auto id = source.find_material(path);
        expect(id.has_value(), "missing referenced MaterialX binding");
        const auto &graph = source.snapshot().materials.at(*id).shader;
        const auto *surface = graph.find(graph.root(psycles::scene::ShaderDomain::surface)->node);
        const auto scalar = [&](const char *socket) {
            return std::get<float>(surface->inputs.at(socket).value->value);
        };
        expect(scalar("CoatWeight") == (first ? .75f : 0.f), "lost or leaked MaterialX coat override");
        expect(scalar("TransmissionWeight") == (first ? .25f : 0.f), "dangling source lost shader value");
        expect(scalar("EmissionStrength") == (first ? 3.f : .125f), "MaterialX interface must win");
        expect(std::get<bool>(surface->inputs.at("ThinWall").value->value) == first,
               "incorrect thin-wall override precedence");
        expect(surface->inputs.at("BaseColor").source.has_value(), "lost MaterialX graph connection");
        const auto alpha = surface->inputs.at("Alpha").source;
        expect(alpha.has_value(), "lost the connected opacity node");
        const auto &opacity = graph.find(alpha->node)->inputs.at("Value");
        expect(std::get<float>(opacity.value->value) == (first ? .5f : source_opacity),
               "only the NodeGraphs path can override upstream values");
    };
    check_mtlx(session, "/MtlxMat", true, .75f);
    check_mtlx(session, "/OtherMtlx", false, .75f);
    const auto inline_id = session.find_material("/InlineMaps");
    expect(inline_id.has_value(), "missing inline MaterialX material");
    const auto &maps = session.snapshot().materials.at(*inline_id).shader;
    const auto &pins = maps.find(maps.root(psycles::scene::ShaderDomain::surface)->node)->inputs;
    const auto input_image = [&](const char *pin, const char *encoding) {
        const auto &connection = pins.at(pin).source;
        expect(connection.has_value(), "inline MaterialX image not connected");
        const auto *image = maps.find(connection->node);
        expect(image && image->type == psycles::compiler::node_type::image_texture &&
                   std::get<std::string>(image->properties.at("ColorSpace").value) == encoding,
               "inline MaterialX file metadata lost");
        return std::get<std::uint64_t>(image->properties.at("Image").value);
    };
    expect(input_image("BaseColor", "sRGB") != input_image("EmissionColor", "Non-Color"),
           "raw and display colors must not share the same decode");
    const auto blend_id = session.find_material("/MdlBlendMat");
    expect(blend_id.has_value(), "missing MdlBlendMat material");
    if (compile_device != nullptr) {
        EngineConfig copts;
        copts.scheduler = psycles::platform::execution_policy(*compile_device).is_cpu()
                              ? PathScheduler::megakernel
                              : PathScheduler::wavefront_staged;
        Engine compiler_backend{
            luisa::compute::Device{compile_device->impl_shared()}, copts};
        const auto compiled = compiler_backend.compile_scene(session.snapshot());
        std::string diag;
        for (const auto &d : compiled.diagnostics) {
            diag += " [" + d.message + "]";
        }
        expect(compiled.ok() && compiled.scene != nullptr,
               "MDL/Mtlx SVM compilation failed:" + diag);
    }
    // Exercise the actual reload entry point, including parallel material
    // extraction, multiple MDL exports and per-binding USD overrides.
    UsdSceneSession reload;
    const auto cold = reload.load_usd_file(usda_file, opts);
    const auto warm = reload.load_usd_file(usda_file, opts);
    expect(cold.ok && warm.ok &&
               cold.stats.mdl.files_read == 1u &&
               cold.stats.mdl.documents_parsed == 3u &&
               warm.stats.mdl.documents_parsed == 0u &&
               warm.stats.mdl.documents_reused == 3u,
           "MDL reload should reuse all three presets from one source");
    expect(cold.stats.material_x.files_read == 1u &&
               cold.stats.material_x.documents_parsed == 1u &&
               warm.stats.material_x.documents_parsed == 0u &&
               warm.stats.material_x.documents_reused == 1u,
           "MaterialX reload must reuse the shared source graph");
    std::cout << "[PASS] USD reload reused " << warm.stats.mdl.documents_reused
              << " MDL presets and " << warm.stats.material_x.documents_reused
              << " MaterialX document\n";
    check_mtlx(reload, "/MtlxMat", true, .75f);
    check_mtlx(reload, "/OtherMtlx", false, .75f);

    // A failed replacement cannot evict the last successful import.
    UsdaStage incomplete;
    incomplete.root_prims.push_back(
        {.name = "Empty", .path = "/Empty", .type_name = "Mesh"});
    const auto rejected = reload.load_usda_stage(incomplete);
    expect(!rejected.ok && !rejected.diagnostics.empty(), "mesh without topology accepted");
    const auto recovered = reload.load_usd_file(usda_file, opts);
    expect(recovered.ok && recovered.stats.mdl.documents_reused == 3u &&
               recovered.stats.material_x.documents_reused == 1u,
           "an unsuccessful replacement evicted the shader archive");

    // Editors and asset synchronizers can preserve both size and timestamp.
    // A second import must read new documents even with identical metadata.
    const auto edit = [](const std::filesystem::path &path, std::string_view before,
                         std::string_view after) {
        const auto time = std::filesystem::last_write_time(path);
        const auto size = std::filesystem::file_size(path);
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        const std::string bytes{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
        const auto pos = bytes.find(before);
        expect(before.size() == after.size() && pos != std::string::npos,
               "shader fixture edit must preserve size");
        file.clear();
        file.seekp(static_cast<std::streamoff>(pos));
        file.write(after.data(), static_cast<std::streamsize>(after.size()));
        file.close();
        expect(file.good(), "shader fixture edit failed");
        std::filesystem::last_write_time(path, time);
        expect(std::filesystem::last_write_time(path) == time &&
                   std::filesystem::file_size(path) == size,
               "shader fixture metadata changed");
    };
    edit(mdl_file, "0.35f", "0.47f");
    const auto mdl_changed = reload.load_usd_file(usda_file, opts);
    expect(mdl_changed.ok && mdl_changed.stats.mdl.documents_parsed == 3u &&
               mdl_changed.stats.material_x.documents_reused == 1u,
           "only the changed MDL file should be reparsed");
    expect(std::abs(preset_roughness(reload, "/MdlMat") - .47f) < 1.e-6f &&
               std::abs(preset_roughness(session, "/MdlMat") - .35f) < 1.e-6f,
           "MDL source cache leaked across imports");
    edit(mtlx_file, R"(value="0.75")", R"(value="0.25")");
    const auto mtlx_changed = reload.load_usd_file(usda_file, opts);
    expect(mtlx_changed.ok && mtlx_changed.stats.mdl.documents_reused == 3u &&
               mtlx_changed.stats.material_x.documents_parsed == 1u,
           "only the changed MaterialX file should be reparsed");
    check_mtlx(reload, "/OtherMtlx", false, .25f);
    check_mtlx(reload, "/MtlxMat", true, .25f);
    check_mtlx(session, "/OtherMtlx", false, .75f);
    expect(reload.load_usda_stage(UsdaStage{}).ok, "empty text stage failed");
    const auto replaced = reload.load_usd_file(usda_file, opts);
    expect(replaced.ok && replaced.stats.mdl.documents_parsed == 3u &&
               replaced.stats.material_x.documents_parsed == 1u,
           "a successful replacement retained unreferenced shader documents");
    std::cout << "[PASS] Omniverse MDL wrappers, OmniGlass, and referenced MaterialX .mtlx\n";
}

void check_banked_svm_geometry_buffers(
    const std::filesystem::path &dir,
    luisa::compute::Device &device) {
    const auto tex_path = dir / "banked_tex.ppm";
    {
        std::ofstream pf(tex_path, std::ios::binary);
        pf << "P6\n2 2\n255\n"
           << "\xff\x30\x20\x20\xff\x40"
           << "\x30\x40\xff\xf0\xe0\x40";
        expect(pf.good(), "failed to write banked_tex.ppm");
    }
    const auto usda_path = dir / "banked_svm.usda";
    {
        std::ofstream f(usda_path);
        f << R"usd(#usda 1.0
(
    defaultPrim = "Stage"
    upAxis = "Y"
    metersPerUnit = 1.0
)
def Xform "Stage" {
    def Camera "Eye" {
        float focalLength = 24.0
        float horizontalAperture = 24.0
        float verticalAperture = 24.0
        double3 xformOp:translate = (0, 0, 4.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def DomeLight "Sky" {
        color3f inputs:color = (0.7, 0.75, 0.8)
        float inputs:intensity = 1.2
    }
    def Material "MatA" {
        token outputs:surface.connect = </Stage/MatA/Surf.outputs:surface>
        def Shader "Surf" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Stage/MatA/Tex.outputs:rgb>
            float inputs:roughness.connect = </Stage/MatA/Rough.outputs:result>
            normal3f inputs:normal.connect = </Stage/MatA/Tex.outputs:rgb>
            token outputs:surface
        }
        def Shader "St" {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "Rough" {
            uniform token info:id = "UsdPrimvarReader_float"
            token inputs:varname = "rough"
            float outputs:result
        }
        def Shader "Tex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./banked_tex.ppm@
            token inputs:sourceColorSpace = "raw"
            float2 inputs:st.connect = </Stage/MatA/St.outputs:result>
            float3 outputs:rgb
        }
    }
    def Material "MatB" {
        token outputs:surface.connect = </Stage/MatB/Surf.outputs:surface>
        def Shader "Surf" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Stage/MatB/Tint.outputs:result>
            float inputs:roughness.connect = </Stage/MatB/Rough.outputs:result>
            token outputs:surface
        }
        def Shader "Tint" {
            uniform token info:id = "UsdPrimvarReader_float3"
            token inputs:varname = "tint"
            float3 outputs:result
        }
        def Shader "Rough" {
            uniform token info:id = "UsdPrimvarReader_float"
            token inputs:varname = "rough"
            float outputs:result
        }
    }
    def Mesh "GridA" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        rel material:binding = </Stage/MatA>
)usd";
        // Emit two 4x4 grids (16 quads = 32 triangles, 96 corners each) so every
        // SVM geometry table exceeds 96 bytes and splits into multiple banks.
        auto emit_grid = [&](float x_off, bool with_uv_tint) {
            f << "        int[] faceVertexCounts = [";
            for (int i = 0; i < 16; ++i) { f << (i ? ",4" : "4"); }
            f << "]\n        int[] faceVertexIndices = [";
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    const int i0 = r * 5 + c;
                    const int i1 = i0 + 1;
                    const int i2 = i0 + 6;
                    const int i3 = i0 + 5;
                    f << ((r || c) ? "," : "") << i0 << "," << i1 << "," << i2 << "," << i3;
                }
            }
            f << "]\n        point3f[] points = [";
            for (int r = 0; r < 5; ++r) {
                for (int c = 0; c < 5; ++c) {
                    const float px = x_off + static_cast<float>(c) * 0.35f;
                    const float py = -0.7f + static_cast<float>(r) * 0.35f;
                    const float pz = ((r + c) & 1) ? 0.08f : -0.08f;
                    f << ((r || c) ? ",(" : "(") << px << "," << py << "," << pz << ")";
                }
            }
            f << "]\n        normal3f[] primvars:normals = [";
            for (int k = 0; k < 64; ++k) {
                const float nx = (k & 1) ? 0.15f : -0.15f;
                f << (k ? ",(" : "(") << nx << ",0.1,0.98)";
            }
            f << "] (interpolation = \"faceVarying\")\n        float[] primvars:rough = [";
            for (int k = 0; k < 64; ++k) {
                f << (k ? "," : "") << (0.2f + 0.01f * static_cast<float>(k % 17));
            }
            f << "] (interpolation = \"faceVarying\")\n";
            if (with_uv_tint) {
                f << "        texCoord2f[] primvars:st = [";
                for (int k = 0; k < 64; ++k) {
                    f << (k ? ",(" : "(")
                      << static_cast<float>(k % 4) * 0.3f << ","
                      << static_cast<float>((k / 4) % 4) * 0.3f << ")";
                }
                f << "] (interpolation = \"faceVarying\")\n";
            } else {
                f << "        float3[] primvars:tint = [";
                for (int k = 0; k < 64; ++k) {
                    f << (k ? ",(" : "(")
                      << 0.25f + 0.01f * static_cast<float>(k % 16) << ",0.55,0.85)";
                }
                f << "] (interpolation = \"faceVarying\")\n";
            }
            f << "    }\n";
        };
        emit_grid(-1.5f, true);
        f << R"usd(    def Mesh "GridB" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        rel material:binding = </Stage/MatB>
)usd";
        emit_grid(0.1f, false);
        f << "}\n";
        expect(f.good(), "failed to write banked_svm.usda");
    }

    UsdSceneSession usd;
    UsdLoadOptions load_opts;
    load_opts.merge_static_meshes = false;
    load_opts.camera_name = "Eye";
    load_opts.subdiv_level = 0;
    const auto loaded = usd.load_usd_file(usda_path, load_opts);
    expect(loaded.ok, "check_banked_svm_geometry_buffers USD load failed");

    EngineConfig opts;
    opts.scheduler = psycles::platform::execution_policy(device).is_cpu()
                         ? PathScheduler::megakernel
                         : PathScheduler::wavefront_staged;
    RenderSettings settings{
        .full_extent = {.width = 32u, .height = 32u},
        .seed = 23u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};

    const auto render_with_limit = [&](const char *limit_override) {
        struct EnvGuard {
            std::optional<std::string> prev;
            EnvGuard(const char *val) {
                if (const char *cur = std::getenv("PSYCLES_INSTANCE_BUFFER_LIMIT_BYTES")) {
                    prev = cur;
                }
                set(val);
            }
            ~EnvGuard() { set(prev ? prev->c_str() : nullptr); }
            static void set(const char *val) {
#ifdef _WIN32
                static_cast<void>(::_putenv_s("PSYCLES_INSTANCE_BUFFER_LIMIT_BYTES", val ? val : ""));
#else
                if (val && val[0]) { static_cast<void>(::setenv("PSYCLES_INSTANCE_BUFFER_LIMIT_BYTES", val, 1)); }
                else { static_cast<void>(::unsetenv("PSYCLES_INSTANCE_BUFFER_LIMIT_BYTES")); }
#endif
            }
        } guard{limit_override};

        Engine backend{luisa::compute::Device{device.impl_shared()}, opts};
        const auto compiled = backend.compile_scene(usd.snapshot());
        expect(compiled.ok() && compiled.scene != nullptr,
               "check_banked_svm_geometry_buffers compile failed");
        auto session = backend.create_session(*compiled.scene, settings);
        expect(session != nullptr, "check_banked_svm_geometry_buffers session failed");
        return render_frame(*session, settings, 4u);
    };

    const auto single_bank = render_with_limit(nullptr);
    const auto multi_bank = render_with_limit("96");
    const double diff = rgb_max_abs_diff(single_bank, multi_bank);
    expect(mean_lum(single_bank) > 0.01 && diff <= 1.0e-5,
           "Banked SVM geometry parity mismatch: mean_lum=" +
               std::to_string(mean_lum(single_bank)) + " max_abs_diff=" + std::to_string(diff));
    std::cout << "[PASS] check_banked_svm_geometry_buffers: max_abs_diff=" << diff << "\n";
}

void check_omniverse_ray_visibility_primvars(
    const std::filesystem::path &dir,
    luisa::compute::Device &device) {
    const auto usda_path = dir / "omniverse_ray_vis.usda";
    {
        std::ofstream f(usda_path);
        f << R"usd(#usda 1.0
(
    defaultPrim = "Stage"
    upAxis = "Y"
    metersPerUnit = 1.0
)
def Xform "Stage" {
    def Camera "Eye" {
        float focalLength = 50.0
        float horizontalAperture = 20.0
        float verticalAperture = 20.0
        double3 xformOp:translate = (0, 0, 3.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def SphereLight "KeyBulb" {
        float inputs:radius = 0.2
        float inputs:intensity = 150.0
        color3f inputs:color = (1.0, 0.9, 0.8)
        bool inputs:normalize = false
        double3 xformOp:translate = (0, 3.0, 2.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Mesh "Receiver" {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-0.8, -0.8, 0.0), (0.8, -0.8, 0.0), (0.8, 0.8, 0.0), (-0.8, 0.8, 0.0)]
    }
    def Xform "ShadowRoot" {
        bool primvars:doNotCastShadows = 1
        def Mesh "ChildInherit" {
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0, 1, 2, 3]
            point3f[] points = [(-4.0, 1.5, -4.0), (4.0, 1.5, -4.0), (4.0, 1.5, 4.0), (-4.0, 1.5, 4.0)]
        }
        def Mesh "ChildOverride" {
            bool primvars:doNotCastShadows = 0
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0, 1, 2, 3]
            point3f[] points = [(9.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 1.0, 0.0), (9.0, 1.0, 0.0)]
        }
    }
    def Mesh "InvisibleSec" {
        bool primvars:invisibleToSecondaryRays = 1
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(12.0, 0.0, 0.0), (13.0, 0.0, 0.0), (13.0, 1.0, 0.0), (12.0, 1.0, 0.0)]
    }
}
)usd";
        expect(f.good(), "failed to write omniverse_ray_vis.usda");
    }

    UsdSceneSession usd;
    UsdLoadOptions load_opts;
    load_opts.merge_static_meshes = false;
    load_opts.camera_name = "Eye";
    load_opts.subdiv_level = 0;
    expect(usd.load_usd_file(usda_path, load_opts).ok, "omniverse_ray_vis USD load failed");

    const auto &snap = usd.snapshot();
    const auto inherit_iid = usd.find_instance("/Stage/ShadowRoot/ChildInherit");
    const auto override_iid = usd.find_instance("/Stage/ShadowRoot/ChildOverride");
    const auto invis_sec_iid = usd.find_instance("/Stage/InvisibleSec");
    expect(inherit_iid.has_value() && override_iid.has_value() && invis_sec_iid.has_value(),
           "omniverse_ray_vis missing expected instances");

    using RV = psycles::scene::RayVisibility;
    const auto cam_bit = psycles::scene::visibility_bit(RV::camera);
    const auto diff_bit = psycles::scene::visibility_bit(RV::diffuse);
    const auto gloss_bit = psycles::scene::visibility_bit(RV::glossy);
    const auto trans_bit = psycles::scene::visibility_bit(RV::transmission);
    const auto vol_bit = psycles::scene::visibility_bit(RV::volume_scatter);
    const auto sh_bit = psycles::scene::visibility_bit(RV::shadow);

    const auto inherit_mask = snap.instances.at(*inherit_iid).visibility_mask;
    expect((inherit_mask & sh_bit) == 0u && (inherit_mask & cam_bit) != 0u &&
               (inherit_mask & (diff_bit | gloss_bit | trans_bit | vol_bit)) ==
                   (diff_bit | gloss_bit | trans_bit | vol_bit),
           "inherited primvars:doNotCastShadows=1 must clear only shadow ray visibility");

    const auto override_mask = snap.instances.at(*override_iid).visibility_mask;
    expect((override_mask & sh_bit) != 0u,
           "child primvars:doNotCastShadows=0 must restore shadow ray visibility");

    const auto invis_mask = snap.instances.at(*invis_sec_iid).visibility_mask;
    expect((invis_mask & (diff_bit | gloss_bit | trans_bit | vol_bit)) == 0u &&
               (invis_mask & (cam_bit | sh_bit)) == (cam_bit | sh_bit),
           "primvars:invisibleToSecondaryRays=1 must clear secondary rays and preserve camera+shadow");

    EngineConfig opts;
    opts.scheduler = psycles::platform::execution_policy(device).is_cpu()
                         ? PathScheduler::megakernel
                         : PathScheduler::wavefront_staged;
    Engine backend{luisa::compute::Device{device.impl_shared()}, opts};
    const auto compiled = backend.compile_scene(snap);
    expect(compiled.ok() && compiled.scene != nullptr,
           "check_omniverse_ray_visibility_primvars compile failed");
    RenderSettings settings{
        .full_extent = {.width = 32u, .height = 32u},
        .seed = 29u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
    auto session = backend.create_session(*compiled.scene, settings);
    expect(session != nullptr, "check_omniverse_ray_visibility_primvars session failed");
    const auto frame = render_frame(*session, settings, 4u);
    const double lum = mean_lum(frame);
    expect(lum > 0.05,
           "shadow ray must pass through doNotCastShadows=1 pane onto Receiver; lum=" +
               std::to_string(lum));
    std::cout << "[PASS] check_omniverse_ray_visibility_primvars: lum=" << lum << "\n";
}

void check_mdl_overloaded_subid_and_unmerged_st(
    const std::filesystem::path &dir,
    luisa::compute::Device *device) {
    if (device == nullptr) {
        return;
    }
    const auto tex_dir = dir / "mdl_overload_tex";
    std::filesystem::create_directories(tex_dir);
    {
        std::ofstream pf(tex_dir / "split_rb.ppm", std::ios::binary);
        const std::array<std::uint8_t, 6> rgb{
            0xff, 0x00, 0x00, 0x00, 0x00, 0xff};
        pf << "P6\n2 1\n255\n";
        pf.write(reinterpret_cast<const char *>(rgb.data()),
                 static_cast<std::streamsize>(rgb.size()));
        expect(pf.good(), "failed to write split_rb.ppm");
    }
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    {
        std::ofstream tf(tex_dir / "white_alpha0.tga", std::ios::binary);
        const std::array<std::uint8_t, 22> tga{
            0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 32, 0,
            0xff, 0xff, 0xff, 0x00};
        tf.write(reinterpret_cast<const char *>(tga.data()),
                 static_cast<std::streamsize>(tga.size()));
        expect(tf.good(), "failed to write white_alpha0.tga");
    }
#endif
    const auto usda = dir / "mdl_overload_and_unmerged_st.usda";
    {
        std::ofstream f(usda);
        f << R"usd(#usda 1.0
(
    defaultPrim = "Stage"
    upAxis = "Y"
    metersPerUnit = 1.0
)
def Xform "Stage" {
    def Camera "Eye" {
        float focalLength = 35
        float horizontalAperture = 54
        float verticalAperture = 18
        double3 xformOp:translate = (0, 0, 5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def DomeLight "Sky" {
        float inputs:intensity = 1.0
        color3f inputs:color = (1.0, 1.0, 1.0)
    }
    def Material "MatMdlOverload" {
        token outputs:mdl:surface.connect = </Stage/MatMdlOverload/Mdl.outputs:out>
        token outputs:surface.connect = </Stage/MatMdlOverload/Decoy.outputs:surface>
        def Shader "Mdl" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR(color,texture_2d,float)"
            color3f inputs:diffuse_color_constant = (0.9, 0.05, 0.05)
            float inputs:reflection_roughness_constant = 0.9
            token outputs:out
        }
        def Shader "Decoy" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.05, 0.9, 0.05)
            token outputs:surface
        }
    }
    def Material "MatUnmergedUv" {
        token outputs:surface.connect = </Stage/MatUnmergedUv/Surface.outputs:surface>
        def Shader "StReader" {
            uniform token info:id = "UsdPrimvarReader_float2"
            string inputs:varname = "st"
            float2 outputs:result
        }
        def Shader "SplitTex" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./mdl_overload_tex/split_rb.ppm@
            token inputs:wrapS = "clamp"
            token inputs:wrapT = "clamp"
            float2 inputs:st.connect = </Stage/MatUnmergedUv/StReader.outputs:result>
            float3 outputs:rgb
        }
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor.connect = </Stage/MatUnmergedUv/SplitTex.outputs:rgb>
            float inputs:roughness = 0.9
            token outputs:surface
        }
    }
    def Material "MatBlueBack" {
        token outputs:surface.connect = </Stage/MatBlueBack/Surface.outputs:surface>
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.05, 0.05, 0.9)
            float inputs:roughness = 0.9
            token outputs:surface
        }
    }
    def Material "MatOpacityAlphaInt" {
        token outputs:mdl:surface.connect = </Stage/MatOpacityAlphaInt/Mdl.outputs:out>
        def Shader "Mdl" {
            uniform token info:implementationSource = "sourceAsset"
            uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
            uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR(color,texture_2d,float)"
            color3f inputs:diffuse_color_constant = (0.05, 0.9, 0.05)
            bool inputs:enable_opacity = 1
            bool inputs:enable_opacity_texture = 1
            int inputs:opacity_mode = 0
            asset inputs:opacity_texture = @./mdl_overload_tex/white_alpha0.tga@
            token outputs:out
        }
    }
    def Mesh "LeftQuad" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-3.4, -0.8, 0), (-1.4, -0.8, 0), (-1.4, 0.8, 0), (-3.4, 0.8, 0)]
        rel material:binding = </Stage/MatMdlOverload>
    }
    def Mesh "MidBack" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-1.0, -0.8, 0), (1.0, -0.8, 0), (1.0, 0.8, 0), (-1.0, 0.8, 0)]
        rel material:binding = </Stage/MatBlueBack>
    }
    def Mesh "MidOpacityCard" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(-1.0, -0.8, 0.4), (1.0, -0.8, 0.4), (1.0, 0.8, 0.4), (-1.0, 0.8, 0.4)]
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)] (interpolation = "faceVarying")
        rel material:binding = </Stage/MatOpacityAlphaInt>
    }
    def Mesh "RightQuad" (prepend apiSchemas = ["MaterialBindingAPI"]) {
        uniform token subdivisionScheme = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(1.4, -0.8, 0), (3.4, -0.8, 0), (3.4, 0.8, 0), (1.4, 0.8, 0)]
        texCoord2f[] primvars:st = [(0.1, 0.5), (0.9, 0.5), (0.9, 0.5), (0.1, 0.5)] (interpolation = "faceVarying")
        int[] primvars:st:indices = [0, 1, 2, 3]
        rel material:binding = </Stage/MatUnmergedUv>
    }
}
)usd";
        expect(f.good(), "failed to write mdl_overload_and_unmerged_st.usda");
    }

    UsdSceneSession usd;
    UsdLoadOptions opts;
    opts.camera_name = "Eye";
    opts.merge_static_meshes = false;
    opts.texture_limit = 0u;
    const auto loaded = usd.load_usd_file(usda, opts);
    expect(loaded.ok, "mdl_overload_and_unmerged_st stage load failed");

    EngineConfig ropts;
    ropts.scheduler = psycles::platform::execution_policy(*device).is_cpu()
                          ? PathScheduler::megakernel
                          : PathScheduler::wavefront_staged;
    Engine renderer{
        luisa::compute::Device{device->impl_shared()}, ropts};
    const auto compiled = renderer.compile_scene(usd.snapshot());
    std::string diag;
    for (const auto &d : compiled.diagnostics) {
        diag += " [" + d.message + "]";
    }
    expect(compiled.ok() && compiled.scene != nullptr,
           "mdl_overload_and_unmerged_st compile failed:" + diag);

    RenderSettings rset{
        .full_extent = {.width = 96u, .height = 32u},
        .seed = 7u,
        .passes = {PassRequest{.kind = PassKind::combined, .name = "Combined", .channels = 4u}}};
    auto session = renderer.create_session(*compiled.scene, rset);
    expect(session != nullptr, "mdl_overload_and_unmerged_st create_session failed");
    const auto frame = render_frame(*session, rset, 8u);

    const auto sample_rgb = [&](std::uint32_t px, std::uint32_t py) {
        const std::size_t idx = (static_cast<std::size_t>(py) * 96u + px) * 4u;
        return std::array<float, 3>{frame[idx + 0u], frame[idx + 1u], frame[idx + 2u]};
    };
    const auto left_mdl = sample_rgb(18u, 16u);
    expect(left_mdl[0] > 0.35f && left_mdl[1] < 0.15f,
           "Overloaded OmniPBR(...) subIdentifier fell back to green UsdPreviewSurface decoy: rgb=(" +
               std::to_string(left_mdl[0]) + "," + std::to_string(left_mdl[1]) + "," +
               std::to_string(left_mdl[2]) + ")");
    const auto right_u_lo = sample_rgb(68u, 16u);
    const auto right_u_hi = sample_rgb(88u, 16u);
    expect(right_u_lo[0] > 0.35f && right_u_lo[2] < 0.15f &&
               right_u_hi[2] > 0.35f && right_u_hi[0] < 0.15f,
           "Unmerged faceVarying primvars:st collapsed UVs: left=(" +
               std::to_string(right_u_lo[0]) + "," + std::to_string(right_u_lo[2]) + "), right=(" +
               std::to_string(right_u_hi[0]) + "," + std::to_string(right_u_hi[2]) + ")");
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    const auto mid_alpha = sample_rgb(48u, 16u);
    expect(mid_alpha[2] > 0.35f && mid_alpha[1] < 0.15f,
           "Integer opacity_mode=0 (mono_alpha) rendered opaque green instead of transparent: rgb=(" +
               std::to_string(mid_alpha[0]) + "," + std::to_string(mid_alpha[1]) + "," +
               std::to_string(mid_alpha[2]) + ")");
#endif
    std::cout << "[PASS] check_mdl_overloaded_subid_and_unmerged_st\n";

    // Keep the old st test intact. Select an independent reversed chart,
    // so a fallback to st or a zero attribute is visible in the render.
    const auto named_path = dir / "named_uv.usda";
    {
        std::ofstream file(named_path);
        file << R"usd(#usda 1.0
(
    defaultPrim = "Stage"
    metersPerUnit = 1.0
    subLayers = [@./mdl_overload_and_unmerged_st.usda@]
)
over "Stage" {
    over "MatUnmergedUv" {
        over "StReader" {
            string inputs:varname = "detail"
        }
    }
    over "RightQuad" {
        texCoord2f[] primvars:detail = [(0.1, 0.5), (0.9, 0.5)] (interpolation = "faceVarying")
        int[] primvars:detail:indices = [1, 0, 0, 1]
        texCoord2f[] primvars:extra = [(0,1), (0,0), (1,1), (1,0)] (interpolation = "vertex")
    }
}
)usd";
    }
    UsdSceneSession named;
    auto merged = opts;
    merged.merge_static_meshes = true;
    expect(named.load_usd_file(named_path, merged).ok, "could not import a named USD UV set");
    bool found_detail = false;
    for (const auto &[id, mesh] : named.snapshot().geometries) {
        expect(!mesh.uv_layers.contains("extra"), "copied an unreferenced UV layer");
        if (mesh.uv_layers.contains("detail")) {
            found_detail = true;
            expect(mesh.uv_layers.at("detail").values.size() == mesh.triangles.size() * 3u &&
                       mesh.uv_layers.contains("st"), "merge lost the alignment of named UVs");
        }
    }
    expect(found_detail, "missing explicitly requested UV primvar");
    const auto named_scene = renderer.compile_scene(named.snapshot());
    expect(named_scene.ok() && named_scene.scene, "named UV scene compile failed");
    auto named_session = renderer.create_session(*named_scene.scene, rset);
    expect(named_session != nullptr, "named UV create_session failed");
    const auto pixels = render_frame(*named_session, rset, 8u);
    const auto lo = (16u * 96u + 68u) * 4u;
    const auto hi = (16u * 96u + 88u) * 4u;
    expect(pixels[lo + 2u] > .35f && pixels[lo] < .15f &&
               pixels[hi] > .35f && pixels[hi + 2u] < .15f,
           "material sampled the default set instead of its own indexed chart");
    std::cout << "[PASS] material_named_uv\n";
}
#endif

} // namespace psycles::test_support::usd_import
