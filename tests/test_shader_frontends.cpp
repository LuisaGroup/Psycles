#include <psycles/bridge/blender/cycles/shader_frontend.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/svm/compiler.h>
#include <psycles/compiler/svm/scene.h>
#include <psycles/compiler/graph/direct_material_builder.h>
#include <psycles/compiler/graph/shader_frontend.h>
#include <psycles/compiler/graph/shader_program.h>
#include <psycles/compiler/graph/usd_material_frontend.h>

#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

void expect(bool cond, const std::string &msg) {
    if (!cond) {
        std::cerr << "test_shader_frontends FAIL: " << msg << std::endl;
        throw std::runtime_error{msg};
    }
}

void compile_to_svm(const psycles::scene::MaterialDesc &mat) {
    const psycles::compiler::ShaderCompiler compiler{
        psycles::compiler::make_core_node_registry()};
    const auto compiled = compiler.compile(mat.shader);
    expect(compiled.ok(),
           "ShaderCompiler failed for material '" + mat.name + "'");
    const std::array units{
        psycles::compiler::svm::ShaderTableCompileUnit{
            .shader_index = 0u,
            .shader = compiled.program.get(),
            .context =
                {.background = false,
                 .displacement_method = mat.displacement_method,
                 .enable_texture_derivatives = false},
            .kernel = {.name = mat.name}}};
    const auto table = psycles::compiler::svm::compile_shader_table(units);
    expect(table.table.valid,
           "SVM compilation failed for '" + mat.name + "': " +
               table.table.diagnostic);
}

}// namespace

int main() {
    using namespace psycles::compiler;
    using namespace psycles::scene;
    using psycles::Vec2f;
    using psycles::Vec3f;

    // 1. Default registry includes DirectMaterialBuilder and UsdMaterialFrontend,
    //    and accepts CyclesShaderFrontend registration without coupling contract/.
    auto &reg = default_shader_frontend_registry();
    expect(reg.find("direct") != nullptr, "missing 'direct' frontend");
    expect(reg.find("usd") != nullptr, "missing 'usd' frontend");

    static_cast<void>(
        reg.register_frontend(std::make_shared<psycles::adapter::blender::CyclesShaderFrontend>()));
    expect(reg.find("cycles") != nullptr, "missing registered 'cycles' frontend");

    // 2. DirectMaterialBuilder variants compile cleanly through core nodes & SVM.
    const DirectMaterialBuilder dmb;
    const auto pbr = dmb.build_pbr({
        .name = "TexturedPbr",
        .base_color = {0.7f, 0.2f, 0.2f},
        .metallic = 0.25f,
        .roughness = 0.3f,
        .base_color_image = ImageId{1u},
        .roughness_image = ImageId{2u},
        .normal_image = ImageId{3u}});
    const auto disp = dmb.build_dispersive_glass({
        .name = "CrownGlass",
        .color = {0.98f, 0.99f, 1.0f},
        .roughness = 0.02f,
        .ior = 1.52f,
        .abbe_number = 28.0f});
    expect(disp.dispersion_abbe == 28.0f, "dispersive glass Abbe mismatch");
    const auto cond = dmb.build_conductor({
        .name = "GoldNk",
        .use_physical_nk = true});
    const auto film = dmb.build_thin_film({
        .name = "SoapBubble",
        .transmissive = true,
        .film_thickness_nm = 520.0f,
        .film_ior = 1.38f});
    const auto vol = dmb.build_principled_volume({
        .name = "FogVolume",
        .density = 0.75f});
    const auto sss = dmb.build_random_walk_sss({
        .name = "MarbleSSS",
        .scale = 0.03f});
    const auto bg = dmb.build_background({
        .name = "HdriBg",
        .environment_image = ImageId{4u},
        .environment_rotation_rad = {1.5707963f, 0.0f, 0.0f}});

    for (const auto &mat : {pbr, disp, cond, film, sss}) {
        expect(validate_material_graph(mat).ok(), "validate failed: " + mat.name);
        compile_to_svm(mat);
    }
    expect(validate_material_graph(vol).ok(), "validate failed for volume");
    {
        const ShaderCompiler compiler{make_core_node_registry()};
        const auto compiled = compiler.compile(vol.shader);
        expect(compiled.ok(), "volume ShaderCompiler failed");
        const std::array units{
            psycles::compiler::svm::ShaderTableCompileUnit{
                .shader_index = 0u,
                .shader = compiled.program.get(),
                .context = {.background = false},
                .kernel = {.name = vol.name}}};
        expect(psycles::compiler::svm::compile_shader_table(units).table.valid,
               "volume SVM compile failed");
    }
    {
        const ShaderCompiler compiler{make_core_node_registry()};
        const auto compiled = compiler.compile(bg.shader);
        expect(compiled.ok(), "bg ShaderCompiler failed");
        const std::array units{
            psycles::compiler::svm::ShaderTableCompileUnit{
                .shader_index = 0u,
                .shader = compiled.program.get(),
                .context = {.background = true},
                .kernel = {.name = bg.name}}};
        expect(psycles::compiler::svm::compile_shader_table(units).table.valid,
               "bg SVM compile failed");
    }

    // 3. CyclesShaderFrontend round-trips a normalized Cycles graph.
    const psycles::adapter::blender::CyclesShaderFrontend cycles_fe;
    psycles::adapter::blender::CyclesNormalizedShaderGraph cgraph;
    cgraph.nodes.push_back({
        .id = 1u,
        .type = "diffuse_bsdf",
        .inputs = {{.socket = "Color", .value = SocketValue::color({0.2f, 0.7f, 0.3f})}}});
    cgraph.set_root(ShaderDomain::surface, psycles::adapter::blender::CyclesOutputRef{.node = 1u, .socket = "BSDF"});
    const auto adapted = cycles_fe.adapt(cgraph, "CyclesDiffuse");
    expect(adapted.ok(), "CyclesShaderFrontend::adapt failed");
    compile_to_svm(*adapted.material);

    // 4. UsdMaterialFrontend: UsdPreviewSurface with UsdUVTexture + UsdTransform2d
    const UsdMaterialFrontend usd_fe;
    {
        UsdShaderNetwork net;
        net.material_name = "UsdTextured";
        auto &pv = net.add_node("Primvar", "UsdPrimvarReader_float2");
        pv.inputs["varname"].value = std::string{"st"};
        auto &xform = net.add_node("Transform2d", "UsdTransform2d");
        xform.inputs["in"].connection = UsdShaderConnection{"Primvar", "result"};
        xform.inputs["scale"].value = Vec2f{2.0f, 2.0f};
        xform.inputs["rotation"].value = 15.0f;
        auto &tex = net.add_node("DiffTex", "UsdUVTexture");
        tex.inputs["file"].value = UsdShaderAsset{"textures/albedo.png"};
        tex.inputs["st"].connection = UsdShaderConnection{"Transform2d", "result"};
        auto &ps = net.add_node("PreviewSurface", "UsdPreviewSurface");
        ps.inputs["diffuseColor"].connection = UsdShaderConnection{"DiffTex", "rgb"};
        ps.inputs["roughness"].connection = UsdShaderConnection{"DiffTex", "r"};
        ps.inputs["opacity"].connection = UsdShaderConnection{"DiffTex", "a"};
        ps.inputs["opacityThreshold"].value = 0.5f;
        ps.inputs["normal"].connection = UsdShaderConnection{"DiffTex", "rgb"};
        net.surface_output = UsdShaderConnection{"PreviewSurface", "surface"};

        const auto res = usd_fe.lower(
            net, [](std::string_view, ImageColorSpace) { return ImageId{10u}; });
        expect(res.ok(), "UsdPreviewSurface lowering failed");
        compile_to_svm(*res.material);
    }

    // 5. UsdMaterialFrontend: MaterialX OpenPBR with dispersion & thin film
    {
        UsdShaderNetwork net;
        net.material_name = "MtlxOpenPbrGlass";
        auto &opbr = net.add_node("OpenPBR", "ND_open_pbr_surface_surfaceshader");
        opbr.inputs["transmission_weight"].value = 1.0f;
        opbr.inputs["transmission_color"].value = Vec3f{0.96f, 0.99f, 1.0f};
        opbr.inputs["specular_ior"].value = 1.54f;
        opbr.inputs["specular_roughness"].value = 0.01f;
        opbr.inputs["transmission_dispersion_abbe_number"].value = 25.0f;
        opbr.inputs["thin_film_weight"].value = 1.0f;
        opbr.inputs["thin_film_thickness"].value = 0.45f; // 450 nm
        net.surface_output = UsdShaderConnection{"OpenPBR", "out"};

        const auto res = usd_fe.lower(net);
        expect(res.ok(), "MaterialX OpenPBR lowering failed");
        expect(res.material->dispersion_abbe == 25.0f,
               "OpenPBR dispersion Abbe number lost");
        compile_to_svm(*res.material);
    }

    // 6. UsdMaterialFrontend: MaterialX OSL custom shader routing (Graph validation)
    {
        UsdShaderNetwork net;
        net.material_name = "MtlxOsl";
        auto &osl = net.add_node("CustomOsl", "ND_osl_script");
        osl.inputs["ScriptName"].value = std::string{"custom_tint"};
        osl.inputs["Bytecode"].value = std::string{"OpenShadingLanguage 1.00\n"};
        osl.inputs["InputTypes"].value = std::string{"Tint=color"};
        osl.inputs["OutputTypes"].value = std::string{"OutColor=color"};
        osl.inputs["Tint"].value = Vec3f{0.9f, 0.3f, 0.2f};
        auto &ps = net.add_node("Surf", "UsdPreviewSurface");
        ps.inputs["diffuseColor"].connection = UsdShaderConnection{"CustomOsl", "OutColor"};
        net.surface_output = UsdShaderConnection{"Surf", "surface"};

        const auto res = usd_fe.lower(net);
        expect(res.ok(), "MaterialX OSL routing validation failed");
    }

    std::cout << "test_shader_frontends: PASS\n";
    return 0;
}
