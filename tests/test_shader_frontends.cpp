#include <psycles/bridge/blender/cycles/shader_frontend.h>
#include <psycles/bridge/registry.h>
#include <psycles/compiler/graph/closures.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/svm/compiler.h>
#include <psycles/compiler/svm/scene.h>
#include <psycles/compiler/graph/direct_builder.h>
#include <psycles/compiler/graph/surfaces/diffuse.h>
#include <psycles/compiler/graph/surfaces/interfaces.h>
#include <psycles/compiler/graph/surfaces/layered_dielectric.h>
#include <psycles/compiler/graph/surfaces/layers.h>
#include <psycles/compiler/graph/surfaces/principled.h>
#include <psycles/compiler/graph/shader_frontend.h>
#include <psycles/compiler/graph/shader_program.h>
#include <psycles/bridge/usd/graph/builder.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <set>
#include <string>
#include <string_view>
#include <variant>

namespace usd_graph = psycles::adapter::usd::graph;

namespace {

void expect(bool cond, const std::string &msg) {
    if (!cond) {
        std::cerr << "test_shader_frontends FAIL: " << msg << std::endl;
        throw std::runtime_error{msg};
    }
}

auto compile_to_svm(const psycles::scene::MaterialDesc &mat, bool background = false) {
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
                {.background = background,
                 .displacement_method = mat.displacement_method,
                 .enable_texture_derivatives = false},
            .kernel = {.name = mat.name}}};
    auto table = psycles::compiler::svm::compile_shader_table(units);
    expect(table.table.valid,
           "SVM compilation failed for '" + mat.name + "': " +
               table.table.diagnostic);
    return table;
}

// One branch of a dual world must preserve the single-world graph, including
// texture color space, optional mapping, tint and the sockets on every edge.
void check_world_branch(const psycles::scene::ShaderGraph &dual,
                        const psycles::scene::ShaderGraph &single,
                        const std::string &prefix, std::size_t first,
                        const std::string &mix_input) {
    using namespace psycles::scene;
    const auto remap = [first](OutputRef ref) {
        ref.node.value += static_cast<std::uint32_t>(first);
        return ref;
    };
    for (std::size_t i = 0; i < single.nodes().size(); ++i) {
        const auto &a = single.nodes()[i];
        const auto &b = dual.nodes().at(first + i);
        expect(b.type == a.type && b.label == prefix + a.label, "world node sequence");
        expect(b.properties == a.properties && b.inputs.size() == a.inputs.size(),
               "world properties: " + b.label);
        for (const auto &[key, input] : a.inputs) {
            const auto &actual = b.inputs.at(key);
            auto source = input.source;
            if (source) { source = remap(*source); }
            expect(actual.value == input.value && actual.source == source,
                   "world input: " + b.label + "." + key);
        }
    }
    const auto *mix = dual.find(dual.root(ShaderDomain::surface).value().node);
    expect(mix && mix->type == psycles::compiler::node_type::mix_closure, "dual world output");
    expect(mix->inputs.at(mix_input).source == remap(single.root(ShaderDomain::surface).value()),
           "world branch: " + mix_input);
    expect(mix->inputs.at("Factor").source.value().socket == "IsCameraRay", "camera selection");
}

void check_threshold_coverage() {
    using namespace psycles::compiler;
    using namespace psycles::scene;
    MaterialDesc material;
    material.name = "Cutout";
    auto &g = material.shader;
    graph::ValueBuilder ops{g};
    const float cutoff = .3f;
    const float below = std::nextafter(cutoff, 0.f);
    expect(surfaces::threshold_coverage(ops, {below}, cutoff).is(0.f) &&
               surfaces::threshold_coverage(ops, {cutoff}, cutoff).is(1.f) &&
               surfaces::threshold_coverage(ops, {1.f}, cutoff).is(1.f) && g.nodes().empty(),
           "literal cutout must include equality without inserting nodes");

    const auto base = g.add_node(node_type::principled_bsdf);
    const auto input = g.add_node(node_type::constant_float);
    expect(g.set_input(input, "Value", SocketValue::floating(cutoff)), "cutout input");
    const OutputRef value{input, "Value"};
    const auto deferred = surfaces::threshold_coverage(
        g, "Mask", cutoff, [&](NodeId id, std::string_view socket) {
            ops.bind_scalar(id, socket, {0.f, value});
        });
    const auto resolved = surfaces::threshold_coverage(ops, {0.f, value}, cutoff);
    expect(resolved.link.has_value(), "cutout must preserve a link over its literal fallback");
    for (const auto &ref : {deferred, *resolved.link}) {
        const auto &keep = *g.find(ref.node);
        const auto &less = *g.find(keep.inputs.at("B").source.value().node);
        expect(keep.properties.at("Operation") == SocketValue::string("SUBTRACT") &&
                   keep.inputs.at("A").value == SocketValue::floating(1.f) &&
                   less.properties.at("Operation") == SocketValue::string("LESS_THAN") &&
                   less.inputs.at("A").source == value &&
                   less.inputs.at("B").value == SocketValue::floating(cutoff),
               "cutout must keep the complement of the below-threshold region");
    }
    ops.bind_scalar(base, "Alpha", resolved);
    g.set_root(ShaderDomain::surface, OutputRef{base, "Closure"});
    compile_to_svm(material);
}

void check_translucent_layer() {
    using namespace psycles::compiler;
    using namespace psycles::scene;
    MaterialDesc material;
    material.name = "Translucent layer";
    auto &g = material.shader;
    graph::ValueBuilder ops{g};
    const auto base = surfaces::diffuse(g, {});
    const OutputRef normal{g.add_node(node_type::geometry), "Normal"};
    const auto bind_color = [&](NodeId id, std::string_view socket) {
        expect(g.set_input(id, std::string{socket}, SocketValue::color({.1f, .25f, .5f})),
               "bind tint color");
    };
    const auto count = g.nodes().size();
    const auto white = surfaces::tint_from_white(ops, "Unused", {}, bind_color);
    expect(g.nodes().size() == count && white.literal() &&
               *white.literal() == SocketValue::color({1.f, 1.f, 1.f}),
           "zero tint should have no upstream nodes");
    const auto strength = g.add_node(node_type::constant_float);
    expect(g.set_input(strength, "Value", SocketValue::floating(.4f)), "tint amount");
    const OutputRef linked{strength, "Value"};
    const auto root = surfaces::mix_translucent(
        ops, "Sheet", base, normal,
        [&](NodeId id, std::string_view socket) {
            const auto color = surfaces::tint_from_white(ops, "Tint", {0.f, linked}, bind_color);
            expect(color.bind(g, id, std::string{socket}), "bind transmission tint");
        },
        [&] { return graph::ScalarSocket{1.f, linked}; });
    g.set_root(ShaderDomain::surface, root);
    const auto &mix = *g.find(root.node);
    const auto &trans = *g.find(mix.inputs.at("B").source.value().node);
    const auto &tint = *g.find(trans.inputs.at("Color").source.value().node);
    expect(mix.type == node_type::mix_closure && mix.inputs.at("A").source == base &&
               mix.inputs.at("Factor").source == linked &&
               trans.type == node_type::translucent_bsdf && trans.inputs.at("Normal").source == normal,
           "translucent layer branch order, weight and normal");
    expect(tint.type == node_type::mix_color && tint.inputs.at("Factor").source == linked &&
               tint.properties.at("ClampFactor") == SocketValue::boolean(true) &&
               tint.inputs.at("A").value == SocketValue::color({1.f, 1.f, 1.f}) &&
               tint.inputs.at("B").value == SocketValue::color({.1f, .25f, .5f}),
           "translucent tint weight and order");
    compile_to_svm(material);
}

void check_layered_dielectric() {
    using namespace psycles::compiler;
    using namespace psycles::scene;
    using psycles::Vec3f;

    // Literal weights fold into the glass tint. The base still needs the
    // angular factor, and a thin shadow uses the original refraction tint.
    MaterialDesc direct;
    direct.name = "Layered";
    graph::ValueBuilder ops{direct.shader};
    surfaces::LayeredDielectric layers{};
    layers.label = direct.name;
    layers.reflection = layers.refraction = layers.thin_shadow = true;
    layers.transmission.color = Vec3f{0.75f, 0.5f, 0.25f};
    layers.transmission.gain = 1.f;
    layers.translucent.emplace().gain = 0.5f;
    const auto result = surfaces::layered_dielectric(ops, layers);
    direct.shader.set_root(ShaderDomain::surface, result);
    const auto &shadow_mix = *direct.shader.find(result.node);
    expect(shadow_mix.type == node_type::mix_closure &&
               shadow_mix.inputs.at("Factor").source.value().socket == "IsShadowRay",
           "thin shadow switch");
    const auto branch = [&](const ShaderNode &node, const std::string &socket) -> const ShaderNode & {
        return *direct.shader.find(node.inputs.at(socket).source.value().node);
    };
    const auto &glass = branch(branch(shadow_mix, "A"), "A");
    const auto &shadow = branch(shadow_mix, "B");
    expect(glass.type == node_type::glass_bsdf && shadow.type == node_type::transparent_bsdf,
           "layered interface closure types");
    expect(glass.inputs.at("TransmissionTint").value ==
               SocketValue::color({0.5f, 1.f / 3.f, 1.f / 6.f}),
           "glass must only receive its normalized tint");
    expect(shadow.inputs.at("Color").value == SocketValue::color(*layers.transmission.color),
           "shadow inherited the camera path partition");
    compile_to_svm(direct);

    // Three channels of one texture drive three distinct gains. Only one
    // inverse and one Fresnel gate may appear in the generated graph.
    usd_graph::Network net;
    net.material_name = "Textured layers";
    auto &tex = net.add_node("Gains", "UsdUVTexture");
    tex.inputs["file"].value = usd_graph::Asset{"gains.exr"};
    auto &surface = net.add_node("Interface", "PxrSurface");
    surface.inputs["refractionGain"].connection = usd_graph::Connection{"Gains", "g"};
    surface.inputs["diffuseGain"].connection = usd_graph::Connection{"Gains", "r"};
    surface.inputs["diffuseDoubleSided"].value = 1.f;
    surface.inputs["diffuseTransmitGain"].connection = usd_graph::Connection{"Gains", "b"};
    surface.inputs["glassIor"].connection = usd_graph::Connection{"Gains", "a"};
    surface.inputs["normal"].connection = usd_graph::Connection{"Gains", "rgb"};
    net.surface_output = usd_graph::Connection{"Interface", "bxdf_out"};
    const auto material = usd_graph::MaterialBuilder{}.build(
        net, [](std::string_view, ImageColorSpace) { return ImageId{1u}; });
    expect(material.ok(), "textured dielectric did not build");
    const ShaderNode *interface_node = nullptr;
    const ShaderNode *gate = nullptr;
    unsigned gates = 0u, divides = 0u, maxima = 0u;
    for (const auto &node : material.material->shader.nodes()) {
        if (node.type == node_type::glass_bsdf) interface_node = &node;
        if (node.type == node_type::fresnel) {
            gate = &node;
            ++gates;
        }
        if (node.type == node_type::math) {
            const auto &op = std::get<std::string>(node.properties.at("Operation").value);
            divides += op == "DIVIDE";
            maxima += op == "MAXIMUM";
        }
    }
    expect(interface_node && gate && gates == 1u && divides == 1u && maxima == 4u,
           "expected three nonnegative gains and one shared energy partition");
    for (const auto *socket : {"IOR", "Normal"}) {
        const auto &source = interface_node->inputs.at(socket).source;
        expect(source && gate->inputs.at(socket).source == source,
               "glass and base must use the same normal and IOR");
    }
    compile_to_svm(*material.material);
}

}// namespace

int main() {
    using namespace psycles::compiler;
    using namespace psycles::scene;
    using psycles::Vec2f;
    using psycles::Vec3f;

    check_threshold_coverage();
    check_translucent_layer();
    check_layered_dielectric();

    // 1. Default registry includes DirectMaterialBuilder and usd_graph::MaterialBuilder,
    //    and accepts CyclesShaderFrontend registration without coupling contract/.
    auto reg = psycles::adapter::make_graph_registry();
    expect(reg.find("direct") != nullptr, "missing 'direct' frontend");
    expect(reg.find("usd") != nullptr, "missing 'usd' frontend");

    static_cast<void>(
        reg.register_frontend(std::make_shared<psycles::adapter::blender::CyclesShaderFrontend>()));
    expect(reg.find("cycles") != nullptr, "missing registered 'cycles' frontend");

    expect(!psycles::adapter::make_graph_registry().find("cycles"),
           "registration escaped its owning registry");
    expect(!reg.register_frontend(std::make_shared<usd_graph::MaterialBuilder>()),
           "duplicate USD registration accepted");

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
    const auto vol = VolumeBuilder{}.build_principled_volume({
        .name = "FogVolume",
        .density = 0.75f});
    const auto sss = dmb.build_random_walk_sss({
        .name = "MarbleSSS",
        .scale = 0.03f});
    const auto bg = dmb.build_background({
        .name = "HdriBg",
        .environment_image = ImageId{4u},
        .environment_rotation_rad = {1.5707963f, 0.0f, 0.0f}});

    const auto diffuse = SurfaceBuilder{}.build_diffuse({});
    const auto emissive = EmitterBuilder{}.build_emissive({});
    for (const auto &mat : {pbr, disp, cond, film, sss, diffuse, emissive}) {
        expect(validate_material_graph(mat).ok(), "validate failed: " + mat.name);
        compile_to_svm(mat);
    }
    // An adapter can add lobes to a graph with both output domains without
    // replacing either root. Only the material owner chooses the final mix.
    {
        auto layered = vol;
        auto &graph = layered.shader;
        const auto medium = graph.root(ShaderDomain::volume);
        const auto under = surfaces::diffuse(graph, {.color = {0.15f, 0.2f, 0.7f}});
        graph.set_root(ShaderDomain::surface, under);
        const auto over = surfaces::principled(graph, {.roughness_image = ImageId{2u},
                                                       .metallic_image = ImageId{3u}});
        expect(graph.root(ShaderDomain::surface) == under && graph.root(ShaderDomain::volume) == medium,
               "surface nodes replaced an existing material output");
        const auto *surface = graph.find(over.node);
        expect(surface && surface->inputs.at("Roughness").source.value().socket == "R" &&
                   surface->inputs.at("Metallic").source.value().socket == "R" &&
                   surface->inputs.at("Roughness").source != surface->inputs.at("Metallic").source,
               "two scalar textures must retain distinct red-channel connections");
        const auto mix = graph.add_node(node_type::mix_closure, "Coating");
        expect(graph.connect(under, mix, "A") && graph.connect(over, mix, "B") &&
                   graph.set_input(mix, "Factor", SocketValue::floating(0.3f)), "material mix failed");
        graph.set_root(ShaderDomain::surface, OutputRef{mix, "Closure"});
        compile_to_svm(layered);
    }
    {
        auto stack = vol;
        auto &shader = stack.shader;
        graph::ValueBuilder ops{shader};
        const auto bottom = surfaces::diffuse(shader, {});
        const auto top = surfaces::glass(shader, {});
        const auto surface = surfaces::residual_layers(ops, {{bottom, .25f}, {top, .5f}});
        shader.set_root(ShaderDomain::surface, surface);
        const auto *upper = shader.find(surface.node);
        expect(upper && upper->type == node_type::mix_closure &&
                   upper->inputs.at("B").source == top &&
                   upper->inputs.at("Factor").value == SocketValue::floating(.5f),
               "top coverage or branch order changed");
        const auto *lower = shader.find(upper->inputs.at("A").source.value().node);
        expect(lower && lower->inputs.at("B").source == bottom &&
                   shader.find(lower->inputs.at("A").source.value().node)->type ==
                       node_type::transparent_bsdf,
               "uncovered area must stay transparent");
        const auto *factor = shader.find(lower->inputs.at("Factor").source.value().node);
        expect(factor && factor->properties.at("Operation") == SocketValue::string("DIVIDE"),
               "lower weight must be relative to remaining coverage");

        const auto medium = shader.root(ShaderDomain::volume).value();
        const auto absorber = shader.add_node(node_type::volume_absorption);
        const auto sum = graph::make_add(shader, SocketType::volume_closure, "Medium sum");
        const auto mix = graph::make_mix(shader, SocketType::volume_closure, "Medium blend");
        expect(sum.ref.socket == "Volume" && mix.ref.socket == "Volume" &&
                   sum.type == SocketType::volume_closure && mix.type == sum.type &&
                   shader.connect(medium, sum.ref.node, "A") &&
                   shader.connect({absorber, "Volume"}, sum.ref.node, "B") &&
                   shader.connect(sum.ref, mix.ref.node, "A") &&
                   shader.connect(medium, mix.ref.node, "B") &&
                   shader.set_input(mix.ref.node, "Factor", SocketValue::floating(.4f)),
               "medium composition chose a surface socket");
        shader.set_root(ShaderDomain::volume, mix.ref);
        compile_to_svm(stack);
        bool rejected = false;
        try {
            static_cast<void>(graph::make_add(shader, SocketType::floating, "Invalid"));
        } catch (const std::invalid_argument &) { rejected = true; }
        expect(rejected, "numeric socket accepted as a closure");
    }
    const auto mirrored = dmb.build_thin_film({.metallic_substrate = true,
                                               .transmissive = true, .dispersion_abbe = 40.0f});
    expect(mirrored.dispersion_abbe == 0.0f, "conductor inherited dielectric dispersion");
    compile_to_svm(mirrored);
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

    const BackgroundMaterialParams env{
        .name = "Environment", .color = {0.75f, 0.25f, 0.5f}, .strength = 2.5f,
        .environment_image = ImageId{4u}, .environment_is_srgb = true,
        .environment_rotation_rad = {0.0f, 0.0f, 0.125f}};
    const BackgroundMaterialParams camera{.name = "Camera", .environment_image = ImageId{5u}};
    const auto light = dmb.build_background(env);
    const auto view = dmb.build_background(camera);
    const auto dual = dmb.build_dual_background(env, camera);
    expect(dual.shader.nodes().size() == light.shader.nodes().size() + view.shader.nodes().size() + 2u,
           "unexpected extra nodes in the dual world");
    check_world_branch(dual.shader, light.shader, "Env_", 0u, "A");
    check_world_branch(dual.shader, view.shader, "Cam_", light.shader.nodes().size(), "B");
    {
        namespace svm = psycles::compiler::svm;
        constexpr std::array world{0u};
        const std::set<ImageId> lighting_only{ImageId{4u}};
        const std::set<ImageId> both{ImageId{4u}, ImageId{5u}};
        const auto bake = [&](const auto &table) {
            return table.image_ids(world, svm::SHADER_TYPE_SURFACE, svm::ImageRayScope::non_camera);
        };
        auto table = compile_to_svm(dual, true);
        expect(table.image_ids(world, svm::SHADER_TYPE_SURFACE) == both,
               "The camera must retain the backdrop");
        expect(bake(table) == lighting_only, "The world bake bound a camera-only image");
        expect(bake(compile_to_svm(dmb.build_dual_background(env, env), true)) == lighting_only,
               "The world bake dropped an image used by both branches");
        expect(bake(compile_to_svm(view, true)) == std::set<ImageId>{ImageId{5u}},
               "A regular world image must remain reachable");
        table.table.ir.valid = false;
        expect(bake(table) == both, "Missing IR must retain all possible world images");
    }
    compile_to_svm(dmb.build_dual_background({}, {}), true);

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

    // 4. usd_graph::MaterialBuilder: UsdPreviewSurface with UsdUVTexture + UsdTransform2d
    const usd_graph::MaterialBuilder usd_builder;
    {
        usd_graph::Network net;
        net.material_name = "UsdTextured";
        auto &pv = net.add_node("Primvar", "UsdPrimvarReader_float2");
        pv.inputs["varname"].value = std::string{"st"};
        auto &xform = net.add_node("Transform2d", "UsdTransform2d");
        xform.inputs["in"].connection = usd_graph::Connection{"Primvar", "result"};
        xform.inputs["scale"].value = Vec2f{2.0f, 2.0f};
        xform.inputs["rotation"].value = 15.0f;
        auto &tex = net.add_node("DiffTex", "UsdUVTexture");
        tex.inputs["file"].value = usd_graph::Asset{"textures/albedo.png"};
        tex.inputs["st"].connection = usd_graph::Connection{"Transform2d", "result"};
        auto &ps = net.add_node("PreviewSurface", "UsdPreviewSurface");
        ps.inputs["diffuseColor"].connection = usd_graph::Connection{"DiffTex", "rgb"};
        ps.inputs["roughness"].connection = usd_graph::Connection{"DiffTex", "r"};
        ps.inputs["opacity"].connection = usd_graph::Connection{"DiffTex", "a"};
        ps.inputs["opacityThreshold"].value = 0.5f;
        ps.inputs["normal"].connection = usd_graph::Connection{"DiffTex", "rgb"};
        net.surface_output = usd_graph::Connection{"PreviewSurface", "surface"};

        const auto res = usd_builder.build(
            net, [](std::string_view, ImageColorSpace) { return ImageId{10u}; });
        expect(res.ok(), "UsdPreviewSurface lowering failed");
        compile_to_svm(*res.material);
    }

    // 5. usd_graph::MaterialBuilder: MaterialX OpenPBR with dispersion & thin film
    {
        usd_graph::Network net;
        net.material_name = "MtlxOpenPbrGlass";
        auto &opbr = net.add_node("OpenPBR", "ND_open_pbr_surface_surfaceshader");
        opbr.inputs["transmission_weight"].value = 1.0f;
        opbr.inputs["transmission_color"].value = Vec3f{0.96f, 0.99f, 1.0f};
        opbr.inputs["specular_ior"].value = 1.54f;
        opbr.inputs["specular_roughness"].value = 0.01f;
        opbr.inputs["transmission_dispersion_abbe_number"].value = 25.0f;
        opbr.inputs["thin_film_weight"].value = 1.0f;
        opbr.inputs["thin_film_thickness"].value = 0.45f; // 450 nm
        net.surface_output = usd_graph::Connection{"OpenPBR", "out"};

        const auto res = usd_builder.build(net);
        expect(res.ok(), "MaterialX OpenPBR lowering failed");
        expect(res.material->dispersion_abbe == 25.0f,
               "OpenPBR dispersion Abbe number lost");
        compile_to_svm(*res.material);

        opbr.inputs["coat_weight"].value = 1.f;
        opbr.inputs["coat_ior"].value = 1.5f;
        opbr.inputs["transmission_depth"].value = 50.f;
        const auto medium = usd_builder.build(net);
        expect(medium.ok(), "absorbing glass failed");
        const auto &shader = medium.material->shader;
        const auto &surface = shader.nodes().front();
        expect(!surface.inputs.contains("CoatBaseAttenuation"),
               "clear transmission evaluated the diffuse substrate");
        const auto tint = surface.inputs.at("TransmissionTint").value.value();
        expect(tint == SocketValue::color({1.f, 1.f, 1.f}), "interior tint was applied twice");
        const auto *inside = shader.find(shader.root(ShaderDomain::volume).value().node);
        const auto absorption = std::get<Vec3f>(
            inside->inputs.at("AbsorptionCoefficients").value.value().value);
        expect(std::abs(absorption.x + 2.f * std::log(.96f)) < 1e-6f && absorption.z == 0.f,
               "reference depth must map centimetres to inverse metres exactly once");
        compile_to_svm(*medium.material);

        opbr.inputs["transmission_weight"].value = 0.f;
        opbr.inputs["base_color"].value = Vec3f{.2f, .3f, .7f};
        const auto coated = usd_builder.build(net);
        expect(coated.ok() && !coated.material->shader.root(ShaderDomain::volume) &&
                   coated.material->shader.nodes().front().inputs.at("CoatBaseAttenuation").source,
               "opaque coating did not request substrate attenuation");
        compile_to_svm(*coated.material);
    }

    // 6. usd_graph::MaterialBuilder: MaterialX OSL custom shader routing (Graph validation)
    {
        usd_graph::Network net;
        net.material_name = "MtlxOsl";
        auto &osl = net.add_node("CustomOsl", "ND_osl_script");
        osl.inputs["ScriptName"].value = std::string{"custom_tint"};
        osl.inputs["Bytecode"].value = std::string{"OpenShadingLanguage 1.00\n"};
        osl.inputs["InputTypes"].value = std::string{"Tint=color"};
        osl.inputs["OutputTypes"].value = std::string{"OutColor=color"};
        osl.inputs["Tint"].value = Vec3f{0.9f, 0.3f, 0.2f};
        auto &ps = net.add_node("Surf", "UsdPreviewSurface");
        ps.inputs["diffuseColor"].connection = usd_graph::Connection{"CustomOsl", "OutColor"};
        net.surface_output = usd_graph::Connection{"Surf", "surface"};

        const auto res = usd_builder.build(net);
        expect(res.ok(), "MaterialX OSL routing validation failed");
    }

    std::cout << "test_shader_frontends: PASS\n";
    return 0;
}
