#include <psycles/compiler/core_nodes.h>
#include <psycles/compiler/direct_material_builder.h>
#include <psycles/compiler/usd_material_frontend.h>
#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/io/image.h>
#include <psycles/luisa/path_tracer.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <luisa/runtime/context.h>

namespace {

using namespace psycles::contract;
using namespace psycles::compiler;
using namespace psycles::luisa_backend;
using psycles::Mat4f;
using psycles::Vec2f;
using psycles::Vec3f;

void expect(bool condition, const std::string &message) {
    if (!condition) {
        std::cerr << "test_luisa_usd_material_frontend FAIL: " << message << std::endl;
        throw std::runtime_error{message};
    }
}

[[nodiscard]] Mat4f make_translation(float x, float y, float z) noexcept {
    Mat4f m{};
    m.elements[12u] = x;
    m.elements[13u] = y;
    m.elements[14u] = z;
    return m;
}

[[nodiscard]] CameraDesc make_camera(float x, float y, float z) noexcept {
    CameraDesc cam;
    cam.name = "Camera";
    cam.projection = CameraProjection::perspective;
    cam.transform.elements = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, -1.0f, 0.0f, 0.0f,
        x, y, z, 1.0f};
    cam.field_of_view = 0.78539816f;
    return cam;
}

[[nodiscard]] ImageDesc make_ppm_checker_image(std::string name,
                                               std::uint32_t width,
                                               std::uint32_t height) {
    std::string header =
        "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    std::vector<std::uint8_t> bytes;
    bytes.reserve(header.size() + static_cast<std::size_t>(width) * height * 3u);
    bytes.insert(bytes.end(), header.begin(), header.end());
    for (std::uint32_t y = 0u; y < height; ++y) {
        for (std::uint32_t x = 0u; x < width; ++x) {
            const bool alt = (((x / 4u) + (y / 4u)) & 1u) != 0u;
            bytes.push_back(alt ? 235u : 40u);
            bytes.push_back(alt ? 40u : 225u);
            bytes.push_back(25u);
        }
    }
    ImageDesc img;
    img.name = std::move(name);
    img.source_format = "ppm";
    img.color_space = ImageColorSpace::srgb;
    img.width = width;
    img.height = height;
    img.encoded_data = std::move(bytes);
    return img;
}

[[nodiscard]] TriangleMeshDesc make_panel_mesh(std::string name,
                                               float half_w,
                                               float half_h,
                                               MaterialId mat_id) {
    TriangleMeshDesc mesh;
    mesh.name = std::move(name);
    mesh.positions = {
        {-half_w, 0.0f, -half_h},
        {half_w, 0.0f, -half_h},
        {half_w, 0.0f, half_h},
        {-half_w, 0.0f, half_h}};
    mesh.triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}};
    mesh.material_slots = {mat_id};
    mesh.uv.domain = MeshAttributeDomain::point;
    mesh.uv.values = {
        {0.0f, 0.0f},
        {1.0f, 0.0f},
        {1.0f, 1.0f},
        {0.0f, 1.0f}};
    mesh.default_uv_available = true;
    mesh.uv_layers["st"] = mesh.uv;
    mesh.uv_layers["UVMap"] = mesh.uv;
    return mesh;
}

[[nodiscard]] TriangleMeshDesc make_closed_box_mesh(std::string name,
                                                    Vec3f half_extents,
                                                    MaterialId mat_id) {
    const float hx = half_extents.x;
    const float hy = half_extents.y;
    const float hz = half_extents.z;
    TriangleMeshDesc mesh;
    mesh.name = std::move(name);
    mesh.positions = {
        {-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz},
        {-hx, -hy, hz},  {hx, -hy, hz},  {hx, hy, hz},  {-hx, hy, hz}};
    // Watertight closed cube with consistent outward CCW winding.
    mesh.triangles = {
        {0u, 3u, 2u}, {0u, 2u, 1u}, // -Z
        {4u, 5u, 6u}, {4u, 6u, 7u}, // +Z
        {0u, 1u, 5u}, {0u, 5u, 4u}, // -Y (camera side)
        {3u, 7u, 6u}, {3u, 6u, 2u}, // +Y
        {0u, 4u, 7u}, {0u, 7u, 3u}, // -X
        {1u, 2u, 6u}, {1u, 6u, 5u}  // +X
    };
    mesh.material_slots = {mat_id};
    return mesh;
}

struct ImageStats {
    double mean_r{};
    double mean_g{};
    double mean_b{};
    [[nodiscard]] double mean_lum() const noexcept {
        return (mean_r + mean_g + mean_b) / 3.0;
    }
};

[[nodiscard]] ImageStats render_and_stats(LuisaPathTracerBackend &renderer,
                                          const SceneSnapshot &snapshot,
                                          SpectrumKind spectrum_kind,
                                          std::uint32_t samples = 8u) {
    auto compiled = renderer.compile_scene(snapshot);
    expect(compiled.ok() && compiled.scene != nullptr, "compile_scene failed");

    RenderSettings settings{
        .full_extent = {.width = 32u, .height = 32u},
        .seed = 19u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .passes = {PassRequest{
            .kind = PassKind::combined,
            .name = "Combined",
            .channels = 4u}}};
    settings.integrator.spectrum.kind = spectrum_kind;

    auto session = renderer.create_session(*compiled.scene, settings);
    expect(session != nullptr, "create_session failed");

    psycles::io::MemoryOutputSink sink;
    expect(session->render_samples(
               SampleRange{.first = 0u, .count = samples, .offset = 0u, .total = samples},
               sink),
           "render_samples failed");

    const auto *combined = sink.find(PassKind::combined);
    expect(combined != nullptr, "Combined pass missing");
    const std::size_t pixel_count =
        static_cast<std::size_t>(settings.full_extent.width) *
        settings.full_extent.height;
    ImageStats st{};
    for (std::size_t i = 0u; i < pixel_count; ++i) {
        const float r = combined->pixels[i * 4u + 0u];
        const float g = combined->pixels[i * 4u + 1u];
        const float b = combined->pixels[i * 4u + 2u];
        expect(std::isfinite(r) && std::isfinite(g) && std::isfinite(b),
               "non-finite pixel in render output");
        st.mean_r += r;
        st.mean_g += g;
        st.mean_b += b;
    }
    st.mean_r /= static_cast<double>(pixel_count);
    st.mean_g /= static_cast<double>(pixel_count);
    st.mean_b /= static_cast<double>(pixel_count);
    return st;
}

[[nodiscard]] ImageStats render_single_object_scene(
    LuisaPathTracerBackend &renderer,
    const MaterialDesc &surface_mat,
    bool closed_box,
    Vec3f world_color,
    bool with_key_light,
    SpectrumKind spectrum_kind,
    const std::optional<ImageDesc> &opt_image = std::nullopt,
    ImageId opt_image_id = ImageId{1u}) {
    const DirectMaterialBuilder dmb;
    SceneDatabase db;
    const MaterialId surf_id{1u};
    const MaterialId world_id{2u};
    const GeometryId geom_id{1u};
    const InstanceId inst_id{1u};
    const LightId light_id{1u};
    const CameraId cam_id{1u};

    SceneDelta d{.base_revision = db.snapshot().revision};
    if (opt_image) {
        d.emplace<UpsertImage>(opt_image_id, *opt_image);
    }
    d.emplace<UpsertMaterial>(surf_id, surface_mat);
    d.emplace<UpsertMaterial>(
        world_id,
        dmb.build_background({.name = "World", .color = world_color, .strength = 1.0f}));
    d.emplace<SetWorldShader>(world_id);
    if (closed_box) {
        d.emplace<UpsertGeometry>(
            geom_id, make_closed_box_mesh("Box", {0.75f, 0.45f, 0.75f}, surf_id));
    } else {
        d.emplace<UpsertGeometry>(
            geom_id, make_panel_mesh("Panel", 1.1f, 1.1f, surf_id));
    }
    d.emplace<UpsertInstance>(
        inst_id,
        InstanceDesc{.name = "Obj", .geometry = geom_id, .transform = Mat4f{}});
    if (with_key_light) {
        d.emplace<UpsertLight>(
            light_id,
            LightDesc{
                .name = "KeyPoint",
                .type = LightType::point,
                .transform = make_translation(0.35f, -2.4f, 0.9f),
                .color = {1.0f, 1.0f, 1.0f},
                .power = 480.0f,
                .size = 0.2f});
    }
    d.emplace<UpsertCamera>(cam_id, make_camera(0.0f, -3.0f, 0.0f));
    d.emplace<SetActiveCamera>(cam_id);
    expect(db.apply(d).committed, "SceneDatabase commit failed");
    return render_and_stats(renderer, db.snapshot(), spectrum_kind, 8u);
}

// A color and a scalar deliberately share the same output through an
// identity color correction. The two consumers need different defaults.
void check_disabled_ptex(const std::string &name, Vec3f base,
                         std::optional<Vec3f> missing = std::nullopt) {
    UsdShaderNetwork net;
    net.material_name = "SharedTexture";
    net.material_inputs["baseColor"].value = base;
    auto &tex = net.add_node(name, "PxrPtexture");
    if (missing) { tex.inputs["missingColor"].value = *missing; }
    auto &cc = net.add_node("Correction", "PxrColorCorrect");
    cc.inputs["inputRGB"].connection = UsdShaderConnection{name, "resultRGB"};
    auto &bsdf = net.add_node("Surface", "PxrDisneyBsdf");
    bsdf.inputs["baseColor"].connection = UsdShaderConnection{"Correction", "resultRGB"};
    bsdf.inputs["roughness"].connection = bsdf.inputs["baseColor"].connection;
    net.surface_output = UsdShaderConnection{"Surface", "bxdf_out"};

    const auto result = UsdMaterialFrontend{}.lower(net);
    expect(result.ok(), "disabled shared Ptex lowering failed");
    const auto &graph = result.material->shader;
    const auto *root = graph.find(graph.root(ShaderDomain::surface).value().node);
    expect(root && root->type == node_type::principled_bsdf, "missing Ptex test BSDF");
    const auto check_color = [&](const char *socket, Vec3f expected) {
        const auto *node = graph.find(root->inputs.at(socket).source.value().node);
        if (node && node->type == node_type::color_to_scalar) {
            node = graph.find(node->inputs.at("Color").source.value().node);
        }
        expect(node && node->type == node_type::constant_color, "expected Ptex fallback color");
        const auto c = std::get<Vec3f>(node->inputs.at("Color").value.value().value);
        expect(c.x == expected.x && c.y == expected.y && c.z == expected.z,
               "wrong disabled Ptex fallback for " + name + " on " + socket);
    };
    check_color("BaseColor", missing.value_or(base));
    check_color("Roughness", missing.value_or(Vec3f{0.5f, 0.5f, 0.5f}));
}

} // namespace

int main(int argc, char **argv) {
    check_disabled_ptex("mask", {0.125f, 0.25f, 0.75f});
    check_disabled_ptex("Texture", {1.0f, 0.0f, 0.0f});
    check_disabled_ptex("Renamed", {1.0f, 0.0f, 1.0f});
    check_disabled_ptex("Other", {0.0f, 1.0f, 0.0f}, Vec3f{0.25f, 0.5f, 1.0f});

    const std::string backend = argc > 1 ? argv[1] : "fallback";
    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(backend);

    LuisaPathTracerOptions options;
    options.scheduler = (backend == "fallback" || backend == "simd")
                            ? LuisaPathScheduler::megakernel
                            : LuisaPathScheduler::wavefront_staged;
    options.wavefront_frame_capacity = 4096u;
    LuisaPathTracerBackend renderer{std::move(device), options};

    const UsdMaterialFrontend usd_fe;
    const DirectMaterialBuilder dmb;

    // A MaterialX scalar map can feed both a roughness socket and a
    // height filter. The green channel flip belongs to the normal map.
    {
        UsdShaderNetwork net;
        net.material_name = "HeightAndRoughness";
        auto &image = net.add_node("Texture", "ND_image_float");
        image.inputs["file"].value = UsdShaderAsset{"height.tif"};
        auto &height = net.add_node("Height", "ND_heighttonormal");
        height.inputs["in"].connection = UsdShaderConnection{"Texture", "out"};
        height.inputs["scale"].value = 2.f;
        for (int i = 0; i < 3; ++i) {
            auto &c = net.add_node("Axis" + std::to_string(i), "ND_extract");
            c.inputs["in"].connection = UsdShaderConnection{"Height", "out"};
            c.inputs["index"].value = static_cast<std::int64_t>(i);
        }
        auto &inv = net.add_node("Invert", "ND_invert");
        inv.inputs["in"].connection = UsdShaderConnection{"Axis1", "out"};
        auto &rgb = net.add_node("RGB", "ND_combine3");
        rgb.inputs["in1"].connection = UsdShaderConnection{"Axis0", "out"};
        rgb.inputs["in2"].connection = UsdShaderConnection{"Invert", "out"};
        rgb.inputs["in3"].connection = UsdShaderConnection{"Axis2", "out"};
        auto &normal = net.add_node("Normal", "ND_normalmap");
        normal.inputs["in"].connection = UsdShaderConnection{"RGB", "out"};
        auto &surface = net.add_node("Surface", "open_pbr_surface");
        surface.inputs["specular_roughness"].connection = UsdShaderConnection{"Texture", "out"};
        surface.inputs["geometry_normal"].connection = UsdShaderConnection{"Normal", "out"};
        net.surface_output = UsdShaderConnection{"Surface", "out"};
        for (const float meters : {0.01f, 1.f}) {
            const auto lowered = usd_fe.lower(
                net, [](std::string_view, ImageColorSpace) { return ImageId{17u}; },
                UsdMaterialLowerOptions{.meters_per_unit = meters});
            expect(lowered.ok(), "MaterialX height filtering failed to lower");
            int direct = 0, filtered = 0, normal_maps = 0, flips = 0;
            for (const auto &n : lowered.material->shader.nodes()) {
                expect(n.type != node_type::bump, "Green-only flip became a signed world bump");
                if (n.type == node_type::image_texture) {
                    if (n.properties.contains("HeightToNormal") &&
                        std::get<bool>(n.properties.at("HeightToNormal").value)) {
                        expect(std::get<float>(n.properties.at("HeightScale").value) == 2.f,
                               "UV height filter must be independent of stage units");
                        ++filtered;
                    } else {
                        ++direct;
                    }
                }
                if (n.type == node_type::normal_map) { ++normal_maps; }
                if (n.type == node_type::math &&
                    std::get<std::string>(n.properties.at("Operation").value) == "SUBTRACT" &&
                    n.inputs.at("B").source && n.inputs.at("B").source->socket == "G") {
                    ++flips;
                }
            }
            expect(direct == 1 && filtered == 1 && normal_maps == 1 && flips == 1,
                   "Image reuse, height filter, or authored Y inversion lost");
        }
    }

    // 1a. UsdPreviewSurface with UsdPrimvarReader_float2 -> UsdTransform2d -> UsdUVTexture (PPM)
    {
        UsdShaderNetwork net;
        net.material_name = "UsdTexturedChecker";
        auto &pv = net.add_node("Primvar", "UsdPrimvarReader_float2");
        pv.inputs["varname"].value = std::string{"st"};
        auto &xf = net.add_node("Xform", "UsdTransform2d");
        xf.inputs["in"].connection = UsdShaderConnection{"Primvar", "result"};
        xf.inputs["scale"].value = Vec2f{1.0f, 1.0f};
        auto &tex = net.add_node("DiffTex", "UsdUVTexture");
        tex.inputs["file"].value = UsdShaderAsset{"usd_checker.ppm"};
        tex.inputs["st"].connection = UsdShaderConnection{"Xform", "result"};
        auto &ps = net.add_node("PreviewSurface", "UsdPreviewSurface");
        ps.inputs["diffuseColor"].connection = UsdShaderConnection{"DiffTex", "rgb"};
        ps.inputs["roughness"].value = 0.45f;
        net.surface_output = UsdShaderConnection{"PreviewSurface", "surface"};

        const ImageId tex_id{10u};
        const auto lowered = usd_fe.lower(
            net, [&](std::string_view, ImageColorSpace) { return tex_id; });
        expect(lowered.ok(), "UsdPreviewSurface textured lowering failed");

        const auto checker_img = make_ppm_checker_image("usd_checker.ppm", 16u, 16u);
        const auto st = render_single_object_scene(
            renderer, *lowered.material, false, {0.02f, 0.02f, 0.02f}, true,
            SpectrumKind::srgb, checker_img, tex_id);
        expect(st.mean_r > 0.08 && st.mean_g > 0.08 && st.mean_b < st.mean_g * 0.5,
               "textured UsdPreviewSurface checkerboard did not tint R/G cleanly");
        std::cout << "[PASS] UsdPreviewSurface textured (" << backend
                  << "): rgb=(" << st.mean_r << ", " << st.mean_g << ", " << st.mean_b << ")\n";
    }

    // 1b. UsdPreviewSurface metallic gold vs emissive blue
    {
        UsdShaderNetwork net_metal;
        net_metal.material_name = "UsdMetal";
        auto &ps_m = net_metal.add_node("PS", "UsdPreviewSurface");
        ps_m.inputs["diffuseColor"].value = Vec3f{0.96f, 0.72f, 0.25f};
        ps_m.inputs["metallic"].value = 1.0f;
        ps_m.inputs["roughness"].value = 0.25f;
        net_metal.surface_output = UsdShaderConnection{"PS", "surface"};
        const auto m_res = usd_fe.lower(net_metal);
        expect(m_res.ok(), "UsdPreviewSurface metallic lowering failed");
        const auto st_metal = render_single_object_scene(
            renderer, *m_res.material, false, {0.12f, 0.12f, 0.12f}, true,
            SpectrumKind::srgb);
        expect(st_metal.mean_r > 0.04 && st_metal.mean_r > st_metal.mean_b * 1.4,
               "metallic UsdPreviewSurface did not produce warm reflection");

        UsdShaderNetwork net_emit;
        net_emit.material_name = "UsdEmissive";
        auto &ps_e = net_emit.add_node("PS", "UsdPreviewSurface");
        ps_e.inputs["diffuseColor"].value = Vec3f{0.05f, 0.05f, 0.05f};
        ps_e.inputs["emissiveColor"].value = Vec3f{0.15f, 0.35f, 1.8f};
        net_emit.surface_output = UsdShaderConnection{"PS", "surface"};
        const auto e_res = usd_fe.lower(net_emit);
        expect(e_res.ok(), "UsdPreviewSurface emissive lowering failed");
        const auto st_emit = render_single_object_scene(
            renderer, *e_res.material, false, {0.0f, 0.0f, 0.0f}, false,
            SpectrumKind::srgb);
        expect(st_emit.mean_b > 0.1 && st_emit.mean_b > st_emit.mean_r * 2.0,
               "emissive UsdPreviewSurface did not emit blue radiance");
        std::cout << "[PASS] UsdPreviewSurface metallic & emissive (" << backend << ")\n";
    }

    // A black diffuse substrate must not turn a clear dielectric into ink.
    // Compare a closed object in a white world to avoid lighting dependence.
    {
        const auto glass = [&](Vec3f base, std::optional<Vec3f> transmission) {
            UsdShaderNetwork net;
            net.material_name = "IndependentTransmission";
            auto &node = net.add_node("Glass", "open_pbr_surface");
            node.inputs["base_color"].value = base;
            node.inputs["specular_ior"].value = 1.1f;
            node.inputs["specular_roughness"].value = 0.03f;
            node.inputs["transmission_weight"].value = 1.0f;
            if (transmission) {
                node.inputs["transmission_color"].value = *transmission;
            }
            net.surface_output = UsdShaderConnection{"Glass", "out"};
            const auto lowered = usd_fe.lower(net);
            expect(lowered.ok(), "independent OpenPBR transmission did not lower");
            return render_single_object_scene(renderer, *lowered.material, true,
                                               {1.0f, 1.0f, 1.0f}, false, SpectrumKind::srgb);
        };
        const auto dark = glass({0.0f, 0.0f, 0.0f}, std::nullopt);
        const auto light = glass({1.0f, 1.0f, 1.0f}, Vec3f{1.0f, 1.0f, 1.0f});
        const auto green = glass({1.0f, 0.0f, 0.0f}, Vec3f{0.1f, 1.0f, 0.1f});
        expect(light.mean_lum() > 0.8 &&
                   std::abs(light.mean_lum() - dark.mean_lum()) < 1.e-5,
               "OpenPBR clear transmission depends on diffuse base color");
        expect(green.mean_g > green.mean_r + 0.1 && green.mean_g > green.mean_b + 0.1,
               "explicit transmission tint missing or taken from the base");
        std::cout << "[PASS] OpenPBR independent transmission (" << backend
                  << ") dark=" << dark.mean_lum() << " white=" << light.mean_lum()
                  << " green=" << green.mean_g << " red=" << green.mean_r << "\n";
    }

    // Changing the opaque substrate should have no effect on a fully
    // subsurface sheet, even with no explicitly authored subsurface color.
    {
        const auto sheet = [&](Vec3f base, std::optional<Vec3f> scatter) {
            UsdShaderNetwork net;
            net.material_name = "SubsurfaceSheet";
            auto &node = net.add_node("Sheet", "open_pbr_surface");
            node.inputs["geometry_thin_walled"].value = true;
            node.inputs["base_color"].value = base;
            node.inputs["subsurface_weight"].value = 1.0f;
            if (scatter) node.inputs["subsurface_color"].value = *scatter;
            net.surface_output = UsdShaderConnection{"Sheet", "out"};
            auto lowered = usd_fe.lower(net);
            expect(lowered.ok(), "OpenPBR sheet did not lower");
            const auto &n = lowered.material->shader.nodes().front();
            const auto radius = std::get<Vec3f>(n.inputs.at("SubsurfaceRadius").value->value);
            const float scale = std::get<float>(n.inputs.at("SubsurfaceScale").value->value);
            expect(radius.x == 1.f && radius.y == .5f && radius.z == .25f &&
                       std::abs(scale - .01f) < 1e-6f,
                   "incorrect OpenPBR default mean free path");
            return render_single_object_scene(renderer, *lowered.material, false,
                                               {1.f, 1.f, 1.f}, false, SpectrumKind::srgb);
        };
        const auto a = sheet({.1f, .1f, .1f}, std::nullopt);
        const auto b = sheet({1.f, .5f, .1f}, std::nullopt);
        const auto c = sheet({1.f, .1f, .1f}, Vec3f{.04f, .9f, .04f});
        std::cout << "Thin subsurface luminance: dark=" << a.mean_lum()
                  << " orange=" << b.mean_lum() << " green=" << c.mean_g
                  << " red=" << c.mean_r << "\n";
        expect(a.mean_lum() > .2 && std::abs(a.mean_lum() - b.mean_lum()) < .01,
               "OpenPBR subsurface albedo still depends on the diffuse substrate");
        expect(c.mean_g > c.mean_r + .08, "missing independent subsurface color");

        UsdShaderNetwork net;
        auto &node = net.add_node("Mix", "ND_open_pbr_surface_surfaceshader");
        node.inputs["base_color"].value = Vec3f{1.f, 0.f, 0.f};
        node.inputs["subsurface_color"].value = Vec3f{0.f, 0.f, 1.f};
        node.inputs["subsurface_weight"].value = .25f;
        node.inputs["subsurface_radius"].value = .5f;
        node.inputs["subsurface_radius_scale"].value = Vec3f{1.f, .4f, .2f};
        net.material_name = "MixedSubstrate";
        net.surface_output = UsdShaderConnection{"Mix", "out"};
        const auto mix = usd_fe.lower(net);
        expect(mix.ok(), "OpenPBR substrate mixture did not lower");
        const auto &n = mix.material->shader.nodes().front();
        expect(std::get<Vec3f>(n.inputs.at("BaseColor").value->value).x == 1.f &&
                   std::get<Vec3f>(n.inputs.at("SubsurfaceColor").value->value).z == 1.f &&
                   std::get<Vec3f>(n.inputs.at("SubsurfaceRadius").value->value).y == .4f &&
                   std::abs(std::get<float>(n.inputs.at("SubsurfaceScale").value->value) -
                            .005f) < 1e-6f,
               "mixed substrate was premixed or scaled twice");
        std::cout << "[PASS] OpenPBR substrate separation and centimeter units (" << backend
                  << ") green=" << c.mean_g << " red=" << c.mean_r << "\n";
    }

    {
        UsdShaderNetwork net;
        net.material_name = "WeightedDielectric";
        auto &node = net.add_node("Layered", "open_pbr_surface");
        net.surface_output = UsdShaderConnection{"Layered", "out"};
        node.inputs["specular_weight"].value = .5f;
        node.inputs["specular_ior"].value = 1.5f;
        node.inputs["specular_roughness"].value = .3f;
        node.inputs["transmission_weight"].value = 1.f;
        node.inputs["thin_film_thickness"].value = 2.f;
        const auto check = [&](float eta, float rough, float nm) {
            const auto lower = usd_fe.lower(net);
            expect(lower.ok(), "OpenPBR weighted dielectric failed to lower");
            const auto &n = lower.material->shader.nodes().front();
            const auto value = [&](const char *key) {
                return std::get<float>(n.inputs.at(key).value->value);
            };
            const float f = (value("IOR") - 1.f) / (value("IOR") + 1.f);
            const float f0 = (eta - 1.f) / (eta + 1.f);
            expect(std::abs(f * f - .5f * f0 * f0) < 1e-6f &&
                       value("SpecularIORLevel") == .5f &&
                       std::abs(value("Roughness") - rough) < 1e-6f &&
                       value("ThinFilmThickness") == nm,
                   "OpenPBR dielectric F0, coat roughening or film coverage mismatch");
        };
        check(1.5f, .3f, 0.f);
        node.inputs["coat_weight"].value = 1.f;
        node.inputs["coat_ior"].value = 1.8f;
        node.inputs["coat_roughness"].value = .4f;
        node.inputs["thin_film_weight"].value = 1.f;
        check(1.8f / 1.5f, std::pow(.0081f + 2.f * .0256f, .25f), 2000.f);
        std::cout << "[PASS] OpenPBR weighted dielectric, coat and film defaults\n";
    }

    {
        UsdShaderNetwork net;
        net.material_name = "AttenuatingMedium";
        auto &node = net.add_node("Medium", "open_pbr_surface");
        node.inputs["transmission_weight"].value = 1.f;
        node.inputs["specular_ior"].value = 1.01f;
        node.inputs["specular_roughness"].value = 0.f;
        net.surface_output = UsdShaderConnection{"Medium", "out"};
        const auto medium = [&](float depth, Vec3f t, Vec3f scatter, bool thin = false) {
            node.inputs["transmission_depth"].value = depth;
            node.inputs["transmission_color"].value = t;
            node.inputs["transmission_scatter"].value = scatter;
            node.inputs["geometry_thin_walled"].value = thin;
            const auto result = usd_fe.lower(net);
            expect(result.ok(), "OpenPBR homogeneous medium failed to lower");
            return *result.material;
        };
        const Vec3f green{.15f, 1.f, .2f};
        for (const auto &mat : {medium(0.f, green, {}), medium(1.f, {1.f, 1.f, 1.f}, {}),
                                medium(1.f, green, {}, true)}) {
            expect(!mat.shader.root(ShaderDomain::volume),
                   "unexpected interior on depth zero, clear or thin glass");
        }
        const auto thick = medium(50.f, green, {});
        const auto thin = medium(200.f, green, {});
        expect(thick.shader.root(ShaderDomain::volume).has_value(),
               "missing absorbing volume");
        const auto &n = thick.shader.nodes().front();
        expect(std::get<Vec3f>(n.inputs.at("TransmissionTint").value->value).x == 1.f,
               "absorption also applied at boundary");
        const auto coefficients = [&](const MaterialDesc &mat, const char *name) {
            for (const auto &v : mat.shader.nodes()) {
                if (v.type == node_type::volume_coefficients) {
                    return std::get<Vec3f>(v.inputs.at(name).value->value);
                }
            }
            throw std::runtime_error{"missing volume coefficients"};
        };
        const auto a = coefficients(thick, "AbsorptionCoefficients");
        const auto b = coefficients(thin, "AbsorptionCoefficients");
        expect(std::abs(std::exp(-a.x * .5f) - green.x) < 1e-6f &&
                   std::abs(a.x - b.x * 4.f) < 1e-6f && a.y == 0.f,
               "OpenPBR Beer extinction or distance unit mismatch");
        const auto milk = medium(10.f, {1.f, .5f, .5f}, {.2f, .1f, .1f});
        const auto sa = coefficients(milk, "AbsorptionCoefficients");
        const auto ss = coefficients(milk, "ScatterCoefficients");
        expect(sa.x == 0.f && std::abs(sa.y - 10.f * (std::log(2.f) + .1f)) < 1e-5f &&
                   ss.x == 2.f && ss.y == 1.f, "negative absorption must shift by neutral gray");
        const auto render = [&](const MaterialDesc &mat) {
            return render_single_object_scene(renderer, mat, true,
                                               {1.f, 1.f, 1.f}, false, SpectrumKind::srgb);
        };
        const auto dark = render(thick);
        const auto light = render(thin);
        expect(light.mean_r > dark.mean_r + .04 && dark.mean_g > dark.mean_r + .08 &&
                   std::abs(light.mean_g - dark.mean_g) < .08,
               "distance-dependent attenuation missing in closed glass");
        std::cout << "[PASS] OpenPBR volume coefficients and transmission depth (" << backend
                  << ") 50cm R=" << dark.mean_r << " 200cm R=" << light.mean_r << "\n";
    }

    // 2. MaterialX / OpenPBR dispersive glass under SpectrumKind::xyz3
    {
        UsdShaderNetwork net;
        net.material_name = "OpenPbrDispersiveGlass";
        auto &opbr = net.add_node("OpenPBR", "ND_open_pbr_surface_surfaceshader");
        opbr.inputs["transmission_weight"].value = 1.0f;
        opbr.inputs["transmission_color"].value = Vec3f{0.96f, 0.99f, 1.0f};
        opbr.inputs["specular_ior"].value = 1.54f;
        opbr.inputs["specular_roughness"].value = 0.02f;
        opbr.inputs["transmission_dispersion_abbe_number"].value = 22.0f;
        net.surface_output = UsdShaderConnection{"OpenPBR", "out"};

        const auto lowered = usd_fe.lower(net);
        expect(lowered.ok() && lowered.material->dispersion_abbe == 22.0f,
               "OpenPBR dispersive glass lowering failed");

        SceneDatabase db;
        const MaterialId glass_id{1u}, back_id{2u}, world_id{3u};
        const GeometryId box_geom{1u}, back_geom{2u};
        const InstanceId box_inst{1u}, back_inst{2u};
        const LightId light_id{1u};
        const CameraId cam_id{1u};

        SceneDelta d{.base_revision = db.snapshot().revision};
        d.emplace<UpsertMaterial>(glass_id, *lowered.material);
        d.emplace<UpsertMaterial>(
            back_id, dmb.build_diffuse({.name = "Back", .color = {0.85f, 0.75f, 0.65f}}));
        d.emplace<UpsertMaterial>(
            world_id,
            dmb.build_background({.name = "World", .color = {0.35f, 0.35f, 0.4f}, .strength = 1.0f}));
        d.emplace<SetWorldShader>(world_id);
        d.emplace<UpsertGeometry>(
            box_geom, make_closed_box_mesh("GlassBox", {0.7f, 0.35f, 0.7f}, glass_id));
        d.emplace<UpsertGeometry>(
            back_geom, make_panel_mesh("BackPanel", 2.0f, 2.0f, back_id));
        d.emplace<UpsertInstance>(
            box_inst, InstanceDesc{.name = "Glass", .geometry = box_geom, .transform = Mat4f{}});
        d.emplace<UpsertInstance>(
            back_inst,
            InstanceDesc{.name = "Back",
                         .geometry = back_geom,
                         .transform = make_translation(0.0f, 1.4f, 0.0f)});
        d.emplace<UpsertLight>(
            light_id,
            LightDesc{
                .name = "Key",
                .type = LightType::point,
                .transform = make_translation(1.2f, -1.6f, 1.2f),
                .color = {1.0f, 1.0f, 1.0f},
                .power = 600.0f,
                .size = 0.25f});
        d.emplace<UpsertCamera>(cam_id, make_camera(0.0f, -2.8f, 0.0f));
        d.emplace<SetActiveCamera>(cam_id);
        expect(db.apply(d).committed, "OpenPBR scene commit failed");

        const auto st = render_and_stats(renderer, db.snapshot(), SpectrumKind::xyz3, 8u);
        expect(st.mean_lum() > 0.05,
               "OpenPBR dispersive glass xyz3 render too dark");
        std::cout << "[PASS] MaterialX OpenPBR dispersive glass xyz3 (" << backend
                  << "): lum=" << st.mean_lum() << "\n";
    }

    // 3. DirectMaterialBuilder: conductor, thin-film, random-walk SSS, principled volume
    {
        const auto cond = dmb.build_conductor({
            .name = "GoldConductor",
            .use_physical_nk = true,
            .roughness = 0.14f});
        const auto st_cond = render_single_object_scene(
            renderer, cond, false, {0.15f, 0.15f, 0.15f}, true, SpectrumKind::srgb);
        expect(st_cond.mean_r > 0.04 && st_cond.mean_r > st_cond.mean_b * 1.2,
               "DirectMaterialBuilder conductor failed warm metal check");

        const auto film = dmb.build_thin_film({
            .name = "SoapBubbleFilm",
            .transmissive = true,
            .base_color = {0.95f, 0.95f, 0.95f},
            .roughness = 0.03f,
            .base_ior = 1.45f,
            .film_thickness_nm = 520.0f,
            .film_ior = 1.38f,
            .dispersion_abbe = 30.0f});
        const auto st_film = render_single_object_scene(
            renderer, film, true, {0.4f, 0.45f, 0.5f}, true, SpectrumKind::xyz3);
        expect(st_film.mean_lum() > 0.04,
               "DirectMaterialBuilder thin-film render failed");

        const auto sss = dmb.build_random_walk_sss({
            .name = "MarbleSSS",
            .color = {0.92f, 0.45f, 0.3f},
            .scale = 0.06f});
        const auto st_sss = render_single_object_scene(
            renderer, sss, true, {0.03f, 0.03f, 0.03f}, true, SpectrumKind::srgb);
        expect(st_sss.mean_r > 0.04 && st_sss.mean_r > st_sss.mean_b * 1.2,
               "DirectMaterialBuilder random-walk SSS failed");

        const auto vol = dmb.build_principled_volume({
            .name = "GlowingSmoke",
            .color = {0.8f, 0.65f, 0.5f},
            .density = 1.2f,
            .emission_strength = 1.5f,
            .emission_color = {0.95f, 0.5f, 0.2f}});
        const auto st_vol = render_single_object_scene(
            renderer, vol, true, {0.01f, 0.01f, 0.01f}, false, SpectrumKind::srgb);
        expect(st_vol.mean_r > 0.03 && st_vol.mean_r > st_vol.mean_b * 1.2,
               "DirectMaterialBuilder principled volume on closed cube failed");

        std::cout << "[PASS] DirectMaterialBuilder conductor/thin_film/sss/volume ("
                  << backend << ")\n";
    }

    // 4. Moana RenderMan Pxr* shader network lowering + render verification
    {
        UsdShaderNetwork net;
        net.material_name = "MoanaPalmFrond";
        net.material_inputs["baseColor"].value = Vec3f{0.28f, 0.52f, 0.16f};
        net.material_inputs["roughness"].value = 0.4f;
        net.material_inputs["specularTint"].value = 0.0f;
        net.material_inputs["diffuseTransmission"].value = 0.3f;
        net.material_inputs["surfaceMap"].value = UsdShaderAsset{"frond.ptx"};

        auto &cc = net.add_node("CC", "PxrColorCorrect");
        cc.inputs["gamma"].value = Vec3f{0.45454547f, 0.45454547f, 0.45454547f};
        cc.inputs["inputRGB"].connection = UsdShaderConnection{"__material__", "baseColor"};

        auto &ptex = net.add_node("PtexTex", "PxrPtexture");
        ptex.inputs["filename"].connection = UsdShaderConnection{"__material__", "surfaceMap"};

        auto &blend = net.add_node("Blend", "PxrBlend");
        blend.inputs["operation"].value = std::int64_t{19};
        blend.inputs["bottomRGB"].connection = UsdShaderConnection{"CC", "resultRGB"};
        blend.inputs["topRGB"].connection = UsdShaderConnection{"PtexTex", "resultRGB"};
        blend.inputs["topA"].value = 0.2f;

        auto &tf3 = net.add_node("TF3", "PxrToFloat3");
        tf3.inputs["inputR"].connection = UsdShaderConnection{"Blend", "resultR"};
        tf3.inputs["inputG"].connection = UsdShaderConnection{"Blend", "resultG"};
        tf3.inputs["inputB"].connection = UsdShaderConnection{"Blend", "resultB"};

        auto &bump = net.add_node("Bump", "PxrBump");
        bump.inputs["inputBump"].connection = UsdShaderConnection{"PtexTex", "resultR"};
        bump.inputs["scale"].value = 0.5f;

        auto &bsdf = net.add_node("Bsdf", "PxrDisneyBsdf");
        bsdf.inputs["baseColor"].connection = UsdShaderConnection{"TF3", "resultRGB"};
        bsdf.inputs["roughness"].connection = UsdShaderConnection{"__material__", "roughness"};
        bsdf.inputs["specularTint"].connection = UsdShaderConnection{"__material__", "specularTint"};
        bsdf.inputs["anisotropic"].connection = UsdShaderConnection{"__material__", "unauthored"};
        bsdf.inputs["diffTrans"].connection = UsdShaderConnection{"__material__", "diffuseTransmission"};
        bsdf.inputs["bumpNormal"].connection = UsdShaderConnection{"Bump", "resultN"};
        net.surface_output = UsdShaderConnection{"Bsdf", "bxdf_out"};

        const auto lowered = usd_fe.lower(net);
        expect(lowered.ok(), "Moana PxrDisneyBsdf + PxrColorCorrect + PxrBlend + PxrBump lowering failed");
        const auto st_moana = render_single_object_scene(
            renderer, *lowered.material, false, {0.1f, 0.1f, 0.1f}, true, SpectrumKind::srgb);
        expect(st_moana.mean_g > st_moana.mean_b * 1.2 && st_moana.mean_g > 0.02,
               "Moana frond PxrDisneyBsdf render should remain greenish and sunlit");
        // Verify PxrDisneyBsdf sheen=1.0 on dark basalt uses subtle Burley scale without heavy washout.
        {
            UsdShaderNetwork rock_no_sheen;
            rock_no_sheen.material_name = "LavaRockNoSheen";
            auto &b0 = rock_no_sheen.add_node("B", "PxrDisneyBsdf");
            b0.inputs["baseColor"].value = Vec3f{0.07f, 0.054f, 0.049f};
            b0.inputs["roughness"].value = 0.65f;
            b0.inputs["sheen"].value = 0.0f;
            rock_no_sheen.surface_output = UsdShaderConnection{"B", "bxdf_out"};
            const auto r0 = usd_fe.lower(rock_no_sheen);
            expect(r0.ok(), "LavaRockNoSheen lowering failed");
            UsdShaderNetwork rock_sheen = rock_no_sheen;
            rock_sheen.material_name = "LavaRockSheen1";
            rock_sheen.find_node("B")->inputs["sheen"].value = 1.0f;
            const auto r1 = usd_fe.lower(rock_sheen);
            expect(r1.ok(), "LavaRockSheen1 lowering failed");
            const auto st0 = render_single_object_scene(
                renderer, *r0.material, false, {0.35f, 0.35f, 0.35f}, false, SpectrumKind::srgb);
            const auto st1 = render_single_object_scene(
                renderer, *r1.material, false, {0.35f, 0.35f, 0.35f}, false, SpectrumKind::srgb);
            expect(st0.mean_lum() > 0.005 && st1.mean_lum() < st0.mean_lum() * 1.35,
                   "PxrDisneyBsdf sheen=1.0 on dark basalt washed out excessively");
        }
        std::cout << "[PASS] Moana PxrDisneyBsdf network (" << backend << "): rgb=("
                  << st_moana.mean_r << ", " << st_moana.mean_g << ", " << st_moana.mean_b << ")\n";
    }

    // 5. PxrSurface (osOcean water) & PxrVolume
    {
        UsdShaderNetwork water;
        water.material_name = "OceanWater";
        auto &cc_dt = water.add_node("CC_dt", "PxrColorCorrect");
        cc_dt.inputs["gamma"].value = Vec3f{0.45454547f, 0.45454547f, 0.45454547f};
        cc_dt.inputs["inputRGB"].value = Vec3f{0.37f, 0.9f, 0.64f};
        auto &surf = water.add_node("Water", "PxrSurface");
        surf.inputs["diffuseGain"].value = 0.0f;
        surf.inputs["diffuseTransmitColor"].connection = UsdShaderConnection{"CC_dt", "resultRGB"};
        surf.inputs["diffuseDoubleSided"].value = 1.0f;
        surf.inputs["diffuseTransmitGain"].value = 0.4f;
        surf.inputs["glassIor"].value = 1.33f;
        surf.inputs["glassRoughness"].value = 0.001f;
        surf.inputs["reflectionGain"].value = 1.0f;
        surf.inputs["refractionGain"].value = 1.0f;
        water.surface_output = UsdShaderConnection{"Water", "bxdf_out"};
        const auto w_res = usd_fe.lower(water);
        expect(w_res.ok(), "PxrSurface water lowering failed");
        bool white_glass = false, translucent = false, fresnel = false, sum = false;
        for (const auto &n : w_res.material->shader.nodes()) {
            if (n.type == node_type::glass_bsdf) {
                const auto rit = n.inputs.find("ReflectionTint");
                expect(rit != n.inputs.end() && !rit->second.source && rit->second.value,
                       "Unit reflection gain must be constant");
                const auto *rc = std::get_if<Vec3f>(&rit->second.value->value);
                expect(rc && *rc == Vec3f{1.f, 1.f, 1.f},
                       "ReflectionTint must stay unattenuated");
                const auto tit = n.inputs.find("TransmissionTint");
                expect(tit != n.inputs.end() && !tit->second.source && tit->second.value,
                       "Constant glass transmission partition must stay constant");
                const auto *tc = std::get_if<Vec3f>(&tit->second.value->value);
                const float inv_total = 1.0f / 1.4f;
                expect(tc && std::abs(tc->x - inv_total) < 1.e-5f &&
                           std::abs(tc->y - inv_total) < 1.e-5f &&
                           std::abs(tc->z - inv_total) < 1.e-5f,
                       "TransmissionTint must partition (1-F) cleanly without color tint");
                white_glass = true;
            }
            translucent |= n.type == node_type::translucent_bsdf;
            fresnel |= n.type == node_type::fresnel;
            sum |= n.type == node_type::add_closure;
        }
        expect(white_glass && translucent && fresnel && sum,
               "PxrSurface ocean water must pair glass with Fresnel-gated translucent_bsdf");
        UsdShaderNetwork sheet = water;
        sheet.material_name = "NonRefractiveDoubleSidedSheet";
        sheet.find_node("Water")->inputs["reflectionGain"].value = 0.0f;
        sheet.find_node("Water")->inputs["refractionGain"].value = 0.0f;
        const auto sheet_res = usd_fe.lower(sheet);
        expect(sheet_res.ok(), "Non-refractive double-sided PxrSurface lowering failed");
        bool sheet_has_translucent = false;
        for (const auto &n : sheet_res.material->shader.nodes()) {
            sheet_has_translucent |= n.type == node_type::translucent_bsdf;
        }
        expect(sheet_has_translucent, "Non-refractive double-sided PxrSurface must retain translucent_bsdf");
        auto single = water;
        single.find_node("Water")->inputs.erase("diffuseDoubleSided");
        const auto s_res = usd_fe.lower(single);
        expect(s_res.ok(), "Single-sided PxrSurface lowering failed");
        for (const auto &n : s_res.material->shader.nodes()) {
            expect(n.type != node_type::translucent_bsdf,
                   "Single-sided diffuse must ignore transmit gain");
        }
        const auto st_water = render_single_object_scene(
            renderer, *w_res.material, true, {0.35f, 0.35f, 0.35f}, true, SpectrumKind::srgb);
        expect(st_water.mean_lum() > 0.02 && st_water.mean_g > st_water.mean_r * 1.08,
               "PxrSurface ocean water must tint emerald under neutral light");

        UsdShaderNetwork water_pure = water;
        water_pure.find_node("Water")->inputs["diffuseTransmitGain"].value = 0.0f;
        const auto w_pure_res = usd_fe.lower(water_pure);
        expect(w_pure_res.ok(), "PxrSurface pure refractive water lowering failed");
        for (const auto &n : w_pure_res.material->shader.nodes()) {
            expect(n.type != node_type::translucent_bsdf,
                   "Zero diffuseTransmitGain water must omit translucent_bsdf");
        }
        const auto st_water_pure = render_single_object_scene(
            renderer, *w_pure_res.material, true, {0.35f, 0.35f, 0.35f}, true, SpectrumKind::srgb);
        expect(std::abs(st_water_pure.mean_g - st_water_pure.mean_r) < 0.02 * std::max(st_water_pure.mean_g, 1e-4),
               "PxrSurface pure refractive water under neutral sky must not tint green");

        // Verify PxrPtexture(linearize=0) resolves as Non-Color (no double gamma when paired with PxrColorCorrect),
        // while HwPtexTexture_1 honors sRGB default and sourceColorSpace=raw override.
        {
            UsdShaderNetwork ptex_net;
            ptex_net.material_name = "PtexColorSpaceCheck";
            auto &ptx = ptex_net.add_node("Ptx", "PxrPtexture");
            ptx.inputs["filename"].value = UsdShaderAsset{"surface.ptx"};
            ptx.inputs["linearize"].value = std::int64_t{0};
            auto &cc = ptex_net.add_node("CC", "PxrColorCorrect");
            cc.inputs["gamma"].value = Vec3f{0.45454547f, 0.45454547f, 0.45454547f};
            cc.inputs["inputRGB"].connection = UsdShaderConnection{"Ptx", "resultRGB"};
            auto &bsdf = ptex_net.add_node("Bsdf", "PxrDisneyBsdf");
            bsdf.inputs["baseColor"].connection = UsdShaderConnection{"CC", "resultRGB"};
            ptex_net.surface_output = UsdShaderConnection{"Bsdf", "bxdf_out"};

            ImageColorSpace got_pxr_cs = ImageColorSpace::srgb;
            const auto res_pxr = usd_fe.lower(
                ptex_net,
                [&](std::string_view, ImageColorSpace cs) -> std::optional<ImageId> {
                    got_pxr_cs = cs;
                    return ImageId{1u};
                },
                UsdMaterialLowerOptions{.enable_ptex_textures = true});
            expect(res_pxr.ok(), "PxrPtexture enabled lowering failed");
            expect(got_pxr_cs == ImageColorSpace::data,
                   "PxrPtexture(linearize=0) must resolve ImageColorSpace::data (Non-Color)");
            bool checked_tex_cs = false;
            for (const auto &n : res_pxr.material->shader.nodes()) {
                if (n.type == node_type::image_texture) {
                    const auto pit = n.properties.find("ColorSpace");
                    const auto *s = (pit != n.properties.end()) ? std::get_if<std::string>(&pit->second.value) : nullptr;
                    expect(s != nullptr && *s == "Non-Color",
                           "PxrPtexture(linearize=0) image_texture node must use Non-Color");
                    expect(std::get<std::string>(n.properties.at("Projection").value) == "PTEX",
                           "PxrPtexture must preserve implicit face coordinate sampling");
                    checked_tex_cs = true;
                }
            }
            expect(checked_tex_cs, "Missing image_texture node for PxrPtexture");

            UsdShaderNetwork hw_net;
            hw_net.material_name = "HwPtexColorSpaceCheck";
            auto &hw = hw_net.add_node("HwPtx", "HwPtexTexture_1");
            hw.inputs["filename"].value = UsdShaderAsset{"surface.ptx"};
            auto &ps = hw_net.add_node("Prev", "UsdPreviewSurface");
            ps.inputs["diffuseColor"].connection = UsdShaderConnection{"HwPtx", "rgb"};
            hw_net.surface_output = UsdShaderConnection{"Prev", "surface"};
            ImageColorSpace got_hw_cs = ImageColorSpace::data;
            const auto res_hw = usd_fe.lower(
                hw_net,
                [&](std::string_view, ImageColorSpace cs) -> std::optional<ImageId> {
                    got_hw_cs = cs;
                    return ImageId{2u};
                },
                UsdMaterialLowerOptions{.enable_ptex_textures = true});
            expect(res_hw.ok() && got_hw_cs == ImageColorSpace::srgb,
                   "HwPtexTexture_1 default must resolve ImageColorSpace::srgb");

            hw_net.find_node("HwPtx")->inputs["sourceColorSpace"].value = std::string{"raw"};
            ImageColorSpace got_hw_raw_cs = ImageColorSpace::srgb;
            const auto res_hw_raw = usd_fe.lower(
                hw_net,
                [&](std::string_view, ImageColorSpace cs) -> std::optional<ImageId> {
                    got_hw_raw_cs = cs;
                    return ImageId{3u};
                },
                UsdMaterialLowerOptions{.enable_ptex_textures = true});
            expect(res_hw_raw.ok() && got_hw_raw_cs == ImageColorSpace::data,
                   "HwPtexTexture_1 with sourceColorSpace=raw must resolve ImageColorSpace::data");
        }

        UsdShaderNetwork vol;
        vol.material_name = "DeepWaterVol";
        auto &pv = vol.add_node("Vol", "PxrVolume");
        pv.inputs["diffuseColor"].value = Vec3f{0.2f, 0.6f, 0.5f};
        pv.inputs["densityFloatPrimVar"].value = std::string{"density"};
        pv.inputs["densityFloat"].value = 2.0f;
        vol.surface_output = UsdShaderConnection{"Vol", "bxdf_out"};
        const auto v_res = usd_fe.lower(vol);
        expect(v_res.ok() && v_res.material->shader.root(ShaderDomain::volume).has_value(),
               "PxrVolume lowering failed to produce volume root");
        const auto check_density = [&](const std::string &field, float expected) {
            const auto result = usd_fe.lower(
                vol, {}, UsdMaterialLowerOptions{.meters_per_unit = 0.25f});
            expect(result.ok(), "PxrVolume density translation failed");
            const auto &graph = result.material->shader;
            const auto *node = graph.find(graph.root(ShaderDomain::volume).value().node);
            expect(node && node->type == node_type::principled_volume,
                   "missing volume node");
            expect(std::get<std::string>(node->properties.at("DensityAttribute").value) == field,
                   "unexpected volume field binding");
            const auto &density = node->inputs.at("Density");
            expect(!density.source && std::get<float>(density.value.value().value) == expected,
                   "wrong density precedence or unit conversion");
        };
        check_density("density", 1.0f);
        pv.inputs["densityFloatPrimVar"].value = std::string{};
        check_density("", 8.0f);
        pv.inputs.erase("densityFloatPrimVar");
        check_density("", 8.0f);
        std::cout << "[PASS] Moana PxrSurface, PxrPtexture ColorSpace & PxrVolume (" << backend << ")\n";

        {
            UsdShaderNetwork omni_black;
            omni_black.material_name = "PaperBlackEm";
            auto &ob = omni_black.add_node("Shader", "OmniPBR");
            ob.inputs["enable_emission"].value = true;
            ob.inputs["emissive_color"].value = Vec3f{0.0f, 0.0f, 0.0f};
            ob.inputs["emissive_intensity"].value = 3250.0f;
            omni_black.surface_output = UsdShaderConnection{"Shader", "out"};
            const auto black_res = usd_fe.lower(omni_black);
            expect(black_res.ok(), "OmniPBR constant-black emission lowering failed");
            const auto *black_pbr = black_res.material->shader.find(
                black_res.material->shader.root(ShaderDomain::surface).value().node);
            expect(black_pbr != nullptr &&
                       black_pbr->type == node_type::principled_bsdf &&
                       std::get<float>(black_pbr->inputs.at("EmissionStrength").value.value().value) == 0.0f,
                   "OmniPBR with emissive_color=(0,0,0) and no texture must set EmissionStrength=0");

            UsdShaderNetwork omni_tinted;
            omni_tinted.material_name = "AshesEm";
            auto &ot = omni_tinted.add_node("Shader", "OmniPBR");
            ot.inputs["enable_emission"].value = true;
            ot.inputs["emissive_color_texture"].value = std::string{"ashes_emissive.png"};
            ot.inputs["emissive_color"].value = Vec3f{1.0f, 0.1f, 0.1f};
            ot.inputs["emissive_intensity"].value = 1000.0f;
            omni_tinted.surface_output = UsdShaderConnection{"Shader", "out"};
            const auto tinted_res = usd_fe.lower(
                omni_tinted,
                [&](std::string_view, ImageColorSpace) -> std::optional<ImageId> {
                    return ImageId{7u};
                });
            expect(tinted_res.ok(), "OmniPBR tinted emissive texture lowering failed");
            const auto &tgraph = tinted_res.material->shader;
            const auto *tpbr = tgraph.find(tgraph.root(ShaderDomain::surface).value().node);
            expect(tpbr != nullptr &&
                       std::get<float>(tpbr->inputs.at("EmissionStrength").value.value().value) == 1000.0f,
                   "OmniPBR tinted emission strength mismatch");
            const auto &tem_in = tpbr->inputs.at("EmissionColor");
            expect(tem_in.source.has_value(), "OmniPBR textured emission must connect EmissionColor");
            const auto *tmul = tgraph.find(tem_in.source->node);
            expect(tmul != nullptr && tmul->type == node_type::multiply_color,
                   "OmniPBR emissive_color_texture with non-white emissive_color must insert multiply_color");
            std::cout << "[PASS] OmniPBR emission black guard & texture tint (" << backend << ")\n";

            UsdShaderNetwork dome_net;
            dome_net.material_name = "SkydomeBackdrop";
            auto &dp = dome_net.add_node("Shader", "OmniProject_Environment");
            dp.inputs["skydome_color_tint"].value = Vec3f{0.5f, 0.7f, 1.0f};
            dp.inputs["exposure"].value = 9.0f;
            dome_net.surface_output = UsdShaderConnection{"Shader", "out"};
            const auto dome_res = usd_fe.lower(dome_net);
            expect(dome_res.ok() &&
                       dome_res.material->emission_sampling == EmissionSampling::none,
                   "OmniProject_Environment must set EmissionSampling::none");
            std::cout << "[PASS] OmniProject_Environment EmissionSampling::none (" << backend << ")\n";
        }
    }

    return 0;
}
