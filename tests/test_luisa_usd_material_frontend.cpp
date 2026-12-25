#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/direct_builder.h>
#include <psycles/bridge/usd/graph/builder.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/runtime/context.h>

namespace usd_graph = psycles::adapter::usd::graph;

namespace {

using namespace psycles::scene;
using namespace psycles::compiler;
using namespace psycles::render;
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

[[nodiscard]] ImageStats render_and_stats(Engine &renderer,
                                          const SceneSnapshot &snapshot,
                                          std::string_view spectrum_name,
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
    settings.integrator.spectrum.plugin_name = spectrum_name;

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
    Engine &renderer,
    const MaterialDesc &surface_mat,
    bool closed_box,
    Vec3f world_color,
    bool with_key_light,
    std::string_view spectrum_name,
    const std::optional<ImageDesc> &opt_image = std::nullopt,
    ImageId opt_image_id = ImageId{1u},
    float key_y = -2.4f) {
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
                .transform = make_translation(0.35f, key_y, 0.9f),
                .color = {1.0f, 1.0f, 1.0f},
                .power = 480.0f,
                .size = 0.2f});
    }
    d.emplace<UpsertCamera>(cam_id, make_camera(0.0f, -3.0f, 0.0f));
    d.emplace<SetActiveCamera>(cam_id);
    expect(db.apply(d).committed, "SceneDatabase commit failed");
    return render_and_stats(renderer, db.snapshot(), spectrum_name, 8u);
}

// A color and a scalar deliberately share the same output through an
// identity color correction. The two consumers need different defaults.
void check_disabled_ptex(const std::string &name, Vec3f base,
                         std::optional<Vec3f> missing = std::nullopt) {
    usd_graph::Network net;
    net.material_name = "SharedTexture";
    net.material_inputs["baseColor"].value = base;
    auto &tex = net.add_node(name, "PxrPtexture");
    if (missing) { tex.inputs["missingColor"].value = *missing; }
    auto &cc = net.add_node("Correction", "PxrColorCorrect");
    cc.inputs["inputRGB"].connection = usd_graph::Connection{name, "resultRGB"};
    auto &bsdf = net.add_node("Surface", "PxrDisneyBsdf");
    bsdf.inputs["baseColor"].connection = usd_graph::Connection{"Correction", "resultRGB"};
    bsdf.inputs["roughness"].connection = bsdf.inputs["baseColor"].connection;
    net.surface_output = usd_graph::Connection{"Surface", "bxdf_out"};

    const auto result = usd_graph::MaterialBuilder{}.build(net);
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

    EngineConfig options;
    options.scheduler = (backend == "fallback" || backend == "simd")
                            ? PathScheduler::megakernel
                            : PathScheduler::wavefront_staged;
    options.wavefront_frame_capacity = 4096u;
    Engine renderer{std::move(device), options};

    const usd_graph::MaterialBuilder usd_builder;
    const DirectMaterialBuilder dmb;

    // A MaterialX scalar map can feed both a roughness socket and a
    // height filter. The green channel flip belongs to the normal map.
    {
        usd_graph::Network net;
        net.material_name = "HeightAndRoughness";
        auto &image = net.add_node("Texture", "ND_image_float");
        image.inputs["file"].value = usd_graph::Asset{"height.tif"};
        auto &height = net.add_node("Height", "ND_heighttonormal");
        height.inputs["in"].connection = usd_graph::Connection{"Texture", "out"};
        height.inputs["scale"].value = 2.f;
        for (int i = 0; i < 3; ++i) {
            auto &c = net.add_node("Axis" + std::to_string(i), "ND_extract");
            c.inputs["in"].connection = usd_graph::Connection{"Height", "out"};
            c.inputs["index"].value = static_cast<std::int64_t>(i);
        }
        auto &inv = net.add_node("Invert", "ND_invert");
        inv.inputs["in"].connection = usd_graph::Connection{"Axis1", "out"};
        auto &rgb = net.add_node("RGB", "ND_combine3");
        rgb.inputs["in1"].connection = usd_graph::Connection{"Axis0", "out"};
        rgb.inputs["in2"].connection = usd_graph::Connection{"Invert", "out"};
        rgb.inputs["in3"].connection = usd_graph::Connection{"Axis2", "out"};
        auto &normal = net.add_node("Normal", "ND_normalmap");
        normal.inputs["in"].connection = usd_graph::Connection{"RGB", "out"};
        auto &surface = net.add_node("Surface", "open_pbr_surface");
        surface.inputs["specular_roughness"].connection = usd_graph::Connection{"Texture", "out"};
        surface.inputs["geometry_normal"].connection = usd_graph::Connection{"Normal", "out"};
        net.surface_output = usd_graph::Connection{"Surface", "out"};
        for (const float meters : {0.01f, 1.f}) {
            const auto lowered = usd_builder.build(
                net, [](std::string_view, ImageColorSpace) { return ImageId{17u}; },
                usd_graph::BuildOptions{.meters_per_unit = meters});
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

    // OmniPBR tangent maps. Two constant tilts in the same direction
    // should compose as a sum of angles, not a sum of strengths.
    {
        auto img = make_ppm_checker_image("inclined.ppm", 8u, 8u);
        img.color_space = ImageColorSpace::data;
        auto &data = img.encoded_data;
        for (auto i = data.size() - 8u * 8u * 3u; i < data.size(); i += 3u) {
            data[i] = 160u;
            data[i + 1] = 191u;
            data[i + 2] = 232u;
        }
        const auto probe = [&](float gain, bool detail, std::optional<float> gain2 = {},
                               std::optional<bool> v = {}, bool u = false) {
            usd_graph::Network net;
            net.material_name = "Tilt";
            auto &p = net.add_node("P", "OmniPBR");
            p.inputs["normalmap_texture"].value = std::string{"base.png"};
            p.inputs["bump_factor"].value = gain;
            if (detail) {
                p.inputs["detail_normalmap_texture"].value = std::string{"detail.png"};
                p.inputs["detail_texture_scale"].value = Vec2f{2.f, 3.f};
                if (gain2) p.inputs["detail_bump_factor"].value = *gain2;
            }
            if (v) p.inputs["flip_tangent_v"].value = *v;
            if (u) p.inputs["flip_tangent_u"].value = true;
            net.surface_output = usd_graph::Connection{"P", "out"};
            const ImageId id{18u};
            int images = 0;
            const auto res = usd_builder.build(net, [&](std::string_view, ImageColorSpace cs) {
                expect(cs == ImageColorSpace::data, "MDL normal must be raw");
                ++images;
                return id;
            });
            for (const auto &d : res.diagnostics) {
                std::cerr << d.node_name << "." << d.input_name << " " << d.message << "\n";
            }
            expect(res.ok(), "MDL tangent normal lowering failed");
            const bool have_detail = detail && gain2.value_or(.3f) != 0.f;
            expect(images == (gain != 0.f) + have_detail, "inactive MDL normal was loaded");
            int normals = 0, transforms = 0;
            for (const auto &n : res.material->shader.nodes()) {
                if (n.type == node_type::normal_map) {
                    ++normals;
                    expect(std::get<std::string>(n.properties.at("Convention").value) ==
                               (v.value_or(true) ? "DIRECTX" : "OPENGL"),
                           "MDL tangent V convention mismatch");
                }
                if (n.type == node_type::mapping) {
                    ++transforms;
                    expect(std::get<Vec3f>(n.inputs.at("Scale").value.value().value) ==
                               Vec3f{2.f, 3.f, 1.f}, "MDL detail UV scale mismatch");
                }
            }
            expect(normals == 1 && transforms == have_detail, "MDL normal graph mismatch");
            return render_single_object_scene(renderer, *res.material, false, {}, true,
                                              "srgb", img, id).mean_lum();
        };
        constexpr float q = (65.f * 65.f + 127.f * 127.f) / (209.f * 209.f);
        const double layered = probe(.2f, true);
        const double equivalent = probe(.5f / (1.f - .2f * .3f * q), false);
        const double single = probe(.2f, false);
        const double zero = probe(.2f, true, 0.f, true);
        const double no_base = probe(0.f, true, .2f);
        const double gl = probe(.2f, false, {}, false);
        const double flip_u = probe(.2f, false, {}, true, true);
        std::cout << "MDL tangent luminance: layered=" << layered << " reference=" << equivalent
                  << " single=" << single << " zero=" << zero << " detail=" << no_base
                  << " GL=" << gl << " flipU=" << flip_u << "\n";
        expect(std::abs(layered - equivalent) < 1.e-3 && std::abs(single - layered) > .005,
               "MDL detail reorientation mismatch");
        expect(std::abs(zero - single) < 1.e-4 && std::abs(no_base - single) < 1.e-4,
               "MDL zero-strength normal changed shading");
        expect(std::abs(gl - single) > .005 && std::abs(flip_u - single) > .001,
               "MDL tangent flips do not affect the rendered normal");
    }

    // 1a. UsdPreviewSurface with UsdPrimvarReader_float2 -> UsdTransform2d -> UsdUVTexture (PPM)
    {
        usd_graph::Network net;
        net.material_name = "UsdTexturedChecker";
        auto &pv = net.add_node("Primvar", "UsdPrimvarReader_float2");
        pv.inputs["varname"].value = std::string{"st"};
        auto &xf = net.add_node("Xform", "UsdTransform2d");
        xf.inputs["in"].connection = usd_graph::Connection{"Primvar", "result"};
        xf.inputs["scale"].value = Vec2f{1.0f, 1.0f};
        auto &tex = net.add_node("DiffTex", "UsdUVTexture");
        tex.inputs["file"].value = usd_graph::Asset{"usd_checker.ppm"};
        tex.inputs["st"].connection = usd_graph::Connection{"Xform", "result"};
        auto &ps = net.add_node("PreviewSurface", "UsdPreviewSurface");
        ps.inputs["diffuseColor"].connection = usd_graph::Connection{"DiffTex", "rgb"};
        ps.inputs["roughness"].value = 0.45f;
        net.surface_output = usd_graph::Connection{"PreviewSurface", "surface"};

        const ImageId tex_id{10u};
        const auto lowered = usd_builder.build(
            net, [&](std::string_view, ImageColorSpace) { return tex_id; });
        expect(lowered.ok(), "UsdPreviewSurface textured lowering failed");

        const auto checker_img = make_ppm_checker_image("usd_checker.ppm", 16u, 16u);
        const auto st = render_single_object_scene(
            renderer, *lowered.material, false, {0.02f, 0.02f, 0.02f}, true,
            "srgb", checker_img, tex_id);
        expect(st.mean_r > 0.08 && st.mean_g > 0.08 && st.mean_b < st.mean_g * 0.5,
               "textured UsdPreviewSurface checkerboard did not tint R/G cleanly");
        std::cout << "[PASS] UsdPreviewSurface textured (" << backend
                  << "): rgb=(" << st.mean_r << ", " << st.mean_g << ", " << st.mean_b << ")\n";
    }

    // 1b. UsdPreviewSurface metallic gold vs emissive blue
    {
        usd_graph::Network net_metal;
        net_metal.material_name = "UsdMetal";
        auto &ps_m = net_metal.add_node("PS", "UsdPreviewSurface");
        ps_m.inputs["diffuseColor"].value = Vec3f{0.96f, 0.72f, 0.25f};
        ps_m.inputs["metallic"].value = 1.0f;
        ps_m.inputs["roughness"].value = 0.25f;
        net_metal.surface_output = usd_graph::Connection{"PS", "surface"};
        const auto m_res = usd_builder.build(net_metal);
        expect(m_res.ok(), "UsdPreviewSurface metallic lowering failed");
        const auto st_metal = render_single_object_scene(
            renderer, *m_res.material, false, {0.12f, 0.12f, 0.12f}, true,
            "srgb");
        expect(st_metal.mean_r > 0.04 && st_metal.mean_r > st_metal.mean_b * 1.4,
               "metallic UsdPreviewSurface did not produce warm reflection");

        usd_graph::Network net_emit;
        net_emit.material_name = "UsdEmissive";
        auto &ps_e = net_emit.add_node("PS", "UsdPreviewSurface");
        ps_e.inputs["diffuseColor"].value = Vec3f{0.05f, 0.05f, 0.05f};
        ps_e.inputs["emissiveColor"].value = Vec3f{0.15f, 0.35f, 1.8f};
        net_emit.surface_output = usd_graph::Connection{"PS", "surface"};
        const auto e_res = usd_builder.build(net_emit);
        expect(e_res.ok(), "UsdPreviewSurface emissive lowering failed");
        const auto st_emit = render_single_object_scene(
            renderer, *e_res.material, false, {0.0f, 0.0f, 0.0f}, false,
            "srgb");
        expect(st_emit.mean_b > 0.1 && st_emit.mean_b > st_emit.mean_r * 2.0,
               "emissive UsdPreviewSurface did not emit blue radiance");
        std::cout << "[PASS] UsdPreviewSurface metallic & emissive (" << backend << ")\n";
    }

    // Luminance has a lower bound, while values above one are valid.
    // Exercise the socket on both sides of zero, including a signed signal.
    {
        const auto panel = [&](float value, bool connected) {
            usd_graph::Network net;
            net.material_name = "OpenPbrEmitter";
            if (connected) {
                auto &signal = net.add_node("Signal", "ND_constant_float");
                signal.inputs["value"].value = value;
            }
            auto &s = net.add_node("Emitter", "ND_open_pbr_surface_surfaceshader");
            s.inputs["emission_color"].value = Vec3f{1.f, 1.f, 1.f};
            if (connected) {
                s.inputs["emission_luminance"].connection = usd_graph::Connection{"Signal", "out"};
            } else {
                s.inputs["emission_luminance"].value = value;
            }
            net.surface_output = usd_graph::Connection{"Emitter", "out"};
            const auto lowered = usd_builder.build(net);
            expect(lowered.ok(), "OpenPBR luminance did not lower");
            return render_single_object_scene(renderer, *lowered.material, false,
                                              {0.f, 0.f, 0.f}, false, "srgb").mean_lum();
        };
        const double reference = panel(1.f, false);
        expect(reference > 0.1, "emitter panel was not visible");
        for (const bool connected : {false, true}) {
            expect(std::abs(panel(-.5f, connected)) < 1.e-6,
                   "negative OpenPBR luminance subtracts radiance");
            expect(std::abs(panel(4.f, connected) - 4. * reference) < 1.e-5,
                   "OpenPBR high luminance lost its dynamic range");
        }
        std::cout << "[PASS] OpenPBR luminance range (" << backend << ")\n";
    }

    // A black diffuse substrate must not turn a clear dielectric into ink.
    // Compare a closed object in a white world to avoid lighting dependence.
    {
        const auto glass = [&](Vec3f base, std::optional<Vec3f> transmission) {
            usd_graph::Network net;
            net.material_name = "IndependentTransmission";
            auto &node = net.add_node("Glass", "open_pbr_surface");
            node.inputs["base_color"].value = base;
            node.inputs["specular_ior"].value = 1.1f;
            node.inputs["specular_roughness"].value = 0.03f;
            node.inputs["transmission_weight"].value = 1.0f;
            if (transmission) {
                node.inputs["transmission_color"].value = *transmission;
            }
            net.surface_output = usd_graph::Connection{"Glass", "out"};
            const auto lowered = usd_builder.build(net);
            expect(lowered.ok(), "independent OpenPBR transmission did not lower");
            return render_single_object_scene(renderer, *lowered.material, true,
                                               {1.0f, 1.0f, 1.0f}, false, "srgb");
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

    // In OmniSurface a thin-wall diffuse transmission lobe is purely
    // transmissive. The reflection is the other side of the layer mix.
    {
        const auto panel = [&](float weight, float key_y) {
            usd_graph::Network net;
            net.material_name = "OmniSheetEnergy";
            auto &m = net.add_node("Sheet", "OmniSurface");
            net.surface_output = usd_graph::Connection{"Sheet", "out"};
            m.inputs["specular_reflection_weight"].value = 0.f;
            m.inputs["diffuse_reflection_weight"].value = 1.f;
            m.inputs["thin_walled"].value = true;
            m.inputs["enable_diffuse_transmission"].value = true;
            m.inputs["subsurface_weight"].value = weight;
            m.inputs["subsurface_transmission_color"].value = Vec3f{.8f, .45f, .35f};
            const auto lowered = usd_builder.build(net, {});
            expect(lowered.ok(), "OmniSurface sheet did not lower");
            return render_single_object_scene(renderer, *lowered.material, false, {}, true,
                                               "srgb", std::nullopt, ImageId{1u}, key_y);
        };
        const auto opaque = panel(0.f, -2.4f);
        const auto front = panel(.36f, -2.4f);
        const auto back = panel(.36f, 2.4f);
        const auto leak = panel(1.f, -2.4f);
        const double unit = opaque.mean_lum();
        std::cout << "OmniSurface sheet: unit=" << unit << " reflection=" << front.mean_lum()
                  << " rear=" << back.mean_r << "," << back.mean_g << "," << back.mean_b
                  << " pure front=" << leak.mean_lum() << "\n";
        expect(unit > .02 && leak.mean_lum() < .001 * unit &&
                   std::abs(front.mean_lum() / unit - .64) < .02,
               "OmniSurface BTDF leaked to the reflective hemisphere");
        expect(std::abs(back.mean_r / unit - .36 * .8) < .02 &&
                   std::abs(back.mean_g / unit - .36 * .45) < .02 &&
                   std::abs(back.mean_b / unit - .36 * .35) < .02,
               "OmniSurface BTDF color or mix weight changed");
    }

    // Changing the opaque substrate should have no effect on a fully
    // subsurface sheet, even with no explicitly authored subsurface color.
    {
        const auto sheet = [&](Vec3f base, std::optional<Vec3f> scatter) {
            usd_graph::Network net;
            net.material_name = "SubsurfaceSheet";
            auto &node = net.add_node("Sheet", "open_pbr_surface");
            node.inputs["geometry_thin_walled"].value = true;
            node.inputs["base_color"].value = base;
            node.inputs["subsurface_weight"].value = 1.0f;
            if (scatter) node.inputs["subsurface_color"].value = *scatter;
            net.surface_output = usd_graph::Connection{"Sheet", "out"};
            auto lowered = usd_builder.build(net);
            expect(lowered.ok(), "OpenPBR sheet did not lower");
            const auto &n = lowered.material->shader.nodes().front();
            const auto radius = std::get<Vec3f>(n.inputs.at("SubsurfaceRadius").value->value);
            const float scale = std::get<float>(n.inputs.at("SubsurfaceScale").value->value);
            expect(radius.x == 1.f && radius.y == .5f && radius.z == .25f &&
                       std::abs(scale - .01f) < 1e-6f,
                   "incorrect OpenPBR default mean free path");
            return render_single_object_scene(renderer, *lowered.material, false,
                                               {1.f, 1.f, 1.f}, false, "srgb");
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

        usd_graph::Network net;
        auto &node = net.add_node("Mix", "ND_open_pbr_surface_surfaceshader");
        node.inputs["base_color"].value = Vec3f{1.f, 0.f, 0.f};
        node.inputs["subsurface_color"].value = Vec3f{0.f, 0.f, 1.f};
        node.inputs["subsurface_weight"].value = .25f;
        node.inputs["subsurface_radius"].value = .5f;
        node.inputs["subsurface_radius_scale"].value = Vec3f{1.f, .4f, .2f};
        net.material_name = "MixedSubstrate";
        net.surface_output = usd_graph::Connection{"Mix", "out"};
        const auto mix = usd_builder.build(net);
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
        usd_graph::Network net;
        net.material_name = "LayeredMixture";
        auto &bg = net.add_node("Background", "ND_standard_surface_surfaceshader");
        bg.inputs["metalness"].value = 1.f;
        auto &fg = net.add_node("Foreground", "ND_standard_surface_surfaceshader");
        fg.inputs["transmission"].value = 1.f;
        fg.inputs["specular_IOR"].value = 1.7f;
        fg.inputs["specular_roughness"].value = .03f;
        auto &mix = net.add_node("SurfaceMix", "ND_mix_surfaceshader");
        mix.inputs["bg"].connection = usd_graph::Connection{"Background", "out"};
        mix.inputs["fg"].connection = usd_graph::Connection{"Foreground", "out"};
        net.surface_output = usd_graph::Connection{"SurfaceMix", "out"};
        for (const float factor : {0.f, .95f, 1.f}) {
            if (factor != 0.f) mix.inputs["mix"].value = factor;
            const auto result = usd_builder.build(net);
            expect(result.ok(), "MaterialX surface mix failed to lower");
            const auto &g = result.material->shader;
            const auto *root = g.find(g.root(ShaderDomain::surface).value().node);
            expect(root && root->type == node_type::mix_closure &&
                       std::get<float>(root->inputs.at("Factor").value->value) == factor,
                   "surface mix factor mismatch");
            const auto *a = g.find(root->inputs.at("A").source.value().node);
            const auto *b = g.find(root->inputs.at("B").source.value().node);
            expect(a && b && a != b && std::get<float>(a->inputs.at("Metallic").value->value) == 1.f &&
                       std::get<float>(b->inputs.at("IOR").value->value) == 1.7f &&
                       std::get<float>(b->inputs.at("Roughness").value->value) == .03f,
                   "surface mix swapped foreground and background");
        }
        auto &fg_inputs = net.find_node("Foreground")->inputs;
        fg_inputs["transmission_dispersion"].value = 50.f;
        expect(!usd_builder.build(net).ok(), "branch-local dispersion cannot be represented by a surface mix");
        fg_inputs.erase("transmission_dispersion");
        auto &mask = net.add_node("Mask", "ND_image_float");
        mask.inputs["file"].value = usd_graph::Asset{"mask.exr"};
        net.find_node("SurfaceMix")->inputs["mix"].connection = usd_graph::Connection{"Mask", "out"};
        auto &outer = net.add_node("Outer", "ND_mix_surfaceshader");
        outer.inputs["bg"].connection = usd_graph::Connection{"Foreground", "out"};
        outer.inputs["fg"].connection = usd_graph::Connection{"SurfaceMix", "out"};
        net.surface_output = usd_graph::Connection{"Outer", "out"};
        const auto nested = usd_builder.build(net);
        expect(nested.ok(), "nested MaterialX surface mix failed");
        const auto &g = nested.material->shader;
        const auto *last = g.find(g.root(ShaderDomain::surface).value().node);
        const auto *inner = g.find(last->inputs.at("B").source.value().node);
        expect(last->inputs.at("A").source->node == inner->inputs.at("B").source->node &&
                   inner->inputs.at("Factor").source.has_value(),
               "surface DAG must share closures and preserve the mask");
        outer.inputs["bg"].connection = usd_graph::Connection{"Outer", "out"};
        expect(!usd_builder.build(net).ok(), "cyclic surface mix must fail");
        outer.inputs["bg"].connection.reset();
        expect(!usd_builder.build(net).ok(), "missing surface mix input must fail");
        outer.inputs["bg"].connection = usd_graph::Connection{"Mask", "out"};
        expect(!usd_builder.build(net).ok(), "value node cannot replace a surface");
        std::cout << "[PASS] MaterialX closure mixing, mask, shared branches and cycles\n";
    }

    for (const char *id : {"ND_standard_surface_surfaceshader", "standard_surface"}) {
        usd_graph::Network net;
        net.material_name = "StandardSurfaceFresnel";
        auto &node = net.add_node("Standard", id);
        net.surface_output = usd_graph::Connection{"Standard", "out"};
        node.inputs["specular_IOR"].value = 1.52f;
        node.inputs["specular_roughness"].value = .37f;
        const auto check = [&](float expected) {
            const auto lower = usd_builder.build(net);
            expect(lower.ok(), "Standard Surface dielectric failed to lower");
            const auto &pbr = lower.material->shader.nodes().front();
            const auto value = [&](const char *key) {
                return std::get<float>(pbr.inputs.at(key).value->value);
            };
            expect(value("SpecularIORLevel") == expected && value("IOR") == 1.52f &&
                       value("Roughness") == .37f,
                   "Standard Surface specular weight, IOR or roughness mismatch");
        };
        check(.5f);
        for (float w : {0.f, .25f, .5f, 1.f}) {
            node.inputs["specular"].value = w;
            check(.5f * w);
        }
        node.inputs["specular_weight"].value = .25f;
        check(.125f);
        node.inputs.erase("specular_weight");
        node.inputs["specular"].value.reset();
        node.inputs["specular"].connection = usd_graph::Connection{"Weight", "out"};
        auto &mul = net.add_node("Weight", "ND_multiply_float");
        mul.inputs["in1"].value = .25f;
        const auto lower = usd_builder.build(net);
        expect(lower.ok(), "Standard Surface linked specular failed to lower");
        const auto &graph = lower.material->shader;
        const auto &input = graph.nodes().front().inputs.at("SpecularIORLevel");
        const auto *scale = input.source ? graph.find(input.source->node) : nullptr;
        expect(scale && std::get<std::string>(scale->properties.at("Operation").value) == "MULTIPLY" &&
                   std::get<float>(scale->inputs.at("B").value->value) == .5f,
               "connected specular must be scaled once");
        const auto &a = scale->inputs.at("A");
        const auto *product = a.source ? graph.find(a.source->node) : nullptr;
        expect(product && std::get<float>(product->inputs.at("A").value->value) == .25f &&
                   std::get<float>(product->inputs.at("B").value->value) == 1.f,
               "MaterialX scalar multiply lost its default multiplier");

        auto &normal = net.add_node("NormalMap", "ND_normalmap_float");
        normal.inputs["in"].value = Vec3f{.5f, .5f, 1.f};
        normal.inputs["scale"].value = .05f;
        for (const auto *socket : {"normal", "coat_normal"}) {
            net.find_node("Standard")->inputs[socket].connection = usd_graph::Connection{"NormalMap", "out"};
        }
        const auto mapped = usd_builder.build(net);
        expect(mapped.ok(), "MaterialX scalar normal-map connection failed");
        const auto &shading = mapped.material->shader;
        const auto &link = shading.nodes().front().inputs.at("Normal").source;
        const auto &coat_link = shading.nodes().front().inputs.at("CoatNormal").source;
        expect(link && coat_link && link->node == coat_link->node,
               "a shared tangent-space map must feed both base and coat");
        const auto *nmap = link ? shading.find(link->node) : nullptr;
        expect(nmap && nmap->type == node_type::normal_map &&
                   std::get<float>(nmap->inputs.at("Strength").value->value) == .05f &&
                   std::get<std::string>(nmap->properties.at("Space").value) == "TANGENT",
               "MaterialX normal-map scale or tangent frame changed");
    }

    // Standard Surface directions are in the USD world frame. Base and
    // coat may point in different directions, even without texture nodes.
    for (const bool y_up : {true, false}) {
        usd_graph::Network net;
        net.material_name = "StandardSurfaceDirections";
        auto &node = net.add_node("Standard", "ND_standard_surface_surfaceshader");
        net.surface_output = usd_graph::Connection{"Standard", "out"};
        node.inputs["coat"].value = .5f;
        node.inputs["normal"].value = Vec3f{0.f, 1.f, 0.f};
        node.inputs["coat_normal"].value = Vec3f{0.f, .8f, .6f};
        node.inputs["tangent"].value = Vec3f{.8f, 0.f, .6f};
        const usd_graph::BuildOptions opts{.stage_y_up = y_up};
        const auto lower = usd_builder.build(net, {}, opts);
        expect(lower.ok(), "constant Standard Surface directions failed to lower");
        const auto &graph = lower.material->shader;
        const auto check_axis = [&](const char *socket, Vec3f expected, bool normal) {
            const auto &inputs = graph.nodes().front().inputs;
            expect(inputs.contains(socket) && inputs.at(socket).source,
                   std::string{"missing direction for "} + socket);
            const auto *axis = graph.find(inputs.at(socket).source->node);
            if (normal) {
                expect(axis && axis->type == node_type::vector_to_normal &&
                           axis->inputs.at("Vector").source,
                       "explicit normal needs a typed conversion");
                axis = graph.find(axis->inputs.at("Vector").source->node);
            }
            expect(axis && axis->type == node_type::combine_xyz &&
                       std::get<float>(axis->inputs.at("X").value->value) == expected.x &&
                       std::get<float>(axis->inputs.at("Y").value->value) == expected.y &&
                       std::get<float>(axis->inputs.at("Z").value->value) == expected.z,
                   std::string{"wrong stage rotation for "} + socket);
        };
        check_axis("Normal", y_up ? Vec3f{0.f, 0.f, 1.f} : Vec3f{0.f, 1.f, 0.f}, true);
        check_axis("CoatNormal", y_up ? Vec3f{0.f, -.6f, .8f} : Vec3f{0.f, .8f, .6f}, true);
        check_axis("Tangent", y_up ? Vec3f{.8f, -.6f, 0.f} : Vec3f{.8f, 0.f, .6f}, false);

        // A raw vector connection wins over the constant and needs the
        // same frame conversion. A typed normal-map connection does not.
        node.inputs["coat_normal"].connection = usd_graph::Connection{"Tilt", "out"};
        auto &tilt = net.add_node("Tilt", "ND_combine3");
        tilt.inputs["in2"].value = .8f;
        tilt.inputs["in3"].value = .6f;
        const auto linked = usd_builder.build(net, {}, opts);
        expect(linked.ok(), "connected coat direction failed to lower");
        const auto &g = linked.material->shader;
        const auto &coat = g.nodes().front().inputs.at("CoatNormal");
        const auto *conv = coat.source ? g.find(coat.source->node) : nullptr;
        expect(conv && conv->type == node_type::vector_to_normal && conv->inputs.at("Vector").source,
               "missing linked coat normal");
        const auto *v = g.find(conv->inputs.at("Vector").source->node);
        expect(v && (y_up ? v->type == node_type::combine_xyz && v->inputs.at("Z").source &&
                                v->inputs.at("Z").source->socket == "Y"
                          : v->type == node_type::color_to_vector),
               "raw coat direction must rotate once on Y-up stages only");
    }

    {
        // A smooth dielectric at 60 degrees distinguishes whole-layer weighting
        // from changing IOR to fit the normal-incidence reflectivity.
        usd_graph::Network net;
        net.material_name = "StandardSurfaceLayer";
        auto &s = net.add_node("Layer", "ND_standard_surface_surfaceshader");
        net.surface_output = usd_graph::Connection{"Layer", "out"};
        s.inputs["base_color"].value = Vec3f{0.f, 0.f, 0.f};
        s.inputs["specular"].value = .5f;
        s.inputs["specular_color"].value = Vec3f{1.f, .5f, .25f};
        s.inputs["specular_roughness"].value = 0.f;
        s.inputs["specular_IOR"].value = 1.5f;
        const auto lowered = usd_builder.build(net);
        expect(lowered.ok(), "weighted Standard Surface failed to lower");
        SceneDatabase db;
        SceneDelta d{.base_revision = db.snapshot().revision};
        const MaterialId mat{1u}, world{2u};
        const GeometryId geom{1u};
        auto panel = make_panel_mesh("Oblique", 1.f, 1.f, mat);
        for (auto &p : panel.positions) { p.y = p.z * std::sqrt(3.f); }
        auto cam = make_camera(0.f, -3.f, 0.f);
        cam.projection = CameraProjection::orthographic;
        cam.orthographic_scale = 1.f;
        d.emplace<UpsertMaterial>(mat, *lowered.material);
        d.emplace<UpsertMaterial>(
            world, dmb.build_background({.name = "White", .color = {1.f, 1.f, 1.f},
                                         .strength = 1.f}));
        d.emplace<SetWorldShader>(world);
        d.emplace<UpsertGeometry>(geom, panel);
        d.emplace<UpsertInstance>(InstanceId{1u}, InstanceDesc{
            .name = "Test", .geometry = geom, .transform = Mat4f{}});
        d.emplace<UpsertCamera>(CameraId{1u}, cam);
        d.emplace<SetActiveCamera>(CameraId{1u});
        expect(db.apply(d).committed, "weighted dielectric panel setup failed");
        const auto stats = render_and_stats(renderer, db.snapshot(), "srgb");
        constexpr double weighted_fresnel = .5 * .089186712802;
        expect(std::abs(stats.mean_r - weighted_fresnel) < 1.e-4 &&
                   std::abs(stats.mean_g - .5 * weighted_fresnel) < 1.e-4 &&
                   std::abs(stats.mean_b - .25 * weighted_fresnel) < 1.e-4,
               "specular weight or color changed the Fresnel angle response");
        std::cout << "[PASS] Standard Surface angled reflection " << stats.mean_r << "\n";

        s.inputs["transmission"].value = .5f;
        for (const bool explicit_white : {false, true}) {
            if (explicit_white) { s.inputs["transmission_color"].value = Vec3f{1.f, 1.f, 1.f}; }
            const auto glass = usd_builder.build(net);
            expect(glass.ok(), "weighted Standard Surface glass failed to lower");
            const auto &pbr = glass.material->shader.nodes().front();
            expect(std::get<Vec3f>(pbr.inputs.at("TransmissionTint").value->value).x == 1.f &&
                       std::get<Vec3f>(pbr.inputs.at("BaseColor").value->value).x == 0.f &&
                       std::get<std::string>(pbr.properties.at("TransmissionColorMode").value)
                           == "INDEPENDENT" &&
                       !pbr.properties.contains("LayerModel"),
                   "Standard Surface changed transmission color or layer model");
        }
    }

    {
        usd_graph::Network net;
        net.material_name = "WeightedDielectric";
        auto &node = net.add_node("Layered", "open_pbr_surface");
        net.surface_output = usd_graph::Connection{"Layered", "out"};
        node.inputs["specular_weight"].value = .5f;
        node.inputs["specular_ior"].value = 1.5f;
        node.inputs["specular_roughness"].value = .3f;
        node.inputs["transmission_weight"].value = 1.f;
        node.inputs["thin_film_thickness"].value = 2.f;
        const auto check = [&](float eta, float rough, float nm) {
            const auto lower = usd_builder.build(net);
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
        node.inputs["coat_roughness_anisotropy"].value = .7f;
        node.inputs["geometry_coat_tangent"].value = Vec3f{0.f, 0.f, 1.f};
        node.inputs["geometry_tangent"].value = Vec3f{1.f, 0.f, 0.f};
        node.inputs["geometry_coat_normal"].value = Vec3f{0.f, 1.f, 0.f};
        node.inputs["coat_roughness"].value = .4f;
        node.inputs["thin_film_weight"].value = 1.f;
        const float broadened = std::pow(.0081f + (1.f - 1.f / 1.8f) * .0256f, .25f);
        check(1.8f / 1.5f, broadened, 2000.f);
        node.inputs["coat_weight"].value = .5f;
        check(.5f * (1.5f + 1.8f / 1.5f), .5f * (.3f + broadened), 2000.f);
        node.inputs["coat_weight"].value = 1.f;
        node.inputs["coat_ior"].value = 1.f;
        check(1.5f, .3f, 2000.f);
        node.inputs["coat_ior"].value = 1.8f;
        const auto coat = usd_builder.build(net);
        expect(coat.ok(), "OpenPBR anisotropic coat failed to lower");
        const auto &inputs = coat.material->shader.nodes().front().inputs;
        expect(std::get<float>(inputs.at("CoatAnisotropic").value->value) == .7f &&
                   inputs.at("CoatTangent").source && inputs.at("Tangent").source &&
                   inputs.at("CoatTangent").source->node != inputs.at("Tangent").source->node,
               "coat anisotropy and its independent tangent must reach the BSDF");
        const auto check_axis = [&](const auto &lowered, float y, float z) {
            const auto &graph = lowered.material->shader;
            const auto &bsdf = graph.nodes().front().inputs;
            expect(bsdf.at("CoatNormal").source && bsdf.at("CoatTangent").source,
                   "OpenPBR coat frame missing");
            const auto *axis = graph.find(bsdf.at("CoatTangent").source->node);
            expect(axis && std::get<float>(axis->inputs.at("Y").value->value) == y &&
                       std::get<float>(axis->inputs.at("Z").value->value) == z,
                   "OpenPBR world tangent must use the USD stage up axis");
        };
        check_axis(coat, -1.f, 0.f);
        const auto z_up = usd_builder.build(net, {}, usd_graph::BuildOptions{.stage_y_up = false});
        expect(z_up.ok(), "Z-up OpenPBR coat failed to lower");
        check_axis(z_up, 0.f, 1.f);
        node.inputs.erase("geometry_tangent");
        node.inputs.erase("geometry_coat_tangent");
        node.inputs["specular_roughness_anisotropy"].value = .4f;
        const auto implicit = usd_builder.build(net);
        expect(implicit.ok(), "OpenPBR default tangents failed to lower");
        const auto &g = implicit.material->shader;
        const auto &sockets = g.nodes().front().inputs;
        const auto &base_axis = sockets.at("Tangent").source;
        const auto &coat_axis = sockets.at("CoatTangent").source;
        expect(base_axis && coat_axis && base_axis->node == coat_axis->node,
               "implicit MaterialX tangents must share Tworld");
        const auto *world = g.find(base_axis->node);
        expect(world && world->type == node_type::vector_transform &&
                   std::get<std::string>(world->properties.at("Type").value) == "VECTOR" &&
                   std::get<std::string>(world->properties.at("Convert From").value) == "OBJECT" &&
                   std::get<std::string>(world->properties.at("Convert To").value) == "WORLD" &&
                   world->inputs.at("Vector").source,
               "Tworld needs the forward transform under non-uniform instance scale");
        const auto *uv0 = g.find(world->inputs.at("Vector").source->node);
        expect(uv0 && uv0->type == node_type::attribute &&
                   std::get<std::string>(uv0->properties.at("Attribute").value) == "tangent",
               "implicit MaterialX tangents must follow UV set 0");
        node.inputs["specular_roughness_anisotropy"].value = 0.f;
        node.inputs["coat_roughness_anisotropy"].value = 0.f;
        const auto isotropic = usd_builder.build(net);
        expect(isotropic.ok(), "isotropic OpenPBR failed to lower");
        for (const auto &n : isotropic.material->shader.nodes()) {
            expect(n.type != node_type::attribute && n.type != node_type::tangent,
                   "isotropic BSDF requested an unused UV tangent");
        }
        std::cout << "[PASS] OpenPBR weighted dielectric, coat and film defaults\n";
    }

    {
        usd_graph::Network net;
        net.material_name = "CoatedSubstrate";
        auto &node = net.add_node("Layer", "ND_open_pbr_surface_surfaceshader");
        net.surface_output = usd_graph::Connection{"Layer", "out"};
        node.inputs["base_color"].value = Vec3f{.2f, .5f, .8f};
        node.inputs["coat_weight"].value = 1.f;
        node.inputs["coat_ior"].value = 1.5f;
        node.inputs["transmission_weight"].value = 1.f;
        const auto active = [&] {
            const auto result = usd_builder.build(net);
            expect(result.ok(), "coated substrate failed to lower");
            const auto &inputs = result.material->shader.nodes().front().inputs;
            const auto it = inputs.find("CoatBaseAttenuation");
            return it != inputs.end() && it->second.source.has_value();
        };
        node.inputs["geometry_thin_walled"].value = true;
        node.inputs["specular_weight"].value = 0.f;
        node.inputs["specular_roughness"].value = 0.f;
        node.inputs["coat_roughness"].value = 0.f;
        const auto check_mode = [&](const usd_graph::BuildOptions &options, const char *expected) {
            const auto result = usd_builder.build(net, {}, options);
            expect(result.ok(), "OpenPBR sheet option failed to lower");
            const auto &props = result.material->shader.nodes().front().properties;
            expect(props.contains("ThinWallScattering") &&
                       std::get<std::string>(props.at("ThinWallScattering").value) == expected,
                   "incorrect OpenPBR sheet scattering mode");
        };
        using Mode = usd_graph::OpenPbrThinScattering;
        check_mode({}, "MULTI");
        check_mode({.open_pbr_thin_scattering = Mode::single}, "SINGLE");
        check_mode({.open_pbr_thin_scattering = Mode::cycles}, "CYCLES");
        const auto furnace = [&] {
            const auto result = usd_builder.build(net);
            expect(result.ok(), "white furnace failed to lower");
            const auto &properties = result.material->shader.nodes().front().properties;
            expect(properties.contains("LayerModel") &&
                       std::get<std::string>(properties.at("LayerModel").value) == "OPENPBR",
                   "missing OpenPBR sheet and fuzz semantics");
            return render_single_object_scene(renderer, *result.material, false,
                                              {1.f, 1.f, 1.f}, false, "srgb");
        };
        const auto neutral_sheet = [](const ImageStats &image, double y) {
            return std::abs(image.mean_r - y) < .002 && std::abs(image.mean_g - y) < .002 &&
                   std::abs(image.mean_b - y) < .002;
        };
        const auto clear = furnace();
        expect(!active(), "a transparent substrate retained diffuse darkening");
        node.inputs["base_color"].value = Vec3f{1.f, 1.f, 1.f};
        const auto white = furnace();
        node.inputs["base_color"].value = Vec3f{.2f, .5f, .8f};
        node.inputs["coat_weight"].value = 0.f;
        const auto bare = furnace();
        node.inputs["coat_weight"].value = 1.f;
        // Adobe OpenPBR 38f6f0db, thin glass at zero specular weight.
        // Reflection is index matched to the coat. Transmission sees the
        // outer medium (n=1) and window (n=1.5). At normal incidence:
        // F + (1-F)^2/(1+F) = 0.926154 for F=.04. The 45-degree camera
        // also sees the white background around the 2.2-wide panel at distance 3.
        constexpr double coated_mean = .941710;
        std::cout << "OpenPBR sheet furnace (" << backend << ") covered="
                  << clear.mean_r << "," << clear.mean_g << "," << clear.mean_b
                  << " white=" << white.mean_r << " bare=" << bare.mean_r << "\n";
        expect(neutral_sheet(bare, 1.), "an uncoated clear sheet absorbed light");
        expect(neutral_sheet(clear, coated_mean) && neutral_sheet(white, coated_mean),
               "incorrect coated window response");
        expect(std::abs(clear.mean_r - white.mean_r) < 1.e-5 &&
                   std::abs(clear.mean_g - white.mean_g) < 1.e-5 &&
                   std::abs(clear.mean_b - white.mean_b) < 1.e-5,
               "the unused base color affected a transparent sheet");
        node.inputs["transmission_weight"].value = 0.f;
        expect(active(), "default coat darkening missing on a diffuse substrate");
        const auto coated = furnace();
        // With the base specular layer disabled its IOR must not affect
        // the substrate albedo or the effective roughness used for K.
        node.inputs["specular_ior"].value = 3.f;
        const auto no_spec = furnace();
        expect(std::abs(coated.mean_r - no_spec.mean_r) < .002 &&
                   std::abs(coated.mean_g - no_spec.mean_g) < .002 &&
                   std::abs(coated.mean_b - no_spec.mean_b) < .002,
               "base IOR leaked into coat darkening at zero specular weight");
        node.inputs["specular_ior"].value = 1.5f;
        node.inputs["coat_darkening"].value = 0.f;
        expect(!active(), "disabled darkening retained a graph dependency");
        const auto plain = furnace();
        expect(coated.mean_r < plain.mean_r && coated.mean_g < plain.mean_g &&
                   coated.mean_b < plain.mean_b,
               "a neutral coat must darken a non-white diffuse substrate");
        node.inputs["coat_darkening"].value = .5f;
        expect(active(), "partial coat darkening was ignored");
        node.inputs["coat_ior"].value = 1.f;
        expect(!active(), "index-matched coat should leave the base unchanged");
        node.inputs["coat_ior"].value = 1.5f;
        node.inputs["coat_weight"].value = 0.f;
        expect(!active(), "zero coat retained base attenuation");
        std::cout << "[PASS] OpenPBR coat substrate controls and clear sheet\n";
    }

    {
        usd_graph::Network net;
        net.material_name = "AttenuatingMedium";
        auto &node = net.add_node("Medium", "open_pbr_surface");
        node.inputs["transmission_weight"].value = 1.f;
        node.inputs["specular_ior"].value = 1.01f;
        node.inputs["specular_roughness"].value = 0.f;
        net.surface_output = usd_graph::Connection{"Medium", "out"};
        const auto medium = [&](float depth, Vec3f t, Vec3f scatter, bool thin = false) {
            node.inputs["transmission_depth"].value = depth;
            node.inputs["transmission_color"].value = t;
            node.inputs["transmission_scatter"].value = scatter;
            node.inputs["geometry_thin_walled"].value = thin;
            const auto result = usd_builder.build(net);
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
                                               {1.f, 1.f, 1.f}, false, "srgb");
        };
        const auto dark = render(thick);
        const auto light = render(thin);
        expect(light.mean_r > dark.mean_r + .04 && dark.mean_g > dark.mean_r + .08 &&
                   std::abs(light.mean_g - dark.mean_g) < .08,
               "distance-dependent attenuation missing in closed glass");
        std::cout << "[PASS] OpenPBR volume coefficients and transmission depth (" << backend
                  << ") 50cm R=" << dark.mean_r << " 200cm R=" << light.mean_r << "\n";
    }

    // 2. MaterialX / OpenPBR dispersive glass under "xyz3"
    {
        usd_graph::Network net;
        net.material_name = "OpenPbrDispersiveGlass";
        auto &opbr = net.add_node("OpenPBR", "ND_open_pbr_surface_surfaceshader");
        opbr.inputs["transmission_weight"].value = 1.0f;
        opbr.inputs["transmission_color"].value = Vec3f{0.96f, 0.99f, 1.0f};
        opbr.inputs["specular_ior"].value = 1.54f;
        opbr.inputs["specular_roughness"].value = 0.02f;
        opbr.inputs["transmission_dispersion_abbe_number"].value = 22.0f;
        net.surface_output = usd_graph::Connection{"OpenPBR", "out"};

        const auto lowered = usd_builder.build(net);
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

        const auto st = render_and_stats(renderer, db.snapshot(), "xyz3", 8u);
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
            renderer, cond, false, {0.15f, 0.15f, 0.15f}, true, "srgb");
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
            renderer, film, true, {0.4f, 0.45f, 0.5f}, true, "xyz3");
        expect(st_film.mean_lum() > 0.04,
               "DirectMaterialBuilder thin-film render failed");

        const auto sss = dmb.build_random_walk_sss({
            .name = "MarbleSSS",
            .color = {0.92f, 0.45f, 0.3f},
            .scale = 0.06f});
        const auto st_sss = render_single_object_scene(
            renderer, sss, true, {0.03f, 0.03f, 0.03f}, true, "srgb");
        expect(st_sss.mean_r > 0.04 && st_sss.mean_r > st_sss.mean_b * 1.2,
               "DirectMaterialBuilder random-walk SSS failed");

        const auto vol = dmb.build_principled_volume({
            .name = "GlowingSmoke",
            .color = {0.8f, 0.65f, 0.5f},
            .density = 1.2f,
            .emission_strength = 1.5f,
            .emission_color = {0.95f, 0.5f, 0.2f}});
        const auto st_vol = render_single_object_scene(
            renderer, vol, true, {0.01f, 0.01f, 0.01f}, false, "srgb");
        expect(st_vol.mean_r > 0.03 && st_vol.mean_r > st_vol.mean_b * 1.2,
               "DirectMaterialBuilder principled volume on closed cube failed");

        std::cout << "[PASS] DirectMaterialBuilder conductor/thin_film/sss/volume ("
                  << backend << ")\n";
    }

    // 4. Moana RenderMan Pxr* shader network lowering + render verification
    {
        usd_graph::Network net;
        net.material_name = "MoanaPalmFrond";
        net.material_inputs["baseColor"].value = Vec3f{0.28f, 0.52f, 0.16f};
        net.material_inputs["roughness"].value = 0.4f;
        net.material_inputs["specularTint"].value = 0.0f;
        net.material_inputs["diffuseTransmission"].value = 0.3f;
        net.material_inputs["surfaceMap"].value = usd_graph::Asset{"frond.ptx"};

        auto &cc = net.add_node("CC", "PxrColorCorrect");
        cc.inputs["gamma"].value = Vec3f{0.45454547f, 0.45454547f, 0.45454547f};
        cc.inputs["inputRGB"].connection = usd_graph::Connection{"__material__", "baseColor"};

        auto &ptex = net.add_node("PtexTex", "PxrPtexture");
        ptex.inputs["filename"].connection = usd_graph::Connection{"__material__", "surfaceMap"};

        auto &blend = net.add_node("Blend", "PxrBlend");
        blend.inputs["operation"].value = std::int64_t{19};
        blend.inputs["bottomRGB"].connection = usd_graph::Connection{"CC", "resultRGB"};
        blend.inputs["topRGB"].connection = usd_graph::Connection{"PtexTex", "resultRGB"};
        blend.inputs["topA"].value = 0.2f;

        auto &tf3 = net.add_node("TF3", "PxrToFloat3");
        tf3.inputs["inputR"].connection = usd_graph::Connection{"Blend", "resultR"};
        tf3.inputs["inputG"].connection = usd_graph::Connection{"Blend", "resultG"};
        tf3.inputs["inputB"].connection = usd_graph::Connection{"Blend", "resultB"};

        auto &bump = net.add_node("Bump", "PxrBump");
        bump.inputs["inputBump"].connection = usd_graph::Connection{"PtexTex", "resultR"};
        bump.inputs["scale"].value = 0.5f;

        auto &bsdf = net.add_node("Bsdf", "PxrDisneyBsdf");
        bsdf.inputs["baseColor"].connection = usd_graph::Connection{"TF3", "resultRGB"};
        bsdf.inputs["roughness"].connection = usd_graph::Connection{"__material__", "roughness"};
        bsdf.inputs["specularTint"].connection = usd_graph::Connection{"__material__", "specularTint"};
        bsdf.inputs["anisotropic"].connection = usd_graph::Connection{"__material__", "unauthored"};
        bsdf.inputs["diffTrans"].connection = usd_graph::Connection{"__material__", "diffuseTransmission"};
        bsdf.inputs["bumpNormal"].connection = usd_graph::Connection{"Bump", "resultN"};
        net.surface_output = usd_graph::Connection{"Bsdf", "bxdf_out"};

        const auto lowered = usd_builder.build(net);
        expect(lowered.ok(), "Moana PxrDisneyBsdf + PxrColorCorrect + PxrBlend + PxrBump lowering failed");
        const auto st_moana = render_single_object_scene(
            renderer, *lowered.material, false, {0.1f, 0.1f, 0.1f}, true, "srgb");
        expect(st_moana.mean_g > st_moana.mean_b * 1.2 && st_moana.mean_g > 0.02,
               "Moana frond PxrDisneyBsdf render should remain greenish and sunlit");
        // Verify PxrDisneyBsdf sheen=1.0 on dark basalt uses subtle Burley scale without heavy washout.
        {
            usd_graph::Network rock_no_sheen;
            rock_no_sheen.material_name = "LavaRockNoSheen";
            auto &b0 = rock_no_sheen.add_node("B", "PxrDisneyBsdf");
            b0.inputs["baseColor"].value = Vec3f{0.07f, 0.054f, 0.049f};
            b0.inputs["roughness"].value = 0.65f;
            b0.inputs["sheen"].value = 0.0f;
            rock_no_sheen.surface_output = usd_graph::Connection{"B", "bxdf_out"};
            const auto r0 = usd_builder.build(rock_no_sheen);
            expect(r0.ok(), "LavaRockNoSheen lowering failed");
            usd_graph::Network rock_sheen = rock_no_sheen;
            rock_sheen.material_name = "LavaRockSheen1";
            rock_sheen.find_node("B")->inputs["sheen"].value = 1.0f;
            const auto r1 = usd_builder.build(rock_sheen);
            expect(r1.ok(), "LavaRockSheen1 lowering failed");
            const auto st0 = render_single_object_scene(
                renderer, *r0.material, false, {0.35f, 0.35f, 0.35f}, false, "srgb");
            const auto st1 = render_single_object_scene(
                renderer, *r1.material, false, {0.35f, 0.35f, 0.35f}, false, "srgb");
            expect(st0.mean_lum() > 0.005 && st1.mean_lum() < st0.mean_lum() * 1.35,
                   "PxrDisneyBsdf sheen=1.0 on dark basalt washed out excessively");
        }
        std::cout << "[PASS] Moana PxrDisneyBsdf network (" << backend << "): rgb=("
                  << st_moana.mean_r << ", " << st_moana.mean_g << ", " << st_moana.mean_b << ")\n";
    }

    // 5. PxrSurface (osOcean water) & PxrVolume
    {
        usd_graph::Network water;
        water.material_name = "OceanWater";
        auto &cc_dt = water.add_node("CC_dt", "PxrColorCorrect");
        cc_dt.inputs["gamma"].value = Vec3f{0.45454547f, 0.45454547f, 0.45454547f};
        cc_dt.inputs["inputRGB"].value = Vec3f{0.37f, 0.9f, 0.64f};
        auto &surf = water.add_node("Water", "PxrSurface");
        surf.inputs["diffuseGain"].value = 0.0f;
        surf.inputs["diffuseTransmitColor"].connection = usd_graph::Connection{"CC_dt", "resultRGB"};
        surf.inputs["diffuseDoubleSided"].value = 1.0f;
        surf.inputs["diffuseTransmitGain"].value = 0.4f;
        surf.inputs["glassIor"].value = 1.33f;
        surf.inputs["glassRoughness"].value = 0.001f;
        surf.inputs["reflectionGain"].value = 1.0f;
        surf.inputs["refractionGain"].value = 1.0f;
        water.surface_output = usd_graph::Connection{"Water", "bxdf_out"};
        const auto w_res = usd_builder.build(water);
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
        usd_graph::Network sheet = water;
        sheet.material_name = "NonRefractiveDoubleSidedSheet";
        sheet.find_node("Water")->inputs["reflectionGain"].value = 0.0f;
        sheet.find_node("Water")->inputs["refractionGain"].value = 0.0f;
        const auto sheet_res = usd_builder.build(sheet);
        expect(sheet_res.ok(), "Non-refractive double-sided PxrSurface lowering failed");
        bool sheet_has_translucent = false;
        for (const auto &n : sheet_res.material->shader.nodes()) {
            sheet_has_translucent |= n.type == node_type::translucent_bsdf;
        }
        expect(sheet_has_translucent, "Non-refractive double-sided PxrSurface must retain translucent_bsdf");
        auto single = water;
        single.find_node("Water")->inputs.erase("diffuseDoubleSided");
        const auto s_res = usd_builder.build(single);
        expect(s_res.ok(), "Single-sided PxrSurface lowering failed");
        for (const auto &n : s_res.material->shader.nodes()) {
            expect(n.type != node_type::translucent_bsdf,
                   "Single-sided diffuse must ignore transmit gain");
        }
        const auto st_water = render_single_object_scene(
            renderer, *w_res.material, true, {0.35f, 0.35f, 0.35f}, true, "srgb");
        expect(st_water.mean_lum() > 0.02 && st_water.mean_g > st_water.mean_r * 1.08,
               "PxrSurface ocean water must tint emerald under neutral light");

        usd_graph::Network water_pure = water;
        water_pure.find_node("Water")->inputs["diffuseTransmitGain"].value = 0.0f;
        const auto w_pure_res = usd_builder.build(water_pure);
        expect(w_pure_res.ok(), "PxrSurface pure refractive water lowering failed");
        for (const auto &n : w_pure_res.material->shader.nodes()) {
            expect(n.type != node_type::translucent_bsdf,
                   "Zero diffuseTransmitGain water must omit translucent_bsdf");
        }
        const auto st_water_pure = render_single_object_scene(
            renderer, *w_pure_res.material, true, {0.35f, 0.35f, 0.35f}, true, "srgb");
        expect(std::abs(st_water_pure.mean_g - st_water_pure.mean_r) < 0.02 * std::max(st_water_pure.mean_g, 1e-4),
               "PxrSurface pure refractive water under neutral sky must not tint green");

        // Verify PxrPtexture(linearize=0) resolves as Non-Color (no double gamma when paired with PxrColorCorrect),
        // while HwPtexTexture_1 honors sRGB default and sourceColorSpace=raw override.
        {
            usd_graph::Network ptex_net;
            ptex_net.material_name = "PtexColorSpaceCheck";
            auto &ptx = ptex_net.add_node("Ptx", "PxrPtexture");
            ptx.inputs["filename"].value = usd_graph::Asset{"surface.ptx"};
            ptx.inputs["linearize"].value = std::int64_t{0};
            auto &cc = ptex_net.add_node("CC", "PxrColorCorrect");
            cc.inputs["gamma"].value = Vec3f{0.45454547f, 0.45454547f, 0.45454547f};
            cc.inputs["inputRGB"].connection = usd_graph::Connection{"Ptx", "resultRGB"};
            auto &bsdf = ptex_net.add_node("Bsdf", "PxrDisneyBsdf");
            bsdf.inputs["baseColor"].connection = usd_graph::Connection{"CC", "resultRGB"};
            ptex_net.surface_output = usd_graph::Connection{"Bsdf", "bxdf_out"};

            ImageColorSpace got_pxr_cs = ImageColorSpace::srgb;
            const auto res_pxr = usd_builder.build(
                ptex_net,
                [&](std::string_view, ImageColorSpace cs) -> std::optional<ImageId> {
                    got_pxr_cs = cs;
                    return ImageId{1u};
                },
                usd_graph::BuildOptions{.enable_ptex_textures = true});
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

            usd_graph::Network hw_net;
            hw_net.material_name = "HwPtexColorSpaceCheck";
            auto &hw = hw_net.add_node("HwPtx", "HwPtexTexture_1");
            hw.inputs["filename"].value = usd_graph::Asset{"surface.ptx"};
            auto &ps = hw_net.add_node("Prev", "UsdPreviewSurface");
            ps.inputs["diffuseColor"].connection = usd_graph::Connection{"HwPtx", "rgb"};
            hw_net.surface_output = usd_graph::Connection{"Prev", "surface"};
            ImageColorSpace got_hw_cs = ImageColorSpace::data;
            const auto res_hw = usd_builder.build(
                hw_net,
                [&](std::string_view, ImageColorSpace cs) -> std::optional<ImageId> {
                    got_hw_cs = cs;
                    return ImageId{2u};
                },
                usd_graph::BuildOptions{.enable_ptex_textures = true});
            expect(res_hw.ok() && got_hw_cs == ImageColorSpace::srgb,
                   "HwPtexTexture_1 default must resolve ImageColorSpace::srgb");

            hw_net.find_node("HwPtx")->inputs["sourceColorSpace"].value = std::string{"raw"};
            ImageColorSpace got_hw_raw_cs = ImageColorSpace::srgb;
            const auto res_hw_raw = usd_builder.build(
                hw_net,
                [&](std::string_view, ImageColorSpace cs) -> std::optional<ImageId> {
                    got_hw_raw_cs = cs;
                    return ImageId{3u};
                },
                usd_graph::BuildOptions{.enable_ptex_textures = true});
            expect(res_hw_raw.ok() && got_hw_raw_cs == ImageColorSpace::data,
                   "HwPtexTexture_1 with sourceColorSpace=raw must resolve ImageColorSpace::data");
        }

        usd_graph::Network vol;
        vol.material_name = "DeepWaterVol";
        auto &pv = vol.add_node("Vol", "PxrVolume");
        pv.inputs["diffuseColor"].value = Vec3f{0.2f, 0.6f, 0.5f};
        pv.inputs["densityFloatPrimVar"].value = std::string{"density"};
        pv.inputs["densityFloat"].value = 2.0f;
        vol.surface_output = usd_graph::Connection{"Vol", "bxdf_out"};
        const auto v_res = usd_builder.build(vol);
        expect(v_res.ok() && v_res.material->shader.root(ShaderDomain::volume).has_value(),
               "PxrVolume lowering failed to produce volume root");
        const auto check_density = [&](const std::string &field, float expected) {
            const auto result = usd_builder.build(
                vol, {}, usd_graph::BuildOptions{.meters_per_unit = 0.25f});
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
            usd_graph::Network omni_black;
            omni_black.material_name = "PaperBlackEm";
            auto &ob = omni_black.add_node("Shader", "OmniPBR");
            ob.inputs["enable_emission"].value = true;
            ob.inputs["emissive_color"].value = Vec3f{0.0f, 0.0f, 0.0f};
            ob.inputs["emissive_intensity"].value = 3250.0f;
            omni_black.surface_output = usd_graph::Connection{"Shader", "out"};
            const auto black_res = usd_builder.build(omni_black);
            expect(black_res.ok(), "OmniPBR constant-black emission lowering failed");
            const auto *black_pbr = black_res.material->shader.find(
                black_res.material->shader.root(ShaderDomain::surface).value().node);
            expect(black_pbr != nullptr &&
                       black_pbr->type == node_type::principled_bsdf &&
                       std::get<float>(black_pbr->inputs.at("EmissionStrength").value.value().value) == 0.0f,
                   "OmniPBR with emissive_color=(0,0,0) and no texture must set EmissionStrength=0");

            // Cross-checked with the MDL SDK CPU baker and both Kit 106
            // and 110 OmniPBR. Compare before the closure squares roughness.
            usd_graph::Network omni;
            omni.material_name = "PbrParameters";
            auto &ot = omni.add_node("Shader", "OmniPBR");
            omni.surface_output = usd_graph::Connection{"Shader", "out"};
            auto lower_omni = [&]() {
                auto result = usd_builder.build(omni, [](std::string_view, ImageColorSpace) {
                    return ImageId{7u};
                });
                expect(result.ok(), "OmniPBR parameter lowering failed");
                return std::move(*result.material);
            };
            auto surface = [](const MaterialDesc &mat) {
                const auto &g = mat.shader;
                return g.find(g.root(ShaderDomain::surface).value().node);
            };
            auto scalar = [&](const MaterialDesc &mat, const std::string &key) {
                const auto &v = surface(mat)->inputs.at(key);
                expect(!v.source && v.value.has_value(), "expected folded scalar");
                return std::get<float>(v.value->value);
            };
            auto source = [&](const MaterialDesc &mat, const std::string &key) {
                const auto &v = surface(mat)->inputs.at(key);
                expect(v.source.has_value(), "expected signal");
                return mat.shader.find(v.source->node);
            };

            ot.inputs["enable_emission"].value = true;
            ot.inputs["emissive_color"].value = Vec3f{1.f, .1f, .1f};
            expect(scalar(lower_omni(), "EmissionStrength") == 40.f,
                   "OmniPBR emission default strength");
            ot.inputs["emissive_intensity"].value = 1000.f;
            ot.inputs["emissive_color_texture"].value = std::string{"glowing.png"};
            const auto textured = lower_omni();
            expect(scalar(textured, "EmissionStrength") == 1000.f &&
                       source(textured, "EmissionColor")->type == node_type::image_texture,
                   "OmniPBR emission texture must replace the constant color");
            ot.inputs["emissive_mask_texture"].value = std::string{"mask.png"};
            const auto masked = lower_omni();
            expect(source(masked, "EmissionColor")->type == node_type::multiply_color,
                   "OmniPBR emissive mask must multiply texture emission");

            ot.inputs.clear();
            ot.inputs["reflection_roughness_constant"].value = .7f;
            ot.inputs["reflection_roughness_texture_influence"].value = 1.f;
            ot.inputs["reflectionroughness_texture"].value = std::string{};
            expect(scalar(lower_omni(), "Roughness") == 0.f, "MDL empty lookup is zero");
            ot.inputs["reflection_roughness_constant"].value = .8f;
            ot.inputs["reflection_roughness_texture_influence"].value = .6f;
            const auto r = scalar(lower_omni(), "Roughness");
            expect(std::abs(r * r - .1024f) < 1.e-6f, "MDL missing map influence");
            ot.inputs["reflectionroughness_texture"].value = std::string{"r.png"};
            ot.inputs["metallic_texture"].value = std::string{"m.png"};
            ot.inputs["metallic_constant"].value = .25f;
            const auto mix = lower_omni();
            expect(source(mix, "Roughness")->type == node_type::mix_float &&
                       scalar(mix, "Metallic") == .25f, "OmniPBR default texture influence");
            const auto missing = usd_builder.build(omni, [](std::string_view, ImageColorSpace) {
                return std::optional<ImageId>{};
            });
            expect(!missing.ok(), "an unresolved file must not silently become an empty handle");

            ot.inputs.clear();
            ot.inputs["enable_opacity"].value = true;
            ot.inputs["opacity_constant"].value = .3f;
            ot.inputs["opacity_threshold"].value = .3f;
            expect(scalar(lower_omni(), "Alpha") == 1.f, "threshold must include equality");
            ot.inputs.erase("opacity_threshold");
            ot.inputs["opacity_texture"].value = std::string{"alpha.png"};
            expect(scalar(lower_omni(), "Alpha") == .3f, "opacity texture defaults off");
            ot.inputs["enable_opacity_texture"].value = true;
            for (int mode = 0; mode < 4; ++mode) {
                if (mode == 1) ot.inputs.erase("opacity_mode");
                else ot.inputs["opacity_mode"].value = static_cast<std::int64_t>(mode);
                const auto mat = lower_omni();
                const auto *src = source(mat, "Alpha");
                if (mode == 0) {
                    expect(src->type == node_type::image_texture &&
                               surface(mat)->inputs.at("Alpha").source->socket == "Alpha",
                           "opacity texture alpha");
                } else if (mode == 3) {
                    expect(std::get<std::string>(src->properties.at("Operation").value) == "MAXIMUM",
                           "opacity texture maximum");
                } else {
                    expect(src->type == node_type::vector_math, "expected RGB projection");
                    const auto w = std::get<Vec3f>(src->inputs.at("B").value.value().value);
                    const auto f = (160.f * w.x + 191.f * w.y + 232.f * w.z) / 255.f;
                    expect(std::abs(f - (mode == 1 ? .76209152f : .73476917f)) < 1.e-6f,
                           "MDL mono channel weights");
                }
            }
            std::cout << "[PASS] OmniPBR emission, roughness and opacity (" << backend << ")\n";

            usd_graph::Network glass;
            glass.material_name = "GlassParameters";
            auto &gs = glass.add_node("Dielectric", "OmniGlass_Opacity");
            glass.surface_output = usd_graph::Connection{"Dielectric", "out"};
            const auto glass_mat = [&]() {
                auto res = usd_builder.build(glass, [](std::string_view, ImageColorSpace) {
                    return ImageId{19u};
                });
                expect(res.ok(), "OmniGlass lowering failed");
                return std::move(*res.material);
            };
            gs.inputs["glass_color"].value = Vec3f{.86f, 1.f, .848f};
            gs.inputs["reflection_color"].value = Vec3f{.1f, .2f, .3f};
            gs.inputs["absorption_coeff"].value = Vec3f{12.f, 3.f, 5.f};
            gs.inputs["frosting_roughness"].value = .4f;
            gs.inputs["depth"].value = .034f;
            const auto solid = glass_mat();
            const auto *wall = surface(solid);
            const auto vol = solid.shader.root(ShaderDomain::volume);
            expect(vol && !std::get<bool>(wall->inputs.at("ThinWall").value->value) &&
                       std::get<Vec3f>(solid.shader.find(vol->node)->inputs.at(
                           "AbsorptionCoefficients").value->value) == Vec3f{.034f, .034f, .034f},
                   "OmniGlass solid must use absorption per meter");
            expect(scalar(solid, "Roughness") == .4f &&
                       std::get<std::string>(wall->properties.at("TransmissionColorMode").value) ==
                           "INDEPENDENT" &&
                       std::get<Vec3f>(wall->inputs.at("TransmissionTint").value->value) ==
                           Vec3f{.86f, 1.f, .848f} &&
                       std::get<Vec3f>(wall->inputs.at("SpecularTint").value->value) ==
                           Vec3f{.1f, .2f, .3f},
                   "OmniGlass reflection or transmission tint mismatch");
            gs.inputs["use_glass_color_texture"].value = false;
            gs.inputs["glass_color_texture"].value = std::string{"transmission.png"};
            gs.inputs["reflection_color_texture"].value = std::string{"reflection.png"};
            gs.inputs["roughness_texture"].value = std::string{"frost.png"};
            gs.inputs["cutout_opacity_texture"].value = std::string{"cutout.png"};
            gs.inputs["enable_opacity"].value = false;
            const auto film = glass_mat();
            expect(!film.shader.root(ShaderDomain::volume) &&
                       std::get<bool>(surface(film)->inputs.at("ThinWall").value->value) &&
                       !surface(film)->inputs.contains("Alpha"),
                   "disabled OmniGlass cutout should make a sheet without driving alpha");
            expect(source(film, "TransmissionTint")->type == node_type::image_texture &&
                       source(film, "SpecularTint")->type == node_type::image_texture &&
                       std::get<std::string>(source(film, "Roughness")->properties.at(
                           "Operation").value) == "MAXIMUM",
                   "OmniGlass needs independent color maps and the largest roughness channel");
            gs.inputs["enable_opacity"].value = true;
            gs.inputs["cutout_opacity_mono_source"].value = std::string{"base::mono_average"};
            const auto cut = glass_mat();
            expect(source(cut, "Alpha")->type == node_type::vector_math,
                   "enabled OmniGlass cutout must honor its channel selection");
            std::cout << "[PASS] OmniGlass surface, volume and opacity (" << backend << ")\n";

            usd_graph::Network fiber;
            fiber.material_name = "TwoSided";
            auto &os = fiber.add_node("Fabric", "OmniSurface");
            fiber.surface_output = usd_graph::Connection{"Fabric", "out"};
            const auto fabric = [&]() {
                auto res = usd_builder.build(fiber, [](std::string_view, ImageColorSpace) {
                    return ImageId{23u};
                }, usd_graph::BuildOptions{.meters_per_unit = .01f});
                expect(res.ok(), "OmniSurface lowering failed");
                return std::move(*res.material);
            };
            os.inputs["thin_walled"].value = true;
            os.inputs["specular_transmission_weight"].value = 1.f;
            os.inputs["enable_specular_transmission"].value = false;
            os.inputs["enable_diffuse_transmission"].value = true;
            os.inputs["subsurface_weight"].value = .36f;
            os.inputs["subsurface_transmission_color"].value = Vec3f{.8f, .45f, .35f};
            os.inputs["diffuse_reflection_color"].value = Vec3f{.75f, .25f, .6f};
            os.inputs["geometry_normal_image"].value = std::string{"fabric_n.png"};
            const auto sheet = fabric();
            const auto *bsdf = surface(sheet);
            expect(std::get<bool>(bsdf->inputs.at("ThinWall").value->value) &&
                       scalar(sheet, "SubsurfaceWeight") == .36f &&
                       scalar(sheet, "SubsurfaceAnisotropy") == 1.f &&
                       !bsdf->inputs.contains("TransmissionWeight") &&
                       scalar(sheet, "SpecularIORLevel") == .5f &&
                       std::get<Vec3f>(bsdf->inputs.at("SubsurfaceColor").value->value) ==
                           Vec3f{.8f, .45f, .35f} &&
                       std::get<Vec3f>(bsdf->inputs.at("BaseColor").value->value) ==
                           Vec3f{.75f * .8f, .25f * .8f, .6f * .8f} &&
                       std::get<std::string>(source(sheet, "Normal")->properties.at("Convention").value) ==
                           "DIRECTX",
                   "OmniSurface sheet must mix independently colored diffuse lobes");
            os.inputs["specular_reflection_roughness_image"].value = std::string{"packed.png"};
            os.inputs["subsurface_weight_image"].value = std::string{"packed.png"};
            os.inputs["subsurface_weight_image_alpha_mode"].value =
                std::string{"::OmniSurface::OmniImage::alpha_green"};
            os.inputs["subsurface_transmission_color_image"].value = std::string{"color.png"};
            os.inputs["geometry_normal_image_flip_g_channel"].value = true;
            const auto mapped = fabric();
            expect(surface(mapped)->inputs.at("Roughness").source->socket == "Alpha" &&
                       surface(mapped)->inputs.at("SubsurfaceWeight").source->socket == "G" &&
                       source(mapped, "SubsurfaceColor")->type == node_type::image_texture &&
                       std::get<std::string>(source(mapped, "Normal")->properties.at("Convention").value) ==
                           "OPENGL",
                   "OmniSurface alpha mode, transmission color or normal convention changed");
            os.inputs["specular_reflection_roughness_image_alpha_mode"].value = std::int64_t{1};
            os.inputs["thin_walled"].value = false;
            os.inputs["subsurface_scattering_color"].value = Vec3f{1.f, .6f, .25f};
            os.inputs["subsurface_scale"].value = .5f;
            const auto bulk = fabric();
            expect(surface(bulk)->inputs.at("Roughness").source->socket == "R" &&
                       scalar(bulk, "SubsurfaceScale") == .005f &&
                       std::get<Vec3f>(surface(bulk)->inputs.at("SubsurfaceRadius").value->value) ==
                           Vec3f{1.f, .6f, .25f},
                   "OmniSurface subsurface mean free path must be in meters");
            os.inputs["enable_diffuse_transmission"].value = false;
            expect(!surface(fabric())->inputs.contains("SubsurfaceWeight"),
                   "disabled diffuse transmission should not evaluate the mask");
            std::cout << "[PASS] OmniSurface thin/solid, image channels and normals (" << backend << ")\n";

            usd_graph::Network dome_net;
            dome_net.material_name = "SkydomeBackdrop";
            auto &dp = dome_net.add_node("Shader", "OmniProject_Environment");
            dp.inputs["skydome_color_tint"].value = Vec3f{0.5f, 0.7f, 1.0f};
            dp.inputs["exposure"].value = 9.0f;
            dome_net.surface_output = usd_graph::Connection{"Shader", "out"};
            const auto dome_res = usd_builder.build(dome_net);
            expect(dome_res.ok() &&
                       dome_res.material->emission_sampling == EmissionSampling::none,
                   "OmniProject_Environment must set EmissionSampling::none");
            std::cout << "[PASS] OmniProject_Environment EmissionSampling::none (" << backend << ")\n";
        }
    }

    return 0;
}
