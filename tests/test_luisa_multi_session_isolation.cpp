#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include <luisa/runtime/context.h>

namespace {

using namespace psycles::contract;
using namespace psycles::compiler;
using namespace psycles::luisa_backend;
using psycles::Vec3f;

void expect(bool condition, const std::string &message) {
    if (!condition) {
        std::cerr << "test_luisa_multi_session_isolation FAIL: " << message << std::endl;
        throw std::runtime_error{message};
    }
}

[[nodiscard]] SceneDatabase make_colored_panel_scene(Vec3f color,
                                                     std::uint64_t rev_seed) {
    SceneDatabase db;
    const MaterialId panel_mat{1u};
    const MaterialId world_mat{2u};
    ShaderGraph panel_graph;
    {
        const auto diff = panel_graph.add_node(node_type::diffuse_bsdf, "Diff");
        expect(panel_graph.set_input(diff, "Color", SocketValue::color(color)),
               "set diffuse color failed");
        panel_graph.set_root(ShaderDomain::surface,
                             OutputRef{.node = diff, .socket = "Closure"});
    }
    ShaderGraph world_graph;
    {
        const auto bg = world_graph.add_node(node_type::background, "Bg");
        expect(world_graph.set_input(
                   bg, "Color", SocketValue::color({0.02f, 0.02f, 0.02f})),
               "set bg failed");
        world_graph.set_root(ShaderDomain::surface,
                             OutputRef{.node = bg, .socket = "Closure"});
    }
    TriangleMeshDesc mesh{
        .name = "Panel",
        .positions = {{-1.2f, 0.0f, -1.2f},
                      {1.2f, 0.0f, -1.2f},
                      {1.2f, 0.0f, 1.2f},
                      {-1.2f, 0.0f, 1.2f}},
        .triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}},
        .material_slots = {panel_mat}};
    CameraDesc cam{
        .name = "Cam",
        .projection = CameraProjection::perspective,
        .transform = {.elements = {1.0f, 0.0f, 0.0f, 0.0f,
                                   0.0f, 0.0f, 1.0f, 0.0f,
                                   0.0f, -1.0f, 0.0f, 0.0f,
                                   0.0f, -2.5f, 0.0f, 1.0f}},
        .field_of_view = 0.78539816f};
    LightDesc light{
        .name = "Point",
        .type = LightType::point,
        .transform = {.elements = {1.0f, 0.0f, 0.0f, 0.0f,
                                   0.0f, 1.0f, 0.0f, 0.0f,
                                   0.0f, 0.0f, 1.0f, 0.0f,
                                   0.0f, -2.0f, 1.5f, 1.0f}},
        .color = {1.0f, 1.0f, 1.0f},
        .power = 260.0f + static_cast<float>(rev_seed),
        .size = 0.2f};

    SceneDelta d{.base_revision = db.snapshot().revision};
    d.emplace<UpsertMaterial>(
        panel_mat, MaterialDesc{.name = "Mat", .shader = panel_graph});
    d.emplace<UpsertMaterial>(
        world_mat, MaterialDesc{.name = "World", .shader = world_graph});
    d.emplace<SetWorldShader>(world_mat);
    d.emplace<UpsertGeometry>(GeometryId{1u}, mesh);
    d.emplace<UpsertInstance>(
        InstanceId{1u},
        InstanceDesc{.name = "Inst", .geometry = GeometryId{1u}});
    d.emplace<UpsertLight>(LightId{1u}, light);
    d.emplace<UpsertCamera>(CameraId{1u}, cam);
    d.emplace<SetActiveCamera>(CameraId{1u});
    expect(db.apply(d).committed, "scene delta commit failed");
    return db;
}

} // namespace

int main(int argc, char **argv) {
    const std::string backend = argc > 1 ? argv[1] : "fallback";
    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(backend);
    const auto sched = (backend == "fallback" || backend == "simd")
                           ? LuisaPathScheduler::megakernel
                           : LuisaPathScheduler::wavefront_staged;

    LuisaPathTracerOptions opts_a;
    opts_a.scheduler = sched;
    opts_a.wavefront_frame_capacity = 4096u;
    opts_a.tuning.xyz3_force_collapse = false;
    opts_a.tuning.dynamic_material_parameters = true;

    LuisaPathTracerOptions opts_b;
    opts_b.scheduler = sched;
    opts_b.wavefront_frame_capacity = 4096u;
    opts_b.tuning.xyz3_force_collapse = true;
    opts_b.tuning.dynamic_material_parameters = false;

    LuisaPathTracerBackend renderer_a{device, opts_a};
    LuisaPathTracerBackend renderer_b{device, opts_b};

    const auto db_a = make_colored_panel_scene({0.90f, 0.05f, 0.05f}, 1u);
    const auto db_b = make_colored_panel_scene({0.05f, 0.05f, 0.90f}, 2u);

    auto comp_a = renderer_a.compile_scene(db_a.snapshot());
    auto comp_b = renderer_b.compile_scene(db_b.snapshot());
    expect(comp_a.ok() && comp_a.scene != nullptr, "compile A failed");
    expect(comp_b.ok() && comp_b.scene != nullptr, "compile B failed");

    RenderSettings set_a{
        .full_extent = {.width = 32u, .height = 24u},
        .seed = 11u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .integrator = {.spectral_rendering = false,
                       .spectral_mode = SpectralMode::none,
                       .spectrum = {.kind = SpectrumKind::srgb}},
        .passes = {PassRequest{
            .kind = PassKind::combined,
            .name = "Combined",
            .channels = 4u}}};

    RenderSettings set_b{
        .full_extent = {.width = 40u, .height = 32u},
        .seed = 29u,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .integrator = {.spectral_rendering = true,
                       .spectral_mode = SpectralMode::xyz3,
                       .spectrum = {.kind = SpectrumKind::xyz3}},
        .passes = {PassRequest{
            .kind = PassKind::combined,
            .name = "Combined",
            .channels = 4u}}};

    auto sess_a = renderer_a.create_session(*comp_a.scene, set_a);
    auto sess_b = renderer_b.create_session(*comp_b.scene, set_b);
    expect(sess_a != nullptr && sess_b != nullptr,
           "create_session A/B failed");

    psycles::io::MemoryOutputSink sink_a;
    psycles::io::MemoryOutputSink sink_b;

    // Interleave sample batches across both sessions in the same process.
    expect(sess_a->render_samples(
               SampleRange{.first = 0u, .count = 2u, .offset = 0u, .total = 4u},
               sink_a),
           "session A batch 1 failed");
    expect(sess_b->render_samples(
               SampleRange{.first = 0u, .count = 2u, .offset = 0u, .total = 4u},
               sink_b),
           "session B batch 1 failed");
    expect(sess_a->render_samples(
               SampleRange{.first = 2u, .count = 2u, .offset = 0u, .total = 4u},
               sink_a),
           "session A batch 2 failed");
    expect(sess_b->render_samples(
               SampleRange{.first = 2u, .count = 2u, .offset = 0u, .total = 4u},
               sink_b),
           "session B batch 2 failed");

    const auto *img_a = sink_a.find(PassKind::combined);
    const auto *img_b = sink_b.find(PassKind::combined);
    expect(img_a != nullptr && img_b != nullptr, "outputs missing");
    expect(img_a->extent.width == 32u && img_a->extent.height == 24u,
           "session A extent isolated check failed");
    expect(img_b->extent.width == 40u && img_b->extent.height == 32u,
           "session B extent isolated check failed");

    const auto stats_of = [&](const psycles::io::PassImage &img) {
        double r = 0.0, g = 0.0, b = 0.0;
        const std::size_t n = img.pixels.size() / 4u;
        for (std::size_t i = 0u; i < n; ++i) {
            const float vr = img.pixels[i * 4u + 0u];
            const float vg = img.pixels[i * 4u + 1u];
            const float vb = img.pixels[i * 4u + 2u];
            expect(std::isfinite(vr) && std::isfinite(vg) && std::isfinite(vb),
                   "non-finite pixel in multi-session output");
            r += vr;
            g += vg;
            b += vb;
        }
        return std::array<double, 3u>{
            r / static_cast<double>(n),
            g / static_cast<double>(n),
            b / static_cast<double>(n)};
    };

    const auto sa = stats_of(*img_a);
    const auto sb = stats_of(*img_b);
    expect(sa[0u] > sa[2u] * 2.0 && sa[0u] > 0.05,
           "session A must stay red (r=" + std::to_string(sa[0u]) +
               ", g=" + std::to_string(sa[1u]) +
               ", b=" + std::to_string(sa[2u]) + ")");
    expect(sb[2u] > sb[0u] * 2.0 && sb[2u] > 0.05,
           "session B must stay blue under xyz3 (r=" + std::to_string(sb[0u]) +
               ", g=" + std::to_string(sb[1u]) +
               ", b=" + std::to_string(sb[2u]) + ")");

    std::cout << "test_luisa_multi_session_isolation(" << backend << "): PASS\n";
    return 0;
}
