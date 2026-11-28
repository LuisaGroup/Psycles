#include <psycles/compiler/core_nodes.h>
#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/io/image.h>
#include <psycles/luisa/path_tracer.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>

#include <luisa/luisa-compute.h>

namespace {

[[nodiscard]] psycles::luisa_backend::LuisaPathScheduler parse_scheduler(
    std::string_view name,
    std::string_view backend) noexcept {
    using psycles::luisa_backend::LuisaPathScheduler;
    if (name == "megakernel") return LuisaPathScheduler::megakernel;
    if (name == "wavefront") return LuisaPathScheduler::wavefront;
    if (name == "wavefront-staged") return LuisaPathScheduler::wavefront_staged;
    if (name == "wavefront-graph") return LuisaPathScheduler::wavefront_graph;
    if (name == "persistent") return LuisaPathScheduler::persistent;
    return (backend == "fallback" || backend == "simd")
               ? LuisaPathScheduler::megakernel
               : LuisaPathScheduler::wavefront_staged;
}

} // namespace

int main(int argc, char **argv) {
    std::string backend = "fallback";
    std::string scheduler_name = "auto";
    std::filesystem::path output_path = "render_core_minimal.ppm";
    std::uint32_t width = 128u;
    std::uint32_t height = 128u;
    std::uint32_t samples = 16u;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        if (arg.starts_with("--backend=")) {
            backend = std::string{arg.substr(10u)};
        } else if (arg.starts_with("--output=")) {
            output_path = std::filesystem::path{arg.substr(9u)};
        } else if (arg.starts_with("--width=")) {
            width = std::max(1u, static_cast<std::uint32_t>(
                                     std::stoul(std::string{arg.substr(8u)})));
        } else if (arg.starts_with("--height=")) {
            height = std::max(1u, static_cast<std::uint32_t>(
                                      std::stoul(std::string{arg.substr(9u)})));
        } else if (arg.starts_with("--samples=")) {
            samples = std::max(1u, static_cast<std::uint32_t>(
                                       std::stoul(std::string{arg.substr(10u)})));
        } else if (arg.starts_with("--scheduler=")) {
            scheduler_name = std::string{arg.substr(12u)};
        }
    }

    using namespace psycles::contract;
    using namespace psycles::compiler;

    SceneDatabase db;
    ShaderGraph floor_graph;
    {
        const auto diff = floor_graph.add_node(node_type::diffuse_bsdf, "Floor");
        (void)floor_graph.set_input(
            diff, "Color", SocketValue::color({0.75f, 0.72f, 0.68f}));
        (void)floor_graph.set_input(
            diff, "Roughness", SocketValue::floating(0.4f));
        floor_graph.set_root(
            ShaderDomain::surface, OutputRef{.node = diff, .socket = "Closure"});
    }
    ShaderGraph box_graph;
    {
        const auto diff = box_graph.add_node(node_type::diffuse_bsdf, "Accent");
        (void)box_graph.set_input(
            diff, "Color", SocketValue::color({0.25f, 0.55f, 0.85f}));
        box_graph.set_root(
            ShaderDomain::surface, OutputRef{.node = diff, .socket = "Closure"});
    }
    ShaderGraph world_graph;
    {
        const auto bg = world_graph.add_node(node_type::background, "Sky");
        (void)world_graph.set_input(
            bg, "Color", SocketValue::color({0.18f, 0.22f, 0.28f}));
        (void)world_graph.set_input(bg, "Strength", SocketValue::floating(1.0f));
        world_graph.set_root(
            ShaderDomain::surface, OutputRef{.node = bg, .socket = "Closure"});
    }

    TriangleMeshDesc floor_mesh{
        .name = "Floor",
        .positions = {{-4.0f, -4.0f, 0.0f},
                      {4.0f, -4.0f, 0.0f},
                      {4.0f, 4.0f, 0.0f},
                      {-4.0f, 4.0f, 0.0f}},
        .triangles = {{0u, 1u, 2u}, {0u, 2u, 3u}},
        .material_slots = {MaterialId{1u}}};

    TriangleMeshDesc wedge_mesh{
        .name = "Wedge",
        .positions = {{-0.8f, -0.5f, 0.0f},
                      {0.8f, -0.5f, 0.0f},
                      {0.8f, 0.5f, 0.0f},
                      {-0.8f, 0.5f, 0.0f},
                      {0.0f, 0.0f, 1.2f}},
        .triangles = {{0u, 1u, 4u},
                      {1u, 2u, 4u},
                      {2u, 3u, 4u},
                      {3u, 0u, 4u}},
        .material_slots = {MaterialId{2u}}};

    CameraDesc camera{
        .name = "Camera",
        .projection = CameraProjection::perspective,
        .transform = {.elements = {1.0f, 0.0f, 0.0f, 0.0f,
                                   0.0f, 0.4472136f, 0.8944272f, 0.0f,
                                   0.0f, -0.8944272f, 0.4472136f, 0.0f,
                                   0.0f, -4.2f, 2.3f, 1.0f}},
        .field_of_view = 0.78539816f};

    LightDesc key_light{
        .name = "KeyPoint",
        .type = LightType::point,
        .transform = {.elements = {1.0f, 0.0f, 0.0f, 0.0f,
                                   0.0f, 1.0f, 0.0f, 0.0f,
                                   0.0f, 0.0f, 1.0f, 0.0f,
                                   1.8f, -1.8f, 3.2f, 1.0f}},
        .color = {1.0f, 0.92f, 0.82f},
        .power = 280.0f,
        .size = 0.25f};

    SceneDelta delta{.base_revision = db.snapshot().revision};
    delta.emplace<UpsertMaterial>(
        MaterialId{1u}, MaterialDesc{.name = "FloorMat", .shader = floor_graph});
    delta.emplace<UpsertMaterial>(
        MaterialId{2u}, MaterialDesc{.name = "WedgeMat", .shader = box_graph});
    delta.emplace<UpsertMaterial>(
        MaterialId{3u}, MaterialDesc{.name = "WorldMat", .shader = world_graph});
    delta.emplace<SetWorldShader>(MaterialId{3u});
    delta.emplace<UpsertGeometry>(GeometryId{1u}, floor_mesh);
    delta.emplace<UpsertGeometry>(GeometryId{2u}, wedge_mesh);
    delta.emplace<UpsertInstance>(
        InstanceId{1u},
        InstanceDesc{.name = "FloorInst", .geometry = GeometryId{1u}});
    delta.emplace<UpsertInstance>(
        InstanceId{2u},
        InstanceDesc{.name = "WedgeInst", .geometry = GeometryId{2u}});
    delta.emplace<UpsertLight>(LightId{1u}, key_light);
    delta.emplace<UpsertCamera>(CameraId{1u}, camera);
    delta.emplace<SetActiveCamera>(CameraId{1u});

    if (!db.apply(delta).committed) {
        std::cerr << "Failed to apply minimal scene delta\n";
        return 1;
    }

    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(backend);
    psycles::luisa_backend::LuisaPathTracerOptions options;
    options.scheduler = parse_scheduler(scheduler_name, backend);
    psycles::luisa_backend::LuisaPathTracerBackend renderer{
        std::move(device), options};

    auto compiled = renderer.compile_scene(db.snapshot());
    if (!compiled.ok() || !compiled.scene) {
        for (const auto &d : compiled.diagnostics) {
            std::cerr << "Compile diagnostic: " << d.message << '\n';
        }
        return 1;
    }

    RenderSettings settings{
        .full_extent = {.width = width, .height = height},
        .passes = {PassRequest{
            .kind = PassKind::combined,
            .name = "Combined",
            .channels = 4u}}};
    auto session = renderer.create_session(*compiled.scene, settings);
    if (!session) {
        std::cerr << "Failed to create render session\n";
        return 1;
    }

    psycles::io::MemoryOutputSink sink;
    if (!session->render_samples(
            SampleRange{.first = 0u, .count = samples, .offset = 0u, .total = samples},
            sink)) {
        std::cerr << "render_samples failed\n";
        return 1;
    }

    const auto *combined = sink.find(PassKind::combined);
    if (combined == nullptr) {
        std::cerr << "Combined pass missing\n";
        return 1;
    }
    if (!psycles::io::write_ppm(*combined, output_path)) {
        std::cerr << "Failed to write PPM to " << output_path << '\n';
        return 1;
    }
    std::cout << "Rendered " << width << "x" << height << " @ " << samples
              << " spp on " << backend << " -> " << output_path.string() << '\n';
    return 0;
}
