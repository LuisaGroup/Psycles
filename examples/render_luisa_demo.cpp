#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>

#include "../tests/psycles_kernel_bench_support.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/runtime/context.h>

namespace {

using namespace psycles;
using namespace psycles::compiler;
using namespace psycles::contract;

constexpr auto pi = 3.14159265358979323846f;

[[nodiscard]] Mat4f transform(
    Vec3f x,
    Vec3f y,
    Vec3f z,
    Vec3f translation) noexcept {
    return Mat4f{{
        x.x, x.y, x.z, 0.0f,
        y.x, y.y, y.z, 0.0f,
        z.x, z.y, z.z, 0.0f,
        translation.x, translation.y, translation.z, 1.0f}};
}

[[nodiscard]] Vec3f subtract(Vec3f a, Vec3f b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

[[nodiscard]] Vec3f multiply(Vec3f v, float s) noexcept {
    return {v.x * s, v.y * s, v.z * s};
}

[[nodiscard]] float dot(Vec3f a, Vec3f b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] Vec3f cross(Vec3f a, Vec3f b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x};
}

[[nodiscard]] Vec3f normalize(Vec3f v) noexcept {
    return multiply(
        v, 1.0f / std::sqrt(std::max(dot(v, v), 1.0e-20f)));
}

[[nodiscard]] Mat4f look_at(
    Vec3f eye,
    Vec3f target) noexcept {
    const auto forward = normalize(subtract(target, eye));
    const auto right =
        normalize(cross(forward, {0.0f, 1.0f, 0.0f}));
    const auto backward = multiply(forward, -1.0f);
    const auto up = normalize(cross(backward, right));
    return transform(right, up, backward, eye);
}

[[nodiscard]] ShaderGraph diffuse(Vec3f color, float roughness) {
    ShaderGraph graph;
    const auto node =
        graph.add_node(node_type::diffuse_bsdf, "Diffuse");
    static_cast<void>(
        graph.set_input(node, "Color", SocketValue::color(color)));
    static_cast<void>(graph.set_input(
        node, "Roughness", SocketValue::floating(roughness)));
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{.node = node, .socket = "Closure"});
    return graph;
}

void add_quad(
    TriangleMeshDesc &mesh,
    std::array<Vec3f, 4u> p,
    Vec3f normal,
    std::uint32_t material) {
    const auto base =
        static_cast<std::uint32_t>(mesh.positions.size());
    for (const auto value : p) {
        mesh.positions.emplace_back(value);
        mesh.normals.values.emplace_back(normal);
    }
    mesh.uv.values.insert(
        mesh.uv.values.end(),
        {{0.0f, 0.0f},
         {1.0f, 0.0f},
         {1.0f, 1.0f},
         {0.0f, 1.0f}});
    mesh.triangles.emplace_back(
        std::array{base, base + 1u, base + 2u});
    mesh.triangles.emplace_back(
        std::array{base, base + 2u, base + 3u});
    mesh.triangle_material_slots.emplace_back(material);
    mesh.triangle_material_slots.emplace_back(material);
}

[[nodiscard]] TriangleMeshDesc room(
    const std::vector<MaterialId> &materials) {
    TriangleMeshDesc mesh;
    mesh.name = "Luisa Cornell room";
    mesh.material_slots = materials;
    add_quad(
        mesh,
        {{{-3.0f, 0.0f, 2.5f},
          {3.0f, 0.0f, 2.5f},
          {3.0f, 0.0f, -3.0f},
          {-3.0f, 0.0f, -3.0f}}},
        {0.0f, 1.0f, 0.0f},
        0u);
    add_quad(
        mesh,
        {{{-3.0f, 0.0f, -3.0f},
          {3.0f, 0.0f, -3.0f},
          {3.0f, 4.5f, -3.0f},
          {-3.0f, 4.5f, -3.0f}}},
        {0.0f, 0.0f, 1.0f},
        0u);
    add_quad(
        mesh,
        {{{-3.0f, 0.0f, 2.5f},
          {-3.0f, 0.0f, -3.0f},
          {-3.0f, 4.5f, -3.0f},
          {-3.0f, 4.5f, 2.5f}}},
        {1.0f, 0.0f, 0.0f},
        1u);
    add_quad(
        mesh,
        {{{3.0f, 0.0f, -3.0f},
          {3.0f, 0.0f, 2.5f},
          {3.0f, 4.5f, 2.5f},
          {3.0f, 4.5f, -3.0f}}},
        {-1.0f, 0.0f, 0.0f},
        2u);
    return mesh;
}

[[nodiscard]] TriangleMeshDesc cube(MaterialId material) {
    TriangleMeshDesc mesh;
    mesh.name = "Unit cube";
    mesh.material_slots = {material};
    add_quad(
        mesh,
        {{{-1.0f, -1.0f, 1.0f},
          {1.0f, -1.0f, 1.0f},
          {1.0f, 1.0f, 1.0f},
          {-1.0f, 1.0f, 1.0f}}},
        {0.0f, 0.0f, 1.0f},
        0u);
    add_quad(
        mesh,
        {{{1.0f, -1.0f, -1.0f},
          {-1.0f, -1.0f, -1.0f},
          {-1.0f, 1.0f, -1.0f},
          {1.0f, 1.0f, -1.0f}}},
        {0.0f, 0.0f, -1.0f},
        0u);
    add_quad(
        mesh,
        {{{-1.0f, -1.0f, -1.0f},
          {-1.0f, -1.0f, 1.0f},
          {-1.0f, 1.0f, 1.0f},
          {-1.0f, 1.0f, -1.0f}}},
        {-1.0f, 0.0f, 0.0f},
        0u);
    add_quad(
        mesh,
        {{{1.0f, -1.0f, 1.0f},
          {1.0f, -1.0f, -1.0f},
          {1.0f, 1.0f, -1.0f},
          {1.0f, 1.0f, 1.0f}}},
        {1.0f, 0.0f, 0.0f},
        0u);
    add_quad(
        mesh,
        {{{-1.0f, 1.0f, 1.0f},
          {1.0f, 1.0f, 1.0f},
          {1.0f, 1.0f, -1.0f},
          {-1.0f, 1.0f, -1.0f}}},
        {0.0f, 1.0f, 0.0f},
        0u);
    return mesh;
}

[[nodiscard]] SceneSnapshot make_scene() {
    constexpr MaterialId white{1u};
    constexpr MaterialId red{2u};
    constexpr MaterialId green{3u};
    constexpr MaterialId blue{4u};
    constexpr GeometryId room_id{10u};
    constexpr GeometryId cube_id{11u};
    constexpr CameraId camera_id{20u};

    SceneSnapshot scene;
    scene.revision = 1u;
    scene.materials.emplace(
        white,
        MaterialDesc{
            .name = "Plaster",
            .shader = diffuse({0.72f, 0.72f, 0.72f}, 0.35f)});
    scene.materials.emplace(
        red,
        MaterialDesc{
            .name = "Red wall",
            .shader = diffuse({0.72f, 0.06f, 0.035f}, 0.45f)});
    scene.materials.emplace(
        green,
        MaterialDesc{
            .name = "Green wall",
            .shader = diffuse({0.04f, 0.54f, 0.12f}, 0.45f)});
    scene.materials.emplace(
        blue,
        MaterialDesc{
            .name = "Blue block",
            .shader = diffuse({0.035f, 0.18f, 0.85f}, 0.16f)});
    scene.geometries.emplace(
        room_id, room({white, red, green}));
    scene.geometries.emplace(cube_id, cube(blue));
    scene.instances.emplace(
        InstanceId{30u},
        InstanceDesc{
            .name = "Room",
            .geometry = room_id,
            .transform = {},
            .motion = {},
            .material_overrides = {},
            .visibility_mask = ~std::uint32_t{0u}});
    scene.instances.emplace(
        InstanceId{31u},
        InstanceDesc{
            .name = "Block",
            .geometry = cube_id,
            .transform = transform(
                {0.72f, 0.0f, 0.0f},
                {0.0f, 1.15f, 0.0f},
                {0.0f, 0.0f, 0.72f},
                {0.35f, 1.15f, -0.55f}),
            .motion = {},
            .material_overrides = {},
            .visibility_mask = ~std::uint32_t{0u}});
    scene.cameras.emplace(
        camera_id,
        CameraDesc{
            .name = "Camera",
            .projection = CameraProjection::perspective,
            .transform =
                look_at({0.0f, 2.05f, 7.0f}, {0.0f, 1.5f, -0.8f}),
            .field_of_view = 47.0f * pi / 180.0f,
            .horizontal_field_of_view = 47.0f * pi / 180.0f,
            .sensor_fit = CameraSensorFit::vertical,
            .orthographic_scale = 1.0f,
            .near_clip = 1.0e-3f,
            .far_clip = 100.0f});
    scene.active_camera = camera_id;
    scene.lights.emplace(
        LightId{40u},
        LightDesc{
            .name = "Ceiling softbox",
            .type = LightType::area,
            .transform = transform(
                {1.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 1.0f},
                {0.0f, 1.0f, 0.0f},
                {-0.4f, 4.25f, -0.6f}),
            .color = {1.0f, 0.82f, 0.62f},
            .power = 18.0f,
            .size = 1.8f,
            .spread = pi,
            .shader = std::nullopt});
    scene.lights.emplace(
        LightId{41u},
        LightDesc{
            .name = "World",
            .type = LightType::background,
            .transform = {},
            .color = {0.008f, 0.012f, 0.025f},
            .power = 1.0f,
            .size = 0.0f,
            .spread = pi,
            .shader = std::nullopt});
    return scene;
}

template<typename T>
[[nodiscard]] std::optional<T> parse_unsigned(
    std::string_view text) {
    T result{};
    const auto parsed = std::from_chars(
        text.data(), text.data() + text.size(), result);
    if (parsed.ec != std::errc{} ||
        parsed.ptr != text.data() + text.size()) {
        return std::nullopt;
    }
    return result;
}

[[nodiscard]] bool is_known_backend(std::string_view name) noexcept {
    return name == "dx" || name == "vk" || name == "cuda" ||
           name == "fallback" || name == "simd" || name == "metal" ||
           name == "metal4" || name == "hip";
}

struct DemoOptions {
    std::filesystem::path output{"psycles-luisa.ppm"};
    std::string backend{"fallback"};
    std::uint32_t width{320u};
    std::uint32_t height{240u};
    std::uint32_t samples{64u};
    bool width_set{false};
    bool height_set{false};
    bool samples_set{false};
    bool scheduler_set{false};
    bool valid{true};
    psycles::luisa_backend::LuisaPathScheduler scheduler{
        psycles::luisa_backend::LuisaPathScheduler::megakernel};
    psycles_bench::BenchOptions bench{};
};

// Positional contract stays <out.ppm> <backend> <width> <height> <samples>,
// while benchmark flags (and --scheduler) may appear anywhere after argv[0].
[[nodiscard]] DemoOptions parse_demo_options(int argc, char **argv) {
    DemoOptions opt{};
    std::vector<std::string_view> positional;
    std::vector<char *> bench_argv;
    bench_argv.reserve(static_cast<std::size_t>(argc) + 2u);
    bench_argv.push_back(argv[0]);
    bench_argv.push_back(nullptr); // backend placeholder at index 1
    std::string_view scheduler_name{"megakernel"};
    auto flag_takes_value = [](std::string_view key) noexcept {
        return key == "--scheduler" || key == "--iterations" ||
               key == "--warmup" || key == "--batch" ||
               key == "--scale" || key == "--kernel" || key == "--json";
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        if (!arg.starts_with("--")) {
            positional.push_back(arg);
            continue;
        }
        const auto eq = arg.find('=');
        const auto key = arg.substr(0u, eq);
        std::string_view value{};
        bool has_value = false;
        if (eq != std::string_view::npos) {
            value = arg.substr(eq + 1u);
            has_value = true;
        } else if (flag_takes_value(key)) {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << key << '\n';
                opt.valid = false;
                break;
            }
            value = argv[++i];
            has_value = true;
        }
        if (key == "--scheduler") {
            if (!has_value || value.empty()) {
                std::cerr << "--scheduler requires a scheduler name\n";
                opt.valid = false;
            } else {
                scheduler_name = value;
                opt.scheduler_set = true;
            }
            continue;
        }
        bench_argv.push_back(argv[i - (has_value && eq == std::string_view::npos ? 1 : 0)]);
        if (has_value && eq == std::string_view::npos) {
            bench_argv.push_back(argv[i]);
        }
    }
    if (positional.size() >= 2u) {
        opt.output = std::filesystem::path{positional[0]};
        opt.backend = std::string{positional[1]};
        const std::string_view dims[] = {
            positional.size() > 2u ? positional[2] : std::string_view{},
            positional.size() > 3u ? positional[3] : std::string_view{},
            positional.size() > 4u ? positional[4] : std::string_view{}};
        std::uint32_t *targets[] = {&opt.width, &opt.height, &opt.samples};
        bool *set_flags[] = {&opt.width_set, &opt.height_set, &opt.samples_set};
        for (std::size_t k = 0u; k < 3u; ++k) {
            if (dims[k].empty()) { continue; }
            const auto parsed = parse_unsigned<std::uint32_t>(dims[k]);
            if (!parsed || *parsed == 0u) {
                std::cerr << "Invalid positive integer argument: " << dims[k] << '\n';
                opt.valid = false;
                return opt;
            }
            *targets[k] = *parsed;
            *set_flags[k] = true;
        }
    } else if (positional.size() == 1u) {
        opt.output = std::filesystem::path{positional[0]};
    }
    bench_argv[1] = opt.backend.data();
    opt.bench = psycles_bench::parse_bench_options(
        static_cast<int>(bench_argv.size()), bench_argv.data());
    if (positional.size() == 1u && is_known_backend(positional[0]) &&
        (opt.bench.enabled || opt.bench.list_only || opt.bench.profile_scope ||
         opt.bench.frame_boundary)) {
        opt.backend = std::string{positional[0]};
        opt.output = "psycles-luisa.ppm";
        bench_argv[1] = opt.backend.data();
        opt.bench = psycles_bench::parse_bench_options(
            static_cast<int>(bench_argv.size()), bench_argv.data());
    }
    const auto parsed_scheduler =
        psycles::luisa_backend::parse_luisa_path_scheduler(scheduler_name);
    if (!parsed_scheduler) {
        std::cerr << "Invalid --scheduler '" << scheduler_name
                  << "' (expected megakernel, megakernel-per-sample, wavefront, "
                     "wavefront-graph, wavefront-staged, or persistent)\n";
        opt.valid = false;
        return opt;
    }
    opt.scheduler = *parsed_scheduler;
    if (opt.bench.enabled) {
        const bool capture_defaults =
            opt.bench.profile_scope || opt.bench.frame_boundary;
        if (!opt.width_set) { opt.width = capture_defaults ? 320u : 960u; }
        if (!opt.height_set) { opt.height = capture_defaults ? 240u : 540u; }
        if (!opt.samples_set) {
            opt.samples = opt.bench.scale != 0u
                              ? opt.bench.scale
                              : (capture_defaults ? 4u : 64u);
        }
    }
    return opt;
}

[[nodiscard]] bool write_demo_outputs(
    const psycles::io::MemoryOutputSink &sink,
    const std::filesystem::path &output) {
    const auto *combined = sink.find(PassKind::combined);
    const auto *normal = sink.find(PassKind::normal);
    const auto *albedo = sink.find(PassKind::albedo);
    if (combined == nullptr || normal == nullptr ||
        albedo == nullptr ||
        !psycles::io::write_ppm(
            *combined, output,
            {.exposure_stops = -0.25f,
             .apply_aces_tonemap = true,
             .apply_srgb_transfer = true})) {
        return false;
    }
    const auto stem = output.parent_path() / output.stem();
    const auto combined_linear =
        std::filesystem::path{stem.string() + "-combined.pfm"};
    const auto normal_linear =
        std::filesystem::path{stem.string() + "-normal.pfm"};
    const auto albedo_linear =
        std::filesystem::path{stem.string() + "-albedo.pfm"};
    if (!psycles::io::write_pfm(*combined, combined_linear) ||
        !psycles::io::write_pfm(*normal, normal_linear) ||
        !psycles::io::write_pfm(*albedo, albedo_linear)) {
        return false;
    }
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    const auto exr_path = std::filesystem::path{stem.string() + ".exr"};
    std::string exr_error;
    if (!psycles::io::write_multilayer_exr(
            sink.images(), exr_path, "ViewLayer", &exr_error)) {
        std::cerr << "could not write multilayer OpenEXR: " << exr_error << '\n';
        return false;
    }
#endif
    return true;
}

void print_demo_linear_paths(const std::filesystem::path &output) {
    const auto stem = output.parent_path() / output.stem();
    std::cout << "Linear Combined: " << std::filesystem::path{stem.string() + "-combined.pfm"} << '\n'
              << "Linear Normal:   " << std::filesystem::path{stem.string() + "-normal.pfm"} << '\n'
              << "Linear Albedo:   " << std::filesystem::path{stem.string() + "-albedo.pfm"} << '\n'
#if defined(PSYCLES_WITH_OPENIMAGEIO)
              << "Multilayer EXR:  " << std::filesystem::path{stem.string() + ".exr"} << '\n'
#endif
        ;
}

void print_demo_summary(std::string_view backend, std::uint32_t width,
                        std::uint32_t height, std::uint32_t samples,
                        double seconds, const std::filesystem::path &output) {
    std::cout << "Luisa/" << backend << " rendered " << width << 'x' << height
              << " at " << samples << " spp in " << seconds
              << " s: " << output << '\n';
}

struct PixelVerification {
    bool finite{false};
    bool non_zero_luminance{false};
    bool deterministic{false};
    double checksum{0.0};
};

[[nodiscard]] PixelVerification verify_demo_pixels(
    const psycles::io::MemoryOutputSink &sink, std::uint32_t width,
    std::uint32_t height, std::optional<double> reference_checksum) {
    PixelVerification out{};
    const auto *combined = sink.find(PassKind::combined);
    if (combined == nullptr || combined->channels < 3u ||
        combined->extent.width != width || combined->extent.height != height ||
        combined->pixels.size() <
            static_cast<std::size_t>(width) * height * combined->channels) {
        return out;
    }
    const auto channels = static_cast<std::size_t>(combined->channels);
    const auto pixels = static_cast<std::size_t>(width) * height;
    double luma_sum = 0.0;
    for (std::size_t p = 0u; p < pixels; ++p) {
        const auto *px = combined->pixels.data() + p * channels;
        if (!std::isfinite(px[0]) || !std::isfinite(px[1]) ||
            !std::isfinite(px[2])) {
            return out;
        }
        luma_sum += 0.2126 * static_cast<double>(px[0]) +
                    0.7152 * static_cast<double>(px[1]) +
                    0.0722 * static_cast<double>(px[2]);
    }
    out.finite = true;
    out.checksum = luma_sum;
    out.non_zero_luminance = luma_sum > 1.0e-6;
    out.deterministic = !reference_checksum.has_value() ||
                        std::abs(luma_sum - *reference_checksum) <=
                            1.0e-4 * std::max(1.0, std::abs(*reference_checksum));
    return out;
}

[[nodiscard]] std::string_view scheduler_cost_model_root(
    psycles::luisa_backend::LuisaPathScheduler scheduler) noexcept {
    switch (scheduler) {
    case psycles::luisa_backend::LuisaPathScheduler::megakernel:
        return "path_megakernel";
    case psycles::luisa_backend::LuisaPathScheduler::megakernel_per_sample:
        return "path_megakernel_per_sample";
    case psycles::luisa_backend::LuisaPathScheduler::wavefront:
        return "path_wavefront";
    case psycles::luisa_backend::LuisaPathScheduler::wavefront_graph:
        return "path_wavefront_graph";
    case psycles::luisa_backend::LuisaPathScheduler::wavefront_staged:
        return "path_wavefront_staged";
    case psycles::luisa_backend::LuisaPathScheduler::persistent:
        return "path_persistent";
    }
    return "path_render";
}

[[nodiscard]] int run_render_benchmark(
    luisa::compute::Device &device,
    luisa::compute::Stream &stream, const DemoOptions &opt,
    std::string_view device_name,
    const psycles::luisa_backend::LuisaPathTracerOptions &tracer_options,
    const psycles::contract::SceneSnapshot &scene,
    psycles::contract::RenderSession &session,
    const psycles::contract::RenderSettings &settings) {
    const auto &bench = opt.bench;
    std::vector<psycles_bench::BenchCaseResult> results;
    bool json_ok = true;
    if (!psycles_bench::bench_kernel_selected(bench, "path_render")) {
        psycles_bench::print_bench_summary(results);
        if (!bench.json_path.empty()) {
            json_ok = psycles_bench::write_bench_json(
                bench.json_path, opt.backend, device_name,
                "psycles_luisa_render_demo", results);
        }
        return json_ok ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    psycles::io::MemoryOutputSink sink;
    std::optional<double> reference_checksum;
    bool render_ok = true;
    bool checksums_consistent = true;
    const auto active_camera_id = scene.active_camera;
    auto render_once = [&]() noexcept {
        // Restart from sample 0 every iteration so per-iteration work and
        // resolved radiance stay identical across the timed steady-state loop.
        // update_camera resets sample counters + film without reallocating
        // runtime resources captured by the compiled executor.
        if (active_camera_id.has_value() &&
            scene.cameras.count(*active_camera_id) != 0u) {
            static_cast<void>(session.update_camera(
                scene.cameras.at(*active_camera_id), settings));
        } else {
            session.reset(settings);
        }
        sink = psycles::io::MemoryOutputSink{};
        render_ok = session.render_samples(
            {.first = 0u, .count = opt.samples, .offset = 0u, .total = opt.samples},
            sink);
        if (!render_ok || bench.skip_verify) { return; }
        const auto check =
            verify_demo_pixels(sink, opt.width, opt.height, reference_checksum);
        if (!check.finite || !check.non_zero_luminance || !check.deterministic) {
            checksums_consistent = false;
        }
        if (!reference_checksum.has_value() && check.finite) {
            reference_checksum = check.checksum;
        }
    };

    const auto timing = psycles_bench::measure_gpu_kernel(stream, bench, render_once);
    if (!render_ok) {
        std::cerr << "render_samples failed during benchmark\n";
        return EXIT_FAILURE;
    }
    psycles_bench::run_profile_scope(device, stream, bench, "path_render", render_once);
    if (!render_ok) {
        std::cerr << "render_samples failed during profile scope\n";
        return EXIT_FAILURE;
    }

    psycles_bench::BenchCaseResult result{};
    result.kernel = "path_render";
    result.shape = std::to_string(opt.width) + "x" + std::to_string(opt.height) +
                   "x" + std::to_string(opt.samples);
    const bool per_pixel_megakernel =
        opt.scheduler == psycles::luisa_backend::LuisaPathScheduler::megakernel ||
        opt.scheduler == psycles::luisa_backend::LuisaPathScheduler::megakernel_per_sample;
    if (per_pixel_megakernel) {
        const auto block = tracer_options.tuning.megakernel_block_size.value_or(
            std::array<std::uint32_t, 3u>{8u, 8u, 1u});
        result.block_size = block[0] * block[1] * block[2];
        result.dispatch_size = luisa::uint3{
            (opt.width + block[0] - 1u) / block[0],
            (opt.height + block[1] - 1u) / block[1],
            opt.scheduler == psycles::luisa_backend::LuisaPathScheduler::megakernel
                ? block[2]
                : opt.samples};
    } else {
        result.block_size = tracer_options.tuning.wavefront_execution_block_size_override
                                .value_or(tracer_options.wavefront_execution_block_size);
        const auto logical = static_cast<std::uint64_t>(opt.width) * opt.height * opt.samples;
        result.dispatch_size = luisa::uint3{
            static_cast<std::uint32_t>(std::min<std::uint64_t>(
                logical, tracer_options.wavefront_frame_capacity)),
            1u, 1u};
    }
    result.timing = timing;
    result.throughput = timing.median_ms > 0.0
                            ? (static_cast<double>(opt.width) * opt.height * opt.samples) /
                                  (timing.median_ms * 1.0e3)
                            : 0.0;
    result.unit = "Msamples/s";
    const bool verified = !bench.skip_verify && checksums_consistent;
    result.verified = verified;
    result.correctness = (bench.skip_verify || verified) ? "PASS" : "FAIL";
    result.cost_model_path =
        psycles_bench::bench_cost_model_path(device, scheduler_cost_model_root(opt.scheduler));
    results.push_back(std::move(result));

    if (!write_demo_outputs(sink, opt.output)) {
        return EXIT_FAILURE;
    }
    print_demo_summary(opt.backend, opt.width, opt.height, opt.samples,
                       timing.median_ms * 1.0e-3, opt.output);
    print_demo_linear_paths(opt.output);
    psycles_bench::print_bench_summary(results);
    if (!bench.json_path.empty()) {
        json_ok = psycles_bench::write_bench_json(
            bench.json_path, opt.backend, device_name,
            "psycles_luisa_render_demo", results);
        if (!json_ok) {
            std::cerr << "Failed to write benchmark JSON to " << bench.json_path << '\n';
        }
    }
    return (bench.skip_verify || verified) && json_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

}// namespace

int main(int argc, char **argv) {
    const auto opt = parse_demo_options(argc, argv);
    if (opt.bench.list_only) {
        std::cout << "path_render\n";
        return EXIT_SUCCESS;
    }
    if (!opt.valid) {
        return EXIT_FAILURE;
    }

    luisa::compute::Context context{argv[0]};
    // Volk uses process-global dispatch tables: enumerate device names before
    // creating a live Vulkan device.
    const auto names = context.backend_device_names(opt.backend);
    const std::string device_name =
        names.empty() ? "unknown" : std::string{names.front()};
    auto device = context.create_device(opt.backend);
    // Keep device/stream handles for DebugCaptureExt before moving the device
    // into the renderer (RenderSession owns its internal dispatch stream).
    auto device_copy = luisa::compute::Device{device};
    auto capture_stream = device.create_stream();
    psycles::luisa_backend::LuisaPathTracerOptions tracer_options{
        .next_event_estimation = true};
    tracer_options.scheduler = opt.scheduler;
    psycles::luisa_backend::apply_psycles_env_overrides(tracer_options);
    psycles::luisa_backend::LuisaPathTracerBackend renderer{
        std::move(device), tracer_options};
    const auto snapshot = make_scene();
    auto compilation = renderer.compile_scene(snapshot);
    if (!compilation.ok()) {
        for (const auto &diagnostic : compilation.diagnostics) {
            std::cerr << diagnostic.message << '\n';
        }
        return EXIT_FAILURE;
    }
    const RenderSettings settings{
        .full_extent = {.width = opt.width, .height = opt.height},
        .window = {},
        .seed = 0x5a17c9e3u,
        .transparent_background = false,
        .integrator = {
            .max_bounces = 7u,
            .min_bounces = 2u,
            .diffuse_bounces = 7u,
            .glossy_bounces = 7u,
            .transmission_bounces = 7u},
        .passes = {
            {.kind = PassKind::combined,
             .name = "Combined",
             .light_group = {},
             .channels = 4u},
            {.kind = PassKind::normal,
             .name = "Normal",
             .light_group = {},
             .channels = 3u},
            {.kind = PassKind::albedo,
             .name = "DiffCol",
             .light_group = {},
             .channels = 3u}}};
    auto session = renderer.create_session(*compilation.scene, settings);
    if (!session) {
        return EXIT_FAILURE;
    }
    if (opt.bench.enabled) {
        return run_render_benchmark(device_copy, capture_stream, opt, device_name,
                                    tracer_options, snapshot, *session, settings);
    }

    psycles::io::MemoryOutputSink sink;
    const auto begin = std::chrono::steady_clock::now();
    if (!session->render_samples(
            {.first = 0u,
             .count = opt.samples,
             .offset = 0u,
             .total = opt.samples},
            sink)) {
        return EXIT_FAILURE;
    }
    if (!write_demo_outputs(sink, opt.output)) {
        return EXIT_FAILURE;
    }
    const auto seconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - begin)
            .count();
    print_demo_summary(opt.backend, opt.width, opt.height, opt.samples,
                       seconds, opt.output);
    print_demo_linear_paths(opt.output);
    return EXIT_SUCCESS;
}
