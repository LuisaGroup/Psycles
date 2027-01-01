#include "volume_path_fixture.h"

#include "../src/render/schedule/memory/ooc/accel_cache.h"
#include "../src/render/world/compiled_scene.h"
#include "../src/render/schedule/session.h"
#include "../src/render/world/volume_majorant.h"
#include "../src/render/schedule/memory/vt/cache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/runtime/context.h>

namespace psycles::render::detail {

struct TileGuidingTestAccess {
    struct Snapshot {
        std::vector<luisa::float4> raw;
        std::vector<luisa::uint> denoised;
    };

    static Snapshot read(scene::RenderSession &base) {
        auto &session = static_cast<DeviceSession &>(base);
        Snapshot result;
        result.raw.resize(session._volume_guiding_raw.size());
        result.denoised.resize(session._volume_guiding_denoised.size());
        session._stream << session._volume_guiding_raw.copy_to(result.raw.data())
                        << session._volume_guiding_denoised.copy_to(result.denoised.data())
                        << luisa::compute::synchronize();
        return result;
    }
};

}// namespace psycles::render::detail

namespace {

using namespace psycles;
using namespace psycles::compiler;
using namespace psycles::scene;

using namespace volume_path_fixture;

[[nodiscard]] bool approximately_equal(
    float actual,
    float expected,
    // Cycles image oracles compare algorithms, not the last bits of a
    // backend-native reciprocal-square-root implementation.
    float tolerance = 1.0e-4f) noexcept {
    return std::abs(actual - expected) <=
           tolerance;
}

template<std::size_t N>
[[nodiscard]] bool
render_direct_fixture(
    psycles::render::
        Engine &renderer,
    SceneSnapshot scene,
    const RenderSettings &settings,
    std::string_view backend,
    std::string_view label,
    const std::array<float, N> &expected,
    psycles::io::MemoryOutputSink
        &sink,
    bool expect_cold_shadow_caches = false) {
    const auto compilation =
        renderer.compile_scene(scene);
    if (!compilation.ok()) {
        for (const auto &diagnostic :
             compilation.diagnostics) {
            std::cerr << diagnostic.message
                      << '\n';
        }
        return false;
    }
    auto session =
        renderer.create_session(
            *compilation.scene,
            settings);
    if (!session) {
        std::cerr
            << "could not create " << label
            << " render session\n";
        return false;
    }
    if (!session->render_samples(
            {.first = 0u,
             .count = 1u,
             .offset = 0u,
             .total = 1u},
            sink)) {
        std::cerr << label
                  << " render failed\n";
        return false;
    }
    const auto *combined =
        sink.find(PassKind::combined);
    const auto *volume =
        sink.find(PassKind::volume_direct);
    if (expect_cold_shadow_caches) {
        const auto *native = dynamic_cast<const psycles::render::detail::DeviceScene *>(
            compilation.scene.get());
        if (!native || !native->data()->ooc_accel_cache || !native->data()->virtual_texture_cache) {
            std::cerr << label << " missing OOC or VT cache\n";
            return false;
        }
        const auto &vt = *native->data()->virtual_texture_cache;
        const auto texture_stats = vt.stats();
        std::cout << label << " VT faults=" << texture_stats.fault_batches
                  << ", pages loaded=" << texture_stats.tiles_loaded << '\n';
        if (vt.eager_fallback_active() || texture_stats.virtual_images != 1u ||
            texture_stats.fault_batches == 0u || texture_stats.tiles_loaded == 0u) {
            std::cerr << label << " did not service the sampled shadow texture\n";
            return false;
        }
        const auto &stats = native->data()->ooc_accel_cache->stats();
        std::cout << label << " " << stats.stats_json() << std::endl;
        if (stats.total_geometries != 7u || stats.required_resident_geometries != 1u ||
            stats.initial_resident_geometries != 1u || stats.demand_service_passes < 6u ||
            stats.evictions == 0u || stats.blas_imports < 7u ||
            stats.peak_resident_blas_bytes * 2u >= stats.total_charged_blas_bytes) {
            std::cerr << label << " did not exercise bounded inline shadow paging\n";
            return false;
        }
    }
    if (combined == nullptr ||
        volume == nullptr) {
        std::cerr << label
                  << " passes were not produced\n";
        return false;
    }
    const auto pixel_count =
        static_cast<std::size_t>(
            settings.full_extent.width) *
            settings.full_extent.height;
    if (N != pixel_count) {
        std::cerr << label
                  << " oracle extent mismatch\n";
        return false;
    }
    auto passed = true;
    for (auto pixel = std::size_t{0u};
         pixel < pixel_count;
         ++pixel) {
        const auto combined_base =
            pixel * combined->channels;
        const auto pass_base =
            pixel * volume->channels;
        for (auto channel = std::size_t{0u};
             channel < 3u;
             ++channel) {
            const auto combined_value =
                combined->pixels[
                    combined_base + channel];
            const auto direct_value =
                volume->pixels[
                    pass_base + channel];
            if (!approximately_equal(
                    combined_value,
                    expected[pixel]) ||
                !approximately_equal(
                    direct_value,
                    expected[pixel])) {
                std::cerr
                    << "Cycles " << label
                    << " regression failed on "
                    << backend << " pixel "
                    << pixel << " channel "
                    << channel << ": got "
                    << combined_value
                    << ", expected "
                    << expected[pixel]
                    << '\n';
                passed = false;
            }
        }
        if (!approximately_equal(
                combined->pixels[
                    combined_base + 3u],
                1.0f)) {
            std::cerr << label
                      << " alpha regression failed on "
                      << backend << " pixel "
                      << pixel << '\n';
            passed = false;
        }
    }
    return passed;
}

inline constexpr std::array
    cycles_heterogeneous_direct{
        0.011216902f,
        0.000000000f,
        0.010174498f,
        0.011000538f,
        0.019292036f,
        0.016054520f,
        0.000000000f,
        0.014974721f,
        0.009519611f,
        0.012089880f,
        0.015181597f,
        0.011744858f,
        0.000000000f,
        0.000000000f,
        0.014666975f,
        0.017768230f};

// The rect light lies to the right of the camera. Direct rays from the receiver
// cross pixel-column boundaries and the narrow blocker before reaching it.
// The volume surrounds the receiver, blocker, camera and light.
[[nodiscard]] SceneSnapshot make_tile_guiding_scene(bool with_volume) {
    auto scene = make_area_direct_scene();
    if (!with_volume) {
        ShaderGraph boundary;
        const auto node = boundary.add_node(node_type::transparent_bsdf, "Clear boundary");
        static_cast<void>(boundary.set_input(node, "Color", SocketValue::color({1.f, 1.f, 1.f})));
        boundary.set_root(ShaderDomain::surface, OutputRef{node, "Closure"});
        scene.materials.at(MaterialId{1u}).shader = std::move(boundary);
    }
    constexpr MaterialId surface{20u};
    ShaderGraph diffuse;
    const auto node = diffuse.add_node(node_type::diffuse_bsdf, "Receiver diffuse");
    static_cast<void>(diffuse.set_input(node, "Color", SocketValue::color({0.8f,0.5f,0.3f})));
    diffuse.set_root(ShaderDomain::surface, OutputRef{node, "Closure"});
    scene.materials.emplace(surface, MaterialDesc{.name = "Tile seam receiver",
        .shader = std::move(diffuse), .source_metadata = MaterialSourceMetadata{.shader_index = 3u}});
    scene.geometries.emplace(GeometryId{21u}, shadow_split_plane(surface));
    scene.instances.emplace(InstanceId{22u}, InstanceDesc{.name = "Diffuse receiver",
        .geometry = GeometryId{21u}, .transform = translated(0.f, 0.f, -1.45f),
        .source_metadata = InstanceSourceMetadata{.object_index = 2u}});
    auto blocker = shadow_split_plane(surface);
    for (auto &p : blocker.positions) p.x = p.x * 0.045f + 0.18f;
    scene.geometries.emplace(GeometryId{23u}, std::move(blocker));
    scene.instances.emplace(InstanceId{24u}, InstanceDesc{.name = "Shadow-only strip",
        .geometry = GeometryId{23u}, .transform = translated(0.f, 0.f, -0.85f),
        .visibility_mask = visibility_bit(RayVisibility::shadow),
        .source_metadata = InstanceSourceMetadata{.object_index = 3u}});
    ensure_source_metadata(scene).background_object_index = 4u;
    scene.lights.at(LightId{6u}).transform = translated(0.65f, 0.10f, -0.25f);
    return scene;
}

void set_tile_test_environment(const char *key, std::string_view value) {
    const std::string setting{value};
#ifdef _WIN32
    _putenv_s(key, setting.c_str());
#else
    if (value.empty()) { unsetenv(key); }
    else { setenv(key, setting.c_str(), 1); }
#endif
}

struct RestoreTileEnvironment {
    const char *key;
    std::string previous;
    explicit RestoreTileEnvironment(const char *name) : key{name} {
        if (const char *value = std::getenv(key)) previous = value;
    }
    ~RestoreTileEnvironment() { set_tile_test_environment(key, previous); }
};

struct TileComparisonError {
    double sum{};
    float maximum{};
    unsigned count{};
    unsigned nonfinite{};

    void add(float a, float b) {
        ++count;
        const float delta = std::abs(a - b);
        if (std::isfinite(delta)) {
            sum += delta;
            maximum = std::max(maximum, delta);
        } else {
            ++nonfinite;
        }
    }
    [[nodiscard]] double mean() const { return count ? sum / count : 0.0; }
};

// A volume-only boundary must resume closest-hit traversal at both its entry
// and its exit, even when no volume scattering bounces are available.
[[nodiscard]] bool test_volume_resume(luisa::compute::Device &device) {
    namespace b = psycles::render;
    auto scene = make_scene();
    auto &camera = scene.cameras.at(CameraId{5u});
    camera.name = "Orthographic camera outside volume";
    camera.transform = translated(0.0f, 0.0f, 4.0f);

    auto &material = scene.materials.at(MaterialId{1u});
    material.name = "Camera-visible volume emission";
    ShaderGraph graph;
    const auto path = graph.add_node(node_type::light_path, "Light Path");
    const auto scale = graph.add_node(node_type::multiply_float, "Camera strength");
    const auto emit = graph.add_node(node_type::volume_emission, "Emission");
    if (!graph.connect({.node = path, .socket = "IsCameraRay"}, scale, "A") ||
        !graph.set_input(scale, "B", SocketValue::floating(0.25f)) ||
        !graph.connect({.node = scale, .socket = "Value"}, emit, "Strength") ||
        !graph.set_input(emit, "Color", SocketValue::color({0.25f, 0.5f, 1.0f}))) {
        std::cerr << "could not construct camera-dependent volume shader\n";
        return false;
    }
    graph.set_root(ShaderDomain::volume, OutputRef{.node = emit, .socket = "Volume"});
    material.shader = std::move(graph);

    b::EngineConfig options{
        .next_event_estimation = true,
        .scheduler = b::PathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 64u};
    options.virtual_texture_cache.enabled = false;
    b::Engine renderer{luisa::compute::Device{device.impl_shared()}, options};
    const auto compilation = renderer.compile_scene(scene);
    if (!compilation.ok()) {
        for (const auto &diagnostic : compilation.diagnostics) std::cerr << diagnostic.message << '\n';
        return false;
    }
    auto settings = make_direct_settings();
    settings.full_extent = {.width = 4u, .height = 2u};
    settings.integrator.volume_bounces = 0u;
    settings.passes.push_back({.kind = PassKind::emission, .name = "Emission", .channels = 3u});
    auto session = renderer.create_session(*compilation.scene, settings);
    io::MemoryOutputSink sink;
    if (!session || !session->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sink)) {
        std::cerr << "staged volume resume render failed\n";
        return false;
    }
    const auto *combined = sink.find(PassKind::combined);
    const auto *emission = sink.find(PassKind::emission);
    const auto *world = sink.find(PassKind::environment);
    constexpr auto pixels = 4u * 2u;
    if (!combined || !emission || !world ||
        combined->channels != 4u || combined->pixels.size() != pixels * 4u ||
        emission->channels != 3u || emission->pixels.size() != pixels * 3u ||
        world->channels != 3u || world->pixels.size() != pixels * 3u) {
        std::cerr << "missing or malformed staged volume resume passes\n";
        return false;
    }
    // Each ray traverses four units of non-absorbing medium at strength 1/4,
    // then reaches the unit white world. Skipping the medium or the exit fails.
    constexpr std::array expected{0.25f, 0.5f, 1.0f};
    for (auto p = 0u; p < pixels; ++p) {
        for (auto c = 0u; c < 3u; ++c) {
            const float e = emission->pixels[3u * p + c];
            const float w = world->pixels[3u * p + c];
            const float result = combined->pixels[4u * p + c];
            if (!approximately_equal(e, expected[c]) || !approximately_equal(w, 1.0f) ||
                !approximately_equal(result, 1.0f + expected[c])) {
                std::cerr << "staged volume resume pixel " << p << " channel " << c
                          << " emission=" << e << " environment=" << w << " combined=" << result << '\n';
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] bool test_camera_update(luisa::compute::Device &device) {
    using namespace psycles::render;
    using Guide = detail::TileGuidingTestAccess;
    const auto check = [](bool ok, const char *why) {
        if (!ok) throw std::runtime_error(why);
    };
    try {
        Engine renderer{luisa::compute::Device{device.impl_shared()},
            {.next_event_estimation = true, .scheduler = PathScheduler::wavefront_staged,
             .wavefront_frame_capacity = 128u}};
        const auto scene = make_tile_guiding_scene(true);
        const auto original = scene.cameras.at(*scene.active_camera);
        auto compiled = renderer.compile_scene(scene);
        check(compiled.ok(), "compile failed");
        auto settings = make_direct_settings();
        settings.full_extent = {17u, 13u};
        settings.integrator.max_bounces = 3u;
        settings.integrator.diffuse_bounces = 2u;
        settings.integrator.volume_bounces = 2u;
        settings.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u},
            {.kind = PassKind::sample_count, .name = "Sample Count", .channels = 1u}};
        auto session = renderer.create_session(*compiled.scene, settings);
        check(session != nullptr, "session creation failed");
        const auto render = [&] {
            psycles::io::MemoryOutputSink sink;
            check(session->render_samples({.first = 0u, .count = 2u, .total = 2u}, sink),
                  "two-sample render failed");
            const auto *film = sink.find(PassKind::combined);
            const auto *count = sink.find(PassKind::sample_count);
            check(film && count && film->pixels.size() == 17u * 13u * 4u &&
                  count->pixels.size() == 17u * 13u, "invalid output extent");
            for (float n : count->pixels) check(n == 2.f, "stale sample count");
            for (float v : film->pixels) check(std::isfinite(v), "nonfinite output");
            return film->pixels;
        };
        const auto zero = [](luisa::float4 v) {
            return v.x == 0.f && v.y == 0.f && v.z == 0.f && v.w == 0.f;
        };
        const auto move = [&](float x, bool rebuild) {
            const auto before = Guide::read(*session);
            check(!std::all_of(before.raw.begin(), before.raw.end(), zero), "empty initial VSPG");
            auto camera = original;
            camera.transform = translated(x, 0.f, 0.f);
            const auto builds = session->executor_build_count();
            check(session->update_camera(camera, settings), "camera update failed");
            check(session->executor_build_count() == builds + (rebuild ? 1u : 0u),
                  "unexpected camera executor rebuild count");
            const auto after = Guide::read(*session);
            check(std::all_of(after.raw.begin(), after.raw.end(), zero) &&
                  std::all_of(after.denoised.begin(), after.denoised.end(),
                              [](auto word) { return word == 0u; }), "stale VSPG history");
            return render();
        };
        const auto a = render();
        const auto b = move(0.6f, false);
        const auto again = move(0.f, false);
        float change = 0.f;
        for (std::size_t i = 0; i < a.size(); ++i) {
            change = std::max(change, std::abs(a[i] - b[i]));
            check(approximately_equal(a[i], again[i]), "camera round trip changed pixels");
        }
        check(change > 1e-3f, "in-volume camera move did not change image");
        // The orthographic view now misses every object against a black world.
        // Leaving the volume changes the kernel signature even with the same lens.
        const auto outside = move(10.f, true);
        for (std::size_t i = 0; i < outside.size(); ++i) {
            if (i % 4u != 3u) check(outside[i] == 0.f, "rebuilt camera saw the original scene");
        }
        std::cout << "[PASS] session camera reuse, volume exit rebuild, film and VSPG reset\n";
        return true;
    } catch (const std::exception &e) {
        std::cerr << "Camera update regression: " << e.what() << '\n';
        return false;
    }
}

[[nodiscard]] bool test_tile_guiding_case(luisa::compute::Device &device,
                                          std::string_view only_mode, std::string_view scenario) {
    using namespace psycles::render;
    const bool volume = scenario != "surface";
    const bool individual = scenario == "individual";
    const auto check = [](bool ok, const std::string &why) {
        if (!ok) throw std::runtime_error(why);
    };
    try {
        Engine renderer{luisa::compute::Device{device.impl_shared()},
            {.next_event_estimation = true, .scheduler = PathScheduler::wavefront_staged,
             .wavefront_frame_capacity = 128u}};
        auto compiled = renderer.compile_scene(make_tile_guiding_scene(volume));
        if (!compiled.ok() || !compiled.scene) {
            for (const auto &diagnostic : compiled.diagnostics) std::cerr << diagnostic.message << '\n';
            throw std::runtime_error("could not compile tile/volume fixture");
        }
        auto settings = make_direct_settings();
        constexpr unsigned w = 17u, h = 13u;
        settings.full_extent = {w,h};
        settings.integrator.max_bounces = 3u;
        settings.integrator.diffuse_bounces = 2u;
        settings.integrator.volume_bounces = 2u;
        settings.passes = {{.kind = PassKind::combined, .name = "Combined", .channels = 4u},
            {.kind = PassKind::volume_direct, .name = "Volume Direct", .channels = 3u},
            {.kind = PassKind::diffuse_direct, .name = "Diffuse Direct", .channels = 3u},
            {.kind = PassKind::albedo, .name = "Albedo", .channels = 3u},
            {.kind = PassKind::normal, .name = "Normal", .channels = 3u},
            {.kind = PassKind::sample_count, .name = "Sample Count", .channels = 1u}};
        constexpr std::array<unsigned, 4> ends{1u, 2u, 4u, 7u};
        using Guide = detail::TileGuidingTestAccess;
        struct Epoch { psycles::io::MemoryOutputSink film; Guide::Snapshot guide; };
        using Snapshots = std::array<Epoch, ends.size()>;
        const auto run = [&](const char *mode, PixelWindow window) {
            set_tile_test_environment("PSYCLES_WAVEFRONT_PIXEL_ORDER", mode);
            settings.window = window;
            auto session = renderer.create_session(*compiled.scene, settings);
            check(session != nullptr, "could not create tile/volume session");
            Snapshots film;
            unsigned start = 0;
            for (unsigned i = 0; i < ends.size(); ++i) {
                while (start < ends[i]) {
                    const unsigned count = individual ? 1u : ends[i] - start;
                    psycles::io::MemoryOutputSink partial;
                    auto &sink = start + count == ends[i] ? film[i].film : partial;
                    check(session->render_samples({.first = start, .count = count, .total = ends.back()}, sink),
                          "tile/volume progressive render failed at " + std::to_string(ends[i]));
                    start += count;
                }
                if (volume) film[i].guide = Guide::read(*session);
            }
            return film;
        };
        float largest_error = 0.f;
        bool passed = true, ran_mode = false;
        const auto compare = [&](const Snapshots &reference, const Snapshots &sample,
                                 PixelWindow window, std::string_view mode) {
            for (unsigned i = 0; i < ends.size(); ++i) {
                if (volume) {
                    const auto &a = reference[i].guide;
                    const auto &b = sample[i].guide;
                    const auto pixels = window.width * window.height;
                    check(a.raw.size() == pixels * volume::guiding::raw_pixel_stride &&
                          b.raw.size() == a.raw.size() &&
                          a.denoised.size() == pixels * volume::guiding::denoised_pixel_stride &&
                          b.denoised.size() == a.denoised.size(), "invalid per-pixel guide buffers");
                    TileComparisonError raw_sum, raw_depth, frozen_sum, frozen_depth;
                    unsigned raw_count_changes = 0, frozen_count_changes = 0, populated = 0;
                    unsigned denoised_changes = 0, state_errors = 0;
                    for (unsigned p = 0; p < pixels; ++p) {
                        const auto base = p * volume::guiding::raw_pixel_stride;
                        const auto depth_at = [base](const Guide::Snapshot &guide) {
                            const auto proposal = guide.raw[base + volume::guiding::optical_depth_slot];
                            return luisa::float4{
                                guide.raw[base + volume::guiding::raw_scatter_slot].w,
                                guide.raw[base + volume::guiding::raw_transmit_slot].w,
                                proposal.x, proposal.y};
                        };
                        const auto av = depth_at(a), bv = depth_at(b);
                        raw_sum.add(av.x, bv.x);
                        frozen_sum.add(av.z, bv.z);
                        raw_count_changes += av.y != bv.y || !std::isfinite(av.y);
                        frozen_count_changes += av.w != bv.w || !std::isfinite(av.w);
                        const auto validate_state = [&](const Snapshots &snapshots, const luisa::float4 &depth) {
                            const auto valid_count = [&](float count) {
                                return std::isfinite(count) && count >= 0.f && count <= ends[i] &&
                                       std::floor(count) == count;
                            };
                            if (!valid_count(depth.y) || !valid_count(depth.w)) return false;
                            // Cuts 1, 2 and 4 run the full-frame filter. The last
                            // three samples retain the proposal captured at 4.
                            const auto last = depth_at(snapshots[i + 1u == ends.size() ? i - 1u : i].guide);
                            return depth.z == last.x && depth.w == last.y;
                        };
                        state_errors += !validate_state(reference, av) || !validate_state(sample, bv);
                        populated += av.y > 0.f;
                        // Zero history selects an infinite majorant fallback. A change
                        // into/out of that branch is separately caught by the count check.
                        raw_depth.add(av.x / std::max(av.y, 1.f), bv.x / std::max(bv.y, 1.f));
                        frozen_depth.add(av.z / std::max(av.w, 1.f), bv.z / std::max(bv.w, 1.f));
                    }
                    for (std::size_t word = 0; word < a.denoised.size(); ++word)
                        denoised_changes += a.denoised[word] != b.denoised[word];
                    const unsigned invalid = raw_sum.nonfinite + raw_depth.nonfinite +
                        frozen_sum.nonfinite + frozen_depth.nonfinite;
                    const bool raw_changed = raw_count_changes != 0u || raw_sum.maximum > 1e-4f ||
                                             raw_depth.maximum > 1e-4f;
                    const bool same_guide = !raw_changed && denoised_changes == 0u &&
                        frozen_count_changes == 0u && frozen_sum.maximum <= 1e-4f &&
                        frozen_depth.maximum <= 1e-4f;
                    passed &= populated != 0u && invalid == 0u && state_errors == 0u && same_guide;
                    std::cout << "[Tile guide] case=" << scenario << " mode=" << mode
                              << " crop=" << window.x << "," << window.y << "," << window.width << "," << window.height
                              << " spp=" << ends[i] << " populated=" << populated
                              << " raw_sum_max=" << raw_sum.maximum << " raw_sum_mean=" << raw_sum.mean()
                              << " raw_count_changes=" << raw_count_changes << " raw_depth_max=" << raw_depth.maximum
                              << " raw_depth_mean=" << raw_depth.mean() << " frozen_sum_max=" << frozen_sum.maximum
                              << " frozen_sum_mean=" << frozen_sum.mean() << " frozen_count_changes=" << frozen_count_changes
                              << " frozen_depth_max=" << frozen_depth.maximum << " frozen_depth_mean=" << frozen_depth.mean()
                              << " denoised_changed=" << denoised_changes << "/" << a.denoised.size()
                              << " nonfinite=" << invalid << " state_errors=" << state_errors
                              << '\n';
                }
                for (const auto &request : settings.passes) {
                    const auto *a = reference[i].film.find(request.kind);
                    const auto *b = sample[i].film.find(request.kind);
                    check(a && b && a->channels == request.channels && b->channels == request.channels &&
                          a->pixels.size() == w*h*request.channels && b->pixels.size() == a->pixels.size(),
                          "missing tile/volume pass " + request.name);
                    std::array<unsigned, 2> lit_reference{}, lit_candidate{};
                    unsigned failures = 0, nonfinite = 0, samples = 0, count_errors = 0;
                    unsigned max_x = 0, max_y = 0, max_channel = 0;
                    float max_error = 0.f, max_reference = 0.f, max_candidate = 0.f;
                    double error_sum = 0.0;
                    for (unsigned y = 0; y < h; ++y) for (unsigned x = 0; x < w; ++x) {
                        const bool in = x >= window.x && x < window.x + window.width &&
                                        y >= window.y && y < window.y + window.height;
                        const auto idx = (y*w + x) * request.channels;
                        for (unsigned k = 0; k < request.channels; ++k) {
                            const float av = a->pixels[idx+k], bv = b->pixels[idx+k];
                            const float error = std::abs(av-bv);
                            const bool counted = request.kind == PassKind::sample_count;
                            const bool valid = std::isfinite(av) && std::isfinite(bv) &&
                                (in || (av == 0.f && bv == 0.f)) &&
                                (volume || request.kind != PassKind::volume_direct || (av == 0.f && bv == 0.f)) &&
                                (!counted || (av == (in ? static_cast<float>(ends[i]) : 0.f) && bv == av));
                            const bool different = error > 1e-4f;
                            failures += !valid || different;
                            if (counted && (av != (in ? static_cast<float>(ends[i]) : 0.f) || bv != av)) ++count_errors;
                            if (in) {
                                ++samples;
                                if (std::isfinite(error)) {
                                    error_sum += error;
                                    if (error > max_error) {
                                        max_error = error; max_reference = av; max_candidate = bv;
                                        max_x = x; max_y = y; max_channel = k;
                                    }
                                } else { ++nonfinite; }
                            }
                        }
                        if (in) {
                            const auto side = (x - window.x) >= 5u;
                            lit_reference[side] += a->pixels[idx] > 1.e-5f;
                            lit_candidate[side] += b->pixels[idx] > 1.e-5f;
                        }
                    }
                    passed &= failures == 0;
                    largest_error = std::max(largest_error, max_error);
                    std::cout << "[Tile parity] case=" << scenario << " mode=" << mode << " crop=" << window.x << "," << window.y
                              << "," << window.width << "," << window.height << " spp=" << ends[i]
                              << " pass=" << request.name << " max=" << max_error
                              << " mean=" << error_sum / samples << " bad_channels=" << failures
                              << " nonfinite=" << nonfinite << " sample_count_errors=" << count_errors
                              << " max_at=" << max_x << "," << max_y << "," << max_channel
                              << " reference=" << max_reference << " candidate=" << max_candidate << '\n';
                    if (i + 1u == ends.size() && ((volume && request.kind == PassKind::volume_direct) ||
                                                   request.kind == PassKind::diffuse_direct)) {
                        if (!lit_reference[0] || !lit_reference[1] || !lit_candidate[0] || !lit_candidate[1]) {
                            std::cerr << "No " << request.name << " on both sides of tile seam\n";
                            passed = false;
                        }
                    }
                }
            }
        };
        // The crop has its own VSPG filter domain. Compare matching domains
        // through all three global guide milestones and the remaining 3 spp.
        for (PixelWindow region : {PixelWindow{0,0,w,h}, PixelWindow{2,1,12,9}}) {
            const auto reference = run("", region);
            for (const char *mode : {"plane", "tile-spp", "drain:5", "drain-spp:5"}) {
                if (!only_mode.empty() && only_mode != mode) continue;
                ran_mode = true;
                const auto candidate = run(mode, region);
                compare(reference, candidate, region, mode);
            }
        }
        check(ran_mode, "unknown tile_order mode " + std::string{only_mode});
        check(passed, "tile parity differences reported above");
        std::cout << "[PASS] staged tile order " << scenario << ", 17x13 and crop (2,1,12,9), "
                     "1/2/4/7 spp, six AOVs, maximum observed difference " << largest_error << '\n';
        return true;
    } catch (const std::exception &e) {
        std::cerr << "Tile regression " << scenario << ": " << e.what() << '\n';
        return false;
    }
}

[[nodiscard]] bool test_tile_guiding(luisa::compute::Device &device,
                                     std::string_view mode = {}, std::string_view scenario = {}) {
    RestoreTileEnvironment old_mode{"PSYCLES_WAVEFRONT_PIXEL_ORDER"};
    if (mode == "all") mode = {};
    if (scenario == "all") scenario = {};
    bool passed = true, ran = false;
    for (std::string_view current : {"surface", "batched", "individual"}) {
        if (!scenario.empty() && current != scenario) continue;
        ran = true;
        passed &= test_tile_guiding_case(device, mode, current);
    }
    if (!ran) std::cerr << "Unknown tile_order scenario " << scenario << '\n';
    return ran && passed;
}

}// namespace

int main(int argc, char **argv) {
    const auto backend =
        std::string_view{
            argc > 1 ? argv[1] : "fallback"};
    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(backend);
    // The default CLI still exercises the entire suite. CTest can time
    // the core path separately from camera updates and tile guiding.
    const bool path_only = argc == 3 && std::string_view{argv[2]} == "--path-only";
    if (argc > 2 && std::string_view{argv[2]} == "volume_resume") {
        return test_volume_resume(device) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc > 2 && std::string_view{argv[2]} == "camera_update") {
        return test_camera_update(device) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc > 2 && std::string_view{argv[2]} == "tile_order") {
        return test_tile_guiding(device, argc > 3 ? argv[3] : "", argc > 4 ? argv[4] : "") ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    psycles::render::Engine
        renderer{
            luisa::compute::Device{device.impl_shared()},
            {.next_event_estimation = true}};
    if (argc > 2 &&
        std::string_view{argv[2]} ==
            "heterogeneous") {
        psycles::io::MemoryOutputSink
            sink;
        const auto passed =
            render_direct_fixture(
                renderer,
                make_heterogeneous_direct_scene(),
                make_direct_settings(),
                backend,
                "heterogeneous volume-direct",
                cycles_heterogeneous_direct,
                sink);
#if defined(PSYCLES_WITH_OPENIMAGEIO)
        if (passed && argc > 3) {
            std::string error;
            if (!psycles::io::write_multilayer_exr(
                    sink.images(),
                    argv[3],
                    "ViewLayer",
                    &error)) {
                std::cerr
                    << "could not write heterogeneous "
                       "volume-direct EXR: "
                    << error << '\n';
                return EXIT_FAILURE;
            }
        }
#endif
        return passed ? EXIT_SUCCESS
                      : EXIT_FAILURE;
    }
    auto heterogeneous = make_scene();
    heterogeneous.materials
        .at(MaterialId{1u})
        .shader = heterogeneous_volume_shader();
    const auto heterogeneous_compilation =
        renderer.compile_scene(heterogeneous);
    if (!heterogeneous_compilation.ok()) {
        for (const auto &diagnostic :
             heterogeneous_compilation
                 .diagnostics) {
            std::cerr << diagnostic.message
                      << '\n';
        }
        std::cerr
            << "raw heterogeneous Volume graph did not "
               "compile through the production majorant path\n";
        return EXIT_FAILURE;
    }
    const auto *heterogeneous_scene =
        dynamic_cast<
            const psycles::render::detail::
                DeviceScene *>(
            heterogeneous_compilation
                .scene.get());
    if (heterogeneous_scene == nullptr ||
        !heterogeneous_scene->data()->volume_majorant_plan ||
        heterogeneous_scene->data()->volume_majorant_plan->roots.size() != 1u ||
        !heterogeneous_scene->data()->volume_majorant_plan->roots.front().heterogeneous ||
        heterogeneous_scene->data()->volume_majorant_plan->ranges.size() != 2u) {
        std::cerr << "spatial Volume graph lost its native majorant plan\n";
        return EXIT_FAILURE;
    }
    {
        // Use the mutable last-owner overload, as in a one-shot scene import.
        auto source = std::make_shared<SceneSnapshot>(heterogeneous);
        const std::weak_ptr<SceneSnapshot> lifetime = source;
        const auto owned = renderer.compile_owned_scene(std::move(source), {});
        const auto *uploaded =
            dynamic_cast<const psycles::render::detail::DeviceScene *>(owned.scene.get());
        if (!owned.ok() || !lifetime.expired() || !uploaded ||
            !uploaded->data()->volume_majorant_plan) {
            std::cerr << "one-shot upload did not preserve the volume plan and release its source\n";
            return EXIT_FAILURE;
        }
        const auto &plan = *uploaded->data()->volume_majorant_plan;
        const auto &reference = *heterogeneous_scene->data()->volume_majorant_plan;
        if (plan.roots.size() != 1u || !plan.roots.front().heterogeneous ||
            plan.world_range != reference.world_range ||
            plan.ranges.size() != reference.ranges.size() ||
            plan.ranges.front().count != 1u ||
            plan.roots.front().shader != reference.roots.front().shader ||
            plan.roots.front().instance_id != reference.roots.front().instance_id) {
            std::cerr << "one-shot upload lost the spatial volume majorant root\n";
            return EXIT_FAILURE;
        }
    }
    const auto native_shader = heterogeneous_scene->data()->material_bindings
        .at(MaterialId{1u}).source_shader_index;
    const auto &kernel_shaders = heterogeneous_scene->data()->shader_runtime->compilation.kernel_shaders;
    if (native_shader >= kernel_shaders.size() ||
        (kernel_shaders[native_shader].flags & psycles::compiler::svm::SD_HETEROGENEOUS_VOLUME) == 0) {
        std::cerr << "spatial Volume graph lost its native heterogeneous shader flag\n";
        return EXIT_FAILURE;
    }
    auto compilation =
        renderer.compile_scene(make_scene());
    if (!compilation.ok()) {
        for (const auto &diagnostic :
             compilation.diagnostics) {
            std::cerr << diagnostic.message << '\n';
        }
        return EXIT_FAILURE;
    }
    const auto *compiled_scene =
        dynamic_cast<
            const psycles::render::detail::
                DeviceScene *>(
            compilation.scene.get());
    if (compiled_scene == nullptr || !compiled_scene->data()->volume_majorant_plan ||
        compiled_scene->data()->volume_majorant_plan->roots.size() != 1u ||
        compiled_scene->data()->volume_majorant_plan->roots.front().heterogeneous ||
        compiled_scene->data()->volume_majorant_plan->ranges.size() != 2u ||
        compiled_scene->data()->volume_majorant_plan->world_range != 1u) {
        std::cerr << "production scene did not retain its native homogeneous majorant plan\n";
        return EXIT_FAILURE;
    }

    const auto settings = make_settings();
    auto session =
        renderer.create_session(
            *compilation.scene, settings);
    if (!session) {
        std::cerr
            << "could not create volume render session\n";
        return EXIT_FAILURE;
    }
    psycles::io::MemoryOutputSink sink;
    if (!session->render_samples(
            {.first = 0u,
             .count = 1u,
             .offset = 0u,
             .total = 1u},
            sink)) {
        std::cerr << "volume render failed\n";
        return EXIT_FAILURE;
    }

    const auto *combined =
        sink.find(PassKind::combined);
    const auto *environment =
        sink.find(PassKind::environment);
    const auto *volume_direct =
        sink.find(PassKind::volume_direct);
    const auto *volume_indirect =
        sink.find(PassKind::volume_indirect);
    if (combined == nullptr ||
        environment == nullptr ||
        volume_direct == nullptr ||
        volume_indirect == nullptr) {
        std::cerr
            << "volume path passes were not produced\n";
        return EXIT_FAILURE;
    }

    // Official Cycles 5.2.0 CPU, one sample, raw Combined pass. The camera
    // starts at its 0.1 near clip, so the finite in-box segment is 1.9 units.
    constexpr std::array cycles_combined{
        0.4676664173603058f,
        0.6218850612640381f,
        0.8269591331481934f,
        1.0f};
    const auto pixel_count =
        static_cast<std::size_t>(
            settings.full_extent.width) *
        settings.full_extent.height;
    for (auto pixel = std::size_t{0u};
         pixel < pixel_count;
         ++pixel) {
        const auto combined_base =
            pixel * combined->channels;
        const auto pass_base =
            pixel * environment->channels;
        for (auto channel = std::size_t{0u};
             channel < cycles_combined.size();
             ++channel) {
            if (!approximately_equal(
                    combined->pixels[
                        combined_base + channel],
                    cycles_combined[channel])) {
                std::cerr
                    << "Cycles volume-segment regression "
                       "failed on "
                    << backend << " pixel " << pixel
                    << " channel " << channel
                    << ": got "
                    << combined->pixels[
                           combined_base + channel]
                    << ", expected "
                    << cycles_combined[channel]
                    << '\n';
                return EXIT_FAILURE;
            }
        }
        for (auto channel = std::size_t{0u};
             channel < 3u;
             ++channel) {
            if (!approximately_equal(
                    environment->pixels[
                        pass_base + channel],
                    cycles_combined[channel]) ||
                !approximately_equal(
                    volume_direct->pixels[
                        pass_base + channel],
                    0.0f) ||
                !approximately_equal(
                    volume_indirect->pixels[
                        pass_base + channel],
                    0.0f)) {
                std::cerr
                    << "volume pass routing regression "
                       "failed on "
                    << backend << " pixel " << pixel
                    << " channel " << channel
                    << '\n';
                return EXIT_FAILURE;
            }
        }
    }

    auto transparent_settings = settings;
    transparent_settings.transparent_background =
        true;
    auto transparent_session =
        renderer.create_session(
            *compilation.scene,
            transparent_settings);
    if (!transparent_session) {
        std::cerr
            << "could not create transparent volume "
               "render session\n";
        return EXIT_FAILURE;
    }
    psycles::io::MemoryOutputSink
        transparent_sink;
    if (!transparent_session->render_samples(
            {.first = 0u,
             .count = 1u,
             .offset = 0u,
             .total = 1u},
            transparent_sink)) {
        std::cerr
            << "transparent volume render failed\n";
        return EXIT_FAILURE;
    }
    const auto *transparent_combined =
        transparent_sink.find(
            PassKind::combined);
    const auto *transparent_environment =
        transparent_sink.find(
            PassKind::environment);
    if (transparent_combined == nullptr ||
        transparent_environment == nullptr) {
        std::cerr
            << "transparent volume passes were not "
               "produced\n";
        return EXIT_FAILURE;
    }
    // Cycles stores average(throughput) as raw Combined transparency and
    // converts it to alpha only after sample normalization. The environment
    // remains available as a pass, but transparent-film rays do not write it
    // to Combined RGB.
    constexpr auto cycles_transparent_alpha =
        0.361163139f;
    for (auto pixel = std::size_t{0u};
         pixel < pixel_count;
         ++pixel) {
        const auto combined_base =
            pixel *
            transparent_combined->channels;
        const auto pass_base =
            pixel *
            transparent_environment->channels;
        for (auto channel = std::size_t{0u};
             channel < 3u;
             ++channel) {
            if (!approximately_equal(
                    transparent_combined
                        ->pixels[
                            combined_base +
                            channel],
                    0.0f) ||
                !approximately_equal(
                    transparent_environment
                        ->pixels[
                            pass_base +
                            channel],
                    cycles_combined[channel])) {
                std::cerr
                    << "transparent volume routing "
                       "regression failed on "
                    << backend << " pixel " << pixel
                    << " channel " << channel
                    << '\n';
                return EXIT_FAILURE;
            }
        }
        if (!approximately_equal(
                transparent_combined->pixels[
                    combined_base + 3u],
                cycles_transparent_alpha)) {
            std::cerr
                << "Cycles transparent volume alpha "
                   "regression failed on "
                << backend << " pixel " << pixel
                << ": got "
                << transparent_combined->pixels[
                       combined_base + 3u]
                << ", expected "
                << cycles_transparent_alpha
                << '\n';
            return EXIT_FAILURE;
        }
    }

    auto direct_compilation =
        renderer.compile_scene(
            make_direct_scene());
    if (!direct_compilation.ok()) {
        for (const auto &diagnostic :
             direct_compilation.diagnostics) {
            std::cerr << diagnostic.message
                      << '\n';
        }
        return EXIT_FAILURE;
    }
    const auto direct_settings =
        make_direct_settings();
    auto direct_session =
        renderer.create_session(
            *direct_compilation.scene,
            direct_settings);
    if (!direct_session) {
        std::cerr
            << "could not create volume-direct "
               "render session\n";
        return EXIT_FAILURE;
    }
    psycles::io::MemoryOutputSink
        direct_sink;
    if (!direct_session->render_samples(
            {.first = 0u,
             .count = 1u,
             .offset = 0u,
             .total = 1u},
            direct_sink)) {
        std::cerr
            << "volume-direct render failed\n";
        return EXIT_FAILURE;
    }
    const auto *direct_combined =
        direct_sink.find(
            PassKind::combined);
    const auto *direct_volume =
        direct_sink.find(
            PassKind::volume_direct);
    const auto *direct_volume_indirect =
        direct_sink.find(
            PassKind::volume_indirect);
    const auto *direct_environment =
        direct_sink.find(
            PassKind::environment);
    if (direct_combined == nullptr ||
        direct_volume == nullptr ||
        direct_volume_indirect == nullptr ||
        direct_environment == nullptr) {
        std::cerr
            << "volume-direct passes were not "
               "produced\n";
        return EXIT_FAILURE;
    }
    // Official Blender 5.2.0/Cycles CPU, Tabulated Sobol, one sample,
    // raw 32-bit Combined EXR. This scene exercises primary-ray VSPG's
    // empty-history defensive probability, distance sampling, isotropic
    // phase evaluation, distant-light NEE/MIS, and volume shadow
    // transmittance without any material pre-baking.
    constexpr std::array cycles_direct{
        0.015102289f,
        0.011529196f,
        0.010234529f,
        0.016950374f,
        0.016323633f,
        0.010089879f,
        0.017004959f,
        0.008192022f,
        0.016794045f,
        0.012923940f,
        0.014676524f,
        0.012400300f,
        0.009641428f,
        0.009475062f,
        0.015544447f,
        0.016437037f};
    for (auto pixel = std::size_t{0u};
         pixel < pixel_count;
         ++pixel) {
        const auto combined_base =
            pixel *
            direct_combined->channels;
        const auto pass_base =
            pixel *
            direct_volume->channels;
        for (auto channel = std::size_t{0u};
             channel < 3u;
             ++channel) {
            const auto combined_value =
                direct_combined->pixels[
                    combined_base + channel];
            const auto direct_value =
                direct_volume->pixels[
                    pass_base + channel];
            if (!approximately_equal(
                    combined_value,
                    cycles_direct[pixel]) ||
                !approximately_equal(
                    direct_value,
                    cycles_direct[pixel]) ||
                !approximately_equal(
                    direct_volume_indirect
                        ->pixels[
                            pass_base +
                            channel],
                    0.0f) ||
                !approximately_equal(
                    direct_environment
                        ->pixels[
                            pass_base +
                            channel],
                    0.0f)) {
                std::cerr
                    << "Cycles volume-direct regression "
                       "failed on "
                    << backend << " pixel " << pixel
                    << " channel " << channel
                    << ": got combined "
                    << combined_value
                    << ", direct "
                    << direct_value
                    << ", expected "
                    << cycles_direct[pixel]
                    << '\n';
                return EXIT_FAILURE;
            }
        }
        if (!approximately_equal(
                direct_combined->pixels[
                    combined_base + 3u],
                1.0f)) {
            std::cerr
                << "volume-direct alpha regression "
                   "failed on "
                << backend << " pixel " << pixel
                << '\n';
            return EXIT_FAILURE;
        }
    }

    // Blender/Cycles main b82c3f0 (intern/cycles unchanged through the
    // checked-out 6f7add4 revision), CPU, one Tabulated Sobol sample. The
    // original Generated-coordinate -> Volume Scatter closure remains raw in
    // both renderers and exercises production majorant traversal, VSPG,
    // distance NEE, and heterogeneous residual-ratio shadow transmittance.
    psycles::io::MemoryOutputSink
        heterogeneous_direct_sink;
    if (!render_direct_fixture(
            renderer,
            make_heterogeneous_direct_scene(),
            direct_settings,
            backend,
            "heterogeneous volume-direct",
            cycles_heterogeneous_direct,
            heterogeneous_direct_sink)) {
        return EXIT_FAILURE;
    }

    // The splitter is behind the camera but intersects every shadow ray to
    // the identity Sun. Cycles re-runs shader_setup_from_volume() for the two
    // resulting intervals, so Light Path.Ray Length is zero in both and the
    // image is exactly the homogeneous 0.5-density oracle above.
    psycles::io::MemoryOutputSink
        shadow_ray_length_sink;
    if (!render_direct_fixture(
            renderer,
            make_shadow_ray_length_scene(),
            direct_settings,
            backend,
            "split shadow Ray Length",
            cycles_direct,
            shadow_ray_length_sink)) {
        return EXIT_FAILURE;
    }

    if (backend == "vk") {
        namespace b = psycles::render;
        const auto layered = make_layered_volume_shadow_scene();
        auto attenuated = cycles_direct;
        for (auto &value : attenuated) value *= 0.5f;
        b::EngineConfig options{
            .next_event_estimation = true,
            .scheduler = b::PathScheduler::wavefront_staged,
            .wavefront_frame_capacity = 64u};
        b::Engine resident{luisa::compute::Device{device.impl_shared()}, options};
        psycles::io::MemoryOutputSink plain_sink, resident_sink;
        const bool plain_passed = render_direct_fixture(
            resident, make_direct_scene(), direct_settings, backend, "plain staged volume", cycles_direct, plain_sink);
        const bool resident_passed = render_direct_fixture(resident, layered, direct_settings, backend,
            "resident layered volume shadow, transparent limit 8", attenuated, resident_sink);
        options.virtual_texture_cache.enabled = true;
        options.virtual_texture_cache.gpu_cache_budget_bytes = 4ull * 1024ull * 1024ull;
        options.ooc_accel_cache.enabled = true;
        options.ooc_accel_cache.initial_resident_limit = 0u;
        options.ooc_accel_cache.max_imports_per_step = 1u;
        options.ooc_accel_cache.gpu_budget_bytes = 24ull * 1024ull;
        options.ooc_accel_cache.lru_pin_steps = 0u;
        options.ooc_accel_cache.pin_auxiliary_geometries = false;
        options.ooc_accel_cache.storage_mode = b::OocAccelStorageMode::memory;
        b::Engine streamed{
            luisa::compute::Device{device.impl_shared()}, options};
        psycles::io::MemoryOutputSink streamed_sink;
        // Exercise mixed suspension even when an independent eager oracle reports
        // a disagreement. Use precisely the same integrator on both sides.
        const bool cold_passed = render_direct_fixture(streamed, layered, direct_settings, backend,
            "cold layered volume shadow", attenuated, streamed_sink, true);
        float max_difference = 0.0f;
        for (const auto pass : {PassKind::combined, PassKind::volume_direct}) {
            const auto *eager_pass = resident_sink.find(pass);
            const auto *cold_pass = streamed_sink.find(pass);
            if (!eager_pass || !cold_pass) return EXIT_FAILURE;
            const auto &reference = eager_pass->pixels;
            const auto &actual = cold_pass->pixels;
            if (actual.size() != reference.size()) return EXIT_FAILURE;
            for (std::size_t i = 0; i < actual.size(); ++i) {
                max_difference = std::max(max_difference, std::abs(actual[i] - reference[i]));
            }
        }
        std::cout << "cold layered volume shadow: maximum eager difference=" << max_difference << '\n';
        if (!plain_passed || !resident_passed || !cold_passed ||
            max_difference >= 1.0e-6f) return EXIT_FAILURE;
    }

    // Cycles copies the complete heterogeneous camera volume stack into the
    // shadow state. This object remains structurally present, but
    // volume_shader_eval_entry<true>() skips its raw closure because the
    // Shadow visibility bit is clear. The camera path still scatters inside
    // it, while its majorant walk and shadow RNG dimensions are retained and
    // post-scatter shadow extinction remains exactly absent.
    constexpr std::array cycles_shadow_invisible_volume{
        0.063440941f,
        0.000000000f,
        0.060402390f,
        0.063143238f,
        0.072821841f,
        0.066506855f,
        0.000000000f,
        0.072754756f,
        0.056631930f,
        0.070871197f,
        0.065295048f,
        0.061580677f,
        0.000000000f,
        0.000000000f,
        0.077021010f,
        0.075240009f};
    psycles::io::MemoryOutputSink
        shadow_invisible_volume_sink;
    if (!render_direct_fixture(
            renderer,
            make_shadow_invisible_volume_scene(),
            direct_settings,
            backend,
            "heterogeneous shadow-invisible volume",
            cycles_shadow_invisible_volume,
            shadow_invisible_volume_sink)) {
        return EXIT_FAILURE;
    }

    auto point_compilation =
        renderer.compile_scene(
            make_point_direct_scene());
    if (!point_compilation.ok()) {
        for (const auto &diagnostic :
             point_compilation.diagnostics) {
            std::cerr << diagnostic.message
                      << '\n';
        }
        return EXIT_FAILURE;
    }
    auto point_session =
        renderer.create_session(
            *point_compilation.scene,
            direct_settings);
    if (!point_session) {
        std::cerr
            << "could not create point-volume "
               "render session\n";
        return EXIT_FAILURE;
    }
    psycles::io::MemoryOutputSink
        point_sink;
    if (!point_session->render_samples(
            {.first = 0u,
             .count = 1u,
             .offset = 0u,
             .total = 1u},
            point_sink)) {
        std::cerr
            << "point-volume render failed\n";
        return EXIT_FAILURE;
    }
    const auto *point_combined =
        point_sink.find(PassKind::combined);
    const auto *point_volume =
        point_sink.find(
            PassKind::volume_direct);
    if (point_combined == nullptr ||
        point_volume == nullptr) {
        std::cerr
            << "point-volume passes were not "
               "produced\n";
        return EXIT_FAILURE;
    }
    // Official Blender 5.2.0/Cycles CPU. The finite emitter is sampled once
    // for the equiangular reference point, MIS remaps the volume scatter
    // dimension before indirect free flight, and the same emitter/random.xy
    // pair is sampled again from the resulting direct collision point.
    constexpr std::array cycles_point_mis{
        0.0151212150f,
        0.0245463103f,
        0.0328574479f,
        0.0312816277f,
        0.0163814686f,
        0.0329394266f,
        0.0488485657f,
        0.0545895584f,
        0.0167177897f,
        0.0477123372f,
        0.1035088152f,
        0.3427364230f,
        0.0208319221f,
        0.0349823460f,
        0.0848462731f,
        0.1400486678f};
    for (auto pixel = std::size_t{0u};
         pixel < pixel_count;
         ++pixel) {
        const auto combined_base =
            pixel *
            point_combined->channels;
        const auto pass_base =
            pixel *
            point_volume->channels;
        for (auto channel = std::size_t{0u};
             channel < 3u;
             ++channel) {
            const auto expected =
                cycles_point_mis[pixel];
            const auto combined_value =
                point_combined->pixels[
                    combined_base + channel];
            const auto direct_value =
                point_volume->pixels[
                    pass_base + channel];
            if (!approximately_equal(
                    combined_value,
                    expected) ||
                !approximately_equal(
                    direct_value,
                    expected)) {
                std::cerr
                    << "Cycles finite point-volume "
                       "regression failed on "
                    << backend << " pixel "
                    << pixel << " channel "
                    << channel << ": got "
                    << combined_value
                    << ", expected "
                    << expected << '\n';
                return EXIT_FAILURE;
            }
        }
        if (!approximately_equal(
                point_combined->pixels[
                    combined_base + 3u],
                1.0f)) {
            std::cerr
                << "point-volume alpha regression "
                   "failed on "
                << backend << " pixel "
                << pixel << '\n';
            return EXIT_FAILURE;
        }
    }

    auto spot_compilation =
        renderer.compile_scene(
            make_spot_direct_scene());
    if (!spot_compilation.ok()) {
        for (const auto &diagnostic :
             spot_compilation.diagnostics) {
            std::cerr << diagnostic.message
                      << '\n';
        }
        return EXIT_FAILURE;
    }
    auto spot_session =
        renderer.create_session(
            *spot_compilation.scene,
            direct_settings);
    if (!spot_session) {
        std::cerr
            << "could not create spot-volume "
               "render session\n";
        return EXIT_FAILURE;
    }
    psycles::io::MemoryOutputSink
        spot_sink;
    if (!spot_session->render_samples(
            {.first = 0u,
             .count = 1u,
             .offset = 0u,
             .total = 1u},
            spot_sink)) {
        std::cerr
            << "spot-volume render failed\n";
        return EXIT_FAILURE;
    }
    const auto *spot_combined =
        spot_sink.find(PassKind::combined);
    const auto *spot_volume =
        spot_sink.find(
            PassKind::volume_direct);
    if (spot_combined == nullptr ||
        spot_volume == nullptr) {
        std::cerr
            << "spot-volume passes were not "
               "produced\n";
        return EXIT_FAILURE;
    }
    // Official Blender 5.2.0/Cycles CPU, one Tabulated Sobol sample. The
    // proposal uses spot_light_sample<true>, clips the volume interval to the
    // enclosing cone, and reuses PRNG_LIGHT.xy with spot_light_sample<false>
    // at the selected collision.
    constexpr std::array cycles_spot_mis{
        0.0f,
        0.0f,
        0.00207081134f,
        0.0f,
        0.0f,
        0.00470471708f,
        0.000760584546f,
        0.00427631568f,
        0.0f,
        0.00933369156f,
        0.205294624f,
        0.0373432599f,
        0.000263685535f,
        0.00348850037f,
        0.0109063750f,
        0.00531436736f};
    for (auto pixel = std::size_t{0u};
         pixel < pixel_count;
         ++pixel) {
        const auto combined_base =
            pixel *
            spot_combined->channels;
        const auto pass_base =
            pixel *
            spot_volume->channels;
        for (auto channel = std::size_t{0u};
             channel < 3u;
             ++channel) {
            const auto expected =
                cycles_spot_mis[pixel];
            const auto combined_value =
                spot_combined->pixels[
                    combined_base + channel];
            const auto direct_value =
                spot_volume->pixels[
                    pass_base + channel];
            if (!approximately_equal(
                    combined_value,
                    expected) ||
                !approximately_equal(
                    direct_value,
                    expected)) {
                std::cerr
                    << "Cycles finite spot-volume "
                       "regression failed on "
                    << backend << " pixel "
                    << pixel << " channel "
                    << channel << ": got "
                    << combined_value
                    << ", expected "
                    << expected << '\n';
                return EXIT_FAILURE;
            }
        }
        if (!approximately_equal(
                spot_combined->pixels[
                    combined_base + 3u],
                1.0f)) {
            std::cerr
                << "spot-volume alpha regression "
                   "failed on "
                << backend << " pixel "
                << pixel << '\n';
            return EXIT_FAILURE;
        }
    }

    // Official Blender 5.2.0/Cycles CPU, one Tabulated Sobol sample. The
    // proposal samples the original rectangle in area measure, clips the
    // volume segment to the conservative spread cone, and reuses
    // PRNG_LIGHT.xy for exact rectangle solid-angle sampling at collision.
    constexpr std::array cycles_area_mis{
        0.069141351f,
        0.050144672f,
        0.069812223f,
        0.042181641f,
        0.171983257f,
        0.160600409f,
        0.193816572f,
        0.054484077f,
        0.070333518f,
        0.298683465f,
        0.530478656f,
        0.423035175f,
        0.078750096f,
        0.089415811f,
        0.527464509f,
        0.281799853f};
    psycles::io::MemoryOutputSink
        area_sink;
    if (!render_direct_fixture(
            renderer,
            make_area_direct_scene(),
            direct_settings,
            backend,
            "finite area-volume",
            cycles_area_mis,
            area_sink)) {
        return EXIT_FAILURE;
    }

    // The same official Cycles oracle with an ellipse primitive and 1.2-rad
    // spread. This exercises the spread-circle/ellipse/rectangle minimum-area
    // selection and the ellipse area-to-solid-angle conversion.
    constexpr std::array
        cycles_narrow_ellipse_area_mis{
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.0f,
            0.313531458f,
            0.412553906f,
            0.102035478f,
            0.004782537f,
            1.085163474f,
            0.603740752f,
            0.247645363f,
            0.090779223f,
            0.0f,
            0.708359420f,
            0.0f};
    psycles::io::MemoryOutputSink
        narrow_ellipse_area_sink;
    if (!render_direct_fixture(
            renderer,
            make_narrow_ellipse_area_direct_scene(),
            direct_settings,
            backend,
            "narrow ellipse area-volume",
            cycles_narrow_ellipse_area_mis,
            narrow_ellipse_area_sink)) {
        return EXIT_FAILURE;
    }

    auto guided_session =
        renderer.create_session(
            *direct_compilation.scene,
            direct_settings);
    if (!guided_session) {
        std::cerr
            << "could not create VSPG history "
               "render session\n";
        return EXIT_FAILURE;
    }
    psycles::io::MemoryOutputSink
        guided_sink;
    psycles::io::MemoryOutputSink
        guided_partial_sink;
    if (!guided_session->render_samples(
            {.first = 0u,
             .count = 3u,
             .offset = 0u,
             .total = 4u},
            guided_partial_sink) ||
        !guided_session->render_samples(
            {.first = 3u,
             .count = 1u,
             .offset = 0u,
             .total = 4u},
            guided_sink)) {
        std::cerr
            << "VSPG history render failed\n";
        return EXIT_FAILURE;
    }
    const auto *guided_combined =
        guided_sink.find(
            PassKind::combined);
    const auto *guided_volume =
        guided_sink.find(
            PassKind::volume_direct);
    const auto *guided_partial_combined =
        guided_partial_sink.find(
            PassKind::combined);
    if (guided_combined == nullptr ||
        guided_partial_combined == nullptr ||
        guided_volume == nullptr) {
        std::cerr
            << "VSPG history passes were not "
               "produced\n";
        return EXIT_FAILURE;
    }
    constexpr auto diagnostic_pixel = 14u;
    constexpr auto cycles_partial_diagnostic =
        0.010638036f;
    const auto partial_diagnostic =
        guided_partial_combined->pixels[
            diagnostic_pixel *
            guided_partial_combined->channels];
    if (!approximately_equal(
            partial_diagnostic,
            cycles_partial_diagnostic,
            1.0e-6f)) {
        std::cerr
            << "Cycles VSPG partial-history "
               "regression failed on "
            << backend << ": got "
            << partial_diagnostic
            << ", expected "
            << cycles_partial_diagnostic
            << '\n';
        return EXIT_FAILURE;
    }
    auto fused_session =
        renderer.create_session(
            *direct_compilation.scene,
            direct_settings);
    if (!fused_session) {
        std::cerr
            << "could not create fused VSPG "
               "render session\n";
        return EXIT_FAILURE;
    }
    psycles::io::MemoryOutputSink
        fused_sink;
    if (!fused_session->render_samples(
            {.first = 0u,
             .count = 4u,
             .offset = 0u,
             .total = 4u},
            fused_sink)) {
        std::cerr
            << "fused VSPG render failed\n";
        return EXIT_FAILURE;
    }
    const auto *fused_combined =
        fused_sink.find(
            PassKind::combined);
    const auto *fused_volume =
        fused_sink.find(
            PassKind::volume_direct);
    if (fused_combined == nullptr ||
        fused_volume == nullptr) {
        std::cerr
            << "fused VSPG passes were not "
               "produced\n";
        return EXIT_FAILURE;
    }
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    if (argc > 3) {
        std::string error;
        if (!psycles::io::write_multilayer_exr(
                guided_sink.images(),
                argv[3],
                "ViewLayer",
                &error)) {
            std::cerr
                << "could not write VSPG history "
                   "diagnostic EXR: "
                << error << '\n';
            return EXIT_FAILURE;
        }
    }
#endif
    // Official Blender 5.2.0/Cycles CPU, four Tabulated Sobol samples.
    // Cycles filters VSPG history after cumulative samples one and two,
    // then uses those quantized spatial guides for later primary segments.
    // The renderer dispatch limit is deliberately eight, so this also
    // regresses the independent power-of-two history update schedule.
    constexpr std::array cycles_guided{
        0.013084637f,
        0.012581268f,
        0.012184560f,
        0.013252687f,
        0.014589819f,
        0.012482958f,
        0.011810919f,
        0.011361255f,
        0.013536201f,
        0.012845095f,
        0.012335613f,
        0.011992678f,
        0.011454757f,
        0.011619815f,
        0.011370411f,
        0.012845693f};
    for (auto pixel = std::size_t{0u};
         pixel < pixel_count;
         ++pixel) {
        const auto combined_base =
            pixel *
            guided_combined->channels;
        const auto volume_base =
            pixel *
            guided_volume->channels;
        for (auto channel = std::size_t{0u};
             channel < 3u;
             ++channel) {
            const auto combined_value =
                guided_combined->pixels[
                    combined_base + channel];
            const auto volume_value =
                guided_volume->pixels[
                    volume_base + channel];
            const auto fused_combined_value =
                fused_combined->pixels[
                    combined_base + channel];
            const auto fused_volume_value =
                fused_volume->pixels[
                    volume_base + channel];
            if (!approximately_equal(
                    combined_value,
                    cycles_guided[pixel],
                    1.0e-6f) ||
                !approximately_equal(
                    volume_value,
                    cycles_guided[pixel],
                    1.0e-6f) ||
                !approximately_equal(
                    fused_combined_value,
                    cycles_guided[pixel],
                    1.0e-6f) ||
                !approximately_equal(
                    fused_volume_value,
                    cycles_guided[pixel],
                    1.0e-6f)) {
                std::cerr
                    << "Cycles VSPG history regression "
                       "failed on "
                    << backend << " pixel " << pixel
                    << " channel " << channel
                    << ": got combined "
                    << combined_value
                    << ", direct "
                    << volume_value
                    << ", fused combined "
                    << fused_combined_value
                    << ", fused direct "
                    << fused_volume_value
                    << ", expected "
                    << cycles_guided[pixel]
                    << '\n';
                return EXIT_FAILURE;
            }
        }
        if (!approximately_equal(
                guided_combined->pixels[
                    combined_base + 3u],
                1.0f) ||
            !approximately_equal(
                fused_combined->pixels[
                    combined_base + 3u],
                1.0f)) {
            std::cerr
                << "VSPG history alpha regression "
                   "failed on "
                << backend << " pixel " << pixel
                << '\n';
            return EXIT_FAILURE;
        }
    }
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    if (argc > 7) {
        std::string error;
        if (!psycles::io::write_multilayer_exr(
                narrow_ellipse_area_sink.images(),
                argv[7],
                "ViewLayer",
                &error)) {
            std::cerr
                << "could not write narrow ellipse "
                   "area-volume diagnostic EXR: "
                << error << '\n';
            return EXIT_FAILURE;
        }
    }
    if (argc > 6) {
        std::string error;
        if (!psycles::io::write_multilayer_exr(
                area_sink.images(),
                argv[6],
                "ViewLayer",
                &error)) {
            std::cerr
                << "could not write area-volume "
                   "diagnostic EXR: "
                << error << '\n';
            return EXIT_FAILURE;
        }
    }
    if (argc > 5) {
        std::string error;
        if (!psycles::io::write_multilayer_exr(
                spot_sink.images(),
                argv[5],
                "ViewLayer",
                &error)) {
            std::cerr
                << "could not write spot-volume "
                   "diagnostic EXR: "
                << error << '\n';
            return EXIT_FAILURE;
        }
    }
    if (argc > 4) {
        std::string error;
        if (!psycles::io::write_multilayer_exr(
                point_sink.images(),
                argv[4],
                "ViewLayer",
                &error)) {
            std::cerr
                << "could not write point-volume "
                   "diagnostic EXR: "
                << error << '\n';
            return EXIT_FAILURE;
        }
    }
    if (argc > 2 && !path_only) {
        std::string error;
        if (!psycles::io::write_multilayer_exr(
                direct_sink.images(),
                argv[2],
                "ViewLayer",
                &error)) {
            std::cerr
                << "could not write volume-direct "
                   "diagnostic EXR: "
                << error << '\n';
            return EXIT_FAILURE;
        }
    }
#endif
    if (backend == "vk" && !path_only) {
        if (!test_camera_update(device)) return EXIT_FAILURE;
        if (!test_tile_guiding(device)) return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
