#include <psycles/compiler/direct_material_builder.h>
#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/frontend_usd/usd_scene_loader.h>
#include <psycles/io/image.h>
#include <psycles/io/post_process.h>
#include <psycles/luisa/path_tracer.h>

#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>

#ifdef PSYCLES_USD_HAS_OIIO
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wunused-parameter"
#endif
#include <OpenImageIO/imageio.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#include <dxgi1_4.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace psycles::contract;
using namespace psycles::frontend_usd;
using namespace psycles::io;
using namespace psycles::luisa_backend;
using psycles::Mat4f;
using psycles::Vec2f;
using psycles::Vec3f;

struct TelemetryMem {
    double peak_rss_mib{};
    double working_set_mib{};
    double vram_usage_mib{};
    double vram_budget_mib{};
    bool has_dxgi{false};
};

[[nodiscard]] TelemetryMem query_memory_telemetry() {
    TelemetryMem mem{};
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(
            GetCurrentProcess(),
            reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc),
            sizeof(pmc))) {
        constexpr double kMiB = 1024.0 * 1024.0;
        mem.peak_rss_mib = static_cast<double>(pmc.PeakWorkingSetSize) / kMiB;
        mem.working_set_mib = static_cast<double>(pmc.WorkingSetSize) / kMiB;
    }

    IDXGIFactory4 *factory = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(
            __uuidof(IDXGIFactory4),
            reinterpret_cast<void **>(&factory))) &&
        factory != nullptr) {
        IDXGIAdapter1 *best_adapter = nullptr;
        std::size_t best_dedicated = 0u;
        for (UINT idx = 0u;; ++idx) {
            IDXGIAdapter1 *adp = nullptr;
            if (factory->EnumAdapters1(idx, &adp) == DXGI_ERROR_NOT_FOUND) {
                break;
            }
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(adp->GetDesc1(&desc)) &&
                (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0u &&
                desc.DedicatedVideoMemory >= best_dedicated) {
                if (best_adapter != nullptr) {
                    best_adapter->Release();
                }
                best_adapter = adp;
                best_dedicated = desc.DedicatedVideoMemory;
            } else {
                adp->Release();
            }
        }
        if (best_adapter != nullptr) {
            IDXGIAdapter3 *adp3 = nullptr;
            if (SUCCEEDED(best_adapter->QueryInterface(
                    __uuidof(IDXGIAdapter3),
                    reinterpret_cast<void **>(&adp3))) &&
                adp3 != nullptr) {
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (SUCCEEDED(adp3->QueryVideoMemoryInfo(
                        0u, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                    constexpr double kMiB = 1024.0 * 1024.0;
                    mem.vram_usage_mib =
                        static_cast<double>(info.CurrentUsage) / kMiB;
                    mem.vram_budget_mib =
                        static_cast<double>(info.Budget) / kMiB;
                    mem.has_dxgi = true;
                }
                adp3->Release();
            }
            best_adapter->Release();
        }
        factory->Release();
    }
#endif
    return mem;
}

[[nodiscard]] CameraDesc make_auto_framed_camera(const SceneSnapshot &snap) {
    Vec3f bmin{1.0e30f, 1.0e30f, 1.0e30f};
    Vec3f bmax{-1.0e30f, -1.0e30f, -1.0e30f};
    bool any = false;
    for (const auto &[iid, inst] : snap.instances) {
        (void)iid;
        const auto git = snap.geometries.find(inst.geometry);
        if (git == snap.geometries.end()) {
            continue;
        }
        const auto &m = inst.transform.elements;
        for (const auto &p : git->second.positions) {
            const float wx = m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12];
            const float wy = m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13];
            const float wz = m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14];
            bmin.x = std::min(bmin.x, wx);
            bmin.y = std::min(bmin.y, wy);
            bmin.z = std::min(bmin.z, wz);
            bmax.x = std::max(bmax.x, wx);
            bmax.y = std::max(bmax.y, wy);
            bmax.z = std::max(bmax.z, wz);
            any = true;
        }
    }
    if (!any) {
        bmin = {-1.0f, -1.0f, -1.0f};
        bmax = {1.0f, 1.0f, 1.0f};
    }
    const Vec3f center{
        0.5f * (bmin.x + bmax.x),
        0.5f * (bmin.y + bmax.y),
        0.5f * (bmin.z + bmax.z)};
    const float dx = bmax.x - bmin.x;
    const float dy = bmax.y - bmin.y;
    const float dz = bmax.z - bmin.z;
    const float radius = std::max(0.5f * std::sqrt(dx * dx + dy * dy + dz * dz), 0.5f);
    const Vec3f eye{
        center.x - radius * 1.4f,
        center.y - radius * 1.6f,
        center.z + radius * 0.65f};

    // Camera local: +X right, +Y up, -Z forward (so +Z points from center toward eye).
    auto normalize = [](Vec3f v) -> Vec3f {
        const float l = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
        return l > 1.0e-8f ? Vec3f{v.x / l, v.y / l, v.z / l} : Vec3f{0.0f, 0.0f, 1.0f};
    };
    auto cross = [](Vec3f a, Vec3f b) -> Vec3f {
        return {a.y * b.z - a.z * b.y,
                a.z * b.x - a.x * b.z,
                a.x * b.y - a.y * b.x};
    };
    const Vec3f bz = normalize({eye.x - center.x, eye.y - center.y, eye.z - center.z});
    Vec3f bx = normalize(cross({0.0f, 0.0f, 1.0f}, bz));
    if (std::sqrt(bx.x * bx.x + bx.y * bx.y + bx.z * bx.z) < 0.5f) {
        bx = {1.0f, 0.0f, 0.0f};
    }
    const Vec3f by = normalize(cross(bz, bx));

    CameraDesc cam;
    cam.name = "AutoFrameCam";
    cam.transform.elements = {
        bx.x, bx.y, bx.z, 0.0f,
        by.x, by.y, by.z, 0.0f,
        bz.x, bz.y, bz.z, 0.0f,
        eye.x, eye.y, eye.z, 1.0f};
    cam.sensor = CameraSensor{.lens_mm = 35.0f, .width_mm = 36.0f, .height_mm = 15.08f};
    cam.sensor_fit = CameraSensorFit::horizontal;
    cam.horizontal_field_of_view = 2.0f * std::atan(36.0f / 70.0f);
    cam.field_of_view = 2.0f * std::atan(15.08f / 70.0f);
    cam.near_clip = std::max(radius * 1.0e-3f, 0.01f);
    cam.far_clip = std::max(radius * 200.0f, 1000.0f);
    return cam;
}

[[nodiscard]] bool write_tonemapped_png(
    const PassImage &combined,
    const std::filesystem::path &out_png,
    const DisplayTransformOptions &display_opts,
    std::string *error) {
#ifdef PSYCLES_USD_HAS_OIIO
    const std::uint32_t w = combined.extent.width;
    const std::uint32_t h = combined.extent.height;
    const std::uint32_t ch = combined.channels;
    if (w == 0u || h == 0u || ch < 3u) {
        if (error != nullptr) *error = "invalid Combined pass extent/channels";
        return false;
    }
    const float exposure_scale = std::exp2(display_opts.exposure_stops);
    const std::size_t px_count =
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    std::vector<std::uint8_t> rgb8(px_count * 3u);
    for (std::size_t i = 0u; i < px_count; ++i) {
        const float *p = &combined.pixels[i * ch];
        const auto srgb = linear_rgb_to_srgb8(
            p[0], p[1], p[2], exposure_scale, display_opts);
        rgb8[i * 3u + 0u] = srgb[0];
        rgb8[i * 3u + 1u] = srgb[1];
        rgb8[i * 3u + 2u] = srgb[2];
    }
    if (!out_png.parent_path().empty()) {
        std::filesystem::create_directories(out_png.parent_path());
    }
    auto out = OIIO::ImageOutput::create(out_png.string());
    if (!out) {
        if (error != nullptr) *error = "OIIO::ImageOutput::create failed";
        return false;
    }
    OIIO::ImageSpec spec(
        static_cast<int>(w), static_cast<int>(h), 3, OIIO::TypeDesc::UINT8);
    if (!out->open(out_png.string(), spec)) {
        if (error != nullptr) *error = out->geterror();
        return false;
    }
    const bool ok = out->write_image(OIIO::TypeDesc::UINT8, rgb8.data());
    if (!ok && error != nullptr) {
        *error = out->geterror();
    }
    out->close();
    return ok;
#else
    (void)combined;
    (void)out_png;
    (void)display_opts;
    if (error != nullptr) *error = "OpenImageIO not enabled for PNG output";
    return false;
#endif
}

struct CliArgs {
    std::filesystem::path usd_path;
    std::string backend{"vk"};
    std::string scheduler{"wavefront-staged"};
    std::string camera;
    std::string element;
    std::uint32_t width{1024u};
    std::uint32_t height{429u};
    std::uint32_t spp{8u};
    std::uint32_t seed{1u};
    std::uint32_t max_bounces{8u};
    std::uint32_t diffuse_bounces{4u};
    std::uint32_t glossy_bounces{4u};
    std::uint32_t transmission_bounces{8u};
    std::uint32_t transparent_bounces{8u};
    std::uint32_t texture_limit{2048u};
    std::uint64_t vt_budget_mb{0u};
    std::uint64_t ooc_budget_mb{0u};
    bool include_pi{false};
    bool include_curves{false};
    bool include_volumes{false};
    bool enable_ptex{false};
    bool merge_static_meshes{true};
    bool load_payloads{true};
    bool use_light_tree{true};
    float exposure_stops{0.0f};
    bool apply_tonemap{true};
    std::filesystem::path out_exr;
    std::filesystem::path out_png;
    std::filesystem::path out_ppm;
};

void print_usage(const char *argv0) {
    std::cout
        << "Usage: " << argv0 << " --usd <file.usd|usda|usdc> [options]\n"
        << "  --backend <vk|dx|hip|fallback|simd>   (default: vk)\n"
        << "  --scheduler <wavefront-staged|megakernel|...>\n"
        << "  --camera <name_or_path>\n"
        << "  --element <name[,name...]>\n"
        << "  --width <px> --height <px>            (default: 1024x429)\n"
        << "  --spp <n> --seed <n> --max-bounces <n>\n"
        << "  --texture-limit <px>                  (default: 2048, 0=unlimited)\n"
        << "  --vt-budget-mb <n> --ooc-budget-mb <n>\n"
        << "  --include-pi --include-curves --include-volumes --enable-ptex\n"
        << "  --no-merge --no-payloads --no-light-tree\n"
        << "  --exposure <stops> --no-tonemap\n"
        << "  --out-exr <path> --out-png <path> --out-ppm <path>\n";
}

[[nodiscard]] bool parse_cli(int argc, char **argv, CliArgs &args) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view a{argv[i]};
        auto next_val = [&](std::string_view flag) -> std::optional<std::string> {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << '\n';
                return std::nullopt;
            }
            return std::string{argv[++i]};
        };
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (a == "--usd") {
            const auto v = next_val(a);
            if (!v) return false;
            args.usd_path = *v;
        } else if (a == "--backend") {
            const auto v = next_val(a);
            if (!v) return false;
            args.backend = *v;
        } else if (a == "--scheduler") {
            const auto v = next_val(a);
            if (!v) return false;
            args.scheduler = *v;
        } else if (a == "--camera") {
            const auto v = next_val(a);
            if (!v) return false;
            args.camera = *v;
        } else if (a == "--element") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.element.empty()) args.element.push_back(',');
            args.element.append(*v);
        } else if (a == "--width") {
            const auto v = next_val(a);
            if (!v) return false;
            args.width = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--height") {
            const auto v = next_val(a);
            if (!v) return false;
            args.height = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--spp") {
            const auto v = next_val(a);
            if (!v) return false;
            args.spp = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--seed") {
            const auto v = next_val(a);
            if (!v) return false;
            args.seed = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--max-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.max_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--diffuse-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.diffuse_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--glossy-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.glossy_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--transmission-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.transmission_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--transparent-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.transparent_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--texture-limit") {
            const auto v = next_val(a);
            if (!v) return false;
            args.texture_limit = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--vt-budget-mb") {
            const auto v = next_val(a);
            if (!v) return false;
            args.vt_budget_mb = std::stoull(*v);
        } else if (a == "--ooc-budget-mb") {
            const auto v = next_val(a);
            if (!v) return false;
            args.ooc_budget_mb = std::stoull(*v);
        } else if (a == "--include-pi") {
            args.include_pi = true;
        } else if (a == "--include-curves") {
            args.include_curves = true;
        } else if (a == "--include-volumes") {
            args.include_volumes = true;
        } else if (a == "--enable-ptex") {
            args.enable_ptex = true;
        } else if (a == "--no-merge") {
            args.merge_static_meshes = false;
        } else if (a == "--no-payloads") {
            args.load_payloads = false;
        } else if (a == "--no-light-tree") {
            args.use_light_tree = false;
        } else if (a == "--exposure") {
            const auto v = next_val(a);
            if (!v) return false;
            args.exposure_stops = std::stof(*v);
        } else if (a == "--no-tonemap") {
            args.apply_tonemap = false;
        } else if (a == "--out-exr") {
            const auto v = next_val(a);
            if (!v) return false;
            args.out_exr = *v;
        } else if (a == "--out-png") {
            const auto v = next_val(a);
            if (!v) return false;
            args.out_png = *v;
        } else if (a == "--out-ppm") {
            const auto v = next_val(a);
            if (!v) return false;
            args.out_ppm = *v;
        } else if (!a.starts_with('-') && args.usd_path.empty()) {
            args.usd_path = a;
        } else {
            std::cerr << "Unknown option: " << a << '\n';
            return false;
        }
    }
    if (args.usd_path.empty()) {
        print_usage(argv[0]);
        return false;
    }
    return true;
}

}// namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);

    CliArgs args;
    if (!parse_cli(argc, argv, args)) {
        return EXIT_FAILURE;
    }

    UsdLoadOptions load_opts{};
    load_opts.include_point_instancers = args.include_pi;
    load_opts.include_curves = args.include_curves;
    load_opts.include_volumes = args.include_volumes;
    load_opts.enable_ptex_textures = args.enable_ptex;
    load_opts.load_payloads = args.load_payloads;
    load_opts.merge_static_meshes = args.merge_static_meshes;
    load_opts.texture_limit = args.texture_limit;
    load_opts.camera_name = args.camera;
    load_opts.element_filter = args.element;

    UsdSceneSession usd_session;
    const auto loaded = usd_session.load_usd_file(args.usd_path, load_opts);
    for (const auto &d : loaded.diagnostics) {
        std::cerr << "usd diagnostic: " << d << '\n';
    }
    if (!loaded.ok) {
        std::cerr << "ERROR: Failed to load USD stage '"
                  << args.usd_path.string() << "'\n";
        return EXIT_FAILURE;
    }

    SceneSnapshot snap = usd_session.snapshot();
    if (!snap.active_camera ||
        !snap.cameras.contains(*snap.active_camera)) {
        const CameraId cid{9000001u};
        snap.cameras.emplace(cid, make_auto_framed_camera(snap));
        snap.active_camera = cid;
        std::cout << "NOTE: No active camera in USD; using auto-framed camera.\n";
    }

    std::cout << "USD Loaded: " << args.usd_path.string()
              << " parse_ms=" << loaded.stats.parse_ms
              << " logical_meshes=" << loaded.stats.logical_meshes
              << " logical_tris=" << loaded.stats.logical_triangles
              << " emitted_geoms=" << loaded.stats.emitted_geometries
              << " emitted_instances=" << loaded.stats.emitted_instances
              << " emitted_tris=" << loaded.stats.emitted_triangles
              << " materials=" << loaded.stats.emitted_materials
              << " images=" << loaded.stats.emitted_images
              << " lights=" << loaded.stats.emitted_lights
              << " cameras=" << loaded.stats.emitted_cameras
              << " skipped_pi=" << loaded.stats.skipped_point_instancers
              << " (pi_instances=" << loaded.stats.logical_point_instances << ")"
              << " skipped_curves=" << loaded.stats.skipped_curves
              << " (logical_curves=" << loaded.stats.logical_curves << ")"
              << " skipped_volumes=" << loaded.stats.skipped_volumes << '\n';
    if (!loaded.stats.unknown_shader_ids.empty()) {
        std::cout << "Unknown shader IDs:";
        for (const auto &s : loaded.stats.unknown_shader_ids) {
            std::cout << " " << s;
        }
        std::cout << '\n';
    }

    LuisaEngineConfig backend_opts{};
    if (const auto sched = parse_luisa_path_scheduler(args.scheduler)) {
        backend_opts.scheduler = *sched;
    } else {
        std::cerr << "Invalid scheduler: " << args.scheduler << '\n';
        return EXIT_FAILURE;
    }
    if (args.vt_budget_mb > 0u) {
        backend_opts.virtual_texture_cache.enabled = true;
        backend_opts.virtual_texture_cache.gpu_cache_budget_bytes =
            args.vt_budget_mb * 1024ull * 1024ull;
        backend_opts.virtual_texture_cache.report_stats = true;
    }
    if (args.ooc_budget_mb > 0u) {
        backend_opts.ooc_accel_cache.enabled = true;
        backend_opts.ooc_accel_cache.gpu_budget_bytes =
            args.ooc_budget_mb * 1024ull * 1024ull;
        backend_opts.ooc_accel_cache.report_stats = true;
    }
    apply_psycles_env_overrides(backend_opts);

    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(args.backend);
    LuisaPathTracerBackend backend{std::move(device), backend_opts};

    const auto t_comp0 = std::chrono::steady_clock::now();
    auto compilation = backend.compile_scene(snap);
    const auto t_comp1 = std::chrono::steady_clock::now();
    const double compile_ms =
        std::chrono::duration<double, std::milli>(t_comp1 - t_comp0).count();
    for (const auto &d : compilation.diagnostics) {
        std::cerr << "compile diagnostic: " << d.message << '\n';
    }
    if (!compilation.ok()) {
        std::cerr << "ERROR: Scene compilation failed\n";
        return EXIT_FAILURE;
    }

    RenderSettings rset{};
    rset.full_extent = {.width = args.width, .height = args.height};
    rset.window = {.x = 0u, .y = 0u, .width = args.width, .height = args.height};
    rset.seed = args.seed;
    rset.pixel_filter = PixelFilter::blackman_harris;
    rset.filter_width = 1.5f;
    rset.integrator.max_bounces = args.max_bounces;
    rset.integrator.diffuse_bounces = args.diffuse_bounces;
    rset.integrator.glossy_bounces = args.glossy_bounces;
    rset.integrator.transmission_bounces = args.transmission_bounces;
    rset.integrator.transparent_max_bounces = args.transparent_bounces;
    rset.integrator.use_light_tree = args.use_light_tree;
    rset.passes = {PassRequest{
        .kind = PassKind::combined,
        .name = "Combined",
        .channels = 4u}};

    auto session = backend.create_session(*compilation.scene, rset);
    if (!session) {
        std::cerr << "ERROR: Failed to create RenderSession\n";
        return EXIT_FAILURE;
    }

    MemoryOutputSink sink;
    const auto t_ren0 = std::chrono::steady_clock::now();
    const bool ok = session->render_samples(
        SampleRange{.first = 0u,
                    .count = args.spp,
                    .offset = 0u,
                    .total = args.spp},
        sink);
    const auto t_ren1 = std::chrono::steady_clock::now();
    const double render_ms =
        std::chrono::duration<double, std::milli>(t_ren1 - t_ren0).count();
    if (!ok) {
        std::cerr << "ERROR: Render failed\n";
        return EXIT_FAILURE;
    }

    const auto *combined = sink.find(PassKind::combined);
    if (combined == nullptr) {
        std::cerr << "ERROR: Missing Combined pass\n";
        return EXIT_FAILURE;
    }

    std::size_t non_finite = 0u;
    double sum_lum = 0.0;
    float max_rgb = 0.0f;
    for (std::size_t i = 0u;
         i + 3u < combined->pixels.size();
         i += combined->channels) {
        const float r = combined->pixels[i + 0u];
        const float g = combined->pixels[i + 1u];
        const float b = combined->pixels[i + 2u];
        const float a = combined->pixels[i + 3u];
        if (!std::isfinite(r) || !std::isfinite(g) ||
            !std::isfinite(b) || !std::isfinite(a)) {
            ++non_finite;
        } else {
            sum_lum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            max_rgb = std::max({max_rgb, r, g, b});
        }
    }

    const TelemetryMem mem = query_memory_telemetry();
    const double mean_lum =
        sum_lum /
        static_cast<double>(std::max<std::size_t>(
            1u,
            static_cast<std::size_t>(combined->extent.width) *
                static_cast<std::size_t>(combined->extent.height)));

    std::cout << "Render Complete: backend=" << args.backend
              << " scheduler=" << args.scheduler
              << " extent=" << args.width << "x" << args.height
              << " spp=" << args.spp
              << " compile_ms=" << compile_ms
              << " render_ms=" << render_ms
              << " blas_builds=" << compilation.scene->blas_build_count()
              << " tlas_builds=" << compilation.scene->tlas_build_count()
              << " mean_lum=" << mean_lum
              << " max_rgb=" << max_rgb
              << " non_finite=" << non_finite
              << " peak_rss_mib=" << mem.peak_rss_mib
              << " vram_usage_mib=" << mem.vram_usage_mib
              << " vram_budget_mib=" << mem.vram_budget_mib << '\n';

    std::string io_err;
    if (!args.out_exr.empty()) {
        if (!args.out_exr.parent_path().empty()) {
            std::filesystem::create_directories(args.out_exr.parent_path());
        }
        if (!write_multilayer_exr(
                sink.images(), args.out_exr, "ViewLayer", &io_err)) {
            std::cerr << "ERROR writing EXR '" << args.out_exr.string()
                      << "': " << io_err << '\n';
            return EXIT_FAILURE;
        }
    }

    const DisplayTransformOptions d_opts{
        .exposure_stops = args.exposure_stops,
        .apply_aces_tonemap = args.apply_tonemap,
        .apply_srgb_transfer = true};
    if (!args.out_ppm.empty()) {
        if (!args.out_ppm.parent_path().empty()) {
            std::filesystem::create_directories(args.out_ppm.parent_path());
        }
        const PpmWriteOptions ppm_opts{
            .exposure_stops = args.exposure_stops,
            .apply_aces_tonemap = args.apply_tonemap,
            .apply_srgb_transfer = true};
        if (!write_ppm(*combined, args.out_ppm, ppm_opts)) {
            std::cerr << "ERROR writing PPM '" << args.out_ppm.string()
                      << "'\n";
            return EXIT_FAILURE;
        }
    }
    if (!args.out_png.empty()) {
        if (!write_tonemapped_png(*combined, args.out_png, d_opts, &io_err)) {
            std::cerr << "ERROR writing PNG '" << args.out_png.string()
                      << "': " << io_err << '\n';
            return EXIT_FAILURE;
        }
    }

    if (non_finite > 0u) {
        std::cerr << "ERROR: Rendered image contains " << non_finite
                  << " non-finite pixels\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
