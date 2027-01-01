#include <psycles/platform/host_profiler.h>
#include "options.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/render/sensors/projection.h>
#include <psycles/render/spectra/spectrum.h>
#include <psycles/compiler/graph/direct_builder.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <psycles/scene/compound_lens.h>
#include <psycles/bridge/usd/import/scene_loader.h>
#include <psycles/io/image.h>
#include <psycles/io/post_process.h>
#include <psycles/render/schedule/renderer.h>
#include "../common/batch_film.h"

#include "../common/device.h"
#include "../common/memory_telemetry.h"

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
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <thread>
#include <unordered_map>

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#endif
#include <charconv>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace psycles::apps::usd;
using psycles::apps::TelemetryMem;
using psycles::apps::query_memory_telemetry;
using psycles::apps::VramPeakMonitor;

// CPU time includes all process threads. Divide by the matching wall interval
// to measure average logical CPU use, including worker and driver threads.
[[nodiscard]] double process_cpu_ms() noexcept {
#ifdef _WIN32
    FILETIME creation{}, exit_time{}, kernel{}, user{};
    if (GetProcessTimes(GetCurrentProcess(), &creation, &exit_time, &kernel, &user)) {
        const auto ticks = [](FILETIME t) {
            return (static_cast<std::uint64_t>(t.dwHighDateTime) << 32u) | t.dwLowDateTime;
        };
        return static_cast<double>(ticks(kernel) + ticks(user)) / 10000.0;
    }
#endif
    return -1.0;
}

void report_cpu(const char *name, double start_ms, double wall_ms) {
    const auto end_ms = process_cpu_ms();
    if (start_ms >= 0.0 && end_ms >= start_ms && wall_ms > 0.0) {
        std::cout << "PSYCLES_PREP_CPU stage=" << name << " cpu_ms=" << end_ms - start_ms
                  << " avg_cores=" << (end_ms - start_ms) / wall_ms
                  << " logical_cpus=" << std::thread::hardware_concurrency() << '\n';
    }
}

[[nodiscard]] CameraDesc make_auto_framed_camera(const SceneSnapshot &snap) {
    Vec3f bmin{1.0e30f, 1.0e30f, 1.0e30f};
    Vec3f bmax{-1.0e30f, -1.0e30f, -1.0e30f};
    bool any = false;
    for (const auto &[iid, inst] : snap.instances) {
        (void)iid;
        if (inst.hidden_in_primary_tlas) {
            continue;
        }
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
    if (snap.partitioned_instances) {
        for (const auto &cell : snap.partitioned_instances->cells) {
            bmin.x = std::min(bmin.x, cell.bounds_min.x);
            bmin.y = std::min(bmin.y, cell.bounds_min.y);
            bmin.z = std::min(bmin.z, cell.bounds_min.z);
            bmax.x = std::max(bmax.x, cell.bounds_max.x);
            bmax.y = std::max(bmax.y, cell.bounds_max.y);
            bmax.z = std::max(bmax.z, cell.bounds_max.z);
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


[[nodiscard]] bool write_lod_telemetry_outputs(
    const std::filesystem::path &dir,
    const TextureLodTelemetry &lod,
    const CliArgs &args) {
    if (lod.width == 0u || lod.height == 0u) {
        std::cerr << "ERROR: Empty LOD telemetry dimensions.\n";
        return false;
    }
    const CropRect roi = args.crop
                             ? *args.crop
                             : CropRect{.x = 0u, .y = 0u, .w = lod.width, .h = lod.height};
    auto extract_rgba = [&](const std::vector<float> &src) -> std::vector<float> {
        const std::size_t out_n = static_cast<std::size_t>(roi.w) * roi.h * 4u;
        std::vector<float> out(out_n, 0.0f);
        if (src.size() < static_cast<std::size_t>(lod.width) * lod.height * 4u) {
            return out;
        }
        for (std::uint32_t ry = 0u; ry < roi.h; ++ry) {
            const std::uint32_t sy = roi.y + ry;
            if (sy >= lod.height) continue;
            for (std::uint32_t rx = 0u; rx < roi.w; ++rx) {
                const std::uint32_t sx = roi.x + rx;
                if (sx >= lod.width) continue;
                const std::size_t si = (static_cast<std::size_t>(sy) * lod.width + sx) * 4u;
                const std::size_t di = (static_cast<std::size_t>(ry) * roi.w + rx) * 4u;
                out[di + 0u] = src[si + 0u];
                out[di + 1u] = src[si + 1u];
                out[di + 2u] = src[si + 2u];
                out[di + 3u] = src[si + 3u];
            }
        }
        return out;
    };
    const ImageExtent ext{.width = roi.w, .height = roi.h};
    auto make_pass = [&](const char *name, std::vector<float> pixels) {
        return PassImage{
            .pass = PassRequest{.kind = PassKind::combined, .name = name, .channels = 4u},
            .extent = ext,
            .channels = 4u,
            .pixels = std::move(pixels)};
    };
    const auto pri_lod = extract_rgba(lod.primary_lod_rgba);
    const auto sec_lod = extract_rgba(lod.secondary_lod_rgba);
    const auto pri_ext = extract_rgba(lod.primary_extra_rgba);

    std::filesystem::create_directories(dir);
    std::string io_err;
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    if (!write_multilayer_exr(
            std::vector<PassImage>{make_pass("LodPrimary", pri_lod)},
            dir / "lod_primary.exr", "ViewLayer", &io_err) ||
        !write_multilayer_exr(
            std::vector<PassImage>{make_pass("LodSecondary", sec_lod)},
            dir / "lod_secondary.exr", "ViewLayer", &io_err) ||
        !write_multilayer_exr(
            std::vector<PassImage>{make_pass("LodPrimaryExtra", pri_ext)},
            dir / "lod_primary_extra.exr", "ViewLayer", &io_err)) {
        std::cerr << "ERROR writing LOD EXRs in '" << dir.string() << "': " << io_err << '\n';
        return false;
    }
#endif

    auto colormap_turbo = [](float t) noexcept -> std::array<std::uint8_t, 3> {
        const float x = std::clamp(t, 0.0f, 1.0f);
        // Compact 5-stop heatmap: dark blue (0) -> cyan -> green -> yellow -> red (1).
        const float r = std::clamp(1.5f - std::abs(4.0f * x - 3.0f), 0.0f, 1.0f) +
                        0.6f * std::max(0.0f, x - 0.75f);
        const float g = std::clamp(1.5f - std::abs(4.0f * x - 2.0f), 0.0f, 1.0f);
        const float b = std::clamp(1.5f - std::abs(4.0f * x - 1.0f), 0.0f, 1.0f);
        return {to_unorm8_clamped(std::clamp(r, 0.0f, 1.0f)),
                to_unorm8_clamped(std::clamp(g, 0.0f, 1.0f)),
                to_unorm8_clamped(std::clamp(b, 0.0f, 1.0f))};
    };
    auto draw_digit3x5 = [](std::vector<std::uint8_t> &rgb, std::uint32_t w,
                            std::uint32_t h, int x0, int y0, int digit) {
        static constexpr std::array<std::uint16_t, 10> kGlyphs = {
            075557, // 0: 111 101 101 101 111
            026227, // 1
            071747, // 2
            071717, // 3
            055711, // 4
            074717, // 5
            074757, // 6
            071111, // 7
            075757, // 8
            075717, // 9
        };
        if (digit < 0 || digit > 9) return;
        const std::uint16_t g = kGlyphs[static_cast<std::size_t>(digit)];
        for (int row = 0; row < 5; ++row) {
            const int bits = (g >> ((4 - row) * 3)) & 7;
            for (int col = 0; col < 3; ++col) {
                if ((bits & (4 >> col)) == 0) continue;
                for (int sy = 0; sy < 2; ++sy) {
                    for (int sx = 0; sx < 2; ++sx) {
                        const int px = x0 + col * 2 + sx;
                        const int py = y0 + row * 2 + sy;
                        if (px >= 0 && px < static_cast<int>(w) &&
                            py >= 0 && py < static_cast<int>(h)) {
                            const std::size_t o = (static_cast<std::size_t>(py) * w + px) * 3u;
                            rgb[o + 0u] = 255u; rgb[o + 1u] = 255u; rgb[o + 2u] = 255u;
                        }
                    }
                }
            }
        }
    };
    auto write_heatmap = [&](const std::filesystem::path &path,
                             const std::vector<float> &src_rgba,
                             int chan, float min_v, float max_v,
                             int min_tick, int max_tick) -> bool {
        const std::uint32_t bar_h = 26u;
        const std::uint32_t out_h = roi.h + bar_h;
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(roi.w) * out_h * 3u, 0u);
        for (std::uint32_t ry = 0u; ry < roi.h; ++ry) {
            for (std::uint32_t rx = 0u; rx < roi.w; ++rx) {
                const std::size_t i = static_cast<std::size_t>(ry) * roi.w + rx;
                const float hits = pri_lod[i * 4u + 3u];
                if (hits > 0.0f) {
                    const float val = src_rgba[i * 4u + static_cast<std::size_t>(chan)];
                    const float t = (max_v > min_v) ? ((val - min_v) / (max_v - min_v)) : 0.0f;
                    const auto c = colormap_turbo(t);
                    rgb[i * 3u + 0u] = c[0];
                    rgb[i * 3u + 1u] = c[1];
                    rgb[i * 3u + 2u] = c[2];
                }
            }
        }
        const int span = std::max(max_tick - min_tick, 1);
        for (std::uint32_t y = roi.h + 2u; y < out_h; ++y) {
            for (std::uint32_t x = 0u; x < roi.w; ++x) {
                const float t = static_cast<float>(x) / static_cast<float>(std::max(roi.w, 2u) - 1u);
                const auto c = (y < roi.h + 13u) ? colormap_turbo(t) : std::array<std::uint8_t, 3>{16u, 16u, 16u};
                const std::size_t o = (static_cast<std::size_t>(y) * roi.w + x) * 3u;
                rgb[o + 0u] = c[0]; rgb[o + 1u] = c[1]; rgb[o + 2u] = c[2];
            }
        }
        for (int tk = min_tick; tk <= max_tick; ++tk) {
            const float f = static_cast<float>(tk - min_tick) / static_cast<float>(span);
            const int tx = static_cast<int>(std::llround(f * static_cast<float>(std::max(roi.w, 8u) - 8u)));
            for (std::uint32_t y = roi.h + 2u; y < roi.h + 13u; ++y) {
                if (tx >= 0 && tx < static_cast<int>(roi.w)) {
                    const std::size_t o = (static_cast<std::size_t>(y) * roi.w + tx) * 3u;
                    rgb[o + 0u] = 255u; rgb[o + 1u] = 255u; rgb[o + 2u] = 255u;
                }
            }
            draw_digit3x5(rgb, roi.w, out_h, std::min(tx, static_cast<int>(roi.w) - 8),
                          static_cast<int>(roi.h) + 15, tk);
        }
        return write_rgb8_png(roi.w, out_h, rgb, path, &io_err);
    };

    if (!write_heatmap(dir / "mip_heatmap_primary.png", pri_lod, 1, 0.0f, 8.0f, 0, 8) ||
        !write_heatmap(dir / "aniso_heatmap_primary.png", pri_ext, 0, 1.0f, 8.0f, 1, 8)) {
        std::cerr << "ERROR writing LOD heatmaps in '" << dir.string() << "': " << io_err << '\n';
        return false;
    }

    std::ofstream jf(dir / "lod_summary.json");
    if (jf) {
        auto write_hist = [&](const char *k, const std::array<std::uint64_t, 16> &h, bool comma) {
            jf << "  \"" << k << "\": [";
            for (std::size_t i = 0u; i < h.size(); ++i) {
                jf << (i == 0u ? "" : ", ") << h[i];
            }
            jf << "]" << (comma ? "," : "") << '\n';
        };
        jf << "{\n"
           << "  \"mip_mode\": \"" << texture_mip_mode_name(args.mip_mode) << "\",\n"
           << "  \"ptex_max_aniso\": " << args.ptex_max_aniso << ",\n"
           << "  \"width\": " << lod.width << ",\n"
           << "  \"height\": " << lod.height << ",\n"
           << "  \"primary_hit_count\": " << lod.primary_hit_count << ",\n"
           << "  \"secondary_hit_count\": " << lod.secondary_hit_count << ",\n"
           << "  \"primary_mismatch_count\": " << lod.primary_mismatch_count << ",\n"
           << "  \"secondary_mismatch_count\": " << lod.secondary_mismatch_count << ",\n"
           << "  \"primary_max_abs_diff\": " << lod.primary_max_abs_diff << ",\n"
           << "  \"secondary_max_abs_diff\": " << lod.secondary_max_abs_diff << ",\n"
           << "  \"primary_mean_continuous_lod\": " << lod.primary_mean_continuous_lod << ",\n"
           << "  \"primary_mean_requested_mip\": " << lod.primary_mean_requested_mip << ",\n"
           << "  \"primary_mean_sampled_mip\": " << lod.primary_mean_sampled_mip << ",\n"
           << "  \"primary_mean_aniso_ratio\": " << lod.primary_mean_aniso_ratio << ",\n"
           << "  \"primary_mean_tap_count\": " << lod.primary_mean_tap_count << ",\n"
           << "  \"secondary_mean_continuous_lod\": " << lod.secondary_mean_continuous_lod << ",\n"
           << "  \"secondary_mean_requested_mip\": " << lod.secondary_mean_requested_mip << ",\n"
           << "  \"secondary_mean_sampled_mip\": " << lod.secondary_mean_sampled_mip << ",\n"
           << "  \"secondary_mean_aniso_ratio\": " << lod.secondary_mean_aniso_ratio << ",\n"
           << "  \"secondary_mean_tap_count\": " << lod.secondary_mean_tap_count << ",\n";
        write_hist("primary_requested_mip_hist", lod.primary_requested_mip_hist, true);
        write_hist("primary_sampled_mip_hist", lod.primary_sampled_mip_hist, true);
        write_hist("secondary_requested_mip_hist", lod.secondary_requested_mip_hist, true);
        write_hist("secondary_sampled_mip_hist", lod.secondary_sampled_mip_hist, false);
        jf << "}\n";
    }
    return true;
}

// Camera names need not be unique in USD. Never silently render another prim in a batch.
[[nodiscard]] std::optional<CameraId> resolve_camera(
    const UsdSceneSession &usd, const SceneSnapshot &snap, std::string_view name) {
    if (name.starts_with('/')) return usd.find_camera(name);
    std::optional<CameraId> result;
    for (const auto &[id, cam] : snap.cameras) {
        if (cam.name != name) continue;
        if (result) return std::nullopt;
        result = id;
    }
    return result;
}

struct ViewRenderer {
    RenderSession &session;
    const SceneCompilation &compilation;
    const SceneSnapshot *parity_source;
    const std::optional<TextureLodTelemetry> &captured_lod;
    VramPeakMonitor &vram_monitor;
    std::chrono::steady_clock::time_point t_wall0;
    double compile_ms;
    double session_compile_ms;

    [[nodiscard]] int render(const CliArgs &args, const CameraDesc &camera, bool last_view);
};

}// namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    std::set_terminate([]() {
        if (const auto ep = std::current_exception()) {
            try {
                std::rethrow_exception(ep);
            } catch (const std::exception &e) {
                std::fprintf(stderr, "\n[FATAL std::terminate] std::exception: %s\n", e.what());
            } catch (...) {
                std::fprintf(stderr, "\n[FATAL std::terminate] unknown C++ exception\n");
            }
        } else {
            std::fprintf(stderr, "\n[FATAL std::terminate] called without active exception\n");
        }
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(134);
    });

    CliArgs args;
    if (!parse_cli(argc, argv, args)) {
        return EXIT_FAILURE;
    }
    try {
    if (!args.devices.prepare(argv[0])) return EXIT_FAILURE;
    if (args.devices.list_devices) return EXIT_SUCCESS;

    if (!args.inspect_ptex_path.empty()) {
        std::string err;
        if (!inspect_ptex_file(args.inspect_ptex_path, std::cout, &err)) {
            std::cerr << "ERROR inspecting Ptex: " << err << '\n';
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }

    if (args.inspect_prims) {
        std::string err;
        if (!inspect_usd_prims(args.usd_path, args.element, std::cout, &err,
                               args.material_purpose, args.time_code)) {
            std::cerr << "ERROR inspecting USD: " << err << '\n';
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }

    if (args.crop) {
        if (args.crop->x + args.crop->w > args.width ||
            args.crop->y + args.crop->h > args.height) {
            std::cerr << "ERROR: --crop exceeds --width/--height bounds\n";
            return EXIT_FAILURE;
        }
    }

    std::optional<FrameRangeSpec> anim_spec;
    if (args.frame_range) {
        anim_spec = parse_frame_range_spec(*args.frame_range);
        if (!anim_spec) {
            std::cerr << "ERROR: Invalid --frame-range '" << *args.frame_range
                      << "' (expected <start:end[:step]> or <auto[:step]>)\n";
            return EXIT_FAILURE;
        }
    }

    const auto t_wall0 = std::chrono::steady_clock::now();

    UsdLoadOptions load_opts{};
    load_opts.include_point_instancers = args.include_pi;
    load_opts.include_curves = args.include_curves;
    load_opts.curve_uv_pair = args.curve_uv_pair;
    load_opts.include_volumes = args.include_volumes;
    load_opts.volume_grid_max_dim = args.volume_grid_max_dim;
    load_opts.enable_ptex_textures = args.enable_ptex;
    load_opts.enable_displacement = args.enable_displacement;
    load_opts.subdiv_level = args.subdiv_level;
    load_opts.adaptive_subdivision = args.adaptive_subdivision;
    load_opts.adaptive_offscreen = args.adaptive_offscreen;
    load_opts.film_width = args.width;
    load_opts.film_height = args.height;
    load_opts.subdivision_pixel_error = args.subdivision_pixel_error;
    load_opts.flat_cage = args.flat_cage;
    load_opts.load_payloads = args.load_payloads;
    load_opts.merge_static_meshes = args.merge_static_meshes;
    load_opts.share_identical_meshes = args.share_identical_meshes.value_or(
        args.ooc_budget_mb != 0u && (args.include_pi || !args.merge_static_meshes));
    load_opts.retain_stage_for_animation = anim_spec.has_value();
    load_opts.camera_name = args.camera;
    load_opts.use_authored_camera_model = args.use_authored_camera_model;
    if (args.fit_camera_window) {
        load_opts.camera_fit_aspect = static_cast<double>(args.width) / args.height;
    }
    load_opts.element_filter = args.element;
    load_opts.curves_elements = args.curves_elements;
    load_opts.instancers_elements = args.instancers_elements;
    load_opts.pi_cull_frustum_margin_deg = args.pi_cull_frustum_margin_deg;
    load_opts.pi_spatial_batch = args.pi_spatial_batch;
    load_opts.pi_bake_max_tris_per_pi = args.pi_bake_max_tris_per_pi;
    load_opts.pi_patch_target_tris = args.pi_patch_target_tris;
    load_opts.pi_nested_proto_bake_max_tris = args.pi_nested_proto_bake_max_tris;
    load_opts.pi_nested_fit_budget = args.pi_nested_fit_budget;
    load_opts.pi_max_instances_per_pi = args.pi_max_instances_per_pi;
    load_opts.dump_material_substr = args.dump_material;
    load_opts.no_shadow_elements = args.no_shadow_elements;
    load_opts.caustics_casters = args.caustics_casters;
    load_opts.caustics_receivers = args.caustics_receivers;
    load_opts.caustics_lights = args.caustics_lights;
    load_opts.photon_only_lights = args.photon_only_lights;
    load_opts.disable_lights = args.disable_lights;
    load_opts.material_purpose = args.material_purpose;
    load_opts.time_code =
        (anim_spec && !anim_spec->is_auto) ? std::optional<double>(anim_spec->start) : args.time_code;
    load_opts.enable_depth_of_field = args.enable_depth_of_field;
    load_opts.explicit_depth_of_field = args.explicit_depth_of_field;
    load_opts.strict = args.strict;
    load_opts.exr_color_space = args.exr_color_space;
    load_opts.multiply_baked_occlusion = args.multiply_baked_occlusion;
    load_opts.open_pbr_thin_scattering = args.open_pbr_thin_scattering;
    load_opts.default_light_camera_visibility = args.default_light_camera_visibility;
    load_opts.debug_material_color = args.debug_material_color;
    load_opts.debug_material_match = args.debug_material_match;
    load_opts.albedo_only_override = args.albedo_only;
    load_opts.raw_ptex_only_override = args.raw_ptex_only;
    load_opts.reconcile_json_path = args.reconcile_json.string();
    load_opts.lossless_pi_partition = args.lossless_pi_partition;
    load_opts.pi_partition_threshold = args.pi_partition_threshold;
    load_opts.pi_partition_max_cells = args.pi_partition_max_cells;
    load_opts.pi_partition_max_insts_per_cell = args.pi_partition_max_insts_per_cell;
    load_opts.pi_partition_page_records = args.pi_partition_page_records;

    if (!args.verify_reconcile_json.empty()) {
        std::string report;
        if (!verify_usd_reconciliation(
                args.usd_path, args.verify_reconcile_json, load_opts, &report)) {
            std::cerr << "RECONCILE FAIL:\n" << report << '\n';
            return EXIT_FAILURE;
        }
        std::cout << "RECONCILE PASS:\n" << report << '\n';
        return EXIT_SUCCESS;
    }

    const auto cpu_load0 = process_cpu_ms();
    const auto t_load0 = std::chrono::steady_clock::now();
    UsdSceneSession usd_session;
    const auto loaded = [&] {
        [[maybe_unused]] auto zone = psycles::platform::host_profiler::zone("psycles.app.load_usd");
#ifdef PSYCLES_HAS_OPENUSD
        return usd_session.load_usd_file(args.usd_path, load_opts);
#else
        return (args.usd_path.extension() == ".usda")
                            ? usd_session.load_usda_file(
                                  args.usd_path, args.use_authored_camera_model)
                            : usd_session.load_usd_file(args.usd_path, load_opts);
#endif
    }();
    for (const auto &d : loaded.diagnostics) {
        std::cerr << "usd diagnostic: " << d << '\n';
    }
    if (!loaded.ok) {
        const auto t_load1 = std::chrono::steady_clock::now();
        const double load_ms =
            std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
        const TelemetryMem s1_mem = query_memory_telemetry();
        std::cout << "[Stage 1/5] Scene Load: load_ms=" << load_ms
                  << " parse_ms=" << loaded.stats.parse_ms
                  << " vram_mib=" << s1_mem.vram_usage_mib
                  << " peak_vram_mib=" << s1_mem.vram_usage_mib
                  << " peak_rss_mib=" << s1_mem.peak_rss_mib << '\n'
                  << std::flush;
        std::cerr << "ERROR: Failed to load USD stage '"
                  << args.usd_path.string() << "'\n";
        return EXIT_FAILURE;
    }

    // Borrow the USD mesh and curve arrays until the scene is compiled.
    // Only auto-framing needs a writable snapshot to insert a camera.
    const auto &authored = usd_session.snapshot();
    if (args.use_authored_camera_model && authored.active_camera &&
        authored.cameras.contains(*authored.active_camera)) {
        const auto &model = authored.cameras.at(*authored.active_camera).model;
        if (model.kind == CameraModelKind::compound_lens && model.compound_lens) {
            const auto &lens = *model.compound_lens;
            if (lens.needs_wavelength() && !SpectrumRegistry::instance().support(args.spectrum).spectral) {
                std::cerr << "A wavelength-dependent camera requires a spectral plugin such as --spectrum hero_4.\n";
                return EXIT_FAILURE;
            }
            std::cout << "PSYCLES_CAMERA_MODEL compound_lens"
                      << " surfaces=" << (lens.program ? lens.program->key.shapes.size() : lens.surfaces.size())
                      << " film_diagonal_mm=" << lens.film_diagonal * 1000.f
                      << " effective_focal_mm=" << lens.effective_focal_length * 1000.f
                      << " rear_gap_mm=" << (lens.program ? lens.program->words[psycles::scene::optics::abi::rear]
                                                         : lens.surfaces.front().vertex_z * 1000.f)
                      << " dispersion=" << (!lens.needs_wavelength() ? "off" :
                                              !lens.program ? "abbe_hero" :
                                              lens.program->key.packet_attenuation ? "packet_attenuation" :
                                                                                     "spectral_hero")
                      << " focus_m=" << authored.cameras.at(*authored.active_camera).focal_distance;
            if (lens.program) {
                const auto &key = lens.program->key;
                std::cout << " optics_layout=" << key.version
                          << " optics=" << (key.model == psycles::scene::optics::Model::physical ? "physical" :
                                             key.model == psycles::scene::optics::Model::fitted ? "fitted" : "wavefront")
                          << " modes=" << key.modes.size()
                          << " unrolled=" << key.unrolled
                          << " pupil_guide=" << key.guided
                          << " coating=" << key.coated
                          << " absorption=" << key.absorption
                          << " optical_paths=" << lens.program->words[psycles::scene::optics::abi::path_count]
                          << " optical_words=" << lens.program->words.size();
            }
            for (const auto &s : lens.surfaces) {
                if (s.radius == 0.f) { std::cout << " stop_mm=" << s.opening * 2000.f; }
            }
            std::cout << '\n';
        } else if (model.effective_kind() == CameraModelKind::opencv_pinhole) {
            const auto &c = model.opencv_pinhole;
            std::cout << "PSYCLES_CAMERA_MODEL opencv_pinhole"
                      << " image_size=" << c.width << 'x' << c.height
                      << " fx=" << c.fx << " fy=" << c.fy
                      << " cx=" << c.cx << " cy=" << c.cy << '\n';
        } else if (model.effective_kind() == CameraModelKind::equidistant) {
            const auto &c = model.equidistant;
            std::cout << "PSYCLES_CAMERA_MODEL equidistant"
                      << " image_size=" << c.width << 'x' << c.height
                      << " fx=" << c.fx << " fy=" << c.fy
                      << " cx=" << c.cx << " cy=" << c.cy << '\n';
        } else {
            std::cout << "PSYCLES_CAMERA_MODEL "
                      << (model.effective_kind() == CameraModelKind::classic_3de
                              ? "classic_3de" : "standard")
                      << " distortion=" << model.classic_3de.distortion
                      << " focal_over_radius=" << model.classic_3de.focal_over_radius << '\n';
        }
    }
    std::optional<SceneSnapshot> auto_framed;
    if (args.additional_views.empty() &&
        (!authored.active_camera || !authored.cameras.contains(*authored.active_camera))) {
        // Animated sessions need the original database for subsequent deltas.
        // For a still, add the fallback camera to the transferred arrays in place.
        if (anim_spec) {
            auto_framed.emplace(authored);
        } else {
            auto_framed.emplace(std::move(usd_session).take_snapshot());
        }
        const CameraId cid{9000001u};
        auto_framed->cameras.emplace(cid, make_auto_framed_camera(*auto_framed));
        auto_framed->active_camera = cid;
        std::cout << "NOTE: No active camera in USD; using auto-framed camera.\n";
    }
    const auto &snap = auto_framed ? *auto_framed : authored;
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms =
        std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    report_cpu("load", cpu_load0, load_ms);
    {
        const TelemetryMem s1_mem = query_memory_telemetry();
        std::cout << "[Stage 1/5] Scene Load: load_ms=" << load_ms
                  << " parse_ms=" << loaded.stats.parse_ms
                  << " vram_mib=" << s1_mem.vram_usage_mib
                  << " peak_vram_mib=" << s1_mem.vram_usage_mib
                  << " peak_rss_mib=" << s1_mem.peak_rss_mib << '\n'
                  << std::flush;
    }
    std::vector<CameraId> camera_ids;
    if (!args.additional_views.empty()) {
        const auto first = resolve_camera(usd_session, snap, args.camera);
        if (!first || first != snap.active_camera || !snap.cameras.contains(*first)) {
            std::cerr << "ERROR: Missing or ambiguous first camera: " << args.camera << '\n';
            return EXIT_FAILURE;
        }
        camera_ids.push_back(*first);
        for (const auto &view : args.additional_views) {
            const auto id = resolve_camera(usd_session, snap, view.camera);
            if (!id || !snap.cameras.contains(*id)) {
                std::cerr << "ERROR: Missing or ambiguous camera: " << view.camera << '\n';
                return EXIT_FAILURE;
            }
            if (std::filesystem::exists(view.directory)) {
                std::cerr << "ERROR: Output directory already exists: " << view.directory << '\n';
                return EXIT_FAILURE;
            }
            camera_ids.push_back(*id);
        }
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
              << " (pi_instances=" << loaded.stats.logical_point_instances
              << ", partitioned_pi_instances=" << loaded.stats.partitioned_pi_instances
              << ", partitioned_cells=" << loaded.stats.partitioned_cells
              << ", partitioned_templates=" << loaded.stats.partitioned_templates << ")"
              << " skipped_curves=" << loaded.stats.skipped_curves
              << " (logical_curves=" << loaded.stats.logical_curves
              << ", emitted_curves=" << loaded.stats.emitted_curves
              << ", emitted_curve_geometries=" << loaded.stats.emitted_curve_geometries
              << ", unsupported_curves=" << loaded.stats.unsupported_curves << ")"
              << " emitted_pi_instances=" << loaded.stats.emitted_pi_instances
              << " culled_pi_instances=" << loaded.stats.culled_pi_instances
              << " skipped_volumes=" << loaded.stats.skipped_volumes << '\n'
              << std::flush;
    if (!loaded.stats.unknown_shader_ids.empty()) {
        std::cout << "Unknown shader IDs:";
        for (const auto &s : loaded.stats.unknown_shader_ids) {
            std::cout << " " << s;
        }
        std::cout << '\n';
    }

    if (args.load_only) {
        return EXIT_SUCCESS;
    }

    EngineConfig backend_opts{};
    if (const auto sched = parse_path_scheduler(args.scheduler)) {
        backend_opts.scheduler = *sched;
    } else {
        std::cerr << "Invalid scheduler: " << args.scheduler << '\n';
        return EXIT_FAILURE;
    }
    backend_opts.direct_texture_mip_mode = args.mip_mode;
    backend_opts.virtual_texture_cache.mip_mode = args.mip_mode;
    backend_opts.virtual_texture_cache.compression_mode = args.vt_compression;
    backend_opts.virtual_texture_cache.native_page_limit_bytes = args.vt_native_bytes;
    backend_opts.virtual_texture_cache.native_pack_limit_bytes = args.vt_pack_bytes;
    backend_opts.virtual_texture_cache.native_page_file = args.vt_native_file;
    backend_opts.virtual_texture_cache.native_warm_file = args.vt_warm_file;
    backend_opts.virtual_texture_cache.native_bc_catalog = args.vt_bc_catalog;
    backend_opts.virtual_texture_cache.native_adaptive_bc = args.vt_adaptive_bc;
    backend_opts.virtual_texture_cache.pack_regular_images = args.vt_pack_regular;
    if (args.vt_host_bytes) {
        backend_opts.virtual_texture_cache.host_decoded_cache_budget_bytes = *args.vt_host_bytes;
    }
    backend_opts.virtual_texture_cache.copy_queue_mode = args.vt_copy_queue;
    backend_opts.virtual_texture_cache.ptex_max_anisotropy = args.ptex_max_aniso;
    backend_opts.virtual_texture_cache.physical_tile_size = args.vt_tile_size;
    backend_opts.virtual_texture_cache.enable_preflight = args.vt_preflight;
    std::optional<TextureLodTelemetry> captured_lod;
    if (!args.dump_lod_dir.empty()) {
        backend_opts.texture_lod_telemetry = TextureLodTelemetryRequest{
            .capture_per_pixel = true,
            .callback = [&](const TextureLodTelemetry &t) { captured_lod = t; }};
    }
    if (args.vt_budget_mb > 0u || args.vt_auto) {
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
    if (args.ooc_storage == "disk") {
        backend_opts.ooc_accel_cache.storage_mode = OocAccelStorageMode::disk;
    } else if (args.ooc_storage == "memory") {
        backend_opts.ooc_accel_cache.storage_mode = OocAccelStorageMode::memory;
    } else if (args.ooc_storage == "auto") {
        backend_opts.ooc_accel_cache.storage_mode = OocAccelStorageMode::auto_select;
    } else {
        std::cerr << "Invalid --ooc-storage '" << args.ooc_storage
                  << "' (expected auto|disk|memory)\n";
        return EXIT_FAILURE;
    }
    if (!args.ooc_disk_dir.empty()) {
        backend_opts.ooc_accel_cache.disk_dir = args.ooc_disk_dir.string();
    }
    backend_opts.ooc_instance_partition.max_resident_slots = args.pi_partition_slots;
    if (args.lossless_pi_partition) {
        backend_opts.ooc_instance_partition.report_stats = true;
    }
    backend_opts.parallel_surface_tasks = args.parallel_surface_tasks;
    if (args.wavefront_frame_capacity > 0u) {
        backend_opts.wavefront_frame_capacity = args.wavefront_frame_capacity;
    }
    backend_opts.adaptive_wavefront_capacity =
        backend_opts.ooc_accel_cache.enabled && !args.wavefront_frame_capacity;
    apply_psycles_env_overrides(backend_opts);
    backend_opts.batch_film = psycles::apps::batch_film(
        args.film_tile, args.spp, !args.progress_spp && !args.frame_range);

    const auto t_dev0 = std::chrono::steady_clock::now();
    auto device = args.devices.create_device(argv[0]);
    const std::filesystem::path vram_anchor =
        args.anim_out_dir.empty() ? args.out_exr : (args.anim_out_dir / "combined.exr");
    VramPeakMonitor vram_monitor{device, vram_anchor};
    Engine backend{luisa::compute::Device{device.impl_shared()}, backend_opts};
    const auto t_dev1 = std::chrono::steady_clock::now();
    const double device_init_ms =
        std::chrono::duration<double, std::milli>(t_dev1 - t_dev0).count();

    RenderSettings rset{};
    rset.full_extent = {.width = args.width, .height = args.height};
    rset.window = args.crop
                      ? decltype(rset.window){
                            .x = args.crop->x,
                            .y = args.crop->y,
                            .width = args.crop->w,
                            .height = args.crop->h}
                      : decltype(rset.window){
                            .x = 0u,
                            .y = 0u,
                            .width = args.width,
                            .height = args.height};
    rset.seed = args.seed;
    rset.sample_scaled_differentials = args.sample_scaled_differentials;
    rset.secondary_footprint = args.secondary_footprint;
    rset.pixel_filter = args.pixel_filter;
    rset.filter_width = args.filter_width;
    rset.filter_sigma = args.filter_sigma;
    rset.integrator.sampler = args.sampler;
    rset.integrator.max_bounces = args.max_bounces;
    rset.integrator.diffuse_bounces = args.diffuse_bounces;
    rset.integrator.glossy_bounces = args.glossy_bounces;
    rset.integrator.transmission_bounces = args.transmission_bounces;
    rset.integrator.transparent_max_bounces = args.transparent_bounces;
    rset.integrator.volume_bounces = args.volume_bounces;
    rset.integrator.filter_glossy = args.filter_glossy;
    rset.integrator.sample_clamp_indirect = args.sample_clamp_indirect;
    rset.integrator.spectrum = args.spectrum;
    std::cout << "USD spectrum=" << args.spectrum.plugin_name << '\n';
    rset.integrator.reflective_caustics = args.reflective_caustics;
    rset.integrator.refractive_caustics = args.refractive_caustics;
    rset.integrator.use_light_tree = args.use_light_tree;
    rset.integrator.caustics_solver = args.caustics_solver;
    rset.integrator.integrator_config = args.integrator_config;
    rset.integrator.sppm = args.sppm;
    rset.integrator.nee_ris_candidates = args.nee_ris_candidates;
    rset.integrator.nee_ris_adaptive = args.nee_ris_adaptive;
    rset.passes = {PassRequest{
        .kind = PassKind::combined,
        .name = "Combined",
        .channels = 4u}};
    if (args.sppm_pass) {
        rset.passes.push_back(PassRequest{
            .kind = PassKind::sppm_caustic, .name = "SPPM", .channels = 3u});
    }
    if (args.sppm_volume_pass) {
        rset.passes.push_back(PassRequest{
            .kind = PassKind::sppm_volume_caustic, .name = "SPPMVolume", .channels = 3u});
    }
    if (args.depth_pass || !args.save_aovs_dir.empty()) {
        rset.passes.push_back(PassRequest{
            .kind = PassKind::depth, .name = "Depth", .channels = 1u});
    }
    if (!args.save_aovs_dir.empty()) {
        rset.passes.push_back(PassRequest{
            .kind = PassKind::normal, .name = "Normal", .channels = 3u});
        rset.passes.push_back(PassRequest{
            .kind = PassKind::geometric_normal,
            .name = "GeometricNormal",
            .channels = 3u});
        rset.passes.push_back(PassRequest{
            .kind = PassKind::object_id,
            .name = "ObjectID",
            .channels = 4u});
        rset.passes.push_back(PassRequest{
            .kind = PassKind::albedo, .name = "Albedo", .channels = 4u});
    }
    if (args.save_light_aovs) {
        if (args.save_aovs_dir.empty()) {
            rset.passes.push_back(PassRequest{
                .kind = PassKind::albedo, .name = "Albedo", .channels = 4u});
        }
        rset.passes.push_back(PassRequest{
            .kind = PassKind::glossy_color, .name = "GlossyColor", .channels = 3u});
        rset.passes.push_back(PassRequest{
            .kind = PassKind::transmission_color,
            .name = "TransmissionColor",
            .channels = 3u});
        rset.passes.push_back(PassRequest{
            .kind = PassKind::diffuse_direct, .name = "DiffDir", .channels = 3u});
        rset.passes.push_back(PassRequest{
            .kind = PassKind::diffuse_indirect, .name = "DiffInd", .channels = 3u});
        rset.passes.push_back(PassRequest{
            .kind = PassKind::glossy_direct, .name = "GlossDir", .channels = 3u});
        rset.passes.push_back(PassRequest{
            .kind = PassKind::glossy_indirect, .name = "GlossInd", .channels = 3u});
        rset.passes.push_back(PassRequest{
            .kind = PassKind::transmission_direct,
            .name = "TransDir",
            .channels = 3u});
        rset.passes.push_back(PassRequest{
            .kind = PassKind::transmission_indirect,
            .name = "TransInd", .channels = 3u});
    }
    if (!args.verify_ptex_parity_dir.empty() && args.save_aovs_dir.empty()) {
        rset.passes.push_back(PassRequest{
            .kind = PassKind::geometric_normal, .name = "GeometricNormal", .channels = 3u});
    }

    const auto cpu_comp0 = process_cpu_ms();
    const auto t_comp0 = std::chrono::steady_clock::now();
    const auto cameras = snap.cameras;
    const auto initial_camera = *snap.active_camera;
    const auto *parity_source = args.verify_ptex_parity_dir.empty() ? nullptr : &snap;
    auto compilation = [&] {
        if (anim_spec || parity_source) { return backend.compile_scene(snap, rset); }
        return backend.compile_owned_scene(
            std::make_shared<SceneSnapshot>(auto_framed
                ? std::move(*auto_framed)
                : std::move(usd_session).take_snapshot()), rset);
    }();
    const auto t_comp1 = std::chrono::steady_clock::now();
    const double compile_ms =
        std::chrono::duration<double, std::milli>(t_comp1 - t_comp0).count();
    report_cpu("compile", cpu_comp0, compile_ms);
    {
        const TelemetryMem s2_mem = vram_monitor.sample_now();
        std::cout << "[Stage 2/5] Scene Compile: device_init_ms=" << device_init_ms
                  << " scene_compile_ms=" << compile_ms
                  << " vram_mib=" << s2_mem.vram_usage_mib
                  << " peak_vram_mib=" << vram_monitor.peak_vram_mib()
                  << " peak_rss_mib=" << s2_mem.peak_rss_mib << '\n'
                  << std::flush;
    }
    for (const auto &d : compilation.diagnostics) {
        std::cerr << "compile diagnostic: " << d.message << '\n';
    }
    if (!compilation.ok()) {
        std::cerr << "ERROR: Scene compilation failed\n";
        return EXIT_FAILURE;
    }

    if (args.vt_pack_only) {
        const auto t_pack0 = std::chrono::steady_clock::now();
        bool ok = false;
        if (args.vt_preflight) {
            std::uint32_t passes = 2u;
            if (const char *env_p = std::getenv("PSYCLES_VT_PACK_PREFLIGHT_PASSES")) {
                const auto v = std::strtoul(env_p, nullptr, 10);
                if (v >= 1ul && v <= 16ul) {
                    passes = static_cast<std::uint32_t>(v);
                }
            }
            bool expand_sources = false;
            if (const char *env_e = std::getenv("PSYCLES_VT_PACK_EXPAND_SOURCES")) {
                expand_sources = (std::string_view{env_e} == "1");
            }
            ok = compiled_scene_pack_virtual_textures(
                *compilation.scene, rset, passes, expand_sources);
        } else {
            ok = compiled_scene_pack_virtual_textures(*compilation.scene);
        }
        const double pack_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pack0).count();
        std::cout << "[Stage 3/5] VT Pack Only: ok=" << (ok ? "true" : "false")
                  << " preflight=" << (args.vt_preflight ? "true" : "false")
                  << " vt_pack_ms=" << pack_ms << '\n' << std::flush;
        if (!ok) {
            const auto err = compiled_scene_fatal_error(*compilation.scene);
            if (!err.empty()) {
                std::cerr << "ERROR: " << err << '\n';
            }
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }

    const auto cpu_sess0 = process_cpu_ms();
    const auto t_sess0 = std::chrono::steady_clock::now();
    std::unique_ptr<RenderSession> session;
    try {
        session = backend.create_session(*compilation.scene, rset);
    } catch (const std::exception &e) {
        std::cerr << "ERROR: Failed to create RenderSession: " << e.what() << '\n';
        return EXIT_FAILURE;
    } catch (...) {
        std::cerr << "ERROR: Failed to create RenderSession: unknown exception\n";
        return EXIT_FAILURE;
    }
    const auto t_sess1 = std::chrono::steady_clock::now();
    const double session_compile_ms =
        std::chrono::duration<double, std::milli>(t_sess1 - t_sess0).count();
    report_cpu("session", cpu_sess0, session_compile_ms);
    {
        const TelemetryMem s3_mem = vram_monitor.sample_now();
        std::cout << "[Stage 3/5] Shader Compile (create_session): shader_compile_ms="
                  << session_compile_ms
                  << " vram_mib=" << s3_mem.vram_usage_mib
                  << " peak_vram_mib=" << vram_monitor.peak_vram_mib()
                  << " peak_rss_mib=" << s3_mem.peak_rss_mib << '\n'
                  << std::flush;
    }
    if (!session) {
        std::cerr << "ERROR: Failed to create RenderSession\n";
        return EXIT_FAILURE;
    }

    ViewRenderer renderer{*session, compilation, parity_source, captured_lod, vram_monitor,
                          t_wall0, compile_ms, session_compile_ms};
    if (anim_spec) {
        double f_start = anim_spec->start;
        double f_end = anim_spec->end;
        const double f_step = anim_spec->step;
        if (anim_spec->is_auto) {
            if (!loaded.timing.has_time_range) {
                std::cerr << "ERROR: --frame-range auto requires authored startTimeCode/endTimeCode in USD.\n";
                return EXIT_FAILURE;
            }
            f_start = loaded.timing.start_time_code;
            f_end = loaded.timing.end_time_code;
            if (f_end < f_start) {
                std::cerr << "ERROR: Authored endTimeCode (" << f_end
                          << ") is less than startTimeCode (" << f_start << ").\n";
                return EXIT_FAILURE;
            }
        }
        std::vector<double> frame_times;
        constexpr std::size_t kMaxAnimFrames = 100000u;
        const double eps = 1.0e-6 * std::max(1.0, std::abs(f_step));
        for (std::size_t k = 0u; k < kMaxAnimFrames; ++k) {
            const double tc = f_start + static_cast<double>(k) * f_step;
            if (f_step > 0.0) {
                if (tc > f_end + eps) break;
                frame_times.push_back(std::min(tc, f_end));
            } else {
                if (tc < f_end - eps) break;
                frame_times.push_back(std::max(tc, f_end));
            }
            if (f_start == f_end) break;
        }
        if (frame_times.empty()) {
            std::cerr << "ERROR: Resolved empty frame list from --frame-range.\n";
            return EXIT_FAILURE;
        }
        std::filesystem::create_directories(args.anim_out_dir);
        struct AnimFrameTelemetry {
            std::size_t index{};
            double time_code{};
            double advance_ms{};
            double frame_ms{};
            bool tlas_rebuilt{false};
            bool lights_rebuilt{false};
            bool blas_rebuilt{false};
        };
        std::vector<AnimFrameTelemetry> frame_logs;
        frame_logs.reserve(frame_times.size());
        const int pad_width = std::max(
            4, static_cast<int>(std::to_string(frame_times.size() - 1u).size()));
        const auto anim_cam_id =
            usd_session.snapshot().active_camera.value_or(initial_camera);
        for (std::size_t fi = 0u; fi < frame_times.size(); ++fi) {
            const double tc = frame_times[fi];
            double advance_ms = 0.0;
            bool tlas_rebuilt = false;
            bool lights_rebuilt = false;
            bool blas_rebuilt = false;
            if (fi > 0u || anim_spec->is_auto) {
                const auto a0 = std::chrono::steady_clock::now();
                const auto upd = usd_session.advance_frame(tc, compilation.scene.get());
                advance_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - a0).count();
                for (const auto &d : upd.diagnostics) {
                    std::cerr << "frame advance diagnostic: " << d << '\n';
                }
                if (!upd.committed) {
                    std::cerr << "ERROR: advance_frame failed at time_code=" << tc << '\n';
                    return EXIT_FAILURE;
                }
                if (upd.compiled_result) {
                    tlas_rebuilt = upd.compiled_result->tlas_rebuilt;
                    lights_rebuilt = upd.compiled_result->lights_rebuilt;
                    blas_rebuilt = upd.compiled_result->blas_rebuilt;
                    if (blas_rebuilt) {
                        std::cerr << "ERROR: advance_frame triggered unexpected BLAS rebuild at time_code="
                                  << tc << '\n';
                        return EXIT_FAILURE;
                    }
                }
            }
            const auto &cur_snap = usd_session.snapshot();
            const CameraDesc cam = cur_snap.cameras.contains(anim_cam_id)
                                       ? cur_snap.cameras.at(anim_cam_id)
                                       : cameras.at(initial_camera);
            RenderSettings frame_rset = rset;
            frame_rset.seed = args.seed + static_cast<std::uint32_t>(fi);
            if (fi > 0u || anim_spec->is_auto) {
                if (!session->update_camera(cam, frame_rset)) {
                    std::cerr << "ERROR: update_camera failed at time_code=" << tc << '\n';
                    return EXIT_FAILURE;
                }
            }
            std::ostringstream fname;
            fname << "frame_" << std::setw(pad_width) << std::setfill('0') << fi;
            CliArgs frame_args = args;
            frame_args.seed = frame_rset.seed;
            frame_args.out_png = args.anim_out_dir / (fname.str() + ".png");
            frame_args.out_exr = args.anim_save_exr
                                     ? (args.anim_out_dir / (fname.str() + ".exr"))
                                     : std::filesystem::path{};
            frame_args.out_aces_png.clear();
            frame_args.out_ppm.clear();
            frame_args.save_aovs_dir.clear();
            std::cout << "PSYCLES_ANIM_FRAME index=" << fi << "/" << frame_times.size()
                      << " time_code=" << tc
                      << " advance_ms=" << advance_ms
                      << " executor_builds=" << session->executor_build_count()
                      << " blas_builds=" << compilation.scene->blas_build_count()
                      << " tlas_builds=" << compilation.scene->tlas_build_count() << '\n';
            const auto f0 = std::chrono::steady_clock::now();
            const int status = renderer.render(frame_args, cam, fi + 1u == frame_times.size());
            const double frame_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - f0).count();
            if (status != EXIT_SUCCESS) {
                return status;
            }
            frame_logs.push_back(AnimFrameTelemetry{
                .index = fi,
                .time_code = tc,
                .advance_ms = advance_ms,
                .frame_ms = frame_ms,
                .tlas_rebuilt = tlas_rebuilt,
                .lights_rebuilt = lights_rebuilt,
                .blas_rebuilt = blas_rebuilt});
        }
        const std::filesystem::path summary_path =
            args.anim_out_dir / "animation_summary.json";
        std::ofstream sof(summary_path, std::ios::binary | std::ios::trunc);
        if (!sof) {
            std::cerr << "ERROR: Failed to write " << summary_path.string() << '\n';
            return EXIT_FAILURE;
        }
        sof << "{\n"
            << "  \"usd_path\": \"" << args.usd_path.filename().string() << "\",\n"
            << "  \"backend\": \"" << args.devices.backend << "\",\n"
            << "  \"width\": " << args.width << ",\n"
            << "  \"height\": " << args.height << ",\n"
            << "  \"spp\": " << args.spp << ",\n"
            << "  \"start_time_code\": " << f_start << ",\n"
            << "  \"end_time_code\": " << f_end << ",\n"
            << "  \"step\": " << f_step << ",\n"
            << "  \"frame_count\": " << frame_logs.size() << ",\n"
            << "  \"load_ms\": " << load_ms << ",\n"
            << "  \"compile_ms\": " << compile_ms << ",\n"
            << "  \"shader_compile_ms\": " << session_compile_ms << ",\n"
            << "  \"executor_build_count\": " << session->executor_build_count() << ",\n"
            << "  \"blas_build_count\": " << compilation.scene->blas_build_count() << ",\n"
            << "  \"tlas_build_count\": " << compilation.scene->tlas_build_count() << ",\n"
            << "  \"peak_vram_mib\": " << vram_monitor.peak_vram_mib() << ",\n"
            << "  \"frames\": [\n";
        for (std::size_t fi = 0u; fi < frame_logs.size(); ++fi) {
            const auto &fl = frame_logs[fi];
            sof << "    {\"index\": " << fl.index
                << ", \"time_code\": " << fl.time_code
                << ", \"advance_ms\": " << fl.advance_ms
                << ", \"frame_ms\": " << fl.frame_ms
                << ", \"tlas_rebuilt\": " << (fl.tlas_rebuilt ? "true" : "false")
                << ", \"lights_rebuilt\": " << (fl.lights_rebuilt ? "true" : "false")
                << ", \"blas_rebuilt\": " << (fl.blas_rebuilt ? "true" : "false")
                << "}" << ((fi + 1u < frame_logs.size()) ? "," : "") << "\n";
        }
        sof << "  ]\n}\n";
        std::cout << "Animation Complete: frames=" << frame_logs.size()
                  << " executor_builds=" << session->executor_build_count()
                  << " blas_builds=" << compilation.scene->blas_build_count()
                  << " tlas_builds=" << compilation.scene->tlas_build_count()
                  << " summary=" << summary_path.string() << '\n';
        return EXIT_SUCCESS;
    }
    if (camera_ids.empty()) {
        return renderer.render(args, cameras.at(initial_camera), true);
    }

    // Film, guiding and the sample range restart per view. Scene caches and the
    // process-wide peak monitor are shared. Stage 5 wall time is cumulative.
    CliArgs view = args;
    for (std::size_t i = 0; i < camera_ids.size(); ++i) {
        const auto id = camera_ids[i];
        const auto &camera = cameras.at(id);
        double update_ms = 0.0;
        if (i != 0u) {
            const auto &next = args.additional_views[i - 1u];
            std::error_code ec;
            if (!std::filesystem::create_directories(next.directory, ec)) {
                std::cerr << "ERROR: Need a new output directory: " << next.directory << '\n';
                return EXIT_FAILURE;
            }
            view.camera = next.camera;
            if (!args.out_exr.empty()) view.out_exr = next.directory / "combined.exr";
            if (!args.out_png.empty()) view.out_png = next.directory / "combined.png";
            if (!args.out_aces_png.empty()) view.out_aces_png = next.directory / "combined_aces.png";
            if (!args.out_ppm.empty()) view.out_ppm = next.directory / "combined.ppm";
            if (!args.save_aovs_dir.empty()) view.save_aovs_dir = next.directory / "aovs";
            if (!args.dump_lod_dir.empty()) view.dump_lod_dir = next.directory / "lod";
            if (!args.verify_ptex_parity_dir.empty()) view.verify_ptex_parity_dir = next.directory / "parity";
            captured_lod.reset();
            const auto start = std::chrono::steady_clock::now();
            if (!session->update_camera(camera, rset)) {
                std::cerr << "ERROR: Cannot switch to camera: " << view.camera << '\n';
                return EXIT_FAILURE;
            }
            update_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start).count();
        }
        std::ostringstream marker;
        marker << std::setprecision(9) << "PSYCLES_VIEW_BEGIN index=" << i
               << " id=" << id.value << " name=" << camera.name
               << " update_ms=" << update_ms << " executor_builds=" << session->executor_build_count()
               << " hfov=" << camera.horizontal_field_of_view << " vfov=" << camera.field_of_view
               << " transform=";
        for (auto v : camera.transform.elements) marker << ' ' << v;
        std::cout << marker.str() << '\n';
        const int status = renderer.render(view, camera, i + 1u == camera_ids.size());
        if (status != EXIT_SUCCESS) return status;
        std::cout << "PSYCLES_VIEW_END index=" << i
                  << " executor_builds=" << session->executor_build_count() << '\n';
    }
    return EXIT_SUCCESS;
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return EXIT_FAILURE;
    } catch (...) {
        std::cerr << "ERROR: unknown exception\n";
        return EXIT_FAILURE;
    }
}

int ViewRenderer::render(const CliArgs &args, const CameraDesc &camera, bool last_view) {
    try {
    MemoryOutputSink sink;
    const auto collect_passes = [&] {
        std::vector<PassImage> images;
        images.reserve(sink.images().size());
        for (const auto &img : sink.images()) {
            if (args.crop) { images.push_back(extract_cropped_pass(img, *args.crop)); }
            else { images.push_back(img); }
        }
        return images;
    };
    // Keep the same film, global sample indices and total for every batch.
    // Reporting must not reset the sampling sequence or the texture footprint.
    using Clock = std::chrono::steady_clock;
    double render_ms = 0.0;
    bool ok = true;
    for (std::uint32_t first = 0u; first < args.spp;) {
        const auto count = std::min(args.spp - first, args.progress_spp ? args.progress_spp : args.spp);
        const auto start = Clock::now();
        ok = session.render_samples(
            SampleRange{.first = first, .count = count, .offset = 0u, .total = args.spp}, sink);
        const double batch_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        render_ms += batch_ms;
        if (!ok) { break; }
        first += count;
        if (args.progress_spp) {
            std::cout << "USD progress completed=" << first << " total=" << args.spp
                      << " batch=" << count << " batch_ms=" << batch_ms
                      << " render_ms=" << render_ms << std::endl;
        }
        if (args.checkpoint && first != args.spp) {
#if defined(PSYCLES_WITH_OPENIMAGEIO)
            const auto dir = args.out_exr.parent_path() / ("spp" + std::to_string(first));
            std::filesystem::create_directories(dir);
            const auto path = dir / args.out_exr.filename();
            const auto passes = collect_passes();
            std::string io_err;
            if (!write_multilayer_exr(passes, path, "ViewLayer", &io_err)) {
                std::cerr << "ERROR writing checkpoint EXR '" << path.string()
                          << "': " << io_err << '\n';
                return EXIT_FAILURE;
            }
#else
            std::cerr << "ERROR: checkpoint EXR requires PSYCLES_WITH_OPENIMAGEIO.\n";
            return EXIT_FAILURE;
#endif
        }
    }
    {
        const TelemetryMem s4_mem = vram_monitor.sample_now();
        std::cout << "[Stage 4/5] Render: render_ms=" << render_ms
                  << " vram_mib=" << s4_mem.vram_usage_mib
                  << " peak_vram_mib=" << vram_monitor.peak_vram_mib()
                  << " peak_rss_mib=" << s4_mem.peak_rss_mib << '\n'
                  << std::flush;
    }
    if (!ok) {
        const std::string vt_fatal =
            compilation.scene
                ? compiled_scene_fatal_error(*compilation.scene)
                : std::string{};
        if (!vt_fatal.empty()) {
            std::cerr << "ERROR: Render failed (VT fatal): " << vt_fatal << '\n';
        } else {
            std::cerr << "ERROR: Render failed\n";
        }
        return EXIT_FAILURE;
    }

    auto output_images = collect_passes();

    const PassImage *combined = nullptr;
    for (const auto &img : output_images) {
        if (img.pass.kind == PassKind::combined) {
            combined = &img;
            break;
        }
    }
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

    const TelemetryMem mem = vram_monitor.sample_now();
    const double mean_lum =
        sum_lum /
        static_cast<double>(std::max<std::size_t>(
            1u,
            static_cast<std::size_t>(combined->extent.width) *
                static_cast<std::size_t>(combined->extent.height)));

    std::cout << "Render Complete: backend=" << args.devices.backend
              << " scheduler=" << args.scheduler
              << " extent=" << combined->extent.width << "x" << combined->extent.height
              << " full_extent=" << args.width << "x" << args.height
              << " spp=" << args.spp
              << " compile_ms=" << compile_ms
              << " shader_compile_ms=" << session_compile_ms
              << " render_ms=" << render_ms
              << " blas_builds=" << compilation.scene->blas_build_count()
              << " tlas_builds=" << compilation.scene->tlas_build_count()
              << " mean_lum=" << mean_lum
              << " max_rgb=" << max_rgb
              << " non_finite=" << non_finite
              << " peak_rss_mib=" << mem.peak_rss_mib
              << " vram_usage_mib=" << mem.vram_usage_mib
              << " peak_vram_mib=" << vram_monitor.peak_vram_mib()
              << " vram_budget_mib=" << mem.vram_budget_mib << '\n'
              << std::flush;

    const auto t_io0 = std::chrono::steady_clock::now();
    [[maybe_unused]] auto output_zone = psycles::platform::host_profiler::zone("psycles.app.write_output");
    std::string io_err;
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    if (!args.out_exr.empty()) {
        if (!args.out_exr.parent_path().empty()) {
            std::filesystem::create_directories(args.out_exr.parent_path());
        }
        if (!write_multilayer_exr(
                output_images, args.out_exr, "ViewLayer", &io_err)) {
            std::cerr << "ERROR writing EXR '" << args.out_exr.string()
                      << "': " << io_err << '\n';
            return EXIT_FAILURE;
        }
    }
#endif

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
    if (!args.out_aces_png.empty()) {
        const DisplayTransformOptions aces_opts{
            .exposure_stops = args.exposure_stops,
            .apply_aces_tonemap = true,
            .apply_srgb_transfer = true};
        if (!write_tonemapped_png(*combined, args.out_aces_png, aces_opts, &io_err)) {
            std::cerr << "ERROR writing ACES PNG '" << args.out_aces_png.string()
                      << "': " << io_err << '\n';
            return EXIT_FAILURE;
        }
    }
    if (!args.save_aovs_dir.empty()) {
        if (!save_diagnostic_aovs(output_images, args.save_aovs_dir, args.exposure_stops, &io_err)) {
            std::cerr << "ERROR saving diagnostic AOVs in '" << args.save_aovs_dir.string()
                      << "': " << io_err << '\n';
            return EXIT_FAILURE;
        }
    }
    const auto t_io1 = std::chrono::steady_clock::now();
    const double io_ms =
        std::chrono::duration<double, std::milli>(t_io1 - t_io0).count();
    const TelemetryMem final_mem = vram_monitor.sample_now();
    if (last_view) vram_monitor.stop_and_join();
    const auto t_wall1 = std::chrono::steady_clock::now();
    const double wall_ms =
        std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
    const double eff_budget_mib =
        final_mem.has_vram ? final_mem.vram_budget_mib : vram_monitor.budget_mib();
    std::cout << "[Stage 5/5] Complete: io_ms=" << io_ms
              << " wall_ms=" << wall_ms
              << " peak_vram_mib=" << vram_monitor.peak_vram_mib()
              << " vram_budget_mib=" << eff_budget_mib
              << " peak_rss_mib=" << final_mem.peak_rss_mib << '\n'
              << std::flush;
    if (!args.dump_lod_dir.empty()) {
        if (!captured_lod.has_value()) {
            std::cerr << "ERROR: --dump-lod-dir requested but no LOD telemetry was delivered.\n";
            return EXIT_FAILURE;
        }
        std::cout << "LOD TELEMETRY (" << texture_mip_mode_name(args.mip_mode)
                  << ", max_aniso=" << args.ptex_max_aniso
                  << ") primary_hits=" << captured_lod->primary_hit_count
                  << " primary_cont=" << captured_lod->primary_mean_continuous_lod
                  << " primary_req=" << captured_lod->primary_mean_requested_mip
                  << " primary_samp=" << captured_lod->primary_mean_sampled_mip
                  << " primary_aniso=" << captured_lod->primary_mean_aniso_ratio
                  << " primary_taps=" << captured_lod->primary_mean_tap_count
                  << " primary_mismatch=" << captured_lod->primary_mismatch_count
                  << " secondary_hits=" << captured_lod->secondary_hit_count
                  << " secondary_cont=" << captured_lod->secondary_mean_continuous_lod
                  << " secondary_mismatch=" << captured_lod->secondary_mismatch_count
                  << '\n';
        if (!write_lod_telemetry_outputs(args.dump_lod_dir, *captured_lod, args)) {
            return EXIT_FAILURE;
        }
    }

    if (!args.verify_ptex_parity_dir.empty()) {
#ifdef PSYCLES_HAS_PTEX
        const PassImage *ng_pass = nullptr;
        for (const auto &img : output_images) {
            if (img.pass.kind == PassKind::geometric_normal) {
                ng_pass = &img;
            }
        }
        if (!parity_source ||
            !run_ptex_parity_verification(*parity_source, camera, args, combined, ng_pass)) {
            return EXIT_FAILURE;
        }
#else
        std::cerr << "ERROR: --verify-ptex-parity requires PSYCLES_HAS_PTEX.\n";
        return EXIT_FAILURE;
#endif
    }

    if (non_finite > 0u) {
        std::cerr << "ERROR: Rendered image contains " << non_finite
                  << " non-finite pixels\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return EXIT_FAILURE;
    } catch (...) {
        std::cerr << "ERROR: unknown exception\n";
        return EXIT_FAILURE;
    }
}
