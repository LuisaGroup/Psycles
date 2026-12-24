#include <psycles/compiler/core_nodes.h>
#include <psycles/compiler/cycles_camera.h>
#include <psycles/compiler/direct_material_builder.h>
#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/contract/compound_lens.h>
#include <psycles/frontend_usd/usd_scene_loader.h>
#include <psycles/io/image.h>
#include <psycles/io/post_process.h>
#include <psycles/luisa/path_tracer.h>
#include "batch_film.h"

#include "render_device_cli.h"
#include "render_memory_telemetry.h"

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
#include <optional>
#include <span>
#include <sstream>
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

using psycles::examples::TelemetryMem;
using psycles::examples::query_memory_telemetry;
using psycles::examples::VramPeakMonitor;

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

struct CropRect {
    std::uint32_t x{};
    std::uint32_t y{};
    std::uint32_t w{};
    std::uint32_t h{};
};

[[nodiscard]] bool write_rgb8_png(
    std::uint32_t w,
    std::uint32_t h,
    const std::vector<std::uint8_t> &rgb8,
    const std::filesystem::path &out_png,
    std::string *error) {
#ifdef PSYCLES_USD_HAS_OIIO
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
    (void)w;
    (void)h;
    (void)rgb8;
    (void)out_png;
    if (error != nullptr) *error = "OpenImageIO not enabled for PNG output";
    return false;
#endif
}

[[nodiscard]] PassImage extract_cropped_pass(
    const PassImage &src,
    const CropRect &crop) {
    PassImage dst;
    dst.pass = src.pass;
    dst.extent = {.width = crop.w, .height = crop.h};
    dst.channels = src.channels;
    dst.pixels.resize(
        static_cast<std::size_t>(crop.w) * crop.h * src.channels, 0.0f);
    for (std::uint32_t y = 0u; y < crop.h; ++y) {
        const auto sy = crop.y + y;
        if (sy >= src.extent.height) break;
        const std::size_t src_off =
            (static_cast<std::size_t>(sy) * src.extent.width + crop.x) *
            src.channels;
        const std::size_t dst_off =
            static_cast<std::size_t>(y) * crop.w * src.channels;
        const std::size_t row_floats =
            static_cast<std::size_t>(
                std::min(crop.w, src.extent.width > crop.x
                                     ? src.extent.width - crop.x
                                     : 0u)) *
            src.channels;
        std::copy_n(src.pixels.data() + src_off, row_floats, dst.pixels.data() + dst_off);
    }
    return dst;
}

[[nodiscard]] std::uint8_t to_unorm8_clamped(float v) noexcept {
    const float c = std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
    return static_cast<std::uint8_t>(std::clamp(std::lround(c * 255.0f), 0l, 255l));
}

[[nodiscard]] bool save_diagnostic_aovs(
    const std::vector<PassImage> &passes,
    const std::filesystem::path &dir,
    float exposure_stops,
    std::string *error) {
    auto find_pass = [&](PassKind kind) -> const PassImage * {
        for (const auto &p : passes) {
            if (p.pass.kind == kind) return &p;
        }
        return nullptr;
    };
    const auto write_normal_vis = [&](const PassImage &img, const char *fname) {
        const std::uint32_t w = img.extent.width;
        const std::uint32_t h = img.extent.height;
        std::vector<std::uint8_t> rgb8(static_cast<std::size_t>(w) * h * 3u);
        for (std::size_t i = 0u; i < static_cast<std::size_t>(w) * h; ++i) {
            const float *p = &img.pixels[i * img.channels];
            rgb8[i * 3u + 0u] = to_unorm8_clamped(0.5f * p[0] + 0.5f);
            rgb8[i * 3u + 1u] = to_unorm8_clamped(0.5f * p[1] + 0.5f);
            rgb8[i * 3u + 2u] = to_unorm8_clamped(0.5f * p[2] + 0.5f);
        }
        return write_rgb8_png(w, h, rgb8, dir / fname, error);
    };
    const auto *nrm = find_pass(PassKind::normal);
    const auto *gnrm = find_pass(PassKind::geometric_normal);
    if (nrm != nullptr && !write_normal_vis(*nrm, "normal.png")) return false;
    if (gnrm != nullptr && !write_normal_vis(*gnrm, "geom_normal.png")) return false;
    if (nrm != nullptr && gnrm != nullptr &&
        nrm->extent.width == gnrm->extent.width &&
        nrm->extent.height == gnrm->extent.height) {
        const std::uint32_t w = nrm->extent.width;
        const std::uint32_t h = nrm->extent.height;
        std::vector<std::uint8_t> rgb8(static_cast<std::size_t>(w) * h * 3u);
        for (std::size_t i = 0u; i < static_cast<std::size_t>(w) * h; ++i) {
            const float *a = &nrm->pixels[i * nrm->channels];
            const float *b = &gnrm->pixels[i * gnrm->channels];
            const float dx = std::abs(a[0] - b[0]) * 2.0f;
            const float dy = std::abs(a[1] - b[1]) * 2.0f;
            const float dz = std::abs(a[2] - b[2]) * 2.0f;
            rgb8[i * 3u + 0u] = to_unorm8_clamped(dx);
            rgb8[i * 3u + 1u] = to_unorm8_clamped(dy);
            rgb8[i * 3u + 2u] = to_unorm8_clamped(dz);
        }
        if (!write_rgb8_png(w, h, rgb8, dir / "normal_diff.png", error)) return false;
    }
    if (const auto *oid = find_pass(PassKind::object_id)) {
        const std::uint32_t w = oid->extent.width;
        const std::uint32_t h = oid->extent.height;
        std::vector<std::uint8_t> id_rgb(static_cast<std::size_t>(w) * h * 3u, 0u);
        std::vector<std::uint8_t> mask_rgb(static_cast<std::size_t>(w) * h * 3u, 0u);
        for (std::size_t i = 0u; i < static_cast<std::size_t>(w) * h; ++i) {
            const float *p = &oid->pixels[i * oid->channels];
            const float hit = (oid->channels >= 4u) ? p[3] : 1.0f;
            if (hit > 0.01f) {
                const std::uint8_t m = to_unorm8_clamped(hit);
                mask_rgb[i * 3u + 0u] = m;
                mask_rgb[i * 3u + 1u] = m;
                mask_rgb[i * 3u + 2u] = m;
                const std::uint32_t id_inst = static_cast<std::uint32_t>(
                    std::max(0L, std::lround(std::isfinite(p[0]) ? p[0] : 0.0f)));
                const std::uint32_t id_geom = static_cast<std::uint32_t>(
                    std::max(0L, std::lround(std::isfinite(p[1]) ? p[1] : 0.0f)));
                std::uint32_t hval = id_inst * 0x9e3779b1u ^ (id_geom * 0x85ebca77u);
                hval ^= hval >> 16u;
                hval *= 0x7feb352du;
                hval ^= hval >> 15u;
                hval *= 0x846ca68bu;
                hval ^= hval >> 16u;
                id_rgb[i * 3u + 0u] = static_cast<std::uint8_t>(64u + (hval & 0xbfu));
                id_rgb[i * 3u + 1u] = static_cast<std::uint8_t>(64u + ((hval >> 8u) & 0xbfu));
                id_rgb[i * 3u + 2u] = static_cast<std::uint8_t>(64u + ((hval >> 16u) & 0xbfu));
            }
        }
        if (!write_rgb8_png(w, h, id_rgb, dir / "object_id.png", error)) return false;
        if (!write_rgb8_png(w, h, mask_rgb, dir / "hit_mask.png", error)) return false;
    }
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    if (const auto *z = find_pass(PassKind::depth)) {
        if (!write_multilayer_exr(
                std::vector<PassImage>{*z}, dir / "depth.exr", "ViewLayer", error)) {
            return false;
        }
    }
#endif
    if (const auto *alb = find_pass(PassKind::albedo)) {
#if defined(PSYCLES_WITH_OPENIMAGEIO)
        if (!write_multilayer_exr(
                std::vector<PassImage>{*alb}, dir / "albedo.exr", "ViewLayer", error)) {
            return false;
        }
#endif
        if (!write_tonemapped_png(*alb, dir / "albedo.png",
                                  DisplayTransformOptions{
                                      .exposure_stops = 0.0f,
                                      .apply_aces_tonemap = false,
                                      .apply_srgb_transfer = true},
                                  error)) {
            return false;
        }
    }
    const std::array<std::pair<PassKind, const char *>, 8u> light_passes{{
        {PassKind::diffuse_direct, "diff_dir"},
        {PassKind::diffuse_indirect, "diff_ind"},
        {PassKind::glossy_direct, "gloss_dir"},
        {PassKind::glossy_indirect, "gloss_ind"},
        {PassKind::transmission_direct, "trans_dir"},
        {PassKind::transmission_indirect, "trans_ind"},
        {PassKind::glossy_color, "glossy_color"},
        {PassKind::transmission_color, "transmission_color"}}};
    for (const auto &[pk, stem] : light_passes) {
        if (const auto *img = find_pass(pk)) {
#if defined(PSYCLES_WITH_OPENIMAGEIO)
            if (!write_multilayer_exr(
                    std::vector<PassImage>{*img},
                    dir / (std::string{stem} + ".exr"),
                    "ViewLayer", error)) {
                return false;
            }
#endif
            if (!write_tonemapped_png(
                    *img, dir / (std::string{stem} + ".png"),
                    DisplayTransformOptions{
                        .exposure_stops = exposure_stops,
                        .apply_aces_tonemap = false,
                        .apply_srgb_transfer = true},
                    error)) {
                return false;
            }
        }
    }
    return true;
}

struct CliArgs {
    struct AdditionalView {
        std::string camera;
        std::filesystem::path directory;
    };
    std::filesystem::path usd_path;
    psycles::examples::RenderDeviceOptions devices;
    std::string scheduler{"wavefront-staged"};
    std::string camera;
    std::vector<AdditionalView> additional_views;
    std::string element;
    std::uint32_t width{1024u};
    std::uint32_t height{429u};
    std::uint32_t spp{8u};
    std::uint32_t progress_spp{};
    bool checkpoint{};
    std::uint32_t seed{1u};
    std::uint32_t max_bounces{8u};
    std::uint32_t diffuse_bounces{4u};
    std::uint32_t glossy_bounces{4u};
    std::uint32_t transmission_bounces{8u};
    std::uint32_t transparent_bounces{8u};
    std::uint32_t volume_bounces{0u};
    float filter_glossy{0.0f};
    SpectralMode spectral_mode{SpectralMode::none};
    bool reflective_caustics{true};
    bool refractive_caustics{true};
    float sample_clamp_indirect{0.0f};
    std::uint32_t texture_limit{2048u};
    std::uint64_t vt_budget_mb{0u};
    bool vt_auto{};
    LuisaVirtualTextureCompressionMode vt_compression{LuisaVirtualTextureCompressionMode::off};
    LuisaVirtualTextureCopyQueueMode vt_copy_queue{LuisaVirtualTextureCopyQueueMode::off};
    bool vt_adaptive_bc{false};
    bool vt_pack_regular{false};
    std::uint64_t vt_native_bytes{UINT64_MAX};
    std::uint64_t vt_pack_bytes{8ull << 30u};
    std::string vt_native_file, vt_warm_file, vt_bc_catalog;
    std::optional<std::uint64_t> vt_host_bytes;
    std::uint64_t ooc_budget_mb{0u};
    std::uint32_t wavefront_frame_capacity{0u};
    bool include_pi{false};
    bool include_curves{false};
    std::optional<UsdCurveUvPair> curve_uv_pair;
    bool include_volumes{false};
    std::uint32_t volume_grid_max_dim{512u}; // 0 preserves the original axis-aligned lattice.
    bool enable_ptex{false};
    bool enable_displacement{false};
    int subdiv_level{-1};
    bool adaptive_subdivision{};
    bool adaptive_offscreen{};
    float subdivision_pixel_error{0.25f};
    bool explicit_subdivision{};
    bool explicit_displacement{};
    bool flat_cage{false};
    bool merge_static_meshes{true};
    std::optional<bool> share_identical_meshes;
    bool load_payloads{true};
    bool use_light_tree{true};
    bool inspect_prims{false};
    bool load_only{false};
    std::filesystem::path inspect_ptex_path;
    LuisaTextureMipMode mip_mode{LuisaTextureMipMode::mip0};
    bool sample_scaled_differentials{false};
    SecondaryFootprint secondary_footprint{SecondaryFootprint::ray_cone};
    std::uint32_t ptex_max_aniso{8u};
    bool legacy_ptex_lod{false};
    std::string film_tile{"auto"};
    std::uint32_t vt_tile_size{64u};
    bool vt_preflight{false};
    PixelFilter pixel_filter{PixelFilter::blackman_harris};
    float filter_width{1.5f};
    float filter_sigma{0.5f};
    SamplerKind sampler{SamplerKind::tabulated_sobol};
    bool albedo_only{false};
    bool raw_ptex_only{false};
    std::filesystem::path verify_ptex_parity_dir;
    std::filesystem::path dump_lod_dir;
    std::string curves_elements;
    std::string instancers_elements;
    float pi_cull_frustum_margin_deg{-1.0f};
    bool pi_spatial_batch{true};
    std::uint64_t pi_bake_max_tris_per_pi{2'000'000ull};
    std::uint32_t pi_bake_max_tris_per_instance{128u};
    std::uint32_t pi_patch_target_tris{250'000u};
    std::uint64_t pi_nested_proto_bake_max_tris{8'000'000ull};
    bool pi_nested_fit_budget{false};
    std::uint64_t pi_max_instances_per_pi{0ull};
    bool lossless_pi_partition{false};
    std::uint64_t pi_partition_threshold{50'000ull};
    std::uint32_t pi_partition_max_cells{256u};
    std::uint32_t pi_partition_max_insts_per_cell{393'216u};
    std::uint32_t pi_partition_page_records{};
    std::uint32_t pi_partition_slots{12u};
    std::string ooc_storage{"auto"};
    std::filesystem::path ooc_disk_dir;
    std::filesystem::path reconcile_json;
    std::filesystem::path verify_reconcile_json;
    std::string dump_material;
    std::string no_shadow_elements;
    std::string caustics_casters;
    std::string caustics_receivers;
    std::string caustics_lights;
    std::string photon_only_lights;
    std::string disable_lights;
    UsdMaterialPurpose material_purpose{UsdMaterialPurpose::all};
    bool default_light_camera_visibility{true};
    bool fit_camera_window{false};
    bool use_authored_camera_model{false};
    std::optional<double> time_code;
    std::optional<std::string> frame_range;
    std::filesystem::path anim_out_dir;
    bool anim_save_exr{false};
    bool enable_depth_of_field{true};
    bool explicit_depth_of_field{false};
    bool strict{false};
    psycles::contract::ImageColorSpace exr_color_space{psycles::contract::ImageColorSpace::linear};
    bool multiply_baked_occlusion{false};
    psycles::compiler::OpenPbrThinScattering open_pbr_thin_scattering{
        psycles::compiler::OpenPbrThinScattering::multi};
    CausticsMethod caustics_method{CausticsMethod::mnee};
    IntegratorConfig integrator_config{};
    SppmConfig sppm{};
    std::uint32_t nee_ris_candidates{0u};
    bool nee_ris_adaptive{true};
    bool sppm_pass{};
    bool sppm_volume_pass{};
    bool save_light_aovs{false};
    std::optional<Vec3f> debug_material_color;
    std::string debug_material_match;
    std::optional<CropRect> crop;
    float exposure_stops{0.0f};
    bool apply_tonemap{false};
    std::filesystem::path out_exr;
    std::filesystem::path out_png;
    std::filesystem::path out_aces_png;
    std::filesystem::path out_ppm;
    std::filesystem::path save_aovs_dir;
    bool depth_pass{};
};

void print_usage(const char *argv0) {
    std::cout
        << "Usage: " << argv0 << " --usd <file.usd|usda|usdc> [options]\n"
        << "  --backend <vk|dx|hip|fallback|simd>   (default: vk)\n"
        << psycles::examples::device_help
        << "  --scheduler <wavefront-staged|megakernel|...>\n"
        << "  --camera <name_or_path>\n"
        << "  --camera-fit <horizontal|fit>  Match width (default) or retain the entire USD camera gate\n"
        << "  --camera-model <standard|authored>  Use authored lens or distortion (default standard)\n"
        << "  --frame <time-code>                   (default: authored default or earliest)\n"
        << "  --frame-range <start:end[:step]|auto[:step]>  Render sequence in one loaded scene\n"
        << "  --anim-out-dir <dir>                  Output directory for --frame-range frames\n"
        << "  --anim-save-exr                       Also save frame_XXXX.exr in --anim-out-dir\n"
        << "  --exr-color-space <linear|srgb|acescg>  Untagged EXR color maps (default: linear)\n"
        << "  --disable-depth-of-field --enable-depth-of-field --multiply-baked-occlusion --strict\n"
        << "  --material-purpose <all|preview|full>  (default: all)\n"
        << "  --openpbr-thin-scatter <multi|single|cycles>  Thin dielectric energy (default multi)\n"
        << "  --light-camera-default <visible|hidden>  Unmarked finite analytic lights (default: visible)\n"
        << "  --next-camera <name_or_path> <new_output_dir> (repeatable, reuses the compiled scene)\n"
        << "  --element <name[,name...]>\n"
        << "  --width <px> --height <px>            (default: 1024x429)\n"
        << "  --crop <x,y,w,h>\n"
        << "  --spp <n> --seed <n> --max-bounces <n>\n"
        << "  --progress-spp <n>       Report cumulative progress every n samples\n"
        << "  --checkpoint             Write partial EXRs under sppN/ next to --out-exr\n"
        << "  --volume-bounces <n> --filter-glossy <f> --sample-clamp-indirect <f>\n"
        << "  --spectral-mode <none|hero4|xyz3>    (default: none)\n"
        << "  --no-reflective-caustics --no-refractive-caustics\n"
        << "  --texture-limit <px>                  (default: 2048, 0=unlimited)\n"
        << "  --vt-budget-mb <auto|n> --ooc-budget-mb <n> --ooc-storage <auto|disk|memory> --ooc-disk-dir <dir>\n"
        << "  --vt-compression <off|bc7|bc>  bc7 compresses bytes, bc also packs native EXR pages on demand. Ptex stays exact.\n"
        << "  --vt-pack <file>           Cache regular and native EXR pages in <file> and immutable .part-N files\n"
        << "  --vt-exr-ram-mb <n> --vt-exr-pack <file> --vt-exr-pack-mb <n>\n"
        << "  --vt-exr-warm <exact-pack>    Pre-transcode observed pages before sampling\n"
        << "  --vt-exr-bc <range-catalog>   Opt into lossy BC for range-checked native EXRs\n"
        << "  --vt-host-cache-mb <auto|n>  Decoded host cache including native EXR pages (0 preloads regular images)\n"
        << "  --vt-copy-queue <off|direct|staged|staged_shader>  Upload queue mode (default off)\n"
        << "  --lossless-pi-partition --pi-partition-threshold <n> --pi-partition-max-cells <n> --pi-partition-max-insts-per-cell <n> --pi-partition-page-records <n> --pi-partition-slots <n>\n"
        << "  --load-only  Import and report geometry before device creation\n"
        << "  --reconcile-json <path> --verify-reconcile <path>\n"
        << "  --wavefront-frame-capacity <auto|n>\n"
        << "  --mip-mode <mip0|isotropic|anisotropic> --ptex-max-aniso <n> --legacy-ptex-lod\n"
        << "  --texture-footprint <pixel|sample>  Camera differentials for mip filtering (default: pixel)\n"
        << "  --secondary-footprint <cone|projected>  Texture filtering after scattering (default: cone)\n"
        << "  --film-tile auto|off|WIDTHxHEIGHT\n"
        << "  --vt-tile-size <n> --vt-preflight --dump-lod-dir <dir>\n"
        << "  --pixel-filter <blackman-harris|box|center>  Default Blackman-Harris 1.5, box spans one pixel\n"
        << "  --gaussian-filter <radius> <sigma>   Edge-subtracted Gaussian in pixels\n"
        << "  --sampler <tabulated_sobol|sobol_burley|pmj02bn|independent>\n"
        << "  --box-filter  Legacy alias for --pixel-filter center\n"
        << "  --albedo-only --raw-ptex-only\n"
        << "  --verify-ptex-parity <dir>\n"
        << "  --include-pi --include-curves --include-volumes --enable-ptex\n"
        << "  --volume-grid-max-dim <n>    VDB resolution limit (default: 512, 0: native axis-aligned grid)\n"
        << "  --curve-uv-pair <u-primvar> <v-primvar>  Use scalar attributes only for missing curve st\n"
        << "  --curves-elements <csv> --instancers-elements <csv>\n"
        << "  --pi-cull-frustum-margin-deg <deg> (APPROX PointInstancer frustum culling)\n"
        << "  --no-pi-spatial-batch --pi-bake-max-tris <n> --pi-patch-target-tris <n> --pi-nested-bake-max-tris <n> --pi-nested-fit-budget --pi-max-instances-per-pi <n>\n"
        << "  --subdiv-offscreen <auto|adaptive>    outside the full gate (default: auto)\n"
        << "  --subdiv-level <auto|adaptive|0|1|2|3> --subdiv-pixel-error <px> --flat-cage\n"
        << "  --enable-displacement | --no-displacement\n"
        << "  --debug-material-match <prim-or-material-substring> --debug-material-color <r,g,b> --inspect-prims\n"
        << "  --no-merge [--share-identical-meshes | --no-share-identical-meshes]\n"
        << "  --no-payloads --no-light-tree\n"
        << "  --exposure <stops> --tonemap --no-tonemap (default: plain linear->sRGB)\n"
        << "  --no-shadow-elements <csv> --caustics-casters <csv> --caustics-receivers <csv|all>\n"
        << "  --caustics-lights <csv|all> --caustics-method <mnee|sms|sppm> --disable-lights <csv>\n"
        << "  --sppm-photons <per-iteration> --sppm-radius <world units> --sppm-stats --sppm-pass\n"
        << "  --sppm-ris-candidates <0=auto|1..128> --sppm-guiding | --no-sppm-guiding (default: on)\n"
        << "  --nee-ris-candidates <0=auto|1..64> --nee-ris-adaptive | --no-nee-ris-adaptive (default: on)\n"
        << "  --sppm-volume [--sppm-volume-radius <world units>] [--sppm-volume-pass]\n"
        << "  --photon-only-lights <csv>   Exact analytic light names or USD paths, excluded from ordinary lighting\n"
        << "  --dump-material <substr> --save-light-aovs\n"
        << "  --out-exr <path> --out-png <path> --out-aces-png <path> --out-ppm <path>\n"
        << "  --depth-pass                   Include camera Z in the linear EXR\n"
        << "  --save-aovs-dir <dir>\n";
}

[[nodiscard]] bool parse_cli(int argc, char **argv, CliArgs &args) {
    using Parse = psycles::examples::RenderDeviceOptions::Parse;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a{argv[i]};
        const auto device_arg = args.devices.parse(i, argc, argv);
        if (device_arg == Parse::invalid) return false;
        if (device_arg == Parse::handled) continue;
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
        } else if (a == "--scheduler") {
            const auto v = next_val(a);
            if (!v) return false;
            args.scheduler = *v;
        } else if (a == "--camera") {
            const auto v = next_val(a);
            if (!v) return false;
            args.camera = *v;
        } else if (a == "--camera-fit") {
            const auto v = next_val(a);
            if (!v || (*v != "horizontal" && *v != "fit")) {
                std::cerr << "Expected horizontal or fit for --camera-fit\n";
                return false;
            }
            args.fit_camera_window = *v == "fit";
        } else if (a == "--camera-model") {
            const auto v = next_val(a);
            if (!v || (*v != "standard" && *v != "authored")) {
                std::cerr << "Expected standard or authored for --camera-model\n";
                return false;
            }
            args.use_authored_camera_model = *v == "authored";
        } else if (a == "--frame") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            char *end = nullptr;
            const auto frame = std::strtod(v->c_str(), &end);
            if (end != v->c_str() + v->size() || !std::isfinite(frame)) {
                std::cerr << "Invalid USD frame " << *v << '\n';
                return false;
            }
            args.time_code = frame;
        } else if (a == "--frame-range") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            args.frame_range = *v;
        } else if (a == "--anim-out-dir") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            args.anim_out_dir = *v;
        } else if (a == "--anim-save-exr") {
            args.anim_save_exr = true;
        } else if (a == "--disable-depth-of-field") {
            args.enable_depth_of_field = false;
            args.explicit_depth_of_field = true;
        } else if (a == "--enable-depth-of-field") {
            args.enable_depth_of_field = true;
            args.explicit_depth_of_field = true;
        } else if (a == "--strict") {
            args.strict = true;
        } else if (a == "--multiply-baked-occlusion") {
            args.multiply_baked_occlusion = true;
        } else if (a == "--exr-color-space") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "linear") args.exr_color_space = ImageColorSpace::linear;
            else if (*v == "srgb") args.exr_color_space = ImageColorSpace::srgb;
            else if (*v == "acescg") args.exr_color_space = ImageColorSpace::acescg;
            else {
                std::cerr << "Expected linear, srgb or acescg for --exr-color-space\n";
                return false;
            }
        } else if (a == "--openpbr-thin-scatter") {
            using Mode = psycles::compiler::OpenPbrThinScattering;
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "multi") args.open_pbr_thin_scattering = Mode::multi;
            else if (*v == "single") args.open_pbr_thin_scattering = Mode::single;
            else if (*v == "cycles") args.open_pbr_thin_scattering = Mode::cycles;
            else {
                std::cerr << "Expected multi, single or cycles for --openpbr-thin-scatter\n";
                return false;
            }
        } else if (a == "--material-purpose") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "all") args.material_purpose = UsdMaterialPurpose::all;
            else if (*v == "preview") args.material_purpose = UsdMaterialPurpose::preview;
            else if (*v == "full") args.material_purpose = UsdMaterialPurpose::full;
            else {
                std::cerr << "Expected all, preview or full for --material-purpose\n";
                return false;
            }
        } else if (a == "--light-camera-default") {
            const auto v = next_val(a);
            if (!v || (*v != "visible" && *v != "hidden")) {
                std::cerr << "Expected visible or hidden for --light-camera-default\n";
                return false;
            }
            args.default_light_camera_visibility = *v == "visible";
        } else if (a == "--next-camera") {
            const auto name = next_val(a);
            const auto directory = next_val(a);
            if (!name || !directory || name->empty() || directory->empty() ||
                name->starts_with("--") || directory->starts_with("--")) return false;
            args.additional_views.push_back({*name, *directory});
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
        } else if (a == "--progress-spp") {
            const auto v = next_val(a);
            if (!v) return false;
            const auto count = std::stoull(*v);
            if (count == 0u || count > UINT32_MAX) return false;
            args.progress_spp = static_cast<std::uint32_t>(count);
        } else if (a == "--checkpoint") {
            args.checkpoint = true;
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
        } else if (a == "--volume-bounces") {
            const auto v = next_val(a);
            if (!v) return false;
            args.volume_bounces = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--filter-glossy") {
            const auto v = next_val(a);
            if (!v) return false;
            args.filter_glossy = std::stof(*v);
        } else if (a == "--sample-clamp-indirect") {
            const auto v = next_val(a);
            if (!v) return false;
            args.sample_clamp_indirect = std::stof(*v);
        } else if (a == "--spectral-mode" || a.starts_with("--spectral-mode=")) {
            const auto mode = a == "--spectral-mode" ? next_val(a) :
                std::optional<std::string>{a.substr(std::string_view{"--spectral-mode="}.size())};
            if (!mode) return false;
            if (*mode == "none") args.spectral_mode = SpectralMode::none;
            else if (*mode == "hero4") args.spectral_mode = SpectralMode::hero4;
            else if (*mode == "xyz3") args.spectral_mode = SpectralMode::xyz3;
            else {
                std::cerr << "ERROR: --spectral-mode must be none, hero4 or xyz3\n";
                return false;
            }
        } else if (a == "--no-reflective-caustics") {
            args.reflective_caustics = false;
        } else if (a == "--no-refractive-caustics") {
            args.refractive_caustics = false;
        } else if (a == "--texture-limit") {
            const auto v = next_val(a);
            if (!v) return false;
            args.texture_limit = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--vt-budget-mb") {
            const auto v = next_val(a);
            if (!v) return false;
            args.vt_auto = *v == "auto";
            args.vt_budget_mb = args.vt_auto ? 0ull : std::stoull(*v);
            if (args.vt_budget_mb > (UINT64_MAX >> 20u)) {
                std::cerr << "Invalid --vt-budget-mb\n";
                return false;
            }
        } else if (a == "--vt-copy-queue") {
            const auto v = next_val(a);
            if (!v) return false;
            using Mode = LuisaVirtualTextureCopyQueueMode;
            bool found = false;
            for (auto mode : {Mode::off, Mode::direct, Mode::staged, Mode::staged_shader}) {
                if (*v == luisa_virtual_texture_copy_queue_mode_name(mode)) {
                    args.vt_copy_queue = mode;
                    found = true;
                    break;
                }
            }
            if (!found) {
                std::cerr << "Invalid --vt-copy-queue (expected off|direct|staged|staged_shader)\n";
                return false;
            }
        } else if (a == "--vt-compression") {
            const auto v = next_val(a);
            if (!v) return false;
            args.vt_adaptive_bc = *v == "bc";
            if (*v == "off") args.vt_compression = LuisaVirtualTextureCompressionMode::off;
            else if (*v == "bc7" || args.vt_adaptive_bc) args.vt_compression = LuisaVirtualTextureCompressionMode::bc7;
            else {
                std::cerr << "Invalid --vt-compression (expected off|bc7|bc)\n";
                return false;
            }
        } else if (a == "--vt-exr-ram-mb" || a == "--vt-exr-pack-mb" || a == "--vt-host-cache-mb") {
            const auto v = next_val(a);
            if (!v) return false;
            if (a == "--vt-host-cache-mb" && *v == "auto") {
                args.vt_host_bytes = LuisaVirtualTextureCacheOptions::automatic_host_budget;
                continue;
            }
            std::uint64_t mb{};
            const auto *end = v->data() + v->size();
            const auto [ptr, ec] = std::from_chars(v->data(), end, mb);
            if (ec != std::errc{} || ptr != end || mb > (UINT64_MAX >> 20u)) {
                std::cerr << "Expected nonnegative MiB for " << a << "\n";
                return false;
            }
            if (a == "--vt-host-cache-mb") args.vt_host_bytes = mb << 20u;
            else if (a == "--vt-exr-ram-mb") args.vt_native_bytes = mb << 20u;
            else args.vt_pack_bytes = mb << 20u;
        } else if (a == "--vt-exr-warm") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            args.vt_warm_file = *v;
        } else if (a == "--vt-pack" || a == "--vt-exr-pack" || a == "--vt-exr-bc") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            if (a == "--vt-exr-bc") {
                args.vt_bc_catalog = *v;
            } else {
                args.vt_pack_regular = a == "--vt-pack";
                args.vt_native_file = *v;
            }
        } else if (a == "--film-tile") {
            const auto v = next_val(a);
            if (!v) return false;
            args.film_tile = *v;
        } else if (a == "--vt-tile-size") {
            const auto v = next_val(a);
            if (!v) return false;
            args.vt_tile_size = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--texture-footprint") {
            const auto v = next_val(a);
            if (!v || (*v != "pixel" && *v != "sample")) {
                std::cerr << "Expected pixel or sample for --texture-footprint\n";
                return false;
            }
            args.sample_scaled_differentials = *v == "sample";
        } else if (a == "--secondary-footprint") {
            const auto v = next_val(a);
            if (!v || (*v != "cone" && *v != "projected")) {
                std::cerr << "Expected cone or projected for --secondary-footprint\n";
                return false;
            }
            args.secondary_footprint = *v == "projected" ? SecondaryFootprint::projected
                                                          : SecondaryFootprint::ray_cone;
        } else if (a == "--mip-mode") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "mip0") {
                args.mip_mode = LuisaTextureMipMode::mip0;
            } else if (*v == "isotropic") {
                args.mip_mode = LuisaTextureMipMode::isotropic;
            } else if (*v == "anisotropic" || *v == "aniso") {
                args.mip_mode = LuisaTextureMipMode::anisotropic;
            } else {
                std::cerr << "Invalid --mip-mode (expected mip0|isotropic|anisotropic): "
                          << *v << '\n';
                return false;
            }
        } else if (a == "--ptex-max-aniso") {
            const auto v = next_val(a);
            if (!v) return false;
            args.ptex_max_aniso = std::max(1u, static_cast<std::uint32_t>(std::stoul(*v)));
        } else if (a == "--legacy-ptex-lod") {
            args.legacy_ptex_lod = true;
        } else if (a == "--dump-lod-dir") {
            const auto v = next_val(a);
            if (!v) return false;
            args.dump_lod_dir = *v;
        } else if (a == "--vt-preflight") {
            args.vt_preflight = true;
        } else if (a == "--sampler") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "tabulated_sobol") args.sampler = SamplerKind::tabulated_sobol;
            else if (*v == "sobol_burley") args.sampler = SamplerKind::sobol_burley;
            else if (*v == "pmj02bn") args.sampler = SamplerKind::pmj02bn;
            else if (*v == "independent") args.sampler = SamplerKind::independent;
            else {
                std::cerr << "Unknown sampler " << *v << '\n';
                return false;
            }
        } else if (a == "--gaussian-filter") {
            const auto read_positive = [&](float &x) {
                const auto v = next_val(a);
                if (!v) return false;
                const auto *end = v->data() + v->size();
                const auto [ptr, ec] = std::from_chars(v->data(), end, x);
                return ec == std::errc{} && ptr == end && std::isfinite(x) && x > 0.f;
            };
            if (!read_positive(args.filter_width) || !read_positive(args.filter_sigma)) {
                std::cerr << "--gaussian-filter requires positive finite radius and sigma\n";
                return false;
            }
            args.pixel_filter = PixelFilter::edge_subtracted_gaussian;
        } else if (a == "--box-filter" || a == "--pixel-filter") {
            // Keep the old near-point filter for deterministic center-ray diagnostics.
            const auto v = a == "--box-filter" ? std::optional<std::string>{"center"} : next_val(a);
            if (!v) return false;
            if (*v == "center" || *v == "box") {
                args.pixel_filter = PixelFilter::box;
                args.filter_width = *v == "center" ? 1.0e-5f : 1.0f;
            } else if (*v == "blackman-harris") {
                args.pixel_filter = PixelFilter::blackman_harris;
                args.filter_width = 1.5f;
            } else {
                std::cerr << "Expected blackman-harris, box or center for --pixel-filter\n";
                return false;
            }
        } else if (a == "--albedo-only") {
            args.albedo_only = true;
        } else if (a == "--raw-ptex-only") {
            args.raw_ptex_only = true;
        } else if (a == "--verify-ptex-parity") {
            const auto v = next_val(a);
            if (!v) return false;
            args.verify_ptex_parity_dir = *v;
        } else if (a == "--ooc-budget-mb") {
            const auto v = next_val(a);
            if (!v) return false;
            args.ooc_budget_mb = std::stoull(*v);
        } else if (a == "--ooc-storage") {
            const auto v = next_val(a);
            if (!v) return false;
            args.ooc_storage = *v;
        } else if (a == "--ooc-disk-dir") {
            const auto v = next_val(a);
            if (!v) return false;
            args.ooc_disk_dir = *v;
        } else if (a == "--wavefront-frame-capacity") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "auto") {
                args.wavefront_frame_capacity = 0u;
                continue;
            }
            const auto cap = std::stoull(*v);
            if (cap == 0u || cap > std::numeric_limits<std::uint32_t>::max()) {
                std::cerr << "Invalid --wavefront-frame-capacity: " << *v << '\n';
                return false;
            }
            args.wavefront_frame_capacity =
                std::max<std::uint32_t>(4096u, static_cast<std::uint32_t>(cap));
        } else if (a == "--include-pi") {
            args.include_pi = true;
        } else if (a == "--include-curves") {
            args.include_curves = true;
        } else if (a == "--curve-uv-pair") {
            const auto u = next_val(a);
            const auto v = next_val(a);
            if (!u || !v || u->empty() || v->empty() ||
                u->starts_with("--") || v->starts_with("--")) {
                std::cerr << "Expected two primvar names for --curve-uv-pair\n";
                return false;
            }
            args.curve_uv_pair = UsdCurveUvPair{*u, *v};
        } else if (a == "--include-volumes") {
            args.include_volumes = true;
        } else if (a == "--volume-grid-max-dim") {
            const auto v = next_val(a);
            if (!v || v->empty() || v->find_first_not_of("0123456789") != std::string::npos) return false;
            const auto dim = std::stoull(*v);
            if (dim > UINT32_MAX || (dim != 0u && dim < 8u)) return false;
            args.volume_grid_max_dim = static_cast<std::uint32_t>(dim);
        } else if (a == "--enable-ptex") {
            args.enable_ptex = true;
        } else if (a == "--enable-displacement" || a == "--no-displacement") {
            args.enable_displacement = a == "--enable-displacement";
            args.explicit_displacement = true;
        } else if (a == "--subdiv-level") {
            args.explicit_subdivision = true;
            const auto v = next_val(a);
            if (!v) return false;
            args.adaptive_subdivision = *v == "adaptive";
            args.subdiv_level = (*v == "auto" || args.adaptive_subdivision) ? -1 : std::stoi(*v);
        } else if (a == "--subdiv-offscreen") {
            const auto v = next_val(a);
            if (!v || (*v != "adaptive" && *v != "auto")) {
                std::cerr << "Expected auto or adaptive for --subdiv-offscreen\n";
                return false;
            }
            args.adaptive_offscreen = *v == "adaptive";
        } else if (a == "--subdiv-pixel-error") {
            const auto v = next_val(a);
            if (!v) return false;
            args.subdivision_pixel_error = std::stof(*v);
            if (!(std::isfinite(args.subdivision_pixel_error) && args.subdivision_pixel_error > 0.f)) {
                std::cerr << "Expected a finite positive --subdiv-pixel-error\n";
                return false;
            }
        } else if (a == "--flat-cage") {
            args.flat_cage = true;
        } else if (a == "--curves-elements") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.curves_elements.empty()) args.curves_elements.push_back(',');
            args.curves_elements.append(*v);
        } else if (a == "--instancers-elements") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.instancers_elements.empty()) args.instancers_elements.push_back(',');
            args.instancers_elements.append(*v);
        } else if (a == "--pi-cull-frustum-margin-deg") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_cull_frustum_margin_deg = std::stof(*v);
        } else if (a == "--no-pi-spatial-batch") {
            args.pi_spatial_batch = false;
        } else if (a == "--pi-bake-max-tris") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_bake_max_tris_per_pi = std::stoull(*v);
        } else if (a == "--pi-patch-target-tris") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_patch_target_tris = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--pi-nested-bake-max-tris") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_nested_proto_bake_max_tris = std::stoull(*v);
        } else if (a == "--pi-nested-fit-budget") {
            args.pi_nested_fit_budget = true;
        } else if (a == "--pi-max-instances-per-pi") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_max_instances_per_pi = std::stoull(*v);
        } else if (a == "--lossless-pi-partition") {
            args.lossless_pi_partition = true;
        } else if (a == "--pi-partition-threshold") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_partition_threshold = std::stoull(*v);
        } else if (a == "--pi-partition-max-cells") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_partition_max_cells = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--pi-partition-max-insts-per-cell") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_partition_max_insts_per_cell = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--pi-partition-page-records") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_partition_page_records = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--pi-partition-slots") {
            const auto v = next_val(a);
            if (!v) return false;
            args.pi_partition_slots = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--reconcile-json") {
            const auto v = next_val(a);
            if (!v) return false;
            args.reconcile_json = *v;
        } else if (a == "--verify-reconcile") {
            const auto v = next_val(a);
            if (!v) return false;
            args.verify_reconcile_json = *v;
        } else if (a == "--load-only") {
            args.load_only = true;
        } else if (a == "--inspect-prims") {
            args.inspect_prims = true;
        } else if (a == "--inspect-ptex") {
            const auto v = next_val(a);
            if (!v) return false;
            args.inspect_ptex_path = *v;
        } else if (a == "--debug-material-match") {
            const auto v = next_val(a);
            if (!v) return false;
            args.debug_material_match = *v;
        } else if (a == "--debug-material-color" || a == "--debug-foliage-color") {
            const auto v = next_val(a);
            if (!v) return false;
            std::array<float, 3u> rgb{};
            std::istringstream iss{*v};
            std::string tok;
            std::size_t idx = 0u;
            while (std::getline(iss, tok, ',') && idx < 3u) {
                rgb[idx++] = std::stof(tok);
            }
            if (idx != 3u) {
                std::cerr << "Invalid " << a << " (expected r,g,b): " << *v << '\n';
                return false;
            }
            args.debug_material_color = Vec3f{rgb[0], rgb[1], rgb[2]};
        } else if (a == "--crop") {
            const auto v = next_val(a);
            if (!v) return false;
            std::array<std::uint32_t, 4u> rect{};
            std::istringstream iss{*v};
            std::string tok;
            std::size_t idx = 0u;
            while (std::getline(iss, tok, ',') && idx < 4u) {
                rect[idx++] = static_cast<std::uint32_t>(std::stoul(tok));
            }
            if (idx != 4u || rect[2] == 0u || rect[3] == 0u) {
                std::cerr << "Invalid --crop (expected x,y,w,h with w,h>0): " << *v << '\n';
                return false;
            }
            args.crop = CropRect{.x = rect[0], .y = rect[1], .w = rect[2], .h = rect[3]};
        } else if (a == "--depth-pass") {
            args.depth_pass = true;
        } else if (a == "--save-aovs-dir") {
            const auto v = next_val(a);
            if (!v) return false;
            args.save_aovs_dir = *v;
        } else if (a == "--save-light-aovs") {
            args.save_light_aovs = true;
        } else if (a == "--dump-material") {
            const auto v = next_val(a);
            if (!v) return false;
            args.dump_material = *v;
        } else if (a == "--no-shadow-elements") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.no_shadow_elements.empty()) args.no_shadow_elements.push_back(',');
            args.no_shadow_elements.append(*v);
        } else if (a == "--caustics-casters") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.caustics_casters.empty()) args.caustics_casters.push_back(',');
            args.caustics_casters.append(*v);
        } else if (a == "--caustics-receivers") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.caustics_receivers.empty()) args.caustics_receivers.push_back(',');
            args.caustics_receivers.append(*v);
        } else if (a == "--caustics-lights") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.caustics_lights.empty()) args.caustics_lights.push_back(',');
            args.caustics_lights.append(*v);
        } else if (a == "--photon-only-lights") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            if (!args.photon_only_lights.empty()) args.photon_only_lights.push_back(',');
            args.photon_only_lights.append(*v);
        } else if (a == "--caustics-method") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "mnee") {
                args.caustics_method = CausticsMethod::mnee;
            } else if (*v == "sms") {
                args.caustics_method = CausticsMethod::sms;
            } else if (*v == "sppm") {
                args.caustics_method = CausticsMethod::sppm;
            } else {
                std::cerr << "Invalid --caustics-method (expected mnee|sms|sppm): " << *v << '\n';
                return false;
            }
        } else if (a == "--integrator") {
            const auto v = next_val(a);
            if (!v || v->empty()) return false;
            auto &cfg = args.integrator_config;
            cfg.plugin_name.clear();
            if (*v == "cycles_path" || *v == "path") {
                cfg.kind = IntegratorKind::cycles_path;
            } else if (*v == "direct_lighting" || *v == "direct") {
                cfg.kind = IntegratorKind::direct_lighting;
            } else if (*v == "debug_albedo" || *v == "albedo") {
                cfg.kind = IntegratorKind::debug_albedo;
            } else if (*v == "debug_normal" || *v == "normal") {
                cfg.kind = IntegratorKind::debug_normal;
            } else if (*v == "debug_ao" || *v == "ao") {
                cfg.kind = IntegratorKind::debug_ao;
            } else if (*v == "bdpt") {
                cfg.kind = IntegratorKind::bdpt;
            } else if (*v == "pssmlt") {
                cfg.kind = IntegratorKind::pssmlt;
            } else if (*v == "mmlt") {
                cfg.kind = IntegratorKind::mmlt;
            } else if (*v == "veach_mlt" || *v == "veach") {
                cfg.kind = IntegratorKind::veach_mlt;
            } else if (*v == "gdpt" || *v == "gradient_domain") {
                cfg.kind = IntegratorKind::gdpt;
            } else if (*v == "restir_pt" || *v == "restir") {
                cfg.kind = IntegratorKind::restir_pt;
            } else if (*v == "nrc" || *v == "neural_radiance_cache") {
                cfg.kind = IntegratorKind::nrc;
            } else {
                cfg.kind = IntegratorKind::custom;
                cfg.plugin_name = std::string{*v};
            }
        } else if (a == "--nrc-lr") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.nrc_learning_rate = std::max(1.0e-5f, std::stof(std::string{*v}));
        } else if (a == "--nrc-ema") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.nrc_ema_decay = std::clamp(std::stof(std::string{*v}), 0.0f, 0.9999f);
        } else if (a == "--nrc-area-spread") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.nrc_area_spread_threshold = std::max(0.0f, std::stof(std::string{*v}));
        } else if (a == "--nrc-batch-size") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.nrc_train_batch_size;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end || dst == 0u) return false;
        } else if (a == "--nrc-train-steps") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.nrc_train_steps_per_pass;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
        } else if (a == "--nrc-warmup-steps") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.nrc_warmup_steps;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
        } else if (a == "--nrc-hash-log2") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.nrc_hash_table_log2;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
            dst = std::clamp(dst, 10u, 18u);
        } else if (a == "--nrc-self-training") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.nrc_self_training = (*v == "1" || *v == "true" || *v == "on");
        } else if (a == "--nrc-persist") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.nrc_persist_weights = (*v == "1" || *v == "true" || *v == "on");
        } else if (a == "--nrc-mode") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "nrc" || *v == "standard") {
                args.integrator_config.nrc_mode = 0u;
            } else if (*v == "cache" || *v == "cache_vis") {
                args.integrator_config.nrc_mode = 1u;
            } else if (*v == "path" || *v == "path_only") {
                args.integrator_config.nrc_mode = 2u;
            } else {
                std::cerr << "Invalid --nrc-mode (expected nrc|cache_vis|path_only): " << *v << '\n';
                return false;
            }
        } else if (a == "--restir-spatial-rounds") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.restir_spatial_rounds;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
        } else if (a == "--restir-spatial-neighbors") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.restir_spatial_neighbors;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end || dst == 0u) return false;
        } else if (a == "--restir-spatial-radius") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.restir_spatial_radius = std::max(1.0f, std::stof(std::string{*v}));
        } else if (a == "--restir-m-cap") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &dst = args.integrator_config.restir_m_cap;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, dst);
            if (parsed.ec != std::errc{} || parsed.ptr != end || dst == 0u) return false;
        } else if (a == "--restir-temporal") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.restir_temporal_reuse = (*v == "1" || *v == "true" || *v == "on");
        } else if (a == "--restir-roughness-threshold") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.restir_roughness_threshold = std::clamp(std::stof(std::string{*v}), 0.0f, 1.0f);
        } else if (a == "--restir-min-distance") {
            const auto v = next_val(a);
            if (!v) return false;
            args.integrator_config.restir_min_distance = std::max(0.0f, std::stof(std::string{*v}));
        } else if (a == "--gdpt-reconstruct") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "l2" || *v == "L2") {
                args.integrator_config.gdpt_reconstruct_mode = 0u;
            } else if (*v == "l1" || *v == "L1") {
                args.integrator_config.gdpt_reconstruct_mode = 1u;
            } else if (*v == "primal") {
                args.integrator_config.gdpt_reconstruct_mode = 2u;
            } else if (*v == "gx" || *v == "Gx") {
                args.integrator_config.gdpt_reconstruct_mode = 3u;
            } else if (*v == "gy" || *v == "Gy") {
                args.integrator_config.gdpt_reconstruct_mode = 4u;
            } else {
                std::cerr << "Invalid --gdpt-reconstruct (expected l2|l1|primal|gx|gy): " << *v << '\n';
                return false;
            }
        } else if (a == "--gdpt-roughness-threshold") {
            const auto v = next_val(a);
            if (!v) return false;
            const std::string s{*v};
            char *end_ptr = nullptr;
            const float val = std::strtof(s.c_str(), &end_ptr);
            if (s.empty() || end_ptr != s.c_str() + s.size() || val < 0.0f || val > 1.0f) {
                std::cerr << "Invalid --gdpt-roughness-threshold (expected [0,1]): " << *v << '\n';
                return false;
            }
            args.integrator_config.gdpt_roughness_threshold = val;
        } else if (a == "--gdpt-min-distance") {
            const auto v = next_val(a);
            if (!v) return false;
            const std::string s{*v};
            char *end_ptr = nullptr;
            const float val = std::strtof(s.c_str(), &end_ptr);
            if (s.empty() || end_ptr != s.c_str() + s.size() || val < 0.0f) {
                std::cerr << "Invalid --gdpt-min-distance (expected >= 0): " << *v << '\n';
                return false;
            }
            args.integrator_config.gdpt_min_distance = val;
        } else if (a == "--gdpt-alpha") {
            const auto v = next_val(a);
            if (!v) return false;
            const std::string s{*v};
            char *end_ptr = nullptr;
            const float val = std::strtof(s.c_str(), &end_ptr);
            if (s.empty() || end_ptr != s.c_str() + s.size() || !(val > 0.0f)) {
                std::cerr << "Invalid --gdpt-alpha (expected > 0): " << *v << '\n';
                return false;
            }
            args.integrator_config.gdpt_alpha = val;
        } else if (a == "--gdpt-reconstruct-iters") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &iters = args.integrator_config.gdpt_reconstruct_iters;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, iters);
            if (parsed.ec != std::errc{} || parsed.ptr != end || iters == 0u) {
                std::cerr << "Invalid --gdpt-reconstruct-iters (expected >= 1): " << *v << '\n';
                return false;
            }
        } else if (a == "--sppm-photons") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &count = args.sppm.photons_per_iteration;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, count);
            if (parsed.ec != std::errc{} || parsed.ptr != end || count == 0u ||
                count > (1u << 30u)) {
                std::cerr << "Expected a positive photon count up to 2^30\n";
                return false;
            }
        } else if (a == "--sppm-radius" || a == "--sppm-volume-radius") {
            const auto v = next_val(a);
            if (!v) return false;
            const bool volume = a == "--sppm-volume-radius";
            auto &radius = volume ? args.sppm.volume_radius : args.sppm.initial_radius;
            if (volume) args.sppm.volume = true;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, radius);
            if (parsed.ec != std::errc{} || parsed.ptr != end ||
                !(radius > 0.f && std::isfinite(radius))) {
                std::cerr << "Expected a finite positive radius for " << a << '\n';
                return false;
            }
        } else if (a == "--sppm-volume" || a == "--sppm-volume-pass") {
            args.sppm.volume = true;
            if (a == "--sppm-volume-pass") args.sppm_volume_pass = true;
        } else if (a == "--sppm-pass") {
            args.sppm_pass = true;
        } else if (a == "--sppm-stats") {
            args.sppm.statistics = true;
        } else if (a == "--sppm-ris-candidates") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &cand = args.sppm.ris_candidates;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, cand);
            if (parsed.ec != std::errc{} || parsed.ptr != end || cand > 128u) {
                std::cerr << "Expected --sppm-ris-candidates in [0, 128]\n";
                return false;
            }
        } else if (a == "--sppm-guiding" || a == "--no-sppm-guiding") {
            args.sppm.guiding = a == "--sppm-guiding";
        } else if (a == "--nee-ris-candidates") {
            const auto v = next_val(a);
            if (!v) return false;
            auto &cand = args.nee_ris_candidates;
            const auto end = v->data() + v->size();
            const auto parsed = std::from_chars(v->data(), end, cand);
            if (parsed.ec != std::errc{} || parsed.ptr != end || cand > 64u) {
                std::cerr << "Expected --nee-ris-candidates in [0, 64]\n";
                return false;
            }
        } else if (a == "--nee-ris-adaptive" || a == "--no-nee-ris-adaptive") {
            args.nee_ris_adaptive = a == "--nee-ris-adaptive";
        } else if (a == "--disable-lights") {
            const auto v = next_val(a);
            if (!v) return false;
            if (!args.disable_lights.empty()) args.disable_lights.push_back(',');
            args.disable_lights.append(*v);
        } else if (a == "--no-merge") {
            args.merge_static_meshes = false;
        } else if (a == "--share-identical-meshes" || a == "--no-share-identical-meshes") {
            const bool enabled = (a == "--share-identical-meshes");
            if (args.share_identical_meshes && *args.share_identical_meshes != enabled) {
                std::cerr << "Conflicting " << a << " option\n";
                return false;
            }
            args.share_identical_meshes = enabled;
        } else if (a == "--no-payloads") {
            args.load_payloads = false;
        } else if (a == "--no-light-tree") {
            args.use_light_tree = false;
        } else if (a == "--exposure") {
            const auto v = next_val(a);
            if (!v) return false;
            args.exposure_stops = std::stof(*v);
        } else if (a == "--tonemap") {
            args.apply_tonemap = true;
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
        } else if (a == "--out-aces-png") {
            const auto v = next_val(a);
            if (!v) return false;
            args.out_aces_png = *v;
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
    if (args.devices.backend.empty()) args.devices.backend = "vk";
    if (args.devices.list_devices) return true;
    if (args.sppm.volume &&
        (args.caustics_method != CausticsMethod::sppm || !args.include_volumes)) {
        std::cerr << "Volume caustics require --caustics-method sppm and --include-volumes\n";
        return false;
    }
    if (args.sppm_pass && args.caustics_method != CausticsMethod::sppm) {
        std::cerr << "--sppm-pass requires --caustics-method sppm\n";
        return false;
    }
    if (args.spp == 0u || (args.checkpoint && (!args.progress_spp || args.out_exr.empty()))) {
        std::cerr << "Expected positive spp. Checkpoint output requires --progress-spp and --out-exr.\n";
        return false;
    }
    if (args.width == 0u || args.height == 0u) {
        std::cerr << "USD render width and height must be positive\n";
        return false;
    }
    if (args.debug_material_color.has_value() != !args.debug_material_match.empty()) {
        std::cerr << "Specify --debug-material-match <prim-or-material-substring> together with "
                     "--debug-material-color <r,g,b> (formerly --debug-foliage-color).\n";
        return false;
    }
    if (args.usd_path.empty() && args.inspect_ptex_path.empty()) {
        print_usage(argv[0]);
        return false;
    }
    if (!args.additional_views.empty() &&
        (args.camera.empty() || args.pi_cull_frustum_margin_deg >= 0.0f || args.enable_displacement ||
         args.adaptive_subdivision || !args.verify_reconcile_json.empty() || args.inspect_prims || !args.inspect_ptex_path.empty())) {
        std::cerr << "ERROR: --next-camera needs an explicit --camera and a camera-independent "
                     "scene (no frustum culling, adaptive tessellation or displacement).\n";
        return false;
    }
    if (args.frame_range.has_value()) {
        if (args.time_code.has_value()) {
            std::cerr << "ERROR: Specify either --frame or --frame-range, not both.\n";
            return false;
        }
        if (args.anim_out_dir.empty()) {
            std::cerr << "ERROR: --frame-range requires --anim-out-dir <dir>.\n";
            return false;
        }
        if (!args.additional_views.empty() || args.pi_cull_frustum_margin_deg >= 0.0f ||
            args.enable_displacement || args.adaptive_subdivision ||
            !args.verify_reconcile_json.empty() || args.inspect_prims ||
            !args.inspect_ptex_path.empty() || args.load_only || args.checkpoint) {
            std::cerr << "ERROR: --frame-range requires a standard static-topology render "
                         "(no --next-camera, frustum culling, adaptive tessellation, displacement, inspect, --load-only, or --checkpoint).\n";
            return false;
        }
    }
    return true;
}

struct FrameRangeSpec {
    bool is_auto{false};
    double start{0.0};
    double end{0.0};
    double step{1.0};
};

[[nodiscard]] std::optional<FrameRangeSpec> parse_frame_range_spec(std::string_view spec) {
    if (spec.empty()) return std::nullopt;
    std::vector<std::string_view> parts;
    for (std::size_t pos = 0u;;) {
        const auto colon = spec.find(':', pos);
        if (colon == std::string_view::npos) {
            parts.push_back(spec.substr(pos));
            break;
        }
        parts.push_back(spec.substr(pos, colon - pos));
        pos = colon + 1u;
    }
    auto parse_num = [](std::string_view s, double &out_v) {
        if (s.empty()) return false;
        std::string tmp(s);
        char *endp = nullptr;
        const double v = std::strtod(tmp.c_str(), &endp);
        if (endp != tmp.c_str() + tmp.size() || !std::isfinite(v)) return false;
        out_v = v;
        return true;
    };
    FrameRangeSpec res;
    if (parts[0] == "auto") {
        if (parts.size() > 2u) return std::nullopt;
        res.is_auto = true;
        if (parts.size() == 2u) {
            if (!parse_num(parts[1], res.step) || res.step <= 0.0) return std::nullopt;
        }
        return res;
    }
    if (parts.size() != 2u && parts.size() != 3u) return std::nullopt;
    if (!parse_num(parts[0], res.start) || !parse_num(parts[1], res.end)) return std::nullopt;
    if (parts.size() == 3u) {
        if (!parse_num(parts[2], res.step) || res.step == 0.0) return std::nullopt;
    } else {
        res.step = (res.end >= res.start) ? 1.0 : -1.0;
    }
    if ((res.end > res.start && res.step <= 0.0) ||
        (res.end < res.start && res.step >= 0.0)) {
        return std::nullopt;
    }
    return res;
}

#ifdef PSYCLES_HAS_PTEX
struct ParityCpuTri {
    Vec3f v0{};
    Vec3f v1{};
    Vec3f v2{};
    Vec2f uv0{};
    Vec2f uv1{};
    Vec2f uv2{};
    std::uint32_t ptex_face_id{};
    std::uint8_t sub_tri{};
    std::int32_t ptex_asset_idx{-1};
};

struct ParityBvhNode {
    Vec3f bmin{1e30f, 1e30f, 1e30f};
    Vec3f bmax{-1e30f, -1e30f, -1e30f};
    std::uint32_t left{};
    std::uint32_t right{};
    std::uint32_t first_tri{};
    std::uint32_t tri_count{};
};

[[nodiscard]] bool run_ptex_parity_verification(
    const SceneSnapshot &snap,
    const CameraDesc &cam,
    const CliArgs &args,
    const PassImage *combined_pass,
    const PassImage *ng_pass) {
    if (combined_pass == nullptr || ng_pass == nullptr) {
        std::cerr << "ERROR: --verify-ptex-parity requires Combined and GeometricNormal passes.\n";
        return false;
    }
    const std::uint32_t full_w = args.width;
    const std::uint32_t full_h = args.height;
    const CropRect roi =
        args.crop.value_or(CropRect{.x = 0u, .y = 0u, .w = full_w, .h = full_h});
    const std::uint32_t out_w = combined_pass->extent.width;
    const std::uint32_t out_h = combined_pass->extent.height;
    if (out_w != roi.w || out_h != roi.h) {
        std::cerr << "ERROR: Parity image dimension mismatch.\n";
        return false;
    }

    // Collect Ptex asset paths in snapshot order.
    std::vector<std::string> ptex_paths;
    std::unordered_map<std::uint64_t, std::int32_t> img_to_ptex;
    for (const auto &[iid, img] : snap.images) {
        if ((img.source_format == "ptex" ||
             std::filesystem::path{img.source_path}.extension() == ".ptx") &&
            !img.source_path.empty()) {
            const auto idx = static_cast<std::int32_t>(ptex_paths.size());
            ptex_paths.push_back(img.source_path);
            img_to_ptex.emplace(iid.value, idx);
        }
    }
    if (ptex_paths.empty()) {
        std::cerr << "ERROR: No Ptex images in SceneSnapshot for --verify-ptex-parity.\n";
        return false;
    }

    // Map each material ID to its primary Ptex asset (if any).
    std::unordered_map<std::uint64_t, std::int32_t> mat_to_ptex;
    for (const auto &[mid, mat] : snap.materials) {
        std::int32_t found = -1;
        for (const auto &node : mat.shader.nodes()) {
            if (node.type == psycles::compiler::node_type::image_texture) {
                if (const auto pit = node.properties.find("Image");
                    pit != node.properties.end()) {
                    if (const auto *u =
                            std::get_if<std::uint64_t>(&pit->second.value)) {
                        if (const auto it = img_to_ptex.find(*u);
                            it != img_to_ptex.end()) {
                            found = it->second;
                            break;
                        }
                    }
                }
            }
        }
        mat_to_ptex.emplace(mid.value, found);
    }

    auto xform_pt = [](const Mat4f &mat, const Vec3f &p) noexcept -> Vec3f {
        const auto &m = mat.elements;
        return {
            m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
    };

    std::vector<ParityCpuTri> tris;
    for (const auto &[iid, inst] : snap.instances) {
        (void)iid;
        if (inst.hidden_in_primary_tlas) {
            continue;
        }
        const auto git = snap.geometries.find(inst.geometry);
        if (git == snap.geometries.end()) {
            continue;
        }
        const auto &mesh = git->second;
        const bool has_fid =
            mesh.triangle_ptex_face_id.size() == mesh.triangles.size();
        const bool has_fdata =
            mesh.triangle_ptex_face_data.size() == mesh.triangles.size();
        const bool has_uv =
            mesh.ptex_uv.domain == MeshAttributeDomain::corner &&
            mesh.ptex_uv.values.size() == mesh.triangles.size() * 3u;
        if ((!has_fid && !has_fdata) || !has_uv) {
            continue;
        }
        for (std::size_t t = 0u; t < mesh.triangles.size(); ++t) {
            const auto &idx = mesh.triangles[t];
            if (idx[0] >= mesh.positions.size() ||
                idx[1] >= mesh.positions.size() ||
                idx[2] >= mesh.positions.size()) {
                continue;
            }
            const std::uint32_t mslot =
                t < mesh.triangle_material_slots.size()
                    ? mesh.triangle_material_slots[t]
                    : 0u;
            std::int32_t ptex_idx = 0;
            if (mslot < mesh.material_slots.size()) {
                const auto mid = mesh.material_slots[mslot];
                if (const auto mit = mat_to_ptex.find(mid.value);
                    mit != mat_to_ptex.end()) {
                    ptex_idx = mit->second;
                }
            }
            if (ptex_idx < 0) {
                continue;
            }
            const std::uint32_t fid =
                has_fid ? mesh.triangle_ptex_face_id[t]
                        : (mesh.triangle_ptex_face_data[t] >> 1u);
            const std::uint8_t sub_tri =
                has_fdata ? static_cast<std::uint8_t>(
                                mesh.triangle_ptex_face_data[t] & 1u)
                          : static_cast<std::uint8_t>(t & 1u);
            tris.push_back(ParityCpuTri{
                .v0 = xform_pt(inst.transform, mesh.positions[idx[0]]),
                .v1 = xform_pt(inst.transform, mesh.positions[idx[1]]),
                .v2 = xform_pt(inst.transform, mesh.positions[idx[2]]),
                .uv0 = mesh.ptex_uv.values[t * 3u + 0u],
                .uv1 = mesh.ptex_uv.values[t * 3u + 1u],
                .uv2 = mesh.ptex_uv.values[t * 3u + 2u],
                .ptex_face_id = fid,
                .sub_tri = sub_tri,
                .ptex_asset_idx = ptex_idx});
        }
    }
    if (tris.empty()) {
        std::cerr << "ERROR: No Ptex-mapped triangles found for --verify-ptex-parity.\n";
        return false;
    }

    std::vector<std::uint32_t> tri_indices(tris.size());
    for (std::uint32_t i = 0u; i < tris.size(); ++i) {
        tri_indices[i] = i;
    }
    std::vector<ParityBvhNode> bvh;
    bvh.reserve(tris.size() * 2u);
    auto build_bvh = [&](auto &self, std::uint32_t begin, std::uint32_t end) -> std::uint32_t {
        const std::uint32_t node_idx = static_cast<std::uint32_t>(bvh.size());
        bvh.emplace_back();
        Vec3f bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
        Vec3f cmin{1e30f, 1e30f, 1e30f}, cmax{-1e30f, -1e30f, -1e30f};
        for (std::uint32_t i = begin; i < end; ++i) {
            const auto &tr = tris[tri_indices[i]];
            for (const Vec3f &v : {tr.v0, tr.v1, tr.v2}) {
                bmin.x = std::min(bmin.x, v.x); bmin.y = std::min(bmin.y, v.y); bmin.z = std::min(bmin.z, v.z);
                bmax.x = std::max(bmax.x, v.x); bmax.y = std::max(bmax.y, v.y); bmax.z = std::max(bmax.z, v.z);
            }
            const Vec3f c{
                (tr.v0.x + tr.v1.x + tr.v2.x) * (1.0f / 3.0f),
                (tr.v0.y + tr.v1.y + tr.v2.y) * (1.0f / 3.0f),
                (tr.v0.z + tr.v1.z + tr.v2.z) * (1.0f / 3.0f)};
            cmin.x = std::min(cmin.x, c.x); cmin.y = std::min(cmin.y, c.y); cmin.z = std::min(cmin.z, c.z);
            cmax.x = std::max(cmax.x, c.x); cmax.y = std::max(cmax.y, c.y); cmax.z = std::max(cmax.z, c.z);
        }
        bvh[node_idx].bmin = bmin;
        bvh[node_idx].bmax = bmax;
        const std::uint32_t count = end - begin;
        if (count <= 8u) {
            bvh[node_idx].first_tri = begin;
            bvh[node_idx].tri_count = count;
            return node_idx;
        }
        const float ex = cmax.x - cmin.x;
        const float ey = cmax.y - cmin.y;
        const float ez = cmax.z - cmin.z;
        const int axis = (ex >= ey && ex >= ez) ? 0 : ((ey >= ez) ? 1 : 2);
        const std::uint32_t mid = begin + count / 2u;
        std::nth_element(
            tri_indices.begin() + begin,
            tri_indices.begin() + mid,
            tri_indices.begin() + end,
            [&](std::uint32_t a, std::uint32_t b) {
                const auto &ta = tris[a];
                const auto &tb = tris[b];
                auto ca = [&](const ParityCpuTri &t) {
                    if (axis == 0) return t.v0.x + t.v1.x + t.v2.x;
                    if (axis == 1) return t.v0.y + t.v1.y + t.v2.y;
                    return t.v0.z + t.v1.z + t.v2.z;
                };
                return ca(ta) < ca(tb);
            });
        const std::uint32_t left = self(self, begin, mid);
        const std::uint32_t right = self(self, mid, end);
        bvh[node_idx].left = left;
        bvh[node_idx].right = right;
        return node_idx;
    };
    static_cast<void>(build_bvh(build_bvh, 0u, static_cast<std::uint32_t>(tri_indices.size())));

    Ptex::PtexCache *ptex_cache = Ptex::PtexCache::create(64, 512ull << 20, false);
    if (ptex_cache == nullptr) {
        std::cerr << "ERROR: Failed to create PtexCache for --verify-ptex-parity.\n";
        return false;
    }
    struct PtexCleanup {
        Ptex::PtexCache *cache;
        ~PtexCleanup() {
            if (cache != nullptr) cache->release();
        }
    } ptex_cleanup{ptex_cache};
    std::atomic<bool> ptex_open_failed{false};
    std::mutex ptex_err_mutex;
    std::string ptex_err_msg;

    const auto proj = psycles::compiler::make_cycles_camera_projection(cam, full_w, full_h);
    Mat4f c2w = cam.transform;
    for (int i = 0; i < 4; ++i) c2w.elements[8 + i] = -c2w.elements[8 + i];

    auto norm3 = [](const Vec3f &v) noexcept -> Vec3f {
        const float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
        const float inv = (l2 > 0.0f) ? (1.0f / std::sqrt(l2)) : 0.0f;
        return {v.x * inv, v.y * inv, v.z * inv};
    };
    auto len3 = [](const Vec3f &v) noexcept -> float {
        return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    };
    auto dot3 = [](const Vec3f &a, const Vec3f &b) noexcept -> float {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    };
    auto cross3 = [](const Vec3f &a, const Vec3f &b) noexcept -> Vec3f {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    };
    auto xform_persp = [](const Mat4f &m, const Vec3f &v) noexcept -> Vec3f {
        const auto &e = m.elements;
        auto drow = [&](int r) {
            return v.x * e[0 + r] + v.y * e[4 + r] + v.z * e[8 + r] + e[12 + r];
        };
        const float w = drow(3);
        if (w == 0.0f) return {};
        return {drow(0) / w, drow(1) / w, drow(2) / w};
    };
    auto xform_dir = [](const Mat4f &m, const Vec3f &v) noexcept -> Vec3f {
        const auto &e = m.elements;
        return {
            v.x * e[0] + v.y * e[4] + v.z * e[8],
            v.x * e[1] + v.y * e[5] + v.z * e[9],
            v.x * e[2] + v.y * e[6] + v.z * e[10]};
    };

    const bool apply_gamma = args.albedo_only && !args.raw_ptex_only;
    constexpr float kComposedInvGamma = 1.0f / 0.45454547f;
    auto xform_color = [&](const Vec3f &c) noexcept -> Vec3f {
        if (!apply_gamma) return c;
        return {
            std::pow(std::max(c.x, 0.0f), kComposedInvGamma),
            std::pow(std::max(c.y, 0.0f), kComposedInvGamma),
            std::pow(std::max(c.z, 0.0f), kComposedInvGamma)};
    };

    const std::size_t npix = static_cast<std::size_t>(out_w) * out_h;
    std::vector<float> ref_mipmatched_rgba(npix * 4u, 0.0f);
    std::vector<float> ref_filter_rgba(npix * 4u, 0.0f);
    std::vector<std::uint8_t> boundary_mask_rgb(npix * 3u, 0u);
    std::vector<std::uint8_t> diff_mip_rgb(npix * 3u, 0u);
    std::vector<std::uint8_t> diff_filt_rgb(npix * 3u, 0u);

    struct PixelClassInfo {
        bool valid_hit{false};
        bool pos_matched{false};
        bool is_boundary{false};
        bool is_diag{false};
        std::uint8_t sub_tri{};
        std::uint32_t mip_selected{};
    };
    std::vector<PixelClassInfo> pix_info(npix);

    auto eval_openptex_mipmatched =
        [&](Ptex::PtexTexture *tx, std::uint32_t fid, float u, float v,
            float du_dx, float dv_dx, float du_dy, float dv_dy,
            std::uint32_t &out_mip0) -> Vec3f {
        const Ptex::FaceInfo fi = tx->getFaceInfo(static_cast<int>(fid));
        const int nfaces = tx->numFaces();
        const int nch = std::max(tx->numChannels(), 1);
        const Ptex::BorderMode u_bm = tx->uBorderMode();
        const Ptex::BorderMode v_bm = tx->vBorderMode();
        auto read_px = [&](int f_i, std::uint8_t ul2, std::uint8_t vl2,
                           int x, int y, int hop, auto &self_fn) -> Vec3f {
            const int w = 1 << ul2;
            const int h = 1 << vl2;
            if (x >= 0 && x < w && y >= 0 && y < h) {
                std::array<float, 4> ch_vals{};
                tx->getPixel(f_i, x, y, ch_vals.data(), 0, std::min(nch, 4),
                             Ptex::Res(static_cast<int8_t>(ul2), static_cast<int8_t>(vl2)));
                if (nch == 1) return {ch_vals[0], ch_vals[0], ch_vals[0]};
                if (nch == 2) return {ch_vals[0], ch_vals[0], ch_vals[0]};
                return {ch_vals[0], ch_vals[1], ch_vals[2]};
            }
            if (hop >= 2) {
                return self_fn(f_i, ul2, vl2, std::clamp(x, 0, w - 1),
                               std::clamp(y, 0, h - 1), hop, self_fn);
            }
            const Ptex::FaceInfo cfi = tx->getFaceInfo(f_i);
            const bool xo = (x < 0 || x >= w);
            const bool yo = (y < 0 || y >= h);
            const bool both = xo && yo;
            auto step_e = [&](bool cx_flag) -> Vec3f {
                Ptex::EdgeId eid = Ptex::e_bottom;
                int depth = 0, self_e_l2 = 0;
                float s = 0.0f;
                if (cx_flag) {
                    self_e_l2 = static_cast<int>(vl2);
                    if (x < 0) {
                        eid = Ptex::e_left;
                        depth = -1 - x;
                        s = 1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
                    } else {
                        eid = Ptex::e_right;
                        depth = x - w;
                        s = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
                    }
                } else {
                    self_e_l2 = static_cast<int>(ul2);
                    if (y < 0) {
                        eid = Ptex::e_bottom;
                        depth = -1 - y;
                        s = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                    } else {
                        eid = Ptex::e_top;
                        depth = y - h;
                        s = 1.0f - (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                    }
                }
                int nf = cfi.adjface(eid);
                if (nf < 0 || nf >= nfaces) {
                    const auto bm =
                        (eid == Ptex::e_left || eid == Ptex::e_right) ? u_bm : v_bm;
                    if (bm == Ptex::m_black) return {0.0f, 0.0f, 0.0f};
                    int cx = x, cy = y;
                    if (bm == Ptex::m_periodic) {
                        cx = ((cx % w) + w) % w;
                        cy = ((cy % h) + h) % h;
                    } else {
                        cx = std::clamp(cx, 0, w - 1);
                        cy = std::clamp(cy, 0, h - 1);
                    }
                    return self_fn(f_i, ul2, vl2, cx, cy, hop + 1, self_fn);
                }
                const Ptex::EdgeId ae = cfi.adjedge(eid);
                Ptex::FaceInfo nfi = tx->getFaceInfo(nf);
                float s_adj = 1.0f - s;
                if (!cfi.isSubface() && nfi.isSubface()) {
                    if (s < 0.5f) {
                        s_adj = 1.0f - s * 2.0f;
                    } else {
                        const int nf2 = nfi.adjface((static_cast<int>(ae) + 3) & 3);
                        if (nf2 >= 0 && nf2 < nfaces) {
                            nf = nf2;
                            nfi = tx->getFaceInfo(nf);
                        }
                        s_adj = 1.0f - (s - 0.5f) * 2.0f;
                    }
                    self_e_l2 = std::max(0, self_e_l2 - 1);
                }
                const int nf_e_l2 = (ae == Ptex::e_bottom || ae == Ptex::e_top)
                                        ? static_cast<int>(nfi.res.ulog2)
                                        : static_cast<int>(nfi.res.vlog2);
                const int sh = std::max(0, nf_e_l2 - self_e_l2);
                const auto nul2 = static_cast<std::uint8_t>(std::clamp<int>(nfi.res.ulog2 - sh, 0, 16));
                const auto nvl2 = static_cast<std::uint8_t>(std::clamp<int>(nfi.res.vlog2 - sh, 0, 16));
                const int wn = 1 << nul2, hn = 1 << nvl2;
                const int dx = std::clamp(depth, 0, wn - 1);
                const int dy = std::clamp(depth, 0, hn - 1);
                int nx = 0, ny = 0;
                switch (ae) {
                    case Ptex::e_bottom:
                        nx = static_cast<int>(std::floor(s_adj * wn));
                        ny = dy;
                        if (!both) nx = std::clamp(nx, 0, wn - 1);
                        break;
                    case Ptex::e_right:
                        nx = wn - 1 - dx;
                        ny = static_cast<int>(std::floor(s_adj * hn));
                        if (!both) ny = std::clamp(ny, 0, hn - 1);
                        break;
                    case Ptex::e_top:
                        nx = static_cast<int>(std::floor((1.0f - s_adj) * wn));
                        ny = hn - 1 - dy;
                        if (!both) nx = std::clamp(nx, 0, wn - 1);
                        break;
                    case Ptex::e_left:
                        nx = dx;
                        ny = static_cast<int>(std::floor((1.0f - s_adj) * hn));
                        if (!both) ny = std::clamp(ny, 0, hn - 1);
                        break;
                }
                return self_fn(nf, nul2, nvl2, nx, ny, hop + 1, self_fn);
            };
            if (both) {
                const Vec3f vx = step_e(true);
                const Vec3f vy = step_e(false);
                return {0.5f * (vx.x + vy.x), 0.5f * (vx.y + vy.y), 0.5f * (vx.z + vy.z)};
            }
            return step_e(xo);
        };
        if (fi.isConstant()) {
            out_mip0 = 0u;
            return read_px(static_cast<int>(fid), 0u, 0u, 0, 0, 0, read_px);
        }
        const bool uses_mips = luisa_texture_mip_mode_uses_mipmaps(args.mip_mode);
        const std::uint32_t max_mip =
            uses_mips
                ? static_cast<std::uint32_t>(std::max<int>(fi.res.ulog2, fi.res.vlog2))
                : 0u;
        const std::uint32_t eff_aniso =
            (args.mip_mode == LuisaTextureMipMode::anisotropic)
                ? std::max(args.ptex_max_aniso, 1u)
                : 1u;
        float lod = 0.0f;
        std::uint32_t tap_count = 1u;
        float span_u = 0.0f, span_v = 0.0f;
        if (uses_mips) {
            const float bw = static_cast<float>(1 << fi.res.ulog2);
            const float bh = static_cast<float>(1 << fi.res.vlog2);
            const float tx_x = du_dx * bw, tx_y = dv_dx * bh;
            const float ty_x = du_dy * bw, ty_y = dv_dy * bh;
            if (std::isfinite(tx_x) && std::isfinite(tx_y) &&
                std::isfinite(ty_x) && std::isfinite(ty_y)) {
                const float m_uu = tx_x * tx_x + ty_x * ty_x;
                const float m_uv = tx_x * tx_y + ty_x * ty_y;
                const float m_vv = tx_y * tx_y + ty_y * ty_y;
                const float half_tr = 0.5f * (m_uu + m_vv);
                const float half_diff = 0.5f * (m_uu - m_vv);
                const float half_disc = std::sqrt(std::max(half_diff * half_diff + m_uv * m_uv, 0.0f));
                const float lambda_max = std::max(half_tr + half_disc, 0.0f);
                const float lambda_min = std::max(half_tr - half_disc, 0.0f);
                const float r_major = std::sqrt(lambda_max);
                const float r_minor = std::sqrt(lambda_min);
                const float denom_minor = std::max(r_minor, 1.0f);
                const float clamped_aniso = std::clamp(
                    r_major / std::max(denom_minor, 1.0e-12f),
                    1.0f, static_cast<float>(eff_aniso));
                const bool multi_tap =
                    (eff_aniso > 1u) && (clamped_aniso > 1.05f) && (r_major > 1.0f);
                tap_count = multi_tap
                    ? std::clamp(static_cast<std::uint32_t>(std::ceil(clamped_aniso - 1.0e-4f)),
                                 1u, eff_aniso)
                    : 1u;
                const float filter_w = (eff_aniso > 1u)
                    ? std::max(r_minor, r_major / static_cast<float>(std::max(tap_count, 1u)))
                    : r_major;
                if (filter_w > 0.0f && lambda_max > 0.0f && max_mip > 0u) {
                    lod = std::clamp(std::log2(std::max(filter_w, 1.0e-15f)),
                                     0.0f, static_cast<float>(max_mip));
                }
                if (multi_tap) {
                    const float ex = (half_diff >= 0.0f) ? (half_diff + half_disc) : m_uv;
                    const float ey = (half_diff >= 0.0f) ? m_uv : (-half_diff + half_disc);
                    const float el2 = ex * ex + ey * ey;
                    if (el2 > 1.0e-24f) {
                        const float inv_e = 1.0f / std::sqrt(el2);
                        span_u = (ex * inv_e * r_major) / bw;
                        span_v = (ey * inv_e * r_major) / bh;
                    }
                }
            }
        }
        std::uint32_t m0 = 0u, m1 = 0u;
        float frac = 0.0f;
        if (max_mip > 0u) {
            m0 = std::min(static_cast<std::uint32_t>(std::floor(lod)), max_mip);
            m1 = std::min(m0 + 1u, max_mip);
            const float f = std::clamp(lod - static_cast<float>(m0), 0.0f, 1.0f);
            if (f < 1.0e-4f || m0 == m1) {
                m1 = m0;
                frac = 0.0f;
            } else if (f > 1.0f - 1.0e-4f) {
                m0 = m1;
                frac = 0.0f;
            } else {
                frac = f;
            }
        }
        out_mip0 = m0;
        auto sample_mip_bilin = [&](std::uint32_t mip) -> Vec3f {
            const auto ul2 = static_cast<std::uint8_t>(std::max<int>(0, static_cast<int>(fi.res.ulog2) - static_cast<int>(mip)));
            const auto vl2 = static_cast<std::uint8_t>(std::max<int>(0, static_cast<int>(fi.res.vlog2) - static_cast<int>(mip)));
            const float mw_f = static_cast<float>(1 << ul2);
            const float mh_f = static_cast<float>(1 << vl2);
            auto mix3 = [](const Vec3f &a, const Vec3f &b, float t) noexcept -> Vec3f {
                return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
            };
            Vec3f acc{0.0f, 0.0f, 0.0f};
            const float taps_f = static_cast<float>(std::max(tap_count, 1u));
            for (std::uint32_t tap = 0u; tap < tap_count; ++tap) {
                const float t_off = (static_cast<float>(tap) + 0.5f) / taps_f - 0.5f;
                const float tu = std::clamp(u + t_off * span_u, 0.0f, 1.0f);
                const float tv = std::clamp(v + t_off * span_v, 0.0f, 1.0f);
                const float px = tu * mw_f - 0.5f;
                const float py = tv * mh_f - 0.5f;
                const int x0 = static_cast<int>(std::floor(px));
                const int y0 = static_cast<int>(std::floor(py));
                const float wx = px - static_cast<float>(x0);
                const float wy = py - static_cast<float>(y0);
                const Vec3f c00 = read_px(static_cast<int>(fid), ul2, vl2, x0, y0, 0, read_px);
                const Vec3f c10 = read_px(static_cast<int>(fid), ul2, vl2, x0 + 1, y0, 0, read_px);
                const Vec3f c01 = read_px(static_cast<int>(fid), ul2, vl2, x0, y0 + 1, 0, read_px);
                const Vec3f c11 = read_px(static_cast<int>(fid), ul2, vl2, x0 + 1, y0 + 1, 0, read_px);
                const Vec3f s = mix3(mix3(c00, c10, wx), mix3(c01, c11, wx), wy);
                acc.x += s.x; acc.y += s.y; acc.z += s.z;
            }
            const float inv_t = 1.0f / taps_f;
            return {acc.x * inv_t, acc.y * inv_t, acc.z * inv_t};
        };
        const Vec3f c0 = sample_mip_bilin(m0);
        if (frac <= 0.0f || m0 == m1) return c0;
        const Vec3f c1 = sample_mip_bilin(m1);
        return {c0.x + (c1.x - c0.x) * frac,
                c0.y + (c1.y - c0.y) * frac,
                c0.z + (c1.z - c0.z) * frac};
    };

    const unsigned nthreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    workers.reserve(nthreads);
    for (unsigned tid = 0u; tid < nthreads; ++tid) {
        workers.emplace_back([&, tid]() {
            std::vector<std::uint32_t> stack;
            stack.reserve(64u);
            std::int32_t cached_asset_idx = -1;
            Ptex::PtexTexture *cached_tx = nullptr;
            struct WorkerTxCleanup {
                Ptex::PtexTexture **tx;
                ~WorkerTxCleanup() {
                    if (*tx != nullptr) (*tx)->release();
                }
            } worker_tx_cleanup{&cached_tx};
            const std::uint32_t row_begin = (out_h * tid) / nthreads;
            const std::uint32_t row_end = (out_h * (tid + 1u)) / nthreads;
            for (std::uint32_t ry = row_begin; ry < row_end; ++ry) {
                const std::uint32_t py = roi.y + ry;
                const std::uint32_t cycles_y = full_h - 1u - py;
                for (std::uint32_t rx = 0u; rx < out_w; ++rx) {
                    const std::uint32_t px = roi.x + rx;
                    const std::size_t pidx = static_cast<std::size_t>(ry) * out_w + rx;
                    const Vec3f raster{
                        static_cast<float>(px) + 0.5f,
                        static_cast<float>(cycles_y) + 0.5f,
                        0.0f};
                    const Vec3f Pcam = xform_persp(proj.raster_to_camera, raster);
                    const Vec3f center = xform_dir(c2w, Pcam);
                    const Vec3f dir = norm3(center);
                    Vec3f org{c2w.elements[12], c2w.elements[13], c2w.elements[14]};
                    const Vec3f c_dx{center.x + proj.dx.x, center.y + proj.dx.y, center.z + proj.dx.z};
                    const Vec3f c_dy{center.x + proj.dy.x, center.y + proj.dy.y, center.z + proj.dy.z};
                    const Vec3f ndx = norm3(c_dx);
                    const Vec3f ndy = norm3(c_dy);
                    const float dD = 0.5f * (len3({ndx.x - dir.x, ndx.y - dir.y, ndx.z - dir.z}) +
                                             len3({ndy.x - dir.x, ndy.y - dir.y, ndy.z - dir.z}));
                    const Vec3f nPcam = norm3(Pcam);
                    const float z_inv = (nPcam.z != 0.0f) ? (1.0f / nPcam.z) : 1.0f;
                    const float near_t = cam.near_clip * z_inv;
                    org = {org.x + dir.x * near_t, org.y + dir.y * near_t, org.z + dir.z * near_t};
                    const float ray_dP = near_t * dD;
                    const float tmax = (cam.far_clip - cam.near_clip) * z_inv;
                    const Vec3f inv_d{
                        std::abs(dir.x) > 1e-20f ? (1.0f / dir.x) : 1e20f,
                        std::abs(dir.y) > 1e-20f ? (1.0f / dir.y) : 1e20f,
                        std::abs(dir.z) > 1e-20f ? (1.0f / dir.z) : 1e20f};

                    float best_t = tmax;
                    float best_u = 0.0f, best_v = 0.0f;
                    std::uint32_t best_tri = ~0u;

                    auto aabb_hit = [&](const Vec3f &bmin, const Vec3f &bmax) noexcept -> bool {
                        float t0 = 0.0f, t1 = best_t;
                        auto slab = [&](float o, float id, float mn, float mx) noexcept {
                            float a = (mn - o) * id;
                            float b = (mx - o) * id;
                            if (a > b) std::swap(a, b);
                            t0 = std::max(t0, a);
                            t1 = std::min(t1, b);
                        };
                        slab(org.x, inv_d.x, bmin.x, bmax.x);
                        slab(org.y, inv_d.y, bmin.y, bmax.y);
                        slab(org.z, inv_d.z, bmin.z, bmax.z);
                        return t0 <= t1;
                    };

                    stack.clear();
                    stack.push_back(0u);
                    while (!stack.empty()) {
                        const std::uint32_t ni = stack.back();
                        stack.pop_back();
                        const auto &node = bvh[ni];
                        if (!aabb_hit(node.bmin, node.bmax)) continue;
                        if (node.tri_count > 0u) {
                            for (std::uint32_t i = 0u; i < node.tri_count; ++i) {
                                const std::uint32_t ti = tri_indices[node.first_tri + i];
                                const auto &tr = tris[ti];
                                const Vec3f e1{tr.v1.x - tr.v0.x, tr.v1.y - tr.v0.y, tr.v1.z - tr.v0.z};
                                const Vec3f e2{tr.v2.x - tr.v0.x, tr.v2.y - tr.v0.y, tr.v2.z - tr.v0.z};
                                const Vec3f pvec = cross3(dir, e2);
                                const float det = dot3(e1, pvec);
                                if (std::abs(det) < 1e-20f) continue;
                                const float inv_det = 1.0f / det;
                                const Vec3f tvec{org.x - tr.v0.x, org.y - tr.v0.y, org.z - tr.v0.z};
                                const float u = dot3(tvec, pvec) * inv_det;
                                if (u < 0.0f || u > 1.0f) continue;
                                const Vec3f qvec = cross3(tvec, e1);
                                const float v = dot3(dir, qvec) * inv_det;
                                if (v < 0.0f || u + v > 1.0f) continue;
                                const float t = dot3(e2, qvec) * inv_det;
                                if (t > 0.0f && t < best_t) {
                                    best_t = t;
                                    best_u = u;
                                    best_v = v;
                                    best_tri = ti;
                                }
                            }
                        } else {
                            stack.push_back(node.left);
                            stack.push_back(node.right);
                        }
                    }

                    if (best_tri == ~0u) {
                        continue;
                    }
                    const auto &tr = tris[best_tri];
                    const float b0 = 1.0f - best_u - best_v;

                    Vec3f dPdu{tr.v1.x - tr.v0.x, tr.v1.y - tr.v0.y, tr.v1.z - tr.v0.z};
                    Vec3f dPdv{tr.v2.x - tr.v0.x, tr.v2.y - tr.v0.y, tr.v2.z - tr.v0.z};
                    Vec3f Ng = norm3(cross3(dPdu, dPdv));
                    if (dot3(Ng, Vec3f{-dir.x, -dir.y, -dir.z}) < 0.0f) {
                        Ng = {-Ng.x, -Ng.y, -Ng.z};
                        dPdu = {-dPdu.x, -dPdu.y, -dPdu.z};
                        dPdv = {-dPdv.x, -dPdv.y, -dPdv.z};
                    }
                    const Vec3f gpu_ng{
                        ng_pass->pixels[pidx * ng_pass->channels + 0u],
                        ng_pass->pixels[pidx * ng_pass->channels + 1u],
                        ng_pass->pixels[pidx * ng_pass->channels + 2u]};
                    const float gpu_ng_len = len3(gpu_ng);

                    pix_info[pidx].valid_hit = true;
                    pix_info[pidx].pos_matched =
                        (gpu_ng_len > 0.5f &&
                         std::abs(dot3(Ng, gpu_ng)) / gpu_ng_len > 0.98f);
                    pix_info[pidx].sub_tri = tr.sub_tri;
                    const float p_u = b0 * tr.uv0.x + best_u * tr.uv1.x + best_v * tr.uv2.x;
                    const float p_v = b0 * tr.uv0.y + best_u * tr.uv1.y + best_v * tr.uv2.y;

                    // Derive independent face-UV derivatives from neighboring primary
                    // rays (px+-0.5, py) and (px, py+-0.5) intersected against the
                    // triangle's geometric plane, rather than using Cycles' compact sd_dP.
                    const Vec3f e1_w{tr.v1.x - tr.v0.x, tr.v1.y - tr.v0.y, tr.v1.z - tr.v0.z};
                    const Vec3f e2_w{tr.v2.x - tr.v0.x, tr.v2.y - tr.v0.y, tr.v2.z - tr.v0.z};
                    const Vec3f ng_raw = cross3(e1_w, e2_w);
                    const float ng_raw_len2 = dot3(ng_raw, ng_raw);
                    const float center_denom = dot3(dir, ng_raw);
                    const Vec3f base_org{c2w.elements[12], c2w.elements[13], c2w.elements[14]};
                    auto cast_neighbor_ray = [&](float r_x, float r_cy, Vec3f &no, Vec3f &nd) noexcept {
                        const Vec3f pc = xform_persp(proj.raster_to_camera, Vec3f{r_x, r_cy, 0.0f});
                        if (cam.projection == CameraProjection::orthographic) {
                            const Vec3f po = xform_dir(c2w, Vec3f{pc.x, pc.y, pc.z + cam.near_clip});
                            no = {base_org.x + po.x, base_org.y + po.y, base_org.z + po.z};
                            nd = norm3(xform_dir(c2w, Vec3f{0.0f, 0.0f, 1.0f}));
                        } else {
                            nd = norm3(xform_dir(c2w, pc));
                            const Vec3f np = norm3(pc);
                            const float zi = (np.z != 0.0f) ? (1.0f / np.z) : 1.0f;
                            const float nt = cam.near_clip * zi;
                            no = {base_org.x + nd.x * nt, base_org.y + nd.y * nt, base_org.z + nd.z * nt};
                        }
                    };
                    auto intersect_neighbor_uv = [&](float off_x, float off_cy, Vec2f &out_uv) noexcept -> bool {
                        if (ng_raw_len2 <= 1.0e-24f) return false;
                        Vec3f no{}, nd{};
                        cast_neighbor_ray(raster.x + off_x, raster.y + off_cy, no, nd);
                        const float denom = dot3(nd, ng_raw);
                        if (denom * center_denom <= 0.0f ||
                            std::abs(denom) <= 1.0e-12f * std::sqrt(ng_raw_len2)) {
                            return false;
                        }
                        const Vec3f ro{tr.v0.x - no.x, tr.v0.y - no.y, tr.v0.z - no.z};
                        const float tp = dot3(ro, ng_raw) / denom;
                        if (!std::isfinite(tp) || tp <= 0.0f) return false;
                        const Vec3f ph{no.x + tp * nd.x, no.y + tp * nd.y, no.z + tp * nd.z};
                        const Vec3f dl{ph.x - tr.v0.x, ph.y - tr.v0.y, ph.z - tr.v0.z};
                        const float inv_n2 = 1.0f / ng_raw_len2;
                        const float ub = dot3(cross3(dl, e2_w), ng_raw) * inv_n2;
                        const float vb = dot3(cross3(e1_w, dl), ng_raw) * inv_n2;
                        const float wb = 1.0f - ub - vb;
                        out_uv = {wb * tr.uv0.x + ub * tr.uv1.x + vb * tr.uv2.x,
                                  wb * tr.uv0.y + ub * tr.uv1.y + vb * tr.uv2.y};
                        return std::isfinite(out_uv.x) && std::isfinite(out_uv.y);
                    };
                    float pu_dx = 0.0f, pv_dx = 0.0f, pu_dy = 0.0f, pv_dy = 0.0f;
                    Vec2f uv_xm{}, uv_xp{}, uv_ym{}, uv_yp{};
                    const bool ok_xm = intersect_neighbor_uv(-0.5f, 0.0f, uv_xm);
                    const bool ok_xp = intersect_neighbor_uv(+0.5f, 0.0f, uv_xp);
                    if (ok_xm && ok_xp) {
                        pu_dx = uv_xp.x - uv_xm.x;
                        pv_dx = uv_xp.y - uv_xm.y;
                    } else if (ok_xp) {
                        pu_dx = 2.0f * (uv_xp.x - p_u);
                        pv_dx = 2.0f * (uv_xp.y - p_v);
                    } else if (ok_xm) {
                        pu_dx = 2.0f * (p_u - uv_xm.x);
                        pv_dx = 2.0f * (p_v - uv_xm.y);
                    }
                    const bool ok_ym = intersect_neighbor_uv(0.0f, -0.5f, uv_ym);
                    const bool ok_yp = intersect_neighbor_uv(0.0f, +0.5f, uv_yp);
                    if (ok_ym && ok_yp) {
                        pu_dy = uv_yp.x - uv_ym.x;
                        pv_dy = uv_yp.y - uv_ym.y;
                    } else if (ok_yp) {
                        pu_dy = 2.0f * (uv_yp.x - p_u);
                        pv_dy = 2.0f * (uv_yp.y - p_v);
                    } else if (ok_ym) {
                        pu_dy = 2.0f * (p_u - uv_ym.x);
                        pv_dy = 2.0f * (p_v - uv_ym.y);
                    }
                    if (!((ok_xm || ok_xp) && (ok_ym || ok_yp))) {
                        const float sd_dP = ray_dP + best_t * dD;
                        Vec3f ortho = (Ng.x != Ng.y || Ng.x != Ng.z)
                            ? Vec3f{Ng.z - Ng.y, Ng.x - Ng.z, Ng.y - Ng.x}
                            : Vec3f{Ng.z - Ng.y, Ng.x + Ng.z, -Ng.y - Ng.x};
                        ortho = norm3(ortho);
                        const Vec3f ortho2 = cross3(Ng, ortho);
                        Vec3f dpx{sd_dP * ortho.x, sd_dP * ortho.y, sd_dP * ortho.z};
                        Vec3f dpy{sd_dP * ortho2.x, sd_dP * ortho2.y, sd_dP * ortho2.z};
                        Vec3f pdu = dPdu, pdv = dPdv;
                        const float ax = std::abs(Ng.x), ay = std::abs(Ng.y), az = std::abs(Ng.z);
                        if (az < ax || az < ay) {
                            if (ay < ax || ay < az) {
                                pdu.x = pdu.y; pdv.x = pdv.y; dpx.x = dpx.y; dpy.x = dpy.y;
                            }
                            pdu.y = pdu.z; pdv.y = pdv.z; dpx.y = dpx.z; dpy.y = dpy.z;
                        }
                        float det2 = pdu.x * pdv.y - pdv.x * pdu.y;
                        if (det2 != 0.0f) det2 = 1.0f / det2;
                        const float du_dx = (dpx.x * pdv.y - dpx.y * pdv.x) * det2;
                        const float dv_dx = (dpx.y * pdu.x - dpx.x * pdu.y) * det2;
                        const float du_dy = (dpy.x * pdv.y - dpy.y * pdv.x) * det2;
                        const float dv_dy = (dpy.y * pdu.x - dpy.x * pdu.y) * det2;
                        pu_dx = du_dx * tr.uv1.x + dv_dx * tr.uv2.x - (du_dx + dv_dx) * tr.uv0.x;
                        pv_dx = du_dx * tr.uv1.y + dv_dx * tr.uv2.y - (du_dx + dv_dx) * tr.uv0.y;
                        pu_dy = du_dy * tr.uv1.x + dv_dy * tr.uv2.x - (du_dy + dv_dy) * tr.uv0.x;
                        pv_dy = du_dy * tr.uv1.y + dv_dy * tr.uv2.y - (du_dy + dv_dy) * tr.uv0.y;
                    }

                    if (tr.ptex_asset_idx != cached_asset_idx) {
                        if (cached_tx != nullptr) {
                            cached_tx->release();
                            cached_tx = nullptr;
                        }
                        cached_asset_idx = tr.ptex_asset_idx;
                        if (cached_asset_idx >= 0 &&
                            static_cast<std::size_t>(cached_asset_idx) < ptex_paths.size()) {
                            Ptex::String err;
                            cached_tx = ptex_cache->get(
                                ptex_paths[static_cast<std::size_t>(cached_asset_idx)].c_str(), err);
                            if (cached_tx == nullptr &&
                                !ptex_open_failed.exchange(true, std::memory_order_acq_rel)) {
                                std::lock_guard<std::mutex> lock(ptex_err_mutex);
                                ptex_err_msg = "Failed to open Ptex '" +
                                               ptex_paths[static_cast<std::size_t>(cached_asset_idx)] +
                                               "': " + err.c_str();
                            }
                        }
                    }
                    Ptex::PtexTexture *tx = cached_tx;
                    if (tx == nullptr) {
                        continue;
                    }
                    const Ptex::FaceInfo fi = tx->getFaceInfo(static_cast<int>(tr.ptex_face_id));
                    const int nch = std::max(tx->numChannels(), 1);
                    const float fw = static_cast<float>(1 << fi.res.ulog2);
                    const float fh = static_cast<float>(1 << fi.res.vlog2);
                    const float edge_dist = std::min(
                        std::min(p_u * fw, (1.0f - p_u) * fw),
                        std::min(p_v * fh, (1.0f - p_v) * fh));
                    pix_info[pidx].is_boundary = (edge_dist <= 1.5f);
                    pix_info[pidx].is_diag =
                        (std::abs(p_u - p_v) * std::min(fw, fh) <= 1.5f);
                    if (pix_info[pidx].is_boundary) {
                        boundary_mask_rgb[pidx * 3u + 0u] = 255u;
                        boundary_mask_rgb[pidx * 3u + 1u] = 64u;
                        boundary_mask_rgb[pidx * 3u + 2u] = 64u;
                    } else if (pix_info[pidx].is_diag) {
                        boundary_mask_rgb[pidx * 3u + 0u] = 64u;
                        boundary_mask_rgb[pidx * 3u + 1u] = 200u;
                        boundary_mask_rgb[pidx * 3u + 2u] = 255u;
                    } else {
                        boundary_mask_rgb[pidx * 3u + 0u] = 20u;
                        boundary_mask_rgb[pidx * 3u + 1u] = 40u;
                        boundary_mask_rgb[pidx * 3u + 2u] = 20u;
                    }

                    std::uint32_t mip_sel = 0u;
                    const Vec3f raw_mip = eval_openptex_mipmatched(
                        tx, tr.ptex_face_id, p_u, p_v, pu_dx, pv_dx, pu_dy, pv_dy, mip_sel);
                    pix_info[pidx].mip_selected = mip_sel;

                    std::array<float, 4> filt_vals{};
                    const bool use_fp = luisa_texture_mip_mode_uses_mipmaps(args.mip_mode);
                    const Ptex::PtexFilter::Options fopts(
                        Ptex::PtexFilter::f_bilinear,
                        use_fp,
                        0.0f,
                        false);
                    Ptex::PtexFilter::eval(
                        tx, fopts, filt_vals.data(), 0, std::min(nch, 4),
                        static_cast<int>(tr.ptex_face_id),
                        std::clamp(p_u, 0.0f, 1.0f),
                        std::clamp(p_v, 0.0f, 1.0f),
                        use_fp ? pu_dx : 0.0f,
                        use_fp ? pv_dx : 0.0f,
                        use_fp ? pu_dy : 0.0f,
                        use_fp ? pv_dy : 0.0f);
                    const Vec3f raw_filt =
                        (nch < 3) ? Vec3f{filt_vals[0], filt_vals[0], filt_vals[0]}
                                  : Vec3f{filt_vals[0], filt_vals[1], filt_vals[2]};

                    const Vec3f ref_mip = xform_color(raw_mip);
                    const Vec3f ref_filt = xform_color(raw_filt);
                    ref_mipmatched_rgba[pidx * 4u + 0u] = ref_mip.x;
                    ref_mipmatched_rgba[pidx * 4u + 1u] = ref_mip.y;
                    ref_mipmatched_rgba[pidx * 4u + 2u] = ref_mip.z;
                    ref_mipmatched_rgba[pidx * 4u + 3u] = 1.0f;
                    ref_filter_rgba[pidx * 4u + 0u] = ref_filt.x;
                    ref_filter_rgba[pidx * 4u + 1u] = ref_filt.y;
                    ref_filter_rgba[pidx * 4u + 2u] = ref_filt.z;
                    ref_filter_rgba[pidx * 4u + 3u] = 1.0f;
                }
            }
        });
    }
    for (auto &w : workers) w.join();
    if (ptex_open_failed.load(std::memory_order_acquire)) {
        std::cerr << "ERROR: " << ptex_err_msg << '\n';
        return false;
    }

    struct BucketStats {
        std::size_t count{};
        double sum_sq{};
        double sum_abs{};
        double max_abs{};
        std::size_t worst_px{};
        std::size_t worst_py{};
    };
    auto accum = [](BucketStats &b, double dr, double dg, double db, std::size_t px, std::size_t py) {
        const double m = std::max({std::abs(dr), std::abs(dg), std::abs(db)});
        b.sum_sq += (dr * dr + dg * dg + db * db) / 3.0;
        b.sum_abs += (std::abs(dr) + std::abs(dg) + std::abs(db)) / 3.0;
        if (m >= b.max_abs) {
            b.max_abs = m;
            b.worst_px = px;
            b.worst_py = py;
        }
        ++b.count;
    };

    BucketStats vs_mip_all, vs_mip_interior, vs_mip_bound, vs_mip_sub0, vs_mip_sub1, vs_mip_diag;
    BucketStats vs_filt_all, vs_filt_interior, vs_filt_bound, vs_filt_diag, vs_flat_all;
    std::array<BucketStats, 12> vs_mip_per_level{};
    std::size_t hit_total = 0u, matched_total = 0u, grazing_mismatches = 0u;

    const Vec3f flat_fb = xform_color(Vec3f{0.784f, 0.787f, 0.8f});

    for (std::size_t ry = 0u; ry < out_h; ++ry) {
        for (std::size_t rx = 0u; rx < out_w; ++rx) {
            const std::size_t pidx = ry * out_w + rx;
            const auto &pi = pix_info[pidx];
            if (!pi.valid_hit) continue;
            ++hit_total;
            if (!pi.pos_matched) {
                ++grazing_mismatches;
                continue;
            }
            ++matched_total;
            const float gr = combined_pass->pixels[pidx * 4u + 0u];
            const float gg = combined_pass->pixels[pidx * 4u + 1u];
            const float gb = combined_pass->pixels[pidx * 4u + 2u];
            const float rr = ref_mipmatched_rgba[pidx * 4u + 0u];
            const float rg = ref_mipmatched_rgba[pidx * 4u + 1u];
            const float rb = ref_mipmatched_rgba[pidx * 4u + 2u];
            const float fr = ref_filter_rgba[pidx * 4u + 0u];
            const float fg = ref_filter_rgba[pidx * 4u + 1u];
            const float fb = ref_filter_rgba[pidx * 4u + 2u];

            const double dr = gr - rr, dg = gg - rg, db = gb - rb;
            const double dfr = gr - fr, dfg = gg - fg, dfb = gb - fb;
            accum(vs_mip_all, dr, dg, db, roi.x + rx, roi.y + ry);
            accum(vs_filt_all, dfr, dfg, dfb, roi.x + rx, roi.y + ry);
            accum(vs_flat_all, gr - flat_fb.x, gg - flat_fb.y, gb - flat_fb.z, roi.x + rx, roi.y + ry);
            if (pi.is_boundary) {
                accum(vs_mip_bound, dr, dg, db, roi.x + rx, roi.y + ry);
                accum(vs_filt_bound, dfr, dfg, dfb, roi.x + rx, roi.y + ry);
            } else {
                accum(vs_mip_interior, dr, dg, db, roi.x + rx, roi.y + ry);
                accum(vs_filt_interior, dfr, dfg, dfb, roi.x + rx, roi.y + ry);
            }
            if (pi.sub_tri == 0u) {
                accum(vs_mip_sub0, dr, dg, db, roi.x + rx, roi.y + ry);
            } else {
                accum(vs_mip_sub1, dr, dg, db, roi.x + rx, roi.y + ry);
            }
            if (pi.is_diag) {
                accum(vs_mip_diag, dr, dg, db, roi.x + rx, roi.y + ry);
                accum(vs_filt_diag, dfr, dfg, dfb, roi.x + rx, roi.y + ry);
            }
            if (pi.mip_selected < vs_mip_per_level.size()) {
                accum(vs_mip_per_level[pi.mip_selected], dr, dg, db, roi.x + rx, roi.y + ry);
            }

            diff_mip_rgb[pidx * 3u + 0u] = to_unorm8_clamped(static_cast<float>(std::abs(dr) * 10.0));
            diff_mip_rgb[pidx * 3u + 1u] = to_unorm8_clamped(static_cast<float>(std::abs(dg) * 10.0));
            diff_mip_rgb[pidx * 3u + 2u] = to_unorm8_clamped(static_cast<float>(std::abs(db) * 10.0));
            diff_filt_rgb[pidx * 3u + 0u] = to_unorm8_clamped(static_cast<float>(std::abs(dfr) * 10.0));
            diff_filt_rgb[pidx * 3u + 1u] = to_unorm8_clamped(static_cast<float>(std::abs(dfg) * 10.0));
            diff_filt_rgb[pidx * 3u + 2u] = to_unorm8_clamped(static_cast<float>(std::abs(dfb) * 10.0));
        }
    }

    auto stats_str = [](const char *label, const BucketStats &s) {
        const double rmse = s.count > 0u ? std::sqrt(s.sum_sq / s.count) : 0.0;
        const double mae = s.count > 0u ? (s.sum_abs / s.count) : 0.0;
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(4)
            << label << ": n=" << s.count
            << " rmse=" << rmse << " mean_abs=" << mae
            << " max_abs=" << s.max_abs
            << " (worst=" << s.worst_px << "," << s.worst_py << ")";
        return oss.str();
    };
    std::cout << "PTEX PARITY (" << (args.raw_ptex_only ? "RAW_PTEX" : "ALBEDO_GAMMA")
              << ", mip=" << luisa_texture_mip_mode_name(args.mip_mode)
              << ", max_aniso=" << args.ptex_max_aniso
              << (args.legacy_ptex_lod ? ", legacy_lod=1" : "")
              << ") hits=" << hit_total << " pos_matched=" << matched_total
              << " grazing_skipped=" << grazing_mismatches << '\n'
              << "  " << stats_str("vs_mipmatched_all", vs_mip_all) << '\n'
              << "  " << stats_str("vs_mipmatched_interior", vs_mip_interior) << '\n'
              << "  " << stats_str("vs_mipmatched_boundary", vs_mip_bound) << '\n'
              << "  " << stats_str("vs_mipmatched_subtri0", vs_mip_sub0) << '\n'
              << "  " << stats_str("vs_mipmatched_subtri1", vs_mip_sub1) << '\n'
              << "  " << stats_str("vs_mipmatched_diag", vs_mip_diag) << '\n'
              << "  " << stats_str("vs_ind_ptexfilter_all", vs_filt_all) << '\n'
              << "  " << stats_str("vs_ind_ptexfilter_interior", vs_filt_interior) << '\n'
              << "  " << stats_str("vs_ind_ptexfilter_boundary", vs_filt_bound) << '\n'
              << "  " << stats_str("vs_ind_ptexfilter_diag", vs_filt_diag) << '\n'
              << "  " << stats_str("vs_flat_fallback_all", vs_flat_all) << '\n';
    for (std::size_t m = 0u; m < vs_mip_per_level.size(); ++m) {
        if (vs_mip_per_level[m].count > 0u) {
            std::string lbl = "mip" + std::to_string(m);
            std::cout << "  " << stats_str(lbl.c_str(), vs_mip_per_level[m]) << '\n';
        }
    }

    const auto &dir = args.verify_ptex_parity_dir;
    std::filesystem::create_directories(dir);
    PassImage mip_ref_img{
        .pass = PassRequest{.kind = PassKind::combined, .name = "OpenPtexMipMatched", .channels = 4u},
        .extent = combined_pass->extent,
        .channels = 4u,
        .pixels = std::move(ref_mipmatched_rgba)};
    PassImage filt_ref_img{
        .pass = PassRequest{.kind = PassKind::combined, .name = "OpenPtexFilterEval", .channels = 4u},
        .extent = combined_pass->extent,
        .channels = 4u,
        .pixels = std::move(ref_filter_rgba)};
    std::string io_err;
    const DisplayTransformOptions d_opts{
        .exposure_stops = 0.0f, .apply_aces_tonemap = false, .apply_srgb_transfer = true};
    PassImage ind_filt_ref_img = filt_ref_img;
    if (!write_multilayer_exr(std::vector<PassImage>{*combined_pass}, dir / "gpu_combined.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(*combined_pass, dir / "gpu_combined.png", d_opts, &io_err) ||
        !write_multilayer_exr(std::vector<PassImage>{mip_ref_img}, dir / "openptex_mipmatched_ref.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(mip_ref_img, dir / "openptex_mipmatched_ref.png", d_opts, &io_err) ||
        !write_multilayer_exr(std::vector<PassImage>{filt_ref_img}, dir / "openptex_filter_ref.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(filt_ref_img, dir / "openptex_filter_ref.png", d_opts, &io_err) ||
        !write_multilayer_exr(std::vector<PassImage>{ind_filt_ref_img}, dir / "openptex_independent_filter_ref.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(ind_filt_ref_img, dir / "openptex_independent_filter_ref.png", d_opts, &io_err) ||
        !write_rgb8_png(out_w, out_h, diff_mip_rgb, dir / "diff_gpu_vs_openptex_10x.png", &io_err) ||
        !write_rgb8_png(out_w, out_h, diff_filt_rgb, dir / "diff_gpu_vs_filter_10x.png", &io_err) ||
        !write_rgb8_png(out_w, out_h, diff_filt_rgb, dir / "diff_gpu_vs_ind_filter_10x.png", &io_err) ||
        !write_rgb8_png(out_w, out_h, boundary_mask_rgb, dir / "ptex_face_boundary_mask.png", &io_err)) {
        std::cerr << "ERROR writing parity outputs in '" << dir.string() << "': " << io_err << '\n';
        return false;
    }

    for (const char *json_name : {"parity_report.json", "ptex_parity_summary.json"}) {
        std::ofstream jf(dir / json_name);
        if (!jf) continue;
        auto write_json_b = [&](const char *k, const BucketStats &s, bool comma) {
            const double rmse = s.count > 0u ? std::sqrt(s.sum_sq / s.count) : 0.0;
            const double mae = s.count > 0u ? (s.sum_abs / s.count) : 0.0;
            jf << "  \"" << k << "\": {\"count\": " << s.count
               << ", \"rmse\": " << rmse << ", \"mean_abs\": " << mae
               << ", \"max_abs\": " << s.max_abs
               << ", \"worst_px\": " << s.worst_px << ", \"worst_py\": " << s.worst_py << "}"
               << (comma ? "," : "") << '\n';
        };
        jf << "{\n"
           << "  \"mode\": \"" << (args.raw_ptex_only ? "raw_ptex" : "albedo_gamma") << "\",\n"
           << "  \"mip_mode\": \"" << luisa_texture_mip_mode_name(args.mip_mode) << "\",\n"
           << "  \"ptex_max_aniso\": " << args.ptex_max_aniso << ",\n"
           << "  \"legacy_ptex_lod\": " << (args.legacy_ptex_lod ? "true" : "false") << ",\n"
           << "  \"hits\": " << hit_total << ",\n"
           << "  \"pos_matched\": " << matched_total << ",\n"
           << "  \"grazing_skipped\": " << grazing_mismatches << ",\n";
        write_json_b("vs_mipmatched_all", vs_mip_all, true);
        write_json_b("vs_mipmatched_interior", vs_mip_interior, true);
        write_json_b("vs_mipmatched_boundary", vs_mip_bound, true);
        write_json_b("vs_mipmatched_subtri0", vs_mip_sub0, true);
        write_json_b("vs_mipmatched_subtri1", vs_mip_sub1, true);
        write_json_b("vs_mipmatched_diag", vs_mip_diag, true);
        write_json_b("vs_ind_ptexfilter_all", vs_filt_all, true);
        write_json_b("vs_ind_ptexfilter_interior", vs_filt_interior, true);
        write_json_b("vs_ind_ptexfilter_boundary", vs_filt_bound, true);
        write_json_b("vs_ind_ptexfilter_diag", vs_filt_diag, true);
        write_json_b("vs_ptexfilter_all", vs_filt_all, true);
        write_json_b("vs_flat_fallback_all", vs_flat_all, false);
        jf << "}\n";
    }
    return true;
}
#endif

[[nodiscard]] bool write_lod_telemetry_outputs(
    const std::filesystem::path &dir,
    const LuisaTextureLodTelemetry &lod,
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
           << "  \"mip_mode\": \"" << luisa_texture_mip_mode_name(args.mip_mode) << "\",\n"
           << "  \"ptex_max_aniso\": " << args.ptex_max_aniso << ",\n"
           << "  \"legacy_ptex_lod\": " << (args.legacy_ptex_lod ? "true" : "false") << ",\n"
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
    const std::optional<LuisaTextureLodTelemetry> &captured_lod;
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
    load_opts.texture_limit = args.texture_limit;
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
#ifdef PSYCLES_HAS_OPENUSD
    const auto loaded = usd_session.load_usd_file(args.usd_path, load_opts);
#else
    const auto loaded = (args.usd_path.extension() == ".usda")
                            ? usd_session.load_usda_file(args.usd_path)
                            : usd_session.load_usd_file(args.usd_path, load_opts);
#endif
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
            if (!lens.dispersion.empty() && args.spectral_mode == SpectralMode::none) {
                std::cerr << "A dispersive camera requires --spectral-mode hero4 or xyz3.\n";
                return EXIT_FAILURE;
            }
            std::cout << "PSYCLES_CAMERA_MODEL compound_lens"
                      << " surfaces=" << lens.surfaces.size()
                      << " film_diagonal_mm=" << lens.film_diagonal * 1000.f
                      << " effective_focal_mm=" << lens.effective_focal_length * 1000.f
                      << " rear_gap_mm=" << lens.surfaces.front().vertex_z * 1000.f
                      << " dispersion=" << (lens.dispersion.empty() ? "off" : "abbe_hero")
                      << " focus_m=" << authored.cameras.at(*authored.active_camera).focal_distance;
            for (const auto &s : lens.surfaces) {
                if (s.radius == 0.f) { std::cout << " stop_mm=" << s.opening * 2000.f; }
            }
            std::cout << '\n';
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
        auto_framed.emplace(authored);
        const CameraId cid{9000001u};
        auto_framed->cameras.emplace(cid, make_auto_framed_camera(authored));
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

    LuisaEngineConfig backend_opts{};
    if (const auto sched = parse_luisa_path_scheduler(args.scheduler)) {
        backend_opts.scheduler = *sched;
    } else {
        std::cerr << "Invalid scheduler: " << args.scheduler << '\n';
        return EXIT_FAILURE;
    }
    backend_opts.direct_texture_mip_mode = args.mip_mode;
    backend_opts.ptex_max_anisotropy = args.ptex_max_aniso;
    backend_opts.ptex_legacy_compact_derivatives = args.legacy_ptex_lod;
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
    backend_opts.virtual_texture_cache.ptex_legacy_compact_derivatives = args.legacy_ptex_lod;
    backend_opts.virtual_texture_cache.physical_tile_size = args.vt_tile_size;
    backend_opts.virtual_texture_cache.enable_preflight = args.vt_preflight;
    std::optional<LuisaTextureLodTelemetry> captured_lod;
    if (!args.dump_lod_dir.empty()) {
        backend_opts.texture_lod_telemetry = LuisaTextureLodTelemetryRequest{
            .capture_per_pixel = true,
            .callback = [&](const LuisaTextureLodTelemetry &t) { captured_lod = t; }};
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
        backend_opts.ooc_accel_cache.storage_mode = LuisaOocAccelStorageMode::disk;
    } else if (args.ooc_storage == "memory") {
        backend_opts.ooc_accel_cache.storage_mode = LuisaOocAccelStorageMode::memory;
    } else if (args.ooc_storage == "auto") {
        backend_opts.ooc_accel_cache.storage_mode = LuisaOocAccelStorageMode::auto_select;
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
    if (args.wavefront_frame_capacity > 0u) {
        backend_opts.wavefront_frame_capacity = args.wavefront_frame_capacity;
    }
    backend_opts.adaptive_wavefront_capacity =
        backend_opts.ooc_accel_cache.enabled && !args.wavefront_frame_capacity;
    apply_psycles_env_overrides(backend_opts);
    backend_opts.batch_film = psycles::examples::batch_film(
        args.film_tile, args.spp, !args.progress_spp && !args.frame_range);

    const auto t_dev0 = std::chrono::steady_clock::now();
    auto device = args.devices.create_device(argv[0]);
    const std::filesystem::path vram_anchor =
        args.anim_out_dir.empty() ? args.out_exr : (args.anim_out_dir / "combined.exr");
    VramPeakMonitor vram_monitor{device, vram_anchor};
    LuisaPathTracerBackend backend{luisa::compute::Device{device.impl_shared()}, backend_opts};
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
    rset.integrator.sampler.kind = args.sampler;
    rset.integrator.max_bounces = args.max_bounces;
    rset.integrator.diffuse_bounces = args.diffuse_bounces;
    rset.integrator.glossy_bounces = args.glossy_bounces;
    rset.integrator.transmission_bounces = args.transmission_bounces;
    rset.integrator.transparent_max_bounces = args.transparent_bounces;
    rset.integrator.volume_bounces = args.volume_bounces;
    rset.integrator.filter_glossy = args.filter_glossy;
    rset.integrator.sample_clamp_indirect = args.sample_clamp_indirect;
    rset.integrator.spectral_mode = args.spectral_mode;
    rset.integrator.spectral_rendering = args.spectral_mode != SpectralMode::none;
    rset.integrator.spectrum = effective_spectrum_config(rset.integrator);
    const auto mode = effective_spectral_mode(rset.integrator);
    std::cout << "USD spectral_mode=" << (mode == SpectralMode::xyz3 ? "xyz3" :
                 mode == SpectralMode::hero4 ? "hero4" : "none") << '\n';
    rset.integrator.reflective_caustics = args.reflective_caustics;
    rset.integrator.refractive_caustics = args.refractive_caustics;
    rset.integrator.use_light_tree = args.use_light_tree;
    rset.integrator.caustics_method = args.caustics_method;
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
    auto compilation = backend.compile_scene(snap, rset);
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

    // Compiled scenes own their render inputs. Retain authoring data only
    // for the optional reference Ptex pass, which traces the source meshes.
    const auto cameras = snap.cameras;
    const auto initial_camera = *snap.active_camera;
    const SceneSnapshot *parity_source = nullptr;
    if (!args.verify_ptex_parity_dir.empty()) {
        parity_source = &snap;
    } else if (!anim_spec) {
        usd_session = UsdSceneSession{};
        auto_framed.reset();
    }

    const auto cpu_sess0 = process_cpu_ms();
    const auto t_sess0 = std::chrono::steady_clock::now();
    auto session = backend.create_session(*compilation.scene, rset);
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
}

int ViewRenderer::render(const CliArgs &args, const CameraDesc &camera, bool last_view) {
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
                ? luisa_compiled_scene_fatal_error(*compilation.scene)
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
        std::cout << "LOD TELEMETRY (" << luisa_texture_mip_mode_name(args.mip_mode)
                  << ", max_aniso=" << args.ptex_max_aniso
                  << (args.legacy_ptex_lod ? ", legacy_lod=1" : "")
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
}
