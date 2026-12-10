#include <psycles/compiler/core_nodes.h>
#include <psycles/compiler/cycles_camera.h>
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
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <thread>
#include <unordered_map>

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#endif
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
    if (const auto *alb = find_pass(PassKind::albedo)) {
        if (!write_multilayer_exr(
                std::vector<PassImage>{*alb}, dir / "albedo.exr", "ViewLayer", error)) {
            return false;
        }
        if (!write_tonemapped_png(*alb, dir / "albedo.png",
                                  DisplayTransformOptions{
                                      .exposure_stops = 0.0f,
                                      .apply_aces_tonemap = false,
                                      .apply_srgb_transfer = true},
                                  error)) {
            return false;
        }
    }
    (void)exposure_stops;
    return true;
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
    bool enable_displacement{false};
    int subdiv_level{-1};
    bool flat_cage{false};
    bool merge_static_meshes{true};
    bool load_payloads{true};
    bool use_light_tree{true};
    bool inspect_prims{false};
    std::filesystem::path inspect_ptex_path;
    LuisaTextureMipMode mip_mode{LuisaTextureMipMode::mip0};
    std::uint32_t vt_tile_size{64u};
    bool vt_preflight{false};
    bool box_filter{false};
    bool albedo_only{false};
    bool raw_ptex_only{false};
    std::filesystem::path verify_ptex_parity_dir;
    std::string curves_elements;
    std::string instancers_elements;
    std::optional<Vec3f> debug_foliage_color;
    std::optional<CropRect> crop;
    float exposure_stops{0.0f};
    bool apply_tonemap{false};
    std::filesystem::path out_exr;
    std::filesystem::path out_png;
    std::filesystem::path out_aces_png;
    std::filesystem::path out_ppm;
    std::filesystem::path save_aovs_dir;
};

void print_usage(const char *argv0) {
    std::cout
        << "Usage: " << argv0 << " --usd <file.usd|usda|usdc> [options]\n"
        << "  --backend <vk|dx|hip|fallback|simd>   (default: vk)\n"
        << "  --scheduler <wavefront-staged|megakernel|...>\n"
        << "  --camera <name_or_path>\n"
        << "  --element <name[,name...]>\n"
        << "  --width <px> --height <px>            (default: 1024x429)\n"
        << "  --crop <x,y,w,h>\n"
        << "  --spp <n> --seed <n> --max-bounces <n>\n"
        << "  --texture-limit <px>                  (default: 2048, 0=unlimited)\n"
        << "  --vt-budget-mb <n> --ooc-budget-mb <n>\n"
        << "  --mip-mode <mip0|isotropic> --vt-tile-size <n> --vt-preflight\n"
        << "  --box-filter --albedo-only --raw-ptex-only\n"
        << "  --verify-ptex-parity <dir>\n"
        << "  --include-pi --include-curves --include-volumes --enable-ptex\n"
        << "  --curves-elements <csv> --instancers-elements <csv>\n"
        << "  --subdiv-level <auto|0|1|2|3> --flat-cage --enable-displacement\n"
        << "  --debug-foliage-color <r,g,b> --inspect-prims\n"
        << "  --no-merge --no-payloads --no-light-tree\n"
        << "  --exposure <stops> --tonemap --no-tonemap (default: plain linear->sRGB)\n"
        << "  --out-exr <path> --out-png <path> --out-aces-png <path> --out-ppm <path>\n"
        << "  --save-aovs-dir <dir>\n";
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
        } else if (a == "--vt-tile-size") {
            const auto v = next_val(a);
            if (!v) return false;
            args.vt_tile_size = static_cast<std::uint32_t>(std::stoul(*v));
        } else if (a == "--mip-mode") {
            const auto v = next_val(a);
            if (!v) return false;
            if (*v == "mip0") {
                args.mip_mode = LuisaTextureMipMode::mip0;
            } else if (*v == "isotropic") {
                args.mip_mode = LuisaTextureMipMode::isotropic;
            } else {
                std::cerr << "Invalid --mip-mode (expected mip0|isotropic): " << *v << '\n';
                return false;
            }
        } else if (a == "--vt-preflight") {
            args.vt_preflight = true;
        } else if (a == "--box-filter") {
            args.box_filter = true;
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
        } else if (a == "--include-pi") {
            args.include_pi = true;
        } else if (a == "--include-curves") {
            args.include_curves = true;
        } else if (a == "--include-volumes") {
            args.include_volumes = true;
        } else if (a == "--enable-ptex") {
            args.enable_ptex = true;
        } else if (a == "--enable-displacement") {
            args.enable_displacement = true;
        } else if (a == "--subdiv-level") {
            const auto v = next_val(a);
            if (!v) return false;
            args.subdiv_level = (*v == "auto") ? -1 : std::stoi(*v);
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
        } else if (a == "--inspect-prims") {
            args.inspect_prims = true;
        } else if (a == "--inspect-ptex") {
            const auto v = next_val(a);
            if (!v) return false;
            args.inspect_ptex_path = *v;
        } else if (a == "--debug-foliage-color") {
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
                std::cerr << "Invalid --debug-foliage-color (expected r,g,b): " << *v << '\n';
                return false;
            }
            args.debug_foliage_color = Vec3f{rgb[0], rgb[1], rgb[2]};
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
        } else if (a == "--save-aovs-dir") {
            const auto v = next_val(a);
            if (!v) return false;
            args.save_aovs_dir = *v;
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
    if (args.usd_path.empty() && args.inspect_ptex_path.empty()) {
        print_usage(argv[0]);
        return false;
    }
    return true;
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
    const CliArgs &args,
    const PassImage *combined_pass,
    const PassImage *ng_pass) {
    if (combined_pass == nullptr || ng_pass == nullptr) {
        std::cerr << "ERROR: --verify-ptex-parity requires Combined and GeometricNormal passes.\n";
        return false;
    }
    if (!snap.active_camera || !snap.cameras.contains(*snap.active_camera)) {
        std::cerr << "ERROR: Missing active camera for --verify-ptex-parity.\n";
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

    std::vector<Ptex::PtexTexture *> opened_ptex(ptex_paths.size(), nullptr);
    Ptex::PtexCache *ptex_cache = Ptex::PtexCache::create(32, 1024ull << 20, false);
    for (std::size_t i = 0u; i < ptex_paths.size(); ++i) {
        Ptex::String err;
        opened_ptex[i] = ptex_cache->get(ptex_paths[i].c_str(), err);
        if (opened_ptex[i] == nullptr) {
            std::cerr << "ERROR: Failed to open Ptex '" << ptex_paths[i] << "': "
                      << err.c_str() << '\n';
            ptex_cache->release();
            return false;
        }
    }
    struct PtexCleanup {
        std::vector<Ptex::PtexTexture *> *txs;
        Ptex::PtexCache *cache;
        ~PtexCleanup() {
            for (auto *p : *txs) {
                if (p != nullptr) p->release();
            }
            if (cache != nullptr) cache->release();
        }
    } ptex_cleanup{&opened_ptex, ptex_cache};

    const auto &cam = snap.cameras.at(*snap.active_camera);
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
        const std::uint32_t max_mip =
            (args.mip_mode == LuisaTextureMipMode::isotropic)
                ? static_cast<std::uint32_t>(std::max<int>(fi.res.ulog2, fi.res.vlog2))
                : 0u;
        float lod = 0.0f;
        if (max_mip > 0u) {
            const float bw = static_cast<float>(1 << fi.res.ulog2);
            const float bh = static_cast<float>(1 << fi.res.vlog2);
            const float len2_x = (du_dx * bw) * (du_dx * bw) + (dv_dx * bh) * (dv_dx * bh);
            const float len2_y = (du_dy * bw) * (du_dy * bw) + (dv_dy * bh) * (dv_dy * bh);
            const float ml2 = std::max(len2_x, len2_y);
            if (std::isfinite(len2_x) && std::isfinite(len2_y) && ml2 > 0.0f) {
                lod = std::clamp(0.5f * std::log2(std::max(ml2, 1.0e-30f)),
                                 0.0f, static_cast<float>(max_mip));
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
            const float px = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(1 << ul2) - 0.5f;
            const float py = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(1 << vl2) - 0.5f;
            const int x0 = static_cast<int>(std::floor(px));
            const int y0 = static_cast<int>(std::floor(py));
            const float wx = px - static_cast<float>(x0);
            const float wy = py - static_cast<float>(y0);
            const Vec3f c00 = read_px(static_cast<int>(fid), ul2, vl2, x0, y0, 0, read_px);
            const Vec3f c10 = read_px(static_cast<int>(fid), ul2, vl2, x0 + 1, y0, 0, read_px);
            const Vec3f c01 = read_px(static_cast<int>(fid), ul2, vl2, x0, y0 + 1, 0, read_px);
            const Vec3f c11 = read_px(static_cast<int>(fid), ul2, vl2, x0 + 1, y0 + 1, 0, read_px);
            auto mix3 = [](const Vec3f &a, const Vec3f &b, float t) noexcept -> Vec3f {
                return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t};
            };
            return mix3(mix3(c00, c10, wx), mix3(c01, c11, wx), wy);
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
                    const float sd_dP = ray_dP + best_t * dD;
                    Vec3f ortho;
                    if (Ng.x != Ng.y || Ng.x != Ng.z) {
                        ortho = {Ng.z - Ng.y, Ng.x - Ng.z, Ng.y - Ng.x};
                    } else {
                        ortho = {Ng.z - Ng.y, Ng.x + Ng.z, -Ng.y - Ng.x};
                    }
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

                    const float p_u = b0 * tr.uv0.x + best_u * tr.uv1.x + best_v * tr.uv2.x;
                    const float p_v = b0 * tr.uv0.y + best_u * tr.uv1.y + best_v * tr.uv2.y;
                    const float pu_dx = du_dx * tr.uv1.x + dv_dx * tr.uv2.x - (du_dx + dv_dx) * tr.uv0.x;
                    const float pv_dx = du_dx * tr.uv1.y + dv_dx * tr.uv2.y - (du_dx + dv_dx) * tr.uv0.y;
                    const float pu_dy = du_dy * tr.uv1.x + dv_dy * tr.uv2.x - (du_dy + dv_dy) * tr.uv0.x;
                    const float pv_dy = du_dy * tr.uv1.y + dv_dy * tr.uv2.y - (du_dy + dv_dy) * tr.uv0.y;

                    Ptex::PtexTexture *tx = opened_ptex[static_cast<std::size_t>(tr.ptex_asset_idx)];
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
                    const Ptex::PtexFilter::Options fopts(
                        Ptex::PtexFilter::f_bilinear,
                        args.mip_mode == LuisaTextureMipMode::isotropic,
                        0.0f,
                        false);
                    const bool use_fp = (args.mip_mode == LuisaTextureMipMode::isotropic);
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
    BucketStats vs_filt_all, vs_flat_all;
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
            } else {
                accum(vs_mip_interior, dr, dg, db, roi.x + rx, roi.y + ry);
            }
            if (pi.sub_tri == 0u) {
                accum(vs_mip_sub0, dr, dg, db, roi.x + rx, roi.y + ry);
            } else {
                accum(vs_mip_sub1, dr, dg, db, roi.x + rx, roi.y + ry);
            }
            if (pi.is_diag) {
                accum(vs_mip_diag, dr, dg, db, roi.x + rx, roi.y + ry);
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
              << ", mip=" << (args.mip_mode == LuisaTextureMipMode::isotropic ? "isotropic" : "mip0")
              << ") hits=" << hit_total << " pos_matched=" << matched_total
              << " grazing_skipped=" << grazing_mismatches << '\n'
              << "  " << stats_str("vs_mipmatched_all", vs_mip_all) << '\n'
              << "  " << stats_str("vs_mipmatched_interior", vs_mip_interior) << '\n'
              << "  " << stats_str("vs_mipmatched_boundary", vs_mip_bound) << '\n'
              << "  " << stats_str("vs_mipmatched_subtri0", vs_mip_sub0) << '\n'
              << "  " << stats_str("vs_mipmatched_subtri1", vs_mip_sub1) << '\n'
              << "  " << stats_str("vs_mipmatched_diag", vs_mip_diag) << '\n'
              << "  " << stats_str("vs_ptexfilter_all", vs_filt_all) << '\n'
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
    if (!write_multilayer_exr(std::vector<PassImage>{*combined_pass}, dir / "gpu_combined.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(*combined_pass, dir / "gpu_combined.png", d_opts, &io_err) ||
        !write_multilayer_exr(std::vector<PassImage>{mip_ref_img}, dir / "openptex_mipmatched_ref.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(mip_ref_img, dir / "openptex_mipmatched_ref.png", d_opts, &io_err) ||
        !write_multilayer_exr(std::vector<PassImage>{filt_ref_img}, dir / "openptex_filter_ref.exr", "ViewLayer", &io_err) ||
        !write_tonemapped_png(filt_ref_img, dir / "openptex_filter_ref.png", d_opts, &io_err) ||
        !write_rgb8_png(out_w, out_h, diff_mip_rgb, dir / "diff_gpu_vs_openptex_10x.png", &io_err) ||
        !write_rgb8_png(out_w, out_h, diff_filt_rgb, dir / "diff_gpu_vs_filter_10x.png", &io_err) ||
        !write_rgb8_png(out_w, out_h, boundary_mask_rgb, dir / "ptex_face_boundary_mask.png", &io_err)) {
        std::cerr << "ERROR writing parity outputs in '" << dir.string() << "': " << io_err << '\n';
        return false;
    }

    std::ofstream jf(dir / "parity_report.json");
    if (jf) {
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
           << "  \"mip_mode\": \"" << (args.mip_mode == LuisaTextureMipMode::isotropic ? "isotropic" : "mip0") << "\",\n"
           << "  \"hits\": " << hit_total << ",\n"
           << "  \"pos_matched\": " << matched_total << ",\n"
           << "  \"grazing_skipped\": " << grazing_mismatches << ",\n";
        write_json_b("vs_mipmatched_all", vs_mip_all, true);
        write_json_b("vs_mipmatched_interior", vs_mip_interior, true);
        write_json_b("vs_mipmatched_boundary", vs_mip_bound, true);
        write_json_b("vs_mipmatched_subtri0", vs_mip_sub0, true);
        write_json_b("vs_mipmatched_subtri1", vs_mip_sub1, true);
        write_json_b("vs_mipmatched_diag", vs_mip_diag, true);
        write_json_b("vs_ptexfilter_all", vs_filt_all, true);
        write_json_b("vs_flat_fallback_all", vs_flat_all, false);
        jf << "}\n";
    }
    return true;
}
#endif

}// namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);

    CliArgs args;
    if (!parse_cli(argc, argv, args)) {
        return EXIT_FAILURE;
    }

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
        if (!inspect_usd_prims(args.usd_path, args.element, std::cout, &err)) {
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

    UsdLoadOptions load_opts{};
    load_opts.include_point_instancers = args.include_pi;
    load_opts.include_curves = args.include_curves;
    load_opts.include_volumes = args.include_volumes;
    load_opts.enable_ptex_textures = args.enable_ptex;
    load_opts.enable_displacement = args.enable_displacement;
    load_opts.subdiv_level = args.subdiv_level;
    load_opts.flat_cage = args.flat_cage;
    load_opts.load_payloads = args.load_payloads;
    load_opts.merge_static_meshes = args.merge_static_meshes;
    load_opts.texture_limit = args.texture_limit;
    load_opts.camera_name = args.camera;
    load_opts.element_filter = args.element;
    load_opts.curves_elements = args.curves_elements;
    load_opts.instancers_elements = args.instancers_elements;
    load_opts.debug_foliage_color = args.debug_foliage_color;
    load_opts.albedo_only_override = args.albedo_only;
    load_opts.raw_ptex_only_override = args.raw_ptex_only;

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
    backend_opts.direct_texture_mip_mode = args.mip_mode;
    backend_opts.virtual_texture_cache.mip_mode = args.mip_mode;
    backend_opts.virtual_texture_cache.physical_tile_size = args.vt_tile_size;
    backend_opts.virtual_texture_cache.enable_preflight = args.vt_preflight;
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
    if (args.box_filter) {
        rset.pixel_filter = PixelFilter::box;
        rset.filter_width = 1.0e-5f;
    } else {
        rset.pixel_filter = PixelFilter::blackman_harris;
        rset.filter_width = 1.5f;
    }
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
    if (!args.verify_ptex_parity_dir.empty() && args.save_aovs_dir.empty()) {
        rset.passes.push_back(PassRequest{
            .kind = PassKind::geometric_normal, .name = "GeometricNormal", .channels = 3u});
    }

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

    std::vector<PassImage> output_images;
    output_images.reserve(sink.images().size());
    for (const auto &img : sink.images()) {
        if (args.crop) {
            output_images.push_back(extract_cropped_pass(img, *args.crop));
        } else {
            output_images.push_back(img);
        }
    }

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

    const TelemetryMem mem = query_memory_telemetry();
    const double mean_lum =
        sum_lum /
        static_cast<double>(std::max<std::size_t>(
            1u,
            static_cast<std::size_t>(combined->extent.width) *
                static_cast<std::size_t>(combined->extent.height)));

    std::cout << "Render Complete: backend=" << args.backend
              << " scheduler=" << args.scheduler
              << " extent=" << combined->extent.width << "x" << combined->extent.height
              << " full_extent=" << args.width << "x" << args.height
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
                output_images, args.out_exr, "ViewLayer", &io_err)) {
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
    if (!args.verify_ptex_parity_dir.empty()) {
#ifdef PSYCLES_HAS_PTEX
        const PassImage *ng_pass = nullptr;
        for (const auto &img : output_images) {
            if (img.pass.kind == PassKind::geometric_normal) {
                ng_pass = &img;
            }
        }
        if (!run_ptex_parity_verification(snap, args, combined, ng_pass)) {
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
