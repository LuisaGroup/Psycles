#include "options.h"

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

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>

namespace psycles::apps::usd {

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


} // namespace psycles::apps::usd
