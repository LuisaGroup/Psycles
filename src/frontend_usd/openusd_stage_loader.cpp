#include "catmull_clark_subdiv.h"

#include <psycles/frontend_usd/usd_scene_loader.h>

#include <psycles/compiler/direct_material_builder.h>
#include <psycles/compiler/usd_material_frontend.h>
#include <psycles/contract/shader_graph.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef PSYCLES_HAS_OPENUSD

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4127 4244 4267 4305 4996)
#endif

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/value.h>
#include <pxr/usd/ar/resolver.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/collectionAPI.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/basisCurves.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/imageable.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdLux/diskLight.h>
#include <pxr/usd/usdLux/distantLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdLux/rectLight.h>
#include <pxr/usd/usdLux/sphereLight.h>
#include <pxr/usd/usdShade/connectableAPI.h>
#include <pxr/usd/usdShade/input.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/output.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdShade/tokens.h>
#include <pxr/usd/usdVol/volume.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

#ifdef PSYCLES_USD_HAS_OIIO
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wunused-parameter"
#endif
#include <OpenImageIO/filesystem.h>
#include <OpenImageIO/imagebuf.h>
#include <OpenImageIO/imagebufalgo.h>
#include <OpenImageIO/imageio.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

#endif// PSYCLES_HAS_OPENUSD

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#endif

namespace psycles::frontend_usd {

#ifdef PSYCLES_HAS_OPENUSD
namespace {

using namespace psycles::contract;
using namespace psycles::compiler;

[[nodiscard]] bool is_apple_double(const std::filesystem::path &p) noexcept {
    const auto fn = p.filename().string();
    return fn.starts_with("._");
}

[[nodiscard]] std::string to_lower_ascii(std::string_view sv) {
    std::string out{sv};
    for (char &ch : out) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    return out;
}

[[nodiscard]] Mat4f mat4d_to_core_mat4f(const pxr::GfMatrix4d &gf) noexcept {
    // pxr::GfMatrix4d stores row-vector matrices (`v_row * M`), so row `c` of `gf`
    // is column `c` of column-major `Mat4f`.
    Mat4f m{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            m.elements[static_cast<std::size_t>(col * 4 + row)] =
                static_cast<float>(gf[col][row]);
        }
    }
    return m;
}

[[nodiscard]] Vec3f transform_point_mat4(
    const Mat4f &m,
    const Vec3f &p) noexcept {
    return {
        m.elements[0u] * p.x + m.elements[4u] * p.y + m.elements[8u] * p.z +
            m.elements[12u],
        m.elements[1u] * p.x + m.elements[5u] * p.y + m.elements[9u] * p.z +
            m.elements[13u],
        m.elements[2u] * p.x + m.elements[6u] * p.y + m.elements[10u] * p.z +
            m.elements[14u]};
}

[[nodiscard]] float mat3_determinant_mat4(const Mat4f &m) noexcept {
    const float a00 = m.elements[0u], a01 = m.elements[4u], a02 = m.elements[8u];
    const float a10 = m.elements[1u], a11 = m.elements[5u], a12 = m.elements[9u];
    const float a20 = m.elements[2u], a21 = m.elements[6u], a22 = m.elements[10u];
    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = -(a10 * a22 - a12 * a20);
    const float c02 = a10 * a21 - a11 * a20;
    return a00 * c00 + a01 * c01 + a02 * c02;
}

[[nodiscard]] std::array<float, 9u> normal_matrix_3x3(const Mat4f &m) noexcept {
    const float a00 = m.elements[0u], a01 = m.elements[4u], a02 = m.elements[8u];
    const float a10 = m.elements[1u], a11 = m.elements[5u], a12 = m.elements[9u];
    const float a20 = m.elements[2u], a21 = m.elements[6u], a22 = m.elements[10u];

    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = -(a10 * a22 - a12 * a20);
    const float c02 = a10 * a21 - a11 * a20;
    const float c10 = -(a01 * a22 - a02 * a21);
    const float c11 = a00 * a22 - a02 * a20;
    const float c12 = -(a00 * a21 - a01 * a20);
    const float c20 = a01 * a12 - a02 * a11;
    const float c21 = -(a00 * a12 - a02 * a10);
    const float c22 = a00 * a11 - a01 * a10;

    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::abs(det) <= 1.0e-18f) {
        return {1.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 1.0f};
    }
    const float inv_det = 1.0f / det;
    // Transpose of cofactor matrix / det is (M^{-1})^T, stored column-major?
    // Actually rows of cofactor/det = columns of M^{-T}, so multiply directly as:
    return {
        c00 * inv_det, c01 * inv_det, c02 * inv_det,
        c10 * inv_det, c11 * inv_det, c12 * inv_det,
        c20 * inv_det, c21 * inv_det, c22 * inv_det};
}

[[nodiscard]] Vec3f transform_normal_3x3(
    const std::array<float, 9u> &nmat,
    const Vec3f &n) noexcept {
    const float x = nmat[0u] * n.x + nmat[1u] * n.y + nmat[2u] * n.z;
    const float y = nmat[3u] * n.x + nmat[4u] * n.y + nmat[5u] * n.z;
    const float z = nmat[6u] * n.x + nmat[7u] * n.y + nmat[8u] * n.z;
    const float len2 = x * x + y * y + z * z;
    if (len2 <= 1.0e-20f) {
        return {0.0f, 0.0f, 1.0f};
    }
    const float inv = 1.0f / std::sqrt(len2);
    return {x * inv, y * inv, z * inv};
}

[[nodiscard]] Vec3f extract_euler_xyz_from_mat4(const Mat4f &m) noexcept {
    // Decompose column-major 3x3 R = Rz(z) * Ry(y) * Rx(x).
    const float r00 = m.elements[0u];
    const float r10 = m.elements[1u];
    const float r20 = m.elements[2u];
    const float r21 = m.elements[6u];
    const float r22 = m.elements[10u];
    const float r01 = m.elements[4u];
    const float r11 = m.elements[5u];

    const float sy = std::clamp(-r20, -1.0f, 1.0f);
    const float ry = std::asin(sy);
    if (std::abs(std::cos(ry)) > 1.0e-5f) {
        const float rx = std::atan2(r21, r22);
        const float rz = std::atan2(r10, r00);
        return {rx, ry, rz};
    }
    const float rx = std::atan2(-r01, r11);
    return {rx, ry, 0.0f};
}

[[nodiscard]] std::optional<int> read_camera_visibility_primvar(
    const pxr::UsdPrim &prim) {
    static const pxr::TfToken kTok("primvars:ri:attributes:visibility:camera");
    if (const auto attr = prim.GetAttribute(kTok); attr && attr.HasAuthoredValue()) {
        int val_int = 1;
        if (attr.Get(&val_int)) {
            return val_int;
        }
        bool val_bool = true;
        if (attr.Get(&val_bool)) {
            return val_bool ? 1 : 0;
        }
        float val_float = 1.0f;
        if (attr.Get(&val_float)) {
            return val_float != 0.0f ? 1 : 0;
        }
    }
    return std::nullopt;
}

[[nodiscard]] std::filesystem::path resolve_asset_disk_path(
    const pxr::SdfAssetPath &asset,
    const std::filesystem::path &stage_dir) {
    if (!asset.GetResolvedPath().empty()) {
        std::filesystem::path p{asset.GetResolvedPath()};
        if (!is_apple_double(p)) {
            return p.lexically_normal();
        }
    }
    const auto &raw = asset.GetAssetPath();
    if (!raw.empty()) {
        std::filesystem::path p{raw};
        if (p.is_relative()) {
            p = stage_dir / p;
        }
        if (!is_apple_double(p)) {
            return p.lexically_normal();
        }
    }
    return {};
}

[[nodiscard]] std::optional<UsdShaderValue> vt_to_usd_shader_value(
    const pxr::VtValue &val,
    const std::filesystem::path &stage_dir) {
    if (val.IsEmpty()) {
        return std::nullopt;
    }
    if (val.IsHolding<float>()) {
        return val.UncheckedGet<float>();
    }
    if (val.IsHolding<double>()) {
        return val.UncheckedGet<double>();
    }
    if (val.IsHolding<int>()) {
        return static_cast<std::int64_t>(val.UncheckedGet<int>());
    }
    if (val.IsHolding<std::int64_t>()) {
        return val.UncheckedGet<std::int64_t>();
    }
    if (val.IsHolding<bool>()) {
        return val.UncheckedGet<bool>();
    }
    if (val.IsHolding<pxr::GfVec2f>()) {
        const auto v = val.UncheckedGet<pxr::GfVec2f>();
        return Vec2f{v[0], v[1]};
    }
    if (val.IsHolding<pxr::GfVec2d>()) {
        const auto v = val.UncheckedGet<pxr::GfVec2d>();
        return Vec2f{static_cast<float>(v[0]), static_cast<float>(v[1])};
    }
    if (val.IsHolding<pxr::GfVec3f>()) {
        const auto v = val.UncheckedGet<pxr::GfVec3f>();
        return Vec3f{v[0], v[1], v[2]};
    }
    if (val.IsHolding<pxr::GfVec3d>()) {
        const auto v = val.UncheckedGet<pxr::GfVec3d>();
        return Vec3f{static_cast<float>(v[0]),
                     static_cast<float>(v[1]),
                     static_cast<float>(v[2])};
    }
    if (val.IsHolding<pxr::TfToken>()) {
        return val.UncheckedGet<pxr::TfToken>().GetString();
    }
    if (val.IsHolding<std::string>()) {
        return val.UncheckedGet<std::string>();
    }
    if (val.IsHolding<pxr::SdfAssetPath>()) {
        const auto p = resolve_asset_disk_path(
            val.UncheckedGet<pxr::SdfAssetPath>(), stage_dir);
        return UsdShaderAsset{.path = p.string()};
    }
    return std::nullopt;
}

[[nodiscard]] std::string signature_of_value(const UsdShaderValue &val) {
    std::ostringstream os;
    std::visit(
        [&](const auto &v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, Vec2f>) {
                os << "v2(" << v.x << ',' << v.y << ')';
            } else if constexpr (std::is_same_v<T, Vec3f>) {
                os << "v3(" << v.x << ',' << v.y << ',' << v.z << ')';
            } else if constexpr (std::is_same_v<T, UsdShaderAsset>) {
                os << "a(" << v.path << ')';
            } else if constexpr (std::is_same_v<T, bool>) {
                os << "b(" << (v ? 1 : 0) << ')';
            } else {
                os << v;
            }
        },
        val);
    return os.str();
}

[[nodiscard]] bool is_known_moana_primvar_override(std::string_view name) noexcept {
    return name == "alpha" || name == "anisotropic" || name == "baseColor" ||
           name == "clearcoat" || name == "clearcoatGloss" ||
           name == "diffuseGain" || name == "diffuseTransmission" ||
           name == "diffuseTransmitColor" || name == "diffuseTransmitGain" ||
           name == "displacementMap" || name == "dispOffset" ||
           name == "dispRemapMode" || name == "dispScale" ||
           name == "glassRoughness" || name == "ior" || name == "metallic" ||
           name == "reflectionGain" || name == "refractionGain" ||
           name == "roughness" || name == "sheen" || name == "sheenTint" ||
           name == "specularTint" || name == "specularTransmission" ||
           name == "surfaceMap" || name == "thinSurface" ||
           name == "transmittanceColor" || name == "transmittanceDistance";
}

struct LoadedEnvPreview {
    std::uint32_t width{};
    std::uint32_t height{};
    std::vector<Vec3f> pixels;
};

[[nodiscard]] float srgb_to_linear_channel(float c) noexcept {
    c = std::clamp(c, 0.0f, 1.0f);
    if (c <= 0.04045f) {
        return c / 12.92f;
    }
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

[[nodiscard]] std::optional<ImageDesc> load_image_for_stage(
    const std::filesystem::path &disk_path,
    ImageColorSpace color_space,
    std::uint32_t texture_limit,
    std::vector<std::string> &diagnostics,
    LoadedEnvPreview *env_preview_out = nullptr) {
    if (disk_path.empty() || is_apple_double(disk_path)) {
        return std::nullopt;
    }
    if (!std::filesystem::exists(disk_path)) {
        diagnostics.push_back("Missing image file '" + disk_path.string() + "'");
        return std::nullopt;
    }

    const auto ext = to_lower_ascii(disk_path.extension().string());
    if (ext == ".ptx") {
        ImageDesc image;
        image.name = disk_path.filename().string();
        image.source_format = "ptex";
        image.color_space = color_space;
        image.alpha_type = ImageAlphaType::straight;
        image.width = 0u;
        image.height = 0u;
        image.source_path = disk_path.string();
        return image;
    }
    const bool is_hdr_ext = (ext == ".exr" || ext == ".hdr" || ext == ".tex" ||
                             ext == ".tif" || ext == ".tiff" || ext == ".pfm");

#ifdef PSYCLES_USD_HAS_OIIO
    if (texture_limit > 0u || ext == ".tex" || ext == ".tif" || ext == ".tiff" ||
        env_preview_out != nullptr) {
        auto in = OIIO::ImageInput::open(disk_path.string());
        if (in) {
            int chosen_subimage = 0;
            int chosen_miplevel = 0;
            OIIO::ImageSpec chosen_spec = in->spec();
            auto maybe_select = [&](int sub, int mip, const OIIO::ImageSpec &s) {
                if (sub == 0 && mip == 0) {
                    chosen_subimage = 0;
                    chosen_miplevel = 0;
                    chosen_spec = s;
                    return;
                }
                if (texture_limit == 0u) {
                    return;
                }
                const int cmax = std::max(chosen_spec.width, chosen_spec.height);
                const int smax = std::max(s.width, s.height);
                const int lim = static_cast<int>(texture_limit);
                if ((cmax < lim && smax > cmax) ||
                    (smax >= lim && smax < cmax)) {
                    chosen_subimage = sub;
                    chosen_miplevel = mip;
                    chosen_spec = s;
                }
            };
            int mip = 0;
            while (in->seek_subimage(0, mip)) {
                maybe_select(0, mip, in->spec());
                ++mip;
            }
            if (mip <= 1) {
                int sub = 1;
                while (in->seek_subimage(sub, 0)) {
                    maybe_select(sub, 0, in->spec());
                    ++sub;
                }
            }

            if (in->seek_subimage(chosen_subimage, chosen_miplevel)) {
                const int w = std::max(chosen_spec.width, 1);
                const int h = std::max(chosen_spec.height, 1);
                const int nch = std::clamp(chosen_spec.nchannels, 1, 4);
                std::vector<float> pixels(
                    static_cast<std::size_t>(w) *
                    static_cast<std::size_t>(h) *
                    static_cast<std::size_t>(nch),
                    0.0f);
                const bool read_ok = in->read_image(
                    chosen_subimage, chosen_miplevel, 0, nch,
                    OIIO::TypeDesc::FLOAT, pixels.data());
                in->close();
                if (read_ok) {
                    if (is_hdr_ext) {
                        for (float &v : pixels) {
                            v = std::isfinite(v) ? std::max(v, 0.0f) : 0.0f;
                        }
                    }
                    int dst_w = w;
                    int dst_h = h;
                    OIIO::ImageBuf src_buf(
                        OIIO::ImageSpec(w, h, nch, OIIO::TypeDesc::FLOAT),
                        pixels.data());
                    OIIO::ImageBuf out_buf;
                    const bool need_resize =
                        (texture_limit > 0u &&
                         (w > static_cast<int>(texture_limit) ||
                          h > static_cast<int>(texture_limit)));
                    if (need_resize) {
                        const double scale =
                            static_cast<double>(texture_limit) /
                            static_cast<double>(std::max(w, h));
                        dst_w = std::max(1, static_cast<int>(std::lround(w * scale)));
                        dst_h = std::max(1, static_cast<int>(std::lround(h * scale)));
                        out_buf.reset(OIIO::ImageSpec(
                            dst_w, dst_h, nch, OIIO::TypeDesc::FLOAT));
                        OIIO::ImageBufAlgo::resize(
                            out_buf, src_buf, "triangle", 0.0f,
                            OIIO::ROI(0, dst_w, 0, dst_h, 0, 1, 0, nch));
                    } else {
                        out_buf = std::move(src_buf);
                    }

                    if (env_preview_out != nullptr) {
                        int pw = dst_w;
                        int ph = dst_h;
                        if (pw > 512 || ph > 256) {
                            const double ps = std::min(
                                512.0 / static_cast<double>(dst_w),
                                256.0 / static_cast<double>(dst_h));
                            pw = std::max(1, static_cast<int>(std::lround(dst_w * ps)));
                            ph = std::max(1, static_cast<int>(std::lround(dst_h * ps)));
                        }
                        OIIO::ImageBuf pv_buf;
                        const OIIO::ImageBuf *src_pv = &out_buf;
                        if (pw != dst_w || ph != dst_h) {
                            pv_buf.reset(OIIO::ImageSpec(
                                pw, ph, nch, OIIO::TypeDesc::FLOAT));
                            OIIO::ImageBufAlgo::resize(
                                pv_buf, out_buf, "triangle", 0.0f,
                                OIIO::ROI(0, pw, 0, ph, 0, 1, 0, nch));
                            src_pv = &pv_buf;
                        }
                        const auto *pptr =
                            static_cast<const float *>(src_pv->localpixels());
                        if (pptr != nullptr) {
                            const std::size_t npx =
                                static_cast<std::size_t>(pw) *
                                static_cast<std::size_t>(ph);
                            env_preview_out->width = static_cast<std::uint32_t>(pw);
                            env_preview_out->height = static_cast<std::uint32_t>(ph);
                            env_preview_out->pixels.resize(npx);
                            const bool lin_from_srgb =
                                (color_space == ImageColorSpace::srgb);
                            for (std::size_t i = 0u; i < npx; ++i) {
                                const float *px =
                                    pptr + i * static_cast<std::size_t>(nch);
                                float r = px[0];
                                float g = (nch >= 2) ? px[1] : r;
                                float b = (nch >= 3) ? px[2] : r;
                                r = std::isfinite(r) ? std::max(r, 0.0f) : 0.0f;
                                g = std::isfinite(g) ? std::max(g, 0.0f) : 0.0f;
                                b = std::isfinite(b) ? std::max(b, 0.0f) : 0.0f;
                                if (lin_from_srgb) {
                                    r = srgb_to_linear_channel(r);
                                    g = srgb_to_linear_channel(g);
                                    b = srgb_to_linear_channel(b);
                                }
                                env_preview_out->pixels[i] = {r, g, b};
                            }
                        }
                    }

                    const std::string out_ext = is_hdr_ext ? "exr" : "png";
                    const std::string hint =
                        disk_path.stem().string() + "." + out_ext;
                    OIIO::ImageSpec enc_spec(
                        dst_w, dst_h, nch,
                        is_hdr_ext ? OIIO::TypeDesc::HALF
                                   : OIIO::TypeDesc::UINT8);
                    if (is_hdr_ext) {
                        enc_spec.attribute("compression", "zip");
                    }
                    std::vector<std::uint8_t> encoded;
                    OIIO::Filesystem::IOVecOutput io_out(encoded);
                    if (auto out = OIIO::ImageOutput::create(hint, &io_out);
                        out && out->set_ioproxy(&io_out) &&
                        out->open(hint, enc_spec) &&
                        out->write_image(
                            OIIO::TypeDesc::FLOAT,
                            out_buf.localpixels())) {
                        out->close();
                        ImageDesc desc;
                        desc.name = hint;
                        desc.source_format = out_ext;
                        desc.color_space = color_space;
                        desc.width = static_cast<std::uint32_t>(dst_w);
                        desc.height = static_cast<std::uint32_t>(dst_h);
                        desc.source_path = disk_path.string();
                        desc.encoded_data = std::move(encoded);
                        return desc;
                    }
                }
            } else {
                in->close();
            }
        }
    }
#endif

    // Raw file fallback when texture_limit doesn't require transcoding.
    if (ext == ".tex" || ext == ".tif" || ext == ".tiff") {
        diagnostics.push_back(
            "Unable to decode .tex image '" + disk_path.string() + "'");
        return std::nullopt;
    }
    std::ifstream ifs(disk_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        diagnostics.push_back(
            "Unable to open image '" + disk_path.string() + "'");
        return std::nullopt;
    }
    const auto sz = static_cast<std::size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<std::uint8_t> raw(sz);
    if (!ifs.read(reinterpret_cast<char *>(raw.data()),
                  static_cast<std::streamsize>(sz))) {
        return std::nullopt;
    }
    ImageDesc desc;
    desc.name = disk_path.filename().string();
    desc.source_format = ext.starts_with('.') ? ext.substr(1u) : ext;
    desc.color_space = color_space;
    desc.source_path = disk_path.string();
    desc.encoded_data = std::move(raw);
    return desc;
}

[[nodiscard]] std::vector<std::string> split_filter_tokens(
    std::string_view spec) {
    std::vector<std::string> tokens;
    std::size_t pos = 0u;
    while (pos < spec.size()) {
        const std::size_t sep = spec.find_first_of(",; ", pos);
        const std::string_view part =
            (sep == std::string_view::npos) ? spec.substr(pos)
                                            : spec.substr(pos, sep - pos);
        if (!part.empty()) {
            std::string normalized{part};
            while (!normalized.empty() && normalized.front() == '/') {
                normalized.erase(normalized.begin());
            }
            if (const auto slash = normalized.rfind('/');
                slash != std::string::npos) {
                normalized = normalized.substr(slash + 1u);
            }
            if (!normalized.empty()) {
                tokens.push_back(std::move(normalized));
            }
        }
        if (sep == std::string_view::npos) {
            break;
        }
        pos = sep + 1u;
    }
    return tokens;
}

[[nodiscard]] bool element_tokens_allow_prim(
    const std::vector<std::string> &filter_tokens,
    const pxr::UsdPrim &prim) {
    if (filter_tokens.empty()) {
        return true;
    }
    const std::string pstr = prim.GetPath().GetString();
    const std::string name = prim.GetName().GetString();
    for (const auto &tok : filter_tokens) {
        if (name == tok) {
            return true;
        }
        if (pstr == "/" + tok ||
            pstr.starts_with("/" + tok + "/") ||
            pstr.find("/" + tok + "/") != std::string::npos ||
            pstr.ends_with("/" + tok)) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool is_foliage_debug_match(std::string_view text) noexcept {
    if (text.empty()) {
        return false;
    }
    const std::string lo = to_lower_ascii(text);
    constexpr std::array<std::string_view, 13u> kKeywords{{
        "foliage", "leaf", "leaves", "frond", "needle", "grass",
        "fern", "pine", "bonsai_leaf", "shrub", "branch_leaf",
        "xgbonsai", "xgfrond"}};
    for (const auto kw : kKeywords) {
        if (lo.find(kw) != std::string::npos) {
            return true;
        }
    }
    return false;
}

struct DomeLightRecord {
    std::string name;
    std::string prim_path;
    Vec3f color{1.0f, 1.0f, 1.0f};
    float strength{1.0f};
    std::optional<ImageId> image;
    bool is_srgb{false};
    Vec3f rotation_rad{0.0f, 0.0f, 0.0f};
    std::optional<int> cam_vis;
    bool excludes_root{false};
};

struct MeshBucket {
    std::string name;
    std::string first_prim_path;
    std::size_t prim_count{0u};
    TriangleMeshDesc mesh;
    std::map<MaterialId, std::uint32_t> slot_lookup;
    bool has_normals{false};
    bool has_uvs{false};
    bool has_ptex_face_id{false};
    bool has_ptex_uv{false};
};

struct MergeBucketKey {
    std::int32_t cx{};
    std::int32_t cy{};
    std::int32_t cz{};
    bool has_normals{};
    bool has_uvs{};
    bool has_ptex_face_id{};
    bool has_ptex_uv{};

    [[nodiscard]] auto operator<=>(const MergeBucketKey &) const = default;
};

struct ProtoBucket {
    TriangleMeshDesc mesh;
    std::vector<MaterialId> default_material_slots;
    bool has_normals{false};
    bool has_uvs{false};
    bool has_ptex_face_id{false};
    bool has_ptex_uv{false};
};

struct ProtoSubSlot {
    std::size_t bucket_idx{};
    std::uint32_t slot_idx{};
    std::uint64_t tri_count{};
};

struct ProtoInstanceRec {
    std::string inst_root_path;
    Mat4f world_core;
    std::unordered_map<
        std::size_t,
        std::unordered_map<std::uint32_t, MaterialId>>
        bucket_slot_overrides;
};

struct ProtoGroup {
    std::string proto_key;
    std::vector<ProtoBucket> buckets;
    std::unordered_map<std::string, ProtoSubSlot> sub_mesh_slots;
    std::vector<ProtoInstanceRec> instances;
    std::unordered_map<std::string, std::size_t> instance_index_by_path;
};

inline void sig_append_u8(std::string &out, std::uint8_t v) {
    out.push_back(static_cast<char>(v));
}

template <typename T>
inline void sig_append_pod(std::string &out, const T &v) {
    out.append(reinterpret_cast<const char *>(&v), sizeof(T));
}

inline void sig_append_f32(std::string &out, float f) {
    if (f == 0.0f) {
        f = 0.0f;
    }
    const auto bits = std::bit_cast<std::uint32_t>(f);
    sig_append_pod(out, bits);
}

inline void sig_append_str(std::string &out, std::string_view sv) {
    const auto n = static_cast<std::uint64_t>(sv.size());
    sig_append_pod(out, n);
    out.append(sv.data(), sv.size());
}

inline void sig_append_socket_value(std::string &out, const SocketValue &sv) {
    sig_append_u8(out, static_cast<std::uint8_t>(sv.type));
    sig_append_u8(out, static_cast<std::uint8_t>(sv.value.index()));
    std::visit(
        [&](const auto &v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, bool>) {
                sig_append_u8(out, v ? 1u : 0u);
            } else if constexpr (std::is_same_v<T, std::int64_t> ||
                                 std::is_same_v<T, std::uint64_t>) {
                sig_append_pod(out, v);
            } else if constexpr (std::is_same_v<T, float>) {
                sig_append_f32(out, v);
            } else if constexpr (std::is_same_v<T, Vec2f>) {
                sig_append_f32(out, v.x);
                sig_append_f32(out, v.y);
            } else if constexpr (std::is_same_v<T, Vec3f>) {
                sig_append_f32(out, v.x);
                sig_append_f32(out, v.y);
                sig_append_f32(out, v.z);
            } else if constexpr (std::is_same_v<T, Vec4f>) {
                sig_append_f32(out, v.x);
                sig_append_f32(out, v.y);
                sig_append_f32(out, v.z);
                sig_append_f32(out, v.w);
            } else if constexpr (std::is_same_v<T, Mat4f>) {
                for (float e : v.elements) {
                    sig_append_f32(out, e);
                }
            } else if constexpr (std::is_same_v<T, std::string>) {
                sig_append_str(out, v);
            }
        },
        sv.value);
}

[[nodiscard]] std::string canonical_material_signature(const MaterialDesc &mat) {
    std::string sig;
    sig.reserve(512u);

    sig_append_u8(sig, mat.use_transparent_shadow ? 1u : 0u);
    sig_append_u8(sig, mat.use_bump_map_correction ? 1u : 0u);
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.emission_sampling));
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.volume_sampling));
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.volume_interpolation));
    sig_append_u8(sig, static_cast<std::uint8_t>(mat.displacement_method));
    sig_append_f32(sig, mat.dispersion_abbe);
    if (mat.cycles_compat) {
        sig_append_u8(sig, 1u);
        sig_append_u8(sig, mat.cycles_compat->shader_index ? 1u : 0u);
        if (mat.cycles_compat->shader_index) {
            sig_append_pod(sig, *mat.cycles_compat->shader_index);
        }
        sig_append_pod(sig, mat.cycles_compat->pass_id);
    } else {
        sig_append_u8(sig, 0u);
    }

    constexpr std::array<ShaderDomain, 4u> kDomains{
        ShaderDomain::surface,
        ShaderDomain::volume,
        ShaderDomain::surface_normal,
        ShaderDomain::displacement};
    std::unordered_map<std::uint32_t, std::uint32_t> id_map;
    std::vector<const ShaderNode *> order;

    auto visit = [&](auto &self, NodeId nid) -> std::uint32_t {
        if (const auto it = id_map.find(nid.value); it != id_map.end()) {
            return it->second;
        }
        const auto dense = static_cast<std::uint32_t>(order.size());
        id_map.emplace(nid.value, dense);
        const ShaderNode *node = mat.shader.find(nid);
        order.push_back(node);
        if (node != nullptr) {
            for (const auto &[in_name, binding] : node->inputs) {
                static_cast<void>(in_name);
                if (binding.source) {
                    static_cast<void>(self(self, binding.source->node));
                }
            }
        }
        return dense;
    };

    for (const ShaderDomain dom : kDomains) {
        if (const auto &root = mat.shader.root(dom)) {
            sig_append_u8(sig, 1u);
            const auto mapped = visit(visit, root->node);
            sig_append_pod(sig, mapped);
            sig_append_str(sig, root->socket);
        } else {
            sig_append_u8(sig, 0u);
        }
    }

    const auto node_count = static_cast<std::uint32_t>(order.size());
    sig_append_pod(sig, node_count);
    for (const ShaderNode *node : order) {
        if (node == nullptr) {
            sig_append_u8(sig, 0u);
            continue;
        }
        sig_append_u8(sig, 1u);
        sig_append_str(sig, node->type);
        if (node->blender_compat) {
            sig_append_u8(sig, 1u);
            sig_append_u8(sig, static_cast<std::uint8_t>(node->blender_compat->origin));
        } else {
            sig_append_u8(sig, 0u);
        }

        const auto prop_count = static_cast<std::uint32_t>(node->properties.size());
        sig_append_pod(sig, prop_count);
        for (const auto &[pname, pval] : node->properties) {
            sig_append_str(sig, pname);
            sig_append_socket_value(sig, pval);
        }

        const auto in_count = static_cast<std::uint32_t>(node->inputs.size());
        sig_append_pod(sig, in_count);
        for (const auto &[iname, binding] : node->inputs) {
            sig_append_str(sig, iname);
            if (binding.source) {
                sig_append_u8(sig, 1u);
                sig_append_pod(sig, id_map.at(binding.source->node.value));
                sig_append_str(sig, binding.source->socket);
            } else {
                sig_append_u8(sig, 0u);
            }
            if (binding.value) {
                sig_append_u8(sig, 1u);
                sig_append_socket_value(sig, *binding.value);
            } else {
                sig_append_u8(sig, 0u);
            }
        }
    }
    return sig;
}

[[nodiscard]] bool extract_usd_shader_network(
    const pxr::UsdShadeMaterial &mat,
    const pxr::UsdPrim *mesh_prim,
    const std::filesystem::path &stage_dir,
    UsdShaderNetwork &net,
    std::string &override_sig,
    std::set<std::string> &unknown_shaders) {
    net.material_name = mat.GetPrim().GetPath().GetString();

    static const pxr::TfToken kRi("ri");
    static const pxr::TfToken kGlslfx("glslfx");

    auto get_surf = [&](const pxr::TfToken &ctx) {
        return ctx.IsEmpty() ? mat.GetSurfaceOutput() : mat.GetSurfaceOutput(ctx);
    };
    auto get_vol = [&](const pxr::TfToken &ctx) {
        return ctx.IsEmpty() ? mat.GetVolumeOutput() : mat.GetVolumeOutput(ctx);
    };

    pxr::UsdShadeOutput surf_out = get_surf(kRi);
    if (!surf_out || !surf_out.HasConnectedSource()) {
        surf_out = get_surf(pxr::TfToken{});
    }
    if (!surf_out || !surf_out.HasConnectedSource()) {
        surf_out = get_surf(kGlslfx);
    }

    pxr::UsdShadeOutput vol_out = get_vol(kRi);
    if (!vol_out || !vol_out.HasConnectedSource()) {
        vol_out = get_vol(pxr::TfToken{});
    }

    auto get_disp = [&](const pxr::TfToken &ctx) {
        return ctx.IsEmpty() ? mat.GetDisplacementOutput()
                             : mat.GetDisplacementOutput(ctx);
    };
    pxr::UsdShadeOutput disp_out = get_disp(kRi);
    if (!disp_out || !disp_out.HasConnectedSource()) {
        disp_out = get_disp(pxr::TfToken{});
    }

    if ((!surf_out || !surf_out.HasConnectedSource()) &&
        (!vol_out || !vol_out.HasConnectedSource())) {
        return false;
    }

    const pxr::SdfPath mat_path = mat.GetPrim().GetPath();

    // Capture Material interface inputs.
    for (const auto &in : mat.GetInputs()) {
        UsdShaderInput uin;
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (in.GetConnectedSource(&src, &src_name, &src_type)) {
            if (src.GetPrim().GetPath() == mat_path) {
                uin.connection = UsdShaderConnection{
                    .node = "__material__",
                    .output = src_name.GetString()};
            } else {
                uin.connection = UsdShaderConnection{
                    .node = src.GetPrim().GetPath().GetString(),
                    .output = src_name.GetString()};
            }
        } else {
            pxr::VtValue val;
            if (in.Get(&val) && !val.IsEmpty()) {
                uin.value = vt_to_usd_shader_value(val, stage_dir);
            }
        }
        net.material_inputs.insert_or_assign(in.GetBaseName().GetString(),
                                             std::move(uin));
    }

    // Apply mesh-level primvar overrides (Moana encodes per-mesh look overrides
    // as `primvars:*` matching Material interface inputs).
    if (mesh_prim != nullptr) {
        pxr::UsdGeomPrimvarsAPI pv_api(*mesh_prim);
        std::vector<std::pair<std::string, std::string>> sig_parts;
        for (const auto &pv : pv_api.GetPrimvars()) {
            if (!pv || !pv.HasAuthoredValue()) {
                continue;
            }
            const std::string base = pv.GetPrimvarName().GetString();
            if (!net.material_inputs.contains(base) &&
                !is_known_moana_primvar_override(base)) {
                continue;
            }
            pxr::VtValue val;
            if (!pv.Get(&val) || val.IsEmpty()) {
                continue;
            }
            if (auto sv = vt_to_usd_shader_value(val, stage_dir)) {
                sig_parts.emplace_back(base, signature_of_value(*sv));
                UsdShaderInput ov;
                ov.value = std::move(sv);
                net.material_inputs.insert_or_assign(base, std::move(ov));
            }
        }
        std::sort(sig_parts.begin(), sig_parts.end());
        for (const auto &[k, v] : sig_parts) {
            override_sig.push_back('|');
            override_sig.append(k);
            override_sig.push_back('=');
            override_sig.append(v);
        }
    }

    std::vector<pxr::UsdPrim> worklist;
    std::unordered_set<std::string> visited_paths;
    auto enqueue_source = [&](const pxr::UsdShadeConnectableAPI &src,
                              const pxr::TfToken &src_name) -> std::optional<UsdShaderConnection> {
        const auto &src_prim = src.GetPrim();
        if (!src_prim) {
            return std::nullopt;
        }
        if (src_prim.GetPath() == mat_path) {
            return UsdShaderConnection{
                .node = "__material__",
                .output = src_name.GetString()};
        }
        const std::string path_str = src_prim.GetPath().GetString();
        if (visited_paths.insert(path_str).second) {
            worklist.push_back(src_prim);
        }
        return UsdShaderConnection{
            .node = path_str,
            .output = src_name.GetString()};
    };

    if (surf_out && surf_out.HasConnectedSource()) {
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (surf_out.GetConnectedSource(&src, &src_name, &src_type)) {
            net.surface_output = enqueue_source(src, src_name);
        }
    }
    if (vol_out && vol_out.HasConnectedSource()) {
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (vol_out.GetConnectedSource(&src, &src_name, &src_type)) {
            net.volume_output = enqueue_source(src, src_name);
        }
    }
    if (disp_out && disp_out.HasConnectedSource()) {
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (disp_out.GetConnectedSource(&src, &src_name, &src_type)) {
            net.displacement_output = enqueue_source(src, src_name);
        }
    }

    for (std::size_t idx = 0u; idx < worklist.size(); ++idx) {
        const pxr::UsdPrim &sprim = worklist[idx];
        pxr::UsdShadeShader shader(sprim);
        pxr::TfToken shader_id_tok;
        if (!shader || !shader.GetShaderId(&shader_id_tok)) {
            continue;
        }
        const std::string sid = shader_id_tok.GetString();
        if (sid != "UsdPreviewSurface" && sid != "UsdUVTexture" &&
            !sid.starts_with("UsdPrimvarReader_") &&
            sid != "UsdTransform2d" &&
            !sid.starts_with("ND_") &&
            sid != "open_pbr_surface" && sid != "standard_surface" &&
            sid != "osl_script" &&
            sid != "PxrDisneyBsdf" && sid != "PxrSurface" &&
            sid != "PxrVolume" && sid != "PxrColorCorrect" &&
            sid != "PxrBlend" && sid != "PxrToFloat3" &&
            sid != "PxrBump" && sid != "PxrPtexture" &&
            sid != "HwPtexTexture_1" &&
            sid != "PxrDisplace" && sid != "PxrDispTransform") {
            unknown_shaders.insert(sid);
        }

        UsdShaderNode &unode =
            net.add_node(sprim.GetPath().GetString(), sid);
        for (const auto &in : shader.GetInputs()) {
            UsdShaderInput uin;
            pxr::UsdShadeConnectableAPI src;
            pxr::TfToken src_name;
            pxr::UsdShadeAttributeType src_type{};
            if (in.GetConnectedSource(&src, &src_name, &src_type)) {
                uin.connection = enqueue_source(src, src_name);
            }
            pxr::VtValue val;
            if (in.Get(&val) && !val.IsEmpty()) {
                uin.value = vt_to_usd_shader_value(val, stage_dir);
            }
            unode.inputs.insert_or_assign(in.GetBaseName().GetString(),
                                          std::move(uin));
        }
    }

    return net.surface_output.has_value() || net.volume_output.has_value();
}

[[nodiscard]] PtexDisplacementSpec extract_displacement_spec_from_network(
    const UsdShaderNetwork &net,
    const std::filesystem::path &stage_dir) {
    PtexDisplacementSpec spec;
    auto resolve_input = [&](const UsdShaderInput *in) -> const UsdShaderInput * {
        const UsdShaderInput *cur = in;
        int guard = 0;
        while (cur != nullptr && cur->connection &&
               (cur->connection->node.empty() || cur->connection->node == "__material__") &&
               guard++ < 8) {
            const auto it = net.material_inputs.find(cur->connection->output);
            cur = (it != net.material_inputs.end()) ? &it->second : nullptr;
        }
        return cur;
    };
    auto find_in = [&](const UsdShaderNode &n, std::initializer_list<std::string_view> names)
        -> const UsdShaderInput * {
        for (const auto nm : names) {
            if (const auto it = n.inputs.find(nm); it != n.inputs.end()) {
                return &it->second;
            }
        }
        return nullptr;
    };
    auto read_float = [&](const UsdShaderInput *in) -> std::optional<float> {
        const auto *r = resolve_input(in);
        if (r == nullptr || !r->value) return std::nullopt;
        if (const auto *f = std::get_if<float>(&*r->value)) return *f;
        if (const auto *d = std::get_if<double>(&*r->value)) return static_cast<float>(*d);
        if (const auto *i = std::get_if<std::int64_t>(&*r->value)) return static_cast<float>(*i);
        return std::nullopt;
    };
    auto read_int = [&](const UsdShaderInput *in) -> std::optional<int> {
        const auto *r = resolve_input(in);
        if (r == nullptr || !r->value) return std::nullopt;
        if (const auto *i = std::get_if<std::int64_t>(&*r->value)) return static_cast<int>(*i);
        if (const auto *f = std::get_if<float>(&*r->value)) return static_cast<int>(*f);
        return std::nullopt;
    };
    auto read_path = [&](const UsdShaderInput *in) -> std::filesystem::path {
        const auto *r = resolve_input(in);
        if (r == nullptr || !r->value) return {};
        std::string raw;
        if (const auto *a = std::get_if<UsdShaderAsset>(&*r->value)) raw = a->path;
        else if (const auto *s = std::get_if<std::string>(&*r->value)) raw = *s;
        if (raw.empty()) return {};
        std::filesystem::path p{raw};
        if (p.is_relative() && !stage_dir.empty()) p = stage_dir / p;
        p = p.lexically_normal();
        return is_apple_double(p) ? std::filesystem::path{} : p;
    };

    auto collect_disp_terms = [&](auto &self, const UsdShaderConnection &conn, int depth) -> void {
        if (depth > 8 || conn.node.empty() || conn.node == "__material__") return;
        const auto *node = net.find_node(conn.node);
        if (node == nullptr) return;
        if (node->shader_id == "PxrPtexture" || node->shader_id == "HwPtexTexture_1") {
            const auto p = read_path(find_in(*node, {"filename", "file"}));
            if (!p.empty()) {
                spec.multiply_terms.push_back(PtexDisplacementTerm{.ptex_path = p});
            }
        } else if (node->shader_id == "PxrBlend") {
            const auto *top_in = resolve_input(find_in(*node, {"topRGB", "top"}));
            const auto *bot_in = resolve_input(find_in(*node, {"bottomRGB", "bottom"}));
            if (top_in != nullptr && top_in->connection) {
                self(self, *top_in->connection, depth + 1);
            }
            if (bot_in != nullptr && bot_in->connection) {
                self(self, *bot_in->connection, depth + 1);
            }
        } else if (node->shader_id == "PxrDispTransform") {
            if (const auto rm = read_int(find_in(*node, {"dispRemapMode"}))) spec.remap_mode = *rm;
            if (const auto dc = read_float(find_in(*node, {"dispCenter", "dispOffset"}))) spec.center = *dc;
            if (const auto dh = read_float(find_in(*node, {"dispHeight"}))) spec.height = *dh;
            if (const auto dd = read_float(find_in(*node, {"dispDepth"}))) spec.depth = *dd;
            const auto *sc_in = resolve_input(find_in(*node, {"dispScalar", "dispVector"}));
            if (sc_in != nullptr && sc_in->connection) {
                self(self, *sc_in->connection, depth + 1);
            }
        }
    };

    if (net.displacement_output) {
        if (const auto *disp_node = net.find_node(net.displacement_output->node);
            disp_node != nullptr && disp_node->shader_id == "PxrDisplace") {
            if (const auto amt = read_float(find_in(*disp_node, {"dispAmount", "dispScale"}))) {
                spec.amount = *amt;
            }
            if (const auto *sc_in = resolve_input(find_in(*disp_node, {"dispScalar"}));
                sc_in != nullptr && sc_in->connection) {
                collect_disp_terms(collect_disp_terms, *sc_in->connection, 0);
            }
        } else {
            collect_disp_terms(collect_disp_terms, *net.displacement_output, 0);
        }
    }

    if (std::abs(spec.amount) <= 1.0e-7f) {
        if (const auto it = net.material_inputs.find("dispScale"); it != net.material_inputs.end()) {
            if (const auto amt = read_float(&it->second)) spec.amount = *amt;
        }
    }
    if (const auto it = net.material_inputs.find("dispOffset"); it != net.material_inputs.end()) {
        if (const auto dc = read_float(&it->second)) spec.center = *dc;
    }
    if (const auto it = net.material_inputs.find("dispRemapMode"); it != net.material_inputs.end()) {
        if (const auto rm = read_int(&it->second)) spec.remap_mode = *rm;
    }
    if (spec.multiply_terms.empty()) {
        if (const auto it = net.material_inputs.find("displacementMap"); it != net.material_inputs.end()) {
            const auto p = read_path(&it->second);
            if (!p.empty()) {
                spec.multiply_terms.push_back(PtexDisplacementTerm{.ptex_path = p});
            }
        }
    }
    spec.enabled = (std::abs(spec.amount) > 1.0e-7f && !spec.multiply_terms.empty());
    return spec;
}

}// namespace
#endif// PSYCLES_HAS_OPENUSD

UsdLoadResult UsdSceneSession::load_usd_file(
    const std::filesystem::path &usd_path,
    const UsdLoadOptions &options) {
    UsdLoadResult out;
#ifndef PSYCLES_HAS_OPENUSD
    (void)usd_path;
    (void)options;
    out.diagnostics.push_back(
        "OpenUSD (pxr) support was not enabled at build time; cannot load '" +
        usd_path.string() + "'");
    return out;
#else
    const auto t_start = std::chrono::steady_clock::now();

    if (is_apple_double(usd_path)) {
        out.diagnostics.push_back(
            "Refusing AppleDouble metadata file '" + usd_path.string() + "'");
        return out;
    }
    if (!std::filesystem::exists(usd_path)) {
        out.diagnostics.push_back(
            "USD file does not exist: '" + usd_path.string() + "'");
        return out;
    }

    const pxr::UsdStage::InitialLoadSet load_set =
        options.load_payloads ? pxr::UsdStage::LoadAll
                              : pxr::UsdStage::LoadNone;
    const auto stage = pxr::UsdStage::Open(usd_path.string(), load_set);
    if (!stage) {
        out.diagnostics.push_back(
            "OpenUSD failed to open stage '" + usd_path.string() + "'");
        return out;
    }

    const std::filesystem::path stage_dir = usd_path.parent_path();

    _database = contract::SceneDatabase{};
    _material_ids.clear();
    _image_ids.clear();
    _geometry_ids.clear();
    _instance_ids.clear();
    _light_ids.clear();
    _camera_ids.clear();
    _next_id = 1u;

    _space = {};
    _space.up_axis =
        (pxr::UsdGeomGetStageUpAxis(stage) == pxr::UsdGeomTokens->z)
            ? UsdUpAxis::z
            : UsdUpAxis::y;
    const double mpu = pxr::UsdGeomGetStageMetersPerUnit(stage);
    _space.meters_per_unit =
        (mpu > 0.0) ? static_cast<float>(mpu) : 1.0f;
    out.space = _space;

    contract::SceneDelta delta;
    delta.base_revision = _database.snapshot().revision;

    const auto filter_tokens = split_filter_tokens(options.element_filter);
    auto root_prim = stage->GetDefaultPrim();
    if (!root_prim) {
        for (const auto &child : stage->GetPseudoRoot().GetChildren()) {
            root_prim = child;
            break;
        }
    }
    const std::string root_path_str =
        root_prim ? root_prim.GetPath().GetString() : std::string{};
    bool filter_matches_root = false;
    if (!filter_tokens.empty() && !root_path_str.empty()) {
        const std::string rname = root_prim.GetName().GetString();
        for (const auto &tok : filter_tokens) {
            if (tok == rname) {
                filter_matches_root = true;
                break;
            }
        }
    }

    auto element_allows_prim = [&](const pxr::UsdPrim &prim) -> bool {
        return element_tokens_allow_prim(filter_tokens, prim);
    };

    const DirectMaterialBuilder dmb;
    const UsdMaterialFrontend usd_mat_fe;
    const contract::MaterialId default_mat_id{_next_id++};
    {
        PbrMaterialParams default_pbr;
        default_pbr.name = "UsdDefault";
        default_pbr.base_color = {0.5f, 0.5f, 0.5f};
        default_pbr.roughness = 0.5f;
        delta.emplace<contract::UpsertMaterial>(
            default_mat_id, dmb.build_pbr(default_pbr));
    }
    std::optional<contract::MaterialId> foliage_debug_mat_id;
    if (options.debug_foliage_color) {
        const contract::MaterialId dmid{_next_id++};
        PbrMaterialParams dbg_pbr;
        dbg_pbr.name = "UsdDebugFoliage";
        dbg_pbr.base_color = *options.debug_foliage_color;
        dbg_pbr.roughness = 0.8f;
        delta.emplace<contract::UpsertMaterial>(dmid, dmb.build_pbr(dbg_pbr));
        foliage_debug_mat_id = dmid;
    }

    std::unordered_map<std::string, contract::ImageId> resolved_images;
    std::unordered_map<std::uint64_t, LoadedEnvPreview> env_previews;
    auto resolve_image_asset_impl =
        [&](std::string_view asset_path,
            contract::ImageColorSpace cs,
            bool capture_env_preview) -> std::optional<contract::ImageId> {
        if (asset_path.empty()) {
            return std::nullopt;
        }
        std::filesystem::path p{asset_path};
        if (p.is_relative()) {
            p = stage_dir / p;
        }
        p = p.lexically_normal();
        if (is_apple_double(p)) {
            return std::nullopt;
        }
        const std::string key =
            p.string() + "#" + std::to_string(static_cast<int>(cs));
        if (const auto it = resolved_images.find(key);
            it != resolved_images.end()) {
            return it->second;
        }
        LoadedEnvPreview preview;
        auto img = load_image_for_stage(
            p, cs, options.texture_limit, out.diagnostics,
            capture_env_preview ? &preview : nullptr);
        if (!img) {
            return std::nullopt;
        }
        const contract::ImageId iid{_next_id++};
        if (capture_env_preview && !preview.pixels.empty()) {
            env_previews.emplace(iid.value, std::move(preview));
        }
        delta.emplace<contract::UpsertImage>(iid, std::move(*img));
        _image_ids.emplace(p.string(), iid);
        resolved_images.emplace(key, iid);
        ++out.stats.emitted_images;
        return iid;
    };
    auto resolve_image_asset =
        [&](std::string_view asset_path,
            contract::ImageColorSpace cs) -> std::optional<contract::ImageId> {
        return resolve_image_asset_impl(asset_path, cs, false);
    };

    std::unordered_map<std::string, contract::MaterialId> material_cache;
    std::unordered_map<std::string, PtexDisplacementSpec> material_disp_cache;
    std::unordered_map<std::string, contract::MaterialId> lowered_material_cache;
    std::set<std::string> unknown_shaders;

    pxr::UsdShadeMaterialBindingAPI::BindingsCache mat_bindings_cache;
    pxr::UsdShadeMaterialBindingAPI::CollectionQueryCache mat_col_cache;

    struct ResolvedBoundMaterial {
        contract::MaterialId id{};
        PtexDisplacementSpec disp{};
    };
    auto resolve_bound_material = [&](const pxr::UsdPrim &prim) -> ResolvedBoundMaterial {
        const pxr::UsdShadeMaterial bound =
            pxr::UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial(
                &mat_bindings_cache, &mat_col_cache);
        if (foliage_debug_mat_id) {
            const std::string ppath = prim.GetPath().GetString();
            const std::string mpath =
                bound ? bound.GetPrim().GetPath().GetString() : std::string{};
            if (is_foliage_debug_match(ppath) || is_foliage_debug_match(mpath)) {
                return {*foliage_debug_mat_id, {}};
            }
        }
        if (!bound) {
            return {default_mat_id, {}};
        }
        const std::string mat_path = bound.GetPrim().GetPath().GetString();
        UsdShaderNetwork net;
        std::string ov_sig;
        if (!extract_usd_shader_network(
                bound, &prim, stage_dir, net, ov_sig, unknown_shaders)) {
            return {default_mat_id, {}};
        }
        const std::string cache_key = mat_path + ov_sig;
        if (const auto it = material_cache.find(cache_key);
            it != material_cache.end()) {
            const auto dit = material_disp_cache.find(cache_key);
            return {it->second,
                    dit != material_disp_cache.end() ? dit->second : PtexDisplacementSpec{}};
        }
        const PtexDisplacementSpec disp_spec =
            extract_displacement_spec_from_network(net, stage_dir);
        material_disp_cache.emplace(cache_key, disp_spec);
        const UsdMaterialLowerOptions lower_opts{
            .enable_ptex_textures = options.enable_ptex_textures,
            .meters_per_unit = _space.meters_per_unit,
            .albedo_only_override = options.albedo_only_override,
            .raw_ptex_only_override = options.raw_ptex_only_override};
        auto res = usd_mat_fe.lower(net, resolve_image_asset, lower_opts);
        if (!res.ok()) {
            for (const auto &d : res.diagnostics) {
                if (out.diagnostics.size() < 64u) {
                    out.diagnostics.push_back(
                        "Material '" + mat_path + "': " + d.message);
                }
            }
            material_cache.emplace(cache_key, default_mat_id);
            return {default_mat_id, disp_spec};
        }
        const std::string mat_sig = canonical_material_signature(*res.material);
        if (const auto lit = lowered_material_cache.find(mat_sig);
            lit != lowered_material_cache.end()) {
            const contract::MaterialId existing_mid = lit->second;
            _material_ids.try_emplace(mat_path, existing_mid);
            material_cache.emplace(cache_key, existing_mid);
            return {existing_mid, disp_spec};
        }
        const contract::MaterialId mid{_next_id++};
        delta.emplace<contract::UpsertMaterial>(mid, std::move(*res.material));
        lowered_material_cache.emplace(mat_sig, mid);
        _material_ids.try_emplace(mat_path, mid);
        material_cache.emplace(cache_key, mid);
        ++out.stats.emitted_materials;
        return {mid, disp_spec};
    };

    struct PtexCacheGuard {
        void *ptr{nullptr};
        ~PtexCacheGuard() {
#ifdef PSYCLES_HAS_PTEX
            if (ptr != nullptr) {
                static_cast<Ptex::PtexCache *>(ptr)->release();
                ptr = nullptr;
            }
#endif
        }
    } disp_ptex_cache_guard;
#ifdef PSYCLES_HAS_PTEX
    if (options.enable_displacement) {
        disp_ptex_cache_guard.ptr =
            Ptex::PtexCache::create(32, 128ull * 1024ull * 1024ull, false);
    }
#endif

    std::unordered_map<std::string, contract::GeometryId> prototype_geometries;
    std::unordered_map<std::string, ProtoGroup> proto_groups;
    std::map<MergeBucketKey, std::vector<MeshBucket>> merge_buckets;
    std::uint64_t subdiv_added_tris = 0u;

    auto convert_mesh_data = [&](const pxr::UsdGeomMesh &mesh_prim,
                                 const Mat4f *bake_transform,
                                 const Mat4f &world_for_size,
                                 contract::MaterialId mat_id,
                                 const PtexDisplacementSpec &disp_spec,
                                 contract::TriangleMeshDesc &dst_mesh) -> bool {
        pxr::VtArray<pxr::GfVec3f> points;
        if (!mesh_prim.GetPointsAttr().Get(&points) || points.empty()) {
            return false;
        }
        pxr::VtArray<int> counts;
        pxr::VtArray<int> indices;
        if (!mesh_prim.GetFaceVertexCountsAttr().Get(&counts) ||
            !mesh_prim.GetFaceVertexIndicesAttr().Get(&indices) ||
            counts.empty() || indices.empty()) {
            return false;
        }

        pxr::TfToken orient = pxr::UsdGeomTokens->rightHanded;
        mesh_prim.GetOrientationAttr().Get(&orient);
        const bool is_left_handed =
            (orient == pxr::UsdGeomTokens->leftHanded);

        pxr::TfToken subdiv_scheme = pxr::UsdGeomTokens->catmullClark;
        mesh_prim.GetSubdivisionSchemeAttr().Get(&subdiv_scheme);
        const bool is_catmull_clark =
            (subdiv_scheme == pxr::UsdGeomTokens->catmullClark);

        // Read optional Ptex face offsets.
        const pxr::UsdGeomPrimvarsAPI pv_api(mesh_prim);
        pxr::VtArray<int> ptex_offsets;
        int single_ptex_offset = 0;
        bool has_ptex_offsets = false;
        bool has_single_ptex_offset = false;
        if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("ptexFaceOffset"));
            pv && pv.HasValue()) {
            if (pv.Get(&ptex_offsets) && !ptex_offsets.empty()) {
                has_ptex_offsets = true;
            } else if (pv.Get(&single_ptex_offset)) {
                has_single_ptex_offset = true;
            }
        }
        if (!has_ptex_offsets && !has_single_ptex_offset) {
            if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("ptexFaceIndex"));
                pv && pv.HasValue()) {
                if (pv.Get(&ptex_offsets) && !ptex_offsets.empty()) {
                    has_ptex_offsets = true;
                }
            }
        }
        std::vector<std::uint32_t> face_ptex_ids(counts.size());
        for (std::size_t f = 0u; f < counts.size(); ++f) {
            if (has_ptex_offsets && f < ptex_offsets.size()) {
                face_ptex_ids[f] =
                    static_cast<std::uint32_t>(std::max(ptex_offsets[f], 0));
            } else if (has_single_ptex_offset) {
                face_ptex_ids[f] =
                    static_cast<std::uint32_t>(std::max(single_ptex_offset, 0)) +
                    static_cast<std::uint32_t>(f);
            } else {
                face_ptex_ids[f] = static_cast<std::uint32_t>(f);
            }
        }

        // Read optional normals: prefer `primvars:normals` (with ComputeFlattened
        // for indexed faceVarying/vertex primvars), then fallback to `normals` attr.
        pxr::VtArray<pxr::GfVec3f> src_normals;
        pxr::TfToken normals_interp = pxr::UsdGeomTokens->faceVarying;
        if (const auto pv_n = pv_api.GetPrimvar(pxr::TfToken("normals"));
            pv_n && pv_n.HasAuthoredValue()) {
            if (pv_n.ComputeFlattened(&src_normals) && !src_normals.empty()) {
                normals_interp = pv_n.GetInterpolation();
            } else {
                src_normals.clear();
            }
        }
        if (src_normals.empty() &&
            mesh_prim.GetNormalsAttr().HasAuthoredValue() &&
            mesh_prim.GetNormalsAttr().Get(&src_normals) &&
            !src_normals.empty()) {
            normals_interp = mesh_prim.GetNormalsInterpolation();
        }
        const bool normals_constant =
            !src_normals.empty() && normals_interp == pxr::UsdGeomTokens->constant;
        const bool normals_uniform =
            !src_normals.empty() &&
            normals_interp == pxr::UsdGeomTokens->uniform &&
            src_normals.size() >= counts.size();
        const bool normals_point =
            !src_normals.empty() &&
            src_normals.size() == points.size() &&
            (normals_interp == pxr::UsdGeomTokens->vertex ||
             normals_interp == pxr::UsdGeomTokens->varying);
        const bool normals_corner =
            !src_normals.empty() &&
            normals_interp == pxr::UsdGeomTokens->faceVarying &&
            src_normals.size() == indices.size();
        const bool has_authored_normals =
            normals_constant || normals_uniform || normals_point || normals_corner;

        // Read optional st UVs.
        pxr::VtArray<pxr::GfVec2f> src_uvs;
        pxr::VtArray<int> st_indices;
        pxr::TfToken st_interp = pxr::UsdGeomTokens->faceVarying;
        for (const char *uv_name : {"st", "uv", "UVMap"}) {
            if (const auto pv = pv_api.GetPrimvar(pxr::TfToken(uv_name));
                pv && pv.HasValue()) {
                if (pv.ComputeFlattened(&src_uvs) && !src_uvs.empty()) {
                    st_interp = pv.GetInterpolation();
                    st_indices.clear();
                    break;
                } else if (pv.Get(&src_uvs) && !src_uvs.empty()) {
                    st_interp = pv.GetInterpolation();
                    pv.GetIndices(&st_indices);
                    break;
                }
            }
        }
        const bool uvs_point =
            !src_uvs.empty() && src_uvs.size() == points.size() &&
            st_indices.empty() &&
            (st_interp == pxr::UsdGeomTokens->vertex ||
             st_interp == pxr::UsdGeomTokens->varying);
        const bool uvs_corner =
            !src_uvs.empty() && !uvs_point &&
            ((!st_indices.empty() && st_indices.size() == indices.size()) ||
             src_uvs.size() == indices.size());

        constexpr std::size_t kMaxSubdivCageFaces = 100000u;
        constexpr std::uint64_t kAutoSubdivMacroBudgetTris = 12000000ull;
        constexpr std::uint64_t kAutoSubdivMaxAddedTris = 20000000ull;
        const std::size_t n_faces = counts.size();
        const bool mesh_has_disp =
            options.enable_displacement && disp_spec.enabled &&
            (n_faces <= kMaxSubdivCageFaces);
        auto compute_world_bbox_diag = [&]() -> float {
            Vec3f bmin{points[0][0], points[0][1], points[0][2]};
            Vec3f bmax = bmin;
            for (std::size_t i = 1u; i < points.size(); ++i) {
                bmin.x = std::min(bmin.x, points[i][0]);
                bmin.y = std::min(bmin.y, points[i][1]);
                bmin.z = std::min(bmin.z, points[i][2]);
                bmax.x = std::max(bmax.x, points[i][0]);
                bmax.y = std::max(bmax.y, points[i][1]);
                bmax.z = std::max(bmax.z, points[i][2]);
            }
            const float dx = bmax.x - bmin.x;
            const float dy = bmax.y - bmin.y;
            const float dz = bmax.z - bmin.z;
            auto col_len = [&](std::size_t c) noexcept {
                const float x = world_for_size.elements[c * 4u + 0u];
                const float y = world_for_size.elements[c * 4u + 1u];
                const float z = world_for_size.elements[c * 4u + 2u];
                return std::sqrt(x * x + y * y + z * z);
            };
            const float sx = dx * col_len(0u);
            const float sy = dy * col_len(1u);
            const float sz = dz * col_len(2u);
            return std::sqrt(sx * sx + sy * sy + sz * sz);
        };

        int eff_subdiv_level = 0;
        if (is_catmull_clark && n_faces <= kMaxSubdivCageFaces) {
            if (options.subdiv_level >= 0) {
                eff_subdiv_level = std::clamp(options.subdiv_level, 0, 3);
            } else {
                const float world_diag_m = compute_world_bbox_diag();
                const float approx_face_m =
                    world_diag_m /
                    std::sqrt(std::max(static_cast<float>(n_faces), 1.0f));
                const bool is_macro_coarse = (approx_face_m >= 0.40f);
                if (is_macro_coarse) {
                    if (mesh_has_disp) {
                        eff_subdiv_level = (n_faces <= 35000u) ? 2 : 1;
                    } else {
                        eff_subdiv_level = (n_faces <= 16000u) ? 2 : (n_faces <= 60000u ? 1 : 0);
                    }
                } else if ((mesh_has_disp || approx_face_m >= 0.12f) &&
                           world_diag_m >= 0.5f && n_faces <= 12000u) {
                    eff_subdiv_level = 1;
                }
                if (eff_subdiv_level > 0) {
                    auto est_added_tris = [&](int lv) noexcept -> std::uint64_t {
                        if (lv <= 0) return 0ull;
                        return (static_cast<std::uint64_t>(n_faces) * 2ull) *
                               ((1ull << (2u * static_cast<unsigned>(lv))) - 1ull);
                    };
                    const std::uint64_t cap = is_macro_coarse
                                                  ? kAutoSubdivMaxAddedTris
                                                  : (kAutoSubdivMaxAddedTris -
                                                     std::min(kAutoSubdivMacroBudgetTris,
                                                              kAutoSubdivMaxAddedTris));
                    while (eff_subdiv_level > 0 &&
                           subdiv_added_tris + est_added_tris(eff_subdiv_level) > cap) {
                        --eff_subdiv_level;
                    }
                    subdiv_added_tris += est_added_tris(eff_subdiv_level);
                }
            }
        }
        const bool has_authored_creases_or_corners =
            (n_faces <= kMaxSubdivCageFaces) &&
            (mesh_prim.GetCreaseIndicesAttr().HasAuthoredValue() ||
             mesh_prim.GetCornerIndicesAttr().HasAuthoredValue());
        const bool use_catmull_clark =
            is_catmull_clark &&
            (eff_subdiv_level > 0 || mesh_has_disp ||
             (!options.flat_cage && !has_authored_normals && has_authored_creases_or_corners));

        std::uint32_t mat_slot = 0u;
        {
            bool found = false;
            for (std::uint32_t s = 0u; s < dst_mesh.material_slots.size(); ++s) {
                if (dst_mesh.material_slots[s] == mat_id) {
                    mat_slot = s;
                    found = true;
                    break;
                }
            }
            if (!found) {
                mat_slot = static_cast<std::uint32_t>(dst_mesh.material_slots.size());
                dst_mesh.material_slots.push_back(mat_id);
            }
        }

        const std::optional<std::array<float, 9u>> nmat =
            bake_transform ? std::optional<std::array<float, 9u>>(
                                 normal_matrix_3x3(*bake_transform))
                           : std::nullopt;
        const bool flip_winding =
            is_left_handed ^
            (bake_transform != nullptr &&
             mat3_determinant_mat4(*bake_transform) < 0.0f);

        auto push_ptex_tri_data = [&](std::uint32_t base_ptex_id,
                                      std::uint32_t tri_in_quad,
                                      Vec2f uv0, Vec2f uv1, Vec2f uv2) {
            dst_mesh.triangle_ptex_face_data.push_back(
                (base_ptex_id << 1u) | tri_in_quad);
            dst_mesh.triangle_ptex_face_id.push_back(base_ptex_id);
            dst_mesh.ptex_uv.domain = MeshAttributeDomain::corner;
            dst_mesh.ptex_uv.values.push_back(uv0);
            dst_mesh.ptex_uv.values.push_back(uv1);
            dst_mesh.ptex_uv.values.push_back(uv2);
        };

        auto norm3 = [](Vec3f v) noexcept -> Vec3f {
            const float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
            if (l2 <= 1.0e-20f || !std::isfinite(l2)) return {0.0f, 0.0f, 1.0f};
            const float inv = 1.0f / std::sqrt(l2);
            return {v.x * inv, v.y * inv, v.z * inv};
        };

        if (use_catmull_clark) {
            std::vector<Vec3f> raw_pts(points.size());
            for (std::size_t i = 0u; i < points.size(); ++i) {
                raw_pts[i] = {points[i][0], points[i][1], points[i][2]};
            }
            pxr::VtArray<int> crease_indices, crease_lengths, corner_indices;
            pxr::VtArray<float> crease_sharpnesses, corner_sharpnesses;
            pxr::TfToken interp_boundary = pxr::UsdGeomTokens->edgeAndCorner;
            mesh_prim.GetCreaseIndicesAttr().Get(&crease_indices);
            mesh_prim.GetCreaseLengthsAttr().Get(&crease_lengths);
            mesh_prim.GetCreaseSharpnessesAttr().Get(&crease_sharpnesses);
            mesh_prim.GetCornerIndicesAttr().Get(&corner_indices);
            mesh_prim.GetCornerSharpnessesAttr().Get(&corner_sharpnesses);
            mesh_prim.GetInterpolateBoundaryAttr().Get(&interp_boundary);

            std::vector<Vec2f> cage_corner_uvs;
            if (uvs_point || uvs_corner) {
                cage_corner_uvs.resize(indices.size(), Vec2f{});
                for (std::size_t ci = 0u; ci < indices.size(); ++ci) {
                    if (uvs_corner) {
                        const std::size_t uv_idx =
                            !st_indices.empty()
                                ? static_cast<std::size_t>(st_indices[ci])
                                : ci;
                        if (uv_idx < src_uvs.size()) {
                            cage_corner_uvs[ci] = {src_uvs[uv_idx][0], src_uvs[uv_idx][1]};
                        }
                    } else if (uvs_point) {
                        const int vi = indices[ci];
                        if (vi >= 0 && static_cast<std::size_t>(vi) < src_uvs.size()) {
                            const auto &uv = src_uvs[static_cast<std::size_t>(vi)];
                            cage_corner_uvs[ci] = {uv[0], uv[1]};
                        }
                    }
                }
            }

            CatmullClarkInput cc_in;
            cc_in.positions = raw_pts;
            cc_in.face_vertex_counts = counts;
            cc_in.face_vertex_indices = indices;
            cc_in.crease_indices = crease_indices;
            cc_in.crease_lengths = crease_lengths;
            cc_in.crease_sharpnesses = crease_sharpnesses;
            cc_in.corner_indices = corner_indices;
            cc_in.corner_sharpnesses = corner_sharpnesses;
            cc_in.face_ptex_ids = face_ptex_ids;
            cc_in.corner_uvs = cage_corner_uvs;
            cc_in.interpolate_boundary = interp_boundary.GetString();
            cc_in.is_left_handed = is_left_handed;
            cc_in.subdiv_level = eff_subdiv_level;
            cc_in.compute_limit_normals = !options.flat_cage;
            cc_in.flat_cage = options.flat_cage;
            if (mesh_has_disp) {
                cc_in.displacement = disp_spec;
            }
            cc_in.ptex_cache = disp_ptex_cache_guard.ptr;

            CatmullClarkOutput cc_out;
            if (subdivide_catmull_clark(cc_in, cc_out)) {
                const std::uint32_t base_vertex =
                    static_cast<std::uint32_t>(dst_mesh.positions.size());
                dst_mesh.positions.reserve(base_vertex + cc_out.positions.size());
                if (bake_transform != nullptr) {
                    for (const auto &pt : cc_out.positions) {
                        dst_mesh.positions.push_back(
                            transform_point_mat4(*bake_transform, pt));
                    }
                } else {
                    dst_mesh.positions.insert(
                        dst_mesh.positions.end(),
                        cc_out.positions.begin(),
                        cc_out.positions.end());
                }

                // If authored normals exist and subdivision didn't alter topology
                // (eff_subdiv_level == 0 && !mesh_has_disp), honor authored normals?
                // Wait: here use_catmull_clark at level 0 only runs when
                // !has_authored_normals OR mesh_has_disp.
                const bool use_cc_normals = !cc_out.corner_normals.empty();
                if (use_cc_normals) {
                    dst_mesh.normals.domain = MeshAttributeDomain::corner;
                }
                const bool has_out_uvs = !cc_out.corner_uvs.empty();
                if (has_out_uvs) {
                    dst_mesh.uv.domain = MeshAttributeDomain::corner;
                    dst_mesh.default_uv_available = true;
                }

                std::size_t corner_cursor = 0u;
                const std::size_t out_npts = cc_out.positions.size();
                for (std::size_t f = 0u; f < cc_out.face_vertex_counts.size(); ++f) {
                    const std::size_t vc = cc_out.face_vertex_counts[f];
                    if (vc < 3u || corner_cursor + vc > cc_out.face_vertex_indices.size()) {
                        corner_cursor += vc;
                        continue;
                    }
                    const std::uint32_t base_ptex_id = cc_out.face_ptex_ids[f];
                    const auto [u0, v0_uv, u1, v1_uv] = cc_out.face_ptex_uv_bounds[f];
                    const std::array<Vec2f, 4u> quad_ptex_uvs{{
                        {u0, v0_uv}, {u1, v0_uv}, {u1, v1_uv}, {u0, v1_uv}}};
                    const std::uint8_t is_smooth =
                        (f < cc_out.face_smooth.size()) ? cc_out.face_smooth[f] : 0u;
                    const std::uint32_t i0 = cc_out.face_vertex_indices[corner_cursor];
                    for (std::size_t k = 1u; k + 1u < vc; ++k) {
                        const std::size_t c1 =
                            corner_cursor + (flip_winding ? (k + 1u) : k);
                        const std::size_t c2 =
                            corner_cursor + (flip_winding ? k : (k + 1u));
                        const std::uint32_t i1 = cc_out.face_vertex_indices[c1];
                        const std::uint32_t i2 = cc_out.face_vertex_indices[c2];
                        if (i0 >= out_npts || i1 >= out_npts || i2 >= out_npts) {
                            continue;
                        }
                        dst_mesh.triangles.push_back({
                            base_vertex + i0, base_vertex + i1, base_vertex + i2});
                        dst_mesh.triangle_material_slots.push_back(mat_slot);
                        dst_mesh.triangle_smooth.push_back(
                            use_cc_normals ? is_smooth : 0u);
                        const std::uint32_t sub_tri =
                            (vc == 4u && k == 2u) ? 1u : 0u;
                        if (vc == 4u) {
                            const std::size_t q1 = flip_winding ? (k + 1u) : k;
                            const std::size_t q2 = flip_winding ? k : (k + 1u);
                            push_ptex_tri_data(
                                base_ptex_id, sub_tri,
                                quad_ptex_uvs[0u], quad_ptex_uvs[q1], quad_ptex_uvs[q2]);
                        } else {
                            push_ptex_tri_data(
                                base_ptex_id, sub_tri,
                                {0.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, 1.0f});
                        }
                        if (use_cc_normals) {
                            Vec3f n0 = cc_out.corner_normals[corner_cursor];
                            Vec3f n1 = cc_out.corner_normals[c1];
                            Vec3f n2 = cc_out.corner_normals[c2];
                            if (nmat) {
                                n0 = transform_normal_3x3(*nmat, n0);
                                n1 = transform_normal_3x3(*nmat, n1);
                                n2 = transform_normal_3x3(*nmat, n2);
                            }
                            dst_mesh.normals.values.push_back(n0);
                            dst_mesh.normals.values.push_back(n1);
                            dst_mesh.normals.values.push_back(n2);
                        }
                        if (has_out_uvs) {
                            dst_mesh.uv.values.push_back(cc_out.corner_uvs[corner_cursor]);
                            dst_mesh.uv.values.push_back(cc_out.corner_uvs[c1]);
                            dst_mesh.uv.values.push_back(cc_out.corner_uvs[c2]);
                        }
                    }
                    corner_cursor += vc;
                }
                if (has_out_uvs && bake_transform == nullptr && base_vertex == 0u) {
                    dst_mesh.uv_layers["st"] = dst_mesh.uv;
                }
                return !dst_mesh.triangles.empty();
            }
        }

        // Direct cage path (`subdivisionScheme == "none"`, authored normals at level 0,
        // `flat_cage`, or O(F) fast smooth vertex normals for large/uncreased level-0 Catmull-Clark).
        std::vector<Vec3f> fast_smooth_normals;
        const bool use_fast_smooth_normals =
            is_catmull_clark && !options.flat_cage && !has_authored_normals;
        if (use_fast_smooth_normals) {
            fast_smooth_normals.assign(points.size(), Vec3f{0.0f, 0.0f, 0.0f});
            std::size_t f_cursor = 0u;
            const std::size_t n_pts = points.size();
            for (std::size_t f = 0u; f < counts.size(); ++f) {
                const std::size_t vc = static_cast<std::size_t>(std::max(counts[f], 0));
                if (f_cursor + vc > indices.size()) break;
                if (vc >= 3u) {
                    bool valid_poly = true;
                    Vec3f fn{0.0f, 0.0f, 0.0f};
                    for (std::size_t k = 0u; k < vc; ++k) {
                        const int i0 = indices[f_cursor + k];
                        const int i1 = indices[f_cursor + ((k + 1u) % vc)];
                        if (i0 < 0 || i1 < 0 ||
                            static_cast<std::size_t>(i0) >= n_pts ||
                            static_cast<std::size_t>(i1) >= n_pts) {
                            valid_poly = false;
                            break;
                        }
                        const auto &p0 = points[static_cast<std::size_t>(i0)];
                        const auto &p1 = points[static_cast<std::size_t>(i1)];
                        fn.x += (p0[1] - p1[1]) * (p0[2] + p1[2]);
                        fn.y += (p0[2] - p1[2]) * (p0[0] + p1[0]);
                        fn.z += (p0[0] - p1[0]) * (p0[1] + p1[1]);
                    }
                    if (valid_poly) {
                        if (is_left_handed) {
                            fn = {-fn.x, -fn.y, -fn.z};
                        }
                        fn = norm3(fn);
                        for (std::size_t k = 0u; k < vc; ++k) {
                            const int iv = indices[f_cursor + k];
                            const int in_v = indices[f_cursor + ((k + 1u) % vc)];
                            const int ip_v = indices[f_cursor + ((k + vc - 1u) % vc)];
                            const auto &pv = points[static_cast<std::size_t>(iv)];
                            const auto &pn = points[static_cast<std::size_t>(in_v)];
                            const auto &pp = points[static_cast<std::size_t>(ip_v)];
                            const Vec3f d1 = norm3({pn[0] - pv[0], pn[1] - pv[1], pn[2] - pv[2]});
                            const Vec3f d2 = norm3({pp[0] - pv[0], pp[1] - pv[1], pp[2] - pv[2]});
                            const float dotv = std::clamp(
                                d1.x * d2.x + d1.y * d2.y + d1.z * d2.z, -1.0f, 1.0f);
                            const float w = std::max(std::acos(dotv), 1.0e-4f);
                            auto &acc = fast_smooth_normals[static_cast<std::size_t>(iv)];
                            acc.x += fn.x * w;
                            acc.y += fn.y * w;
                            acc.z += fn.z * w;
                        }
                    }
                }
                f_cursor += vc;
            }
            for (auto &n : fast_smooth_normals) {
                n = norm3(n);
            }
        }

        const std::uint32_t base_vertex =
            static_cast<std::uint32_t>(dst_mesh.positions.size());
        dst_mesh.positions.reserve(base_vertex + points.size());
        if (bake_transform != nullptr) {
            for (const auto &pt : points) {
                dst_mesh.positions.push_back(transform_point_mat4(
                    *bake_transform, Vec3f{pt[0], pt[1], pt[2]}));
            }
        } else {
            for (const auto &pt : points) {
                dst_mesh.positions.push_back(Vec3f{pt[0], pt[1], pt[2]});
            }
        }

        if (has_authored_normals || use_fast_smooth_normals) {
            dst_mesh.normals.domain = MeshAttributeDomain::corner;
        }
        if (uvs_point && bake_transform == nullptr && base_vertex == 0u) {
            dst_mesh.uv.domain = MeshAttributeDomain::point;
            dst_mesh.uv.values.reserve(points.size());
            for (const auto &uv : src_uvs) {
                dst_mesh.uv.values.push_back(Vec2f{uv[0], uv[1]});
            }
            dst_mesh.default_uv_available = true;
            dst_mesh.uv_layers["st"] = dst_mesh.uv;
        } else if (uvs_corner || uvs_point) {
            dst_mesh.uv.domain = MeshAttributeDomain::corner;
            dst_mesh.default_uv_available = true;
        }

        const auto fetch_corner_normal = [&](std::size_t face_idx,
                                             std::size_t corner,
                                             int vert_idx) -> Vec3f {
            Vec3f n{0.0f, 0.0f, 1.0f};
            if (use_fast_smooth_normals) {
                n = fast_smooth_normals[static_cast<std::size_t>(vert_idx)];
            } else if (normals_corner) {
                const auto &sn = src_normals[corner];
                n = {sn[0], sn[1], sn[2]};
            } else if (normals_point) {
                const auto &sn = src_normals[static_cast<std::size_t>(vert_idx)];
                n = {sn[0], sn[1], sn[2]};
            } else if (normals_uniform) {
                const auto &sn = src_normals[face_idx];
                n = {sn[0], sn[1], sn[2]};
            } else if (normals_constant) {
                const auto &sn = src_normals[0u];
                n = {sn[0], sn[1], sn[2]};
            }
            return nmat ? transform_normal_3x3(*nmat, n) : norm3(n);
        };
        const auto fetch_corner_uv = [&](std::size_t corner,
                                         int vert_idx) -> Vec2f {
            if (uvs_corner) {
                const std::size_t uv_idx =
                    !st_indices.empty()
                        ? static_cast<std::size_t>(st_indices[corner])
                        : corner;
                if (uv_idx < src_uvs.size()) {
                    return Vec2f{src_uvs[uv_idx][0], src_uvs[uv_idx][1]};
                }
            } else if (uvs_point) {
                return Vec2f{src_uvs[static_cast<std::size_t>(vert_idx)][0],
                             src_uvs[static_cast<std::size_t>(vert_idx)][1]};
            }
            return {};
        };

        constexpr std::array<Vec2f, 4u> kUnitQuadPtexUVs{{
            {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};

        std::size_t corner_cursor = 0u;
        const std::size_t num_pts = points.size();
        for (std::size_t f = 0u; f < counts.size(); ++f) {
            const std::size_t vc = static_cast<std::size_t>(
                std::max(counts[f], 0));
            if (corner_cursor + vc > indices.size()) {
                break;
            }
            if (vc >= 3u) {
                const std::uint32_t base_ptex_id = face_ptex_ids[f];
                const int i0 = indices[corner_cursor];
                for (std::size_t k = 1u; k + 1u < vc; ++k) {
                    const std::size_t c1 =
                        corner_cursor + (flip_winding ? (k + 1u) : k);
                    const std::size_t c2 =
                        corner_cursor + (flip_winding ? k : (k + 1u));
                    const int i1 = indices[c1];
                    const int i2 = indices[c2];
                    if (i0 < 0 || i1 < 0 || i2 < 0 ||
                        static_cast<std::size_t>(i0) >= num_pts ||
                        static_cast<std::size_t>(i1) >= num_pts ||
                        static_cast<std::size_t>(i2) >= num_pts) {
                        continue;
                    }
                    const std::uint32_t vi0 = base_vertex + static_cast<std::uint32_t>(i0);
                    const std::uint32_t vi1 = base_vertex + static_cast<std::uint32_t>(i1);
                    const std::uint32_t vi2 = base_vertex + static_cast<std::uint32_t>(i2);
                    dst_mesh.triangles.push_back({vi0, vi1, vi2});
                    dst_mesh.triangle_material_slots.push_back(mat_slot);

                    const std::uint32_t sub_tri =
                        (vc == 4u && k == 2u) ? 1u : 0u;
                    if (vc == 4u) {
                        const std::size_t q1 = flip_winding ? (k + 1u) : k;
                        const std::size_t q2 = flip_winding ? k : (k + 1u);
                        push_ptex_tri_data(
                            base_ptex_id, sub_tri,
                            kUnitQuadPtexUVs[0u], kUnitQuadPtexUVs[q1], kUnitQuadPtexUVs[q2]);
                    } else {
                        push_ptex_tri_data(
                            base_ptex_id, sub_tri,
                            {0.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, 1.0f});
                    }

                    std::uint8_t is_smooth = 0u;
                    if (has_authored_normals || use_fast_smooth_normals) {
                        const Vec3f n0 = fetch_corner_normal(f, corner_cursor, i0);
                        const Vec3f n1 = fetch_corner_normal(f, c1, i1);
                        const Vec3f n2 = fetch_corner_normal(f, c2, i2);
                        dst_mesh.normals.values.push_back(n0);
                        dst_mesh.normals.values.push_back(n1);
                        dst_mesh.normals.values.push_back(n2);
                        if (normals_point || use_fast_smooth_normals) {
                            is_smooth = 1u;
                        } else {
                            const Vec3f p0 = dst_mesh.positions[vi0];
                            const Vec3f p1 = dst_mesh.positions[vi1];
                            const Vec3f p2 = dst_mesh.positions[vi2];
                            const Vec3f e1{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
                            const Vec3f e2{p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
                            const Vec3f ng = norm3({
                                e1.y * e2.z - e1.z * e2.y,
                                e1.z * e2.x - e1.x * e2.z,
                                e1.x * e2.y - e1.y * e2.x});
                            auto dot_n = [](Vec3f a, Vec3f b) noexcept {
                                return a.x * b.x + a.y * b.y + a.z * b.z;
                            };
                            const bool flat_face =
                                dot_n(n0, ng) >= 0.9999f &&
                                dot_n(n1, ng) >= 0.9999f &&
                                dot_n(n2, ng) >= 0.9999f &&
                                dot_n(n0, n1) >= 0.9999f &&
                                dot_n(n0, n2) >= 0.9999f;
                            is_smooth = flat_face ? 0u : 1u;
                        }
                    }
                    dst_mesh.triangle_smooth.push_back(is_smooth);

                    if (dst_mesh.uv.domain == MeshAttributeDomain::corner &&
                        !src_uvs.empty()) {
                        dst_mesh.uv.values.push_back(
                            fetch_corner_uv(corner_cursor, i0));
                        dst_mesh.uv.values.push_back(
                            fetch_corner_uv(c1, i1));
                        dst_mesh.uv.values.push_back(
                            fetch_corner_uv(c2, i2));
                    }
                }
            }
            corner_cursor += vc;
        }
        return !dst_mesh.triangles.empty();
    };

    auto append_to_merge_buckets = [&](contract::TriangleMeshDesc &&local_mesh,
                                       contract::MaterialId fallback_mat,
                                       const std::string &prim_path) {
        const std::uint64_t ntris = local_mesh.triangles.size();
        if (ntris == 0u) {
            return;
        }
        Vec3f centroid{0.0f, 0.0f, 0.0f};
        if (!local_mesh.positions.empty()) {
            double sx = 0.0, sy = 0.0, sz = 0.0;
            for (const auto &v : local_mesh.positions) {
                sx += v.x;
                sy += v.y;
                sz += v.z;
            }
            const double inv_n =
                1.0 / static_cast<double>(local_mesh.positions.size());
            centroid = {static_cast<float>(sx * inv_n),
                        static_cast<float>(sy * inv_n),
                        static_cast<float>(sz * inv_n)};
        }
        constexpr float kCellMeters = 32.0f;
        const MergeBucketKey key{
            .cx = static_cast<std::int32_t>(std::floor(centroid.x / kCellMeters)),
            .cy = static_cast<std::int32_t>(std::floor(centroid.y / kCellMeters)),
            .cz = static_cast<std::int32_t>(std::floor(centroid.z / kCellMeters)),
            .has_normals = !local_mesh.normals.values.empty(),
            .has_uvs = !local_mesh.uv.values.empty(),
            .has_ptex_face_id = !local_mesh.triangle_ptex_face_id.empty(),
            .has_ptex_uv = !local_mesh.ptex_uv.values.empty()};

        auto &vec = merge_buckets[key];
        const std::size_t max_tris =
            std::max<std::size_t>(options.static_merge_max_tris, 1u);
        if (vec.empty() ||
            (vec.back().mesh.triangles.size() + ntris > max_tris &&
             vec.back().mesh.triangles.size() > 0u)) {
            vec.emplace_back();
            vec.back().name =
                "StaticCell_" + std::to_string(key.cx) + "_" +
                std::to_string(key.cy) + "_" + std::to_string(key.cz) +
                "_" + std::to_string(vec.size() - 1u);
            vec.back().first_prim_path = prim_path;
            vec.back().mesh.name = vec.back().name;
            vec.back().has_normals = key.has_normals;
            vec.back().has_uvs = key.has_uvs;
            vec.back().has_ptex_face_id = key.has_ptex_face_id;
            vec.back().has_ptex_uv = key.has_ptex_uv;
            if (key.has_normals) {
                vec.back().mesh.normals.domain = MeshAttributeDomain::corner;
            }
            if (key.has_uvs) {
                vec.back().mesh.uv.domain = MeshAttributeDomain::corner;
                vec.back().mesh.default_uv_available = true;
            }
            if (key.has_ptex_uv) {
                vec.back().mesh.ptex_uv.domain = MeshAttributeDomain::corner;
            }
        }

        auto &b = vec.back();
        ++b.prim_count;
        const std::uint32_t v_off =
            static_cast<std::uint32_t>(b.mesh.positions.size());
        b.mesh.positions.insert(
            b.mesh.positions.end(),
            local_mesh.positions.begin(),
            local_mesh.positions.end());

        std::vector<std::uint32_t> slot_remap;
        if (local_mesh.material_slots.empty()) {
            std::uint32_t mapped_slot = 0u;
            if (const auto sit = b.slot_lookup.find(fallback_mat);
                sit != b.slot_lookup.end()) {
                mapped_slot = sit->second;
            } else {
                mapped_slot = static_cast<std::uint32_t>(b.mesh.material_slots.size());
                b.mesh.material_slots.push_back(fallback_mat);
                b.slot_lookup.emplace(fallback_mat, mapped_slot);
            }
            slot_remap.push_back(mapped_slot);
        } else {
            slot_remap.reserve(local_mesh.material_slots.size());
            for (const contract::MaterialId src_mat : local_mesh.material_slots) {
                std::uint32_t mapped_slot = 0u;
                if (const auto sit = b.slot_lookup.find(src_mat);
                    sit != b.slot_lookup.end()) {
                    mapped_slot = sit->second;
                } else {
                    mapped_slot = static_cast<std::uint32_t>(b.mesh.material_slots.size());
                    b.mesh.material_slots.push_back(src_mat);
                    b.slot_lookup.emplace(src_mat, mapped_slot);
                }
                slot_remap.push_back(mapped_slot);
            }
        }

        b.mesh.triangles.reserve(b.mesh.triangles.size() + ntris);
        for (const auto &tri : local_mesh.triangles) {
            b.mesh.triangles.push_back({v_off + tri[0], v_off + tri[1], v_off + tri[2]});
        }
        b.mesh.triangle_material_slots.reserve(
            b.mesh.triangle_material_slots.size() + ntris);
        for (std::uint64_t ti = 0u; ti < ntris; ++ti) {
            const std::uint32_t src_slot =
                ti < local_mesh.triangle_material_slots.size()
                    ? local_mesh.triangle_material_slots[ti]
                    : 0u;
            const std::uint32_t dst_slot =
                src_slot < slot_remap.size() ? slot_remap[src_slot] : slot_remap[0];
            b.mesh.triangle_material_slots.push_back(dst_slot);
        }
        b.mesh.triangle_smooth.insert(
            b.mesh.triangle_smooth.end(),
            local_mesh.triangle_smooth.begin(),
            local_mesh.triangle_smooth.end());
        b.mesh.triangle_ptex_face_data.insert(
            b.mesh.triangle_ptex_face_data.end(),
            local_mesh.triangle_ptex_face_data.begin(),
            local_mesh.triangle_ptex_face_data.end());
        if (key.has_ptex_face_id) {
            b.mesh.triangle_ptex_face_id.insert(
                b.mesh.triangle_ptex_face_id.end(),
                local_mesh.triangle_ptex_face_id.begin(),
                local_mesh.triangle_ptex_face_id.end());
        }
        if (key.has_ptex_uv) {
            b.mesh.ptex_uv.values.insert(
                b.mesh.ptex_uv.values.end(),
                local_mesh.ptex_uv.values.begin(),
                local_mesh.ptex_uv.values.end());
        }
        if (key.has_normals) {
            b.mesh.normals.values.insert(
                b.mesh.normals.values.end(),
                local_mesh.normals.values.begin(),
                local_mesh.normals.values.end());
        }
        if (key.has_uvs) {
            b.mesh.uv.values.insert(
                b.mesh.uv.values.end(),
                local_mesh.uv.values.begin(),
                local_mesh.uv.values.end());
        }
    };

    pxr::UsdGeomXformCache xform_cache;
    std::vector<DomeLightRecord> domes;
    std::optional<contract::CameraId> first_camera;
    std::optional<contract::CameraId> preferred_camera;

    auto range = pxr::UsdPrimRange::Stage(
        stage, pxr::UsdTraverseInstanceProxies());
    for (auto it = range.begin(); it != range.end(); ++it) {
        const pxr::UsdPrim prim = *it;
        if (prim.IsPseudoRoot()) {
            continue;
        }
        if (!prim.IsActive()) {
            it.PruneChildren();
            continue;
        }
        if (prim.IsA<pxr::UsdGeomImageable>()) {
            const pxr::UsdGeomImageable img(prim);
            pxr::TfToken vis_tok;
            if (img.GetVisibilityAttr().Get(&vis_tok) &&
                vis_tok == pxr::UsdGeomTokens->invisible) {
                it.PruneChildren();
                continue;
            }
            pxr::TfToken purp_tok;
            if (img.GetPurposeAttr().Get(&purp_tok) &&
                purp_tok == pxr::UsdGeomTokens->guide) {
                it.PruneChildren();
                continue;
            }
        }

        // Apply --element filter to geometry branches (never prune cameras/lights/root).
        if (!filter_tokens.empty()) {
            const pxr::SdfPath path = prim.GetPath();
            const std::string pstr = path.GetString();
            const std::string name = prim.GetName().GetString();
            const bool is_root =
                (!filter_matches_root && !root_path_str.empty() && pstr == root_path_str);
            const bool is_cam_or_light_branch =
                (name == "cam" || name == "cameras" || name == "lights") ||
                pstr.find("/cam/") != std::string::npos ||
                pstr.find("/cameras/") != std::string::npos ||
                pstr.find("/lights/") != std::string::npos ||
                prim.IsA<pxr::UsdGeomCamera>() ||
                prim.IsA<pxr::UsdLuxDomeLight>() ||
                prim.IsA<pxr::UsdLuxRectLight>() ||
                prim.IsA<pxr::UsdLuxDiskLight>() ||
                prim.IsA<pxr::UsdLuxSphereLight>() ||
                prim.IsA<pxr::UsdLuxDistantLight>();
            if (!is_root && !is_cam_or_light_branch &&
                !element_allows_prim(prim)) {
                it.PruneChildren();
                continue;
            }
        }

        if (prim.IsA<pxr::UsdGeomPointInstancer>()) {
            const pxr::UsdGeomPointInstancer pi(prim);
            pxr::VtArray<pxr::GfVec3f> positions;
            pi.GetPositionsAttr().Get(&positions);
            ++out.stats.logical_point_instancers;
            out.stats.logical_point_instances += positions.size();
            if (!options.include_point_instancers) {
                ++out.stats.skipped_point_instancers;
                it.PruneChildren();
                continue;
            }
            // Stage 3 will expand PointInstancers; skip prototype children here too.
            ++out.stats.skipped_point_instancers;
            it.PruneChildren();
            continue;
        }

        if (prim.IsA<pxr::UsdGeomBasisCurves>()) {
            const pxr::UsdGeomBasisCurves curves(prim);
            pxr::VtArray<int> vcounts;
            curves.GetCurveVertexCountsAttr().Get(&vcounts);
            out.stats.logical_curves += vcounts.size();
            if (!options.include_curves) {
                ++out.stats.skipped_curves;
                continue;
            }
            ++out.stats.skipped_curves;
            continue;
        }

        if (prim.IsA<pxr::UsdVolVolume>()) {
            ++out.stats.logical_volumes;
            if (!options.include_volumes) {
                ++out.stats.skipped_volumes;
                it.PruneChildren();
                continue;
            }
            ++out.stats.skipped_volumes;
            it.PruneChildren();
            continue;
        }

        if (prim.IsA<pxr::UsdGeomCamera>()) {
            const pxr::UsdGeomCamera usd_cam(prim);
            const Mat4f world_usd = mat4d_to_core_mat4f(
                xform_cache.GetLocalToWorldTransform(prim));

            float focal_mm = 35.0f;
            float haperture = 36.0f;
            float vaperture = 20.25f;
            usd_cam.GetFocalLengthAttr().Get(&focal_mm);
            usd_cam.GetHorizontalApertureAttr().Get(&haperture);
            usd_cam.GetVerticalApertureAttr().Get(&vaperture);
            pxr::TfToken proj_tok = pxr::UsdGeomTokens->perspective;
            usd_cam.GetProjectionAttr().Get(&proj_tok);
            pxr::GfVec2f clip_range(0.1f, 100000.0f);
            usd_cam.GetClippingRangeAttr().Get(&clip_range);

            contract::CameraDesc cam;
            cam.name = prim.GetName().GetString();
            cam.transform = usd_camera_transform_to_core(_space, world_usd);
            cam.projection = (proj_tok == pxr::UsdGeomTokens->orthographic)
                                 ? contract::CameraProjection::orthographic
                                 : contract::CameraProjection::perspective;
            cam.sensor_fit = contract::CameraSensorFit::horizontal;
            cam.sensor = contract::CameraSensor{
                .lens_mm = focal_mm,
                .width_mm = haperture,
                .height_mm = vaperture};
            cam.horizontal_field_of_view =
                2.0f * std::atan(haperture / std::max(2.0f * focal_mm, 1.0e-5f));
            cam.field_of_view =
                2.0f * std::atan(vaperture / std::max(2.0f * focal_mm, 1.0e-5f));
            cam.orthographic_scale = haperture * 0.1f;
            cam.near_clip = std::max(
                clip_range[0] * _space.meters_per_unit, 1.0e-4f);
            cam.far_clip = std::max(
                clip_range[1] * _space.meters_per_unit, cam.near_clip + 1.0f);

            const contract::CameraId cid{_next_id++};
            const std::string ppath = prim.GetPath().GetString();
            delta.emplace<contract::UpsertCamera>(cid, std::move(cam));
            _camera_ids.emplace(ppath, cid);
            ++out.stats.emitted_cameras;
            if (!first_camera) {
                first_camera = cid;
            }
            if (!options.camera_name.empty() &&
                (prim.GetName().GetString() == options.camera_name ||
                 ppath == options.camera_name)) {
                preferred_camera = cid;
            }
            continue;
        }

        if (prim.IsA<pxr::UsdLuxDomeLight>()) {
            const pxr::UsdLuxDomeLight dome(prim);
            pxr::GfVec3f col(1.0f, 1.0f, 1.0f);
            float intensity = 1.0f;
            float exposure = 0.0f;
            dome.GetColorAttr().Get(&col);
            dome.GetIntensityAttr().Get(&intensity);
            dome.GetExposureAttr().Get(&exposure);
            pxr::SdfAssetPath tex_asset;
            std::optional<contract::ImageId> env_img;
            bool is_srgb = false;
            if (dome.GetTextureFileAttr().Get(&tex_asset)) {
                const auto disk_p = resolve_asset_disk_path(tex_asset, stage_dir);
                if (!disk_p.empty()) {
                    const auto ext = to_lower_ascii(disk_p.extension().string());
                    is_srgb = (ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
                               ext == ".tga" || ext == ".bmp");
                    env_img = resolve_image_asset_impl(
                        disk_p.string(),
                        is_srgb ? contract::ImageColorSpace::srgb
                                : contract::ImageColorSpace::data,
                        true);
                }
            }
            const Mat4f world_usd = mat4d_to_core_mat4f(
                xform_cache.GetLocalToWorldTransform(prim));
            const auto lt = usd_light_transform_to_core(_space, world_usd);
            // Invert dome linear rotation in stage-core frame: C_unit * (C_unit * R_usd)^T = C_unit * R_usd^T * C_unit^T.
            Mat4f inv_rot{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    inv_rot.elements[static_cast<std::size_t>(c * 4 + r)] =
                        lt.transform.elements[static_cast<std::size_t>(r * 4 + c)];
                }
            }
            Mat4f c_unit{};
            if (_space.up_axis == UsdUpAxis::y) {
                c_unit.elements = {
                    1.0f,  0.0f, 0.0f, 0.0f,
                    0.0f,  0.0f, 1.0f, 0.0f,
                    0.0f, -1.0f, 0.0f, 0.0f,
                    0.0f,  0.0f, 0.0f, 1.0f};
            }
            const Mat4f r_inv_core = multiply_mat4(c_unit, inv_rot);
            constexpr float kPi = 3.14159265358979323846f;
            // Align Y-up USD DomeLight (+Z_local -> u=0.5, +X_local -> u=0.25) with
            // Cycles Z-up equirectangular (+X -> u=0.5, +Y -> u=0.25) via Rz(+pi/2).
            const Mat4f m_env =
                (_space.up_axis == UsdUpAxis::y)
                    ? multiply_mat4(make_rotation_z_mat4(0.5f * kPi), r_inv_core)
                    : r_inv_core;
            const Vec3f euler = extract_euler_xyz_from_mat4(m_env);

            bool excludes_root = false;
            if (!root_path_str.empty()) {
                if (const auto col_api = pxr::UsdCollectionAPI::Get(
                        prim, pxr::TfToken("lightLink"))) {
                    pxr::SdfPathVector exc;
                    col_api.GetExcludesRel().GetTargets(&exc);
                    for (const auto &ep : exc) {
                        if (ep.GetString() == root_path_str) {
                            excludes_root = true;
                            break;
                        }
                    }
                }
            }

            DomeLightRecord rec;
            rec.name = prim.GetName().GetString();
            rec.prim_path = prim.GetPath().GetString();
            rec.color = {col[0], col[1], col[2]};
            rec.strength = intensity * std::exp2(exposure);
            rec.image = env_img;
            rec.is_srgb = is_srgb;
            rec.rotation_rad = euler;
            rec.cam_vis = read_camera_visibility_primvar(prim);
            rec.excludes_root = excludes_root;
            domes.push_back(std::move(rec));
            continue;
        }

        if (prim.IsA<pxr::UsdLuxRectLight>() ||
            prim.IsA<pxr::UsdLuxDiskLight>() ||
            prim.IsA<pxr::UsdLuxSphereLight>() ||
            prim.IsA<pxr::UsdLuxDistantLight>()) {
            const pxr::UsdLuxLightAPI lapi(prim);
            pxr::GfVec3f col(1.0f, 1.0f, 1.0f);
            float intensity = 1.0f;
            float exposure = 0.0f;
            bool normalize = false;
            lapi.GetColorAttr().Get(&col);
            lapi.GetIntensityAttr().Get(&intensity);
            lapi.GetExposureAttr().Get(&exposure);
            lapi.GetNormalizeAttr().Get(&normalize);

            const Mat4f world_usd = mat4d_to_core_mat4f(
                xform_cache.GetLocalToWorldTransform(prim));
            const auto lt = usd_light_transform_to_core(_space, world_usd);

            contract::LightDesc light;
            light.name = prim.GetName().GetString();
            light.transform = lt.transform;
            light.color = {col[0], col[1], col[2]};
            light.power = intensity * std::exp2(exposure);
            light.normalize = normalize;
            if (const auto cam_vis = read_camera_visibility_primvar(prim);
                cam_vis && *cam_vis == 0) {
                light.visibility_mask &=
                    ~contract::visibility_bit(contract::RayVisibility::camera);
            }

            constexpr float kPi = 3.14159265358979323846f;
            if (prim.IsA<pxr::UsdLuxRectLight>()) {
                const pxr::UsdLuxRectLight rect(prim);
                float w = 1.0f, h = 1.0f;
                rect.GetWidthAttr().Get(&w);
                rect.GetHeightAttr().Get(&h);
                light.type = contract::LightType::area;
                light.power *= kPi;
                light.size = w * lt.scale.x;
                light.size_y = h * lt.scale.y;
            } else if (prim.IsA<pxr::UsdLuxDiskLight>()) {
                const pxr::UsdLuxDiskLight disk(prim);
                float r = 0.5f;
                disk.GetRadiusAttr().Get(&r);
                light.type = contract::LightType::area;
                light.power *= kPi;
                light.ellipse = true;
                light.size = 2.0f * r * lt.scale.x;
                light.size_y = 2.0f * r * lt.scale.y;
            } else if (prim.IsA<pxr::UsdLuxSphereLight>()) {
                const pxr::UsdLuxSphereLight sph(prim);
                float r = 0.0f;
                sph.GetRadiusAttr().Get(&r);
                light.type = contract::LightType::point;
                light.power *= kPi;
                light.size = r * lt.scale.x;
            } else {
                const pxr::UsdLuxDistantLight dist(prim);
                float angle_deg = 0.53f;
                dist.GetAngleAttr().Get(&angle_deg);
                constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
                light.type = contract::LightType::distant;
                light.angle = angle_deg * kDegToRad;
            }

            const contract::LightId lid{_next_id++};
            delta.emplace<contract::UpsertLight>(lid, std::move(light));
            _light_ids.emplace(prim.GetPath().GetString(), lid);
            ++out.stats.emitted_lights;
            continue;
        }

        if (prim.IsA<pxr::UsdGeomMesh>()) {
            const pxr::UsdGeomMesh mesh_schema(prim);
            const auto resolved_mat = resolve_bound_material(prim);
            const contract::MaterialId mat_id = resolved_mat.id;
            const pxr::GfMatrix4d prim_world_gf =
                xform_cache.GetLocalToWorldTransform(prim);
            const Mat4f world_usd = mat4d_to_core_mat4f(prim_world_gf);
            const Mat4f world_core = usd_transform_to_core(_space, world_usd);

            if (!options.merge_static_meshes) {
                std::string proto_key = prim.GetPath().GetString();
                if (prim.IsInstanceProxy()) {
                    if (const auto proto_prim = prim.GetPrimInPrototype();
                        proto_prim) {
                        proto_key = proto_prim.GetPath().GetString();
                    }
                }
                contract::GeometryId gid{};
                std::uint64_t mesh_tris = 0u;
                if (const auto git = prototype_geometries.find(proto_key);
                    git != prototype_geometries.end()) {
                    gid = git->second;
                } else {
                    contract::TriangleMeshDesc mesh;
                    mesh.name = prim.GetName().GetString();
                    if (!convert_mesh_data(
                            mesh_schema, nullptr, world_core, mat_id, resolved_mat.disp, mesh)) {
                        continue;
                    }
                    mesh_tris = mesh.triangles.size();
                    out.stats.logical_triangles += mesh_tris;
                    out.stats.emitted_triangles += mesh_tris;
                    gid = contract::GeometryId{_next_id++};
                    delta.emplace<contract::UpsertGeometry>(gid, std::move(mesh));
                    _geometry_ids.try_emplace(proto_key, gid);
                    prototype_geometries.emplace(proto_key, gid);
                    ++out.stats.emitted_geometries;
                }
                ++out.stats.logical_meshes;

                contract::InstanceDesc inst;
                inst.name = prim.GetName().GetString();
                inst.geometry = gid;
                inst.transform = world_core;
                if (prim.IsInstanceProxy()) {
                    inst.material_overrides = {mat_id};
                }
                const contract::InstanceId iid{_next_id++};
                delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                _instance_ids.emplace(prim.GetPath().GetString(), iid);
                ++out.stats.emitted_instances;
            } else if (prim.IsInstanceProxy()) {
                pxr::UsdPrim anc = prim.GetParent();
                while (anc && !anc.IsInstance()) {
                    anc = anc.GetParent();
                }
                pxr::UsdPrim proto = anc ? anc.GetPrototype() : pxr::UsdPrim();
                double det = 0.0;
                pxr::GfMatrix4d inst_inv(1.0);
                pxr::GfMatrix4d inst_world_gf(1.0);
                if (anc && proto) {
                    inst_world_gf = xform_cache.GetLocalToWorldTransform(anc);
                    inst_inv = inst_world_gf.GetInverse(&det);
                }
                if (!anc || !proto || std::abs(det) <= 1.0e-18) {
                    contract::TriangleMeshDesc local_mesh;
                    if (!convert_mesh_data(
                            mesh_schema, &world_core, world_core, mat_id, resolved_mat.disp, local_mesh)) {
                        continue;
                    }
                    ++out.stats.logical_meshes;
                    out.stats.logical_triangles += local_mesh.triangles.size();
                    append_to_merge_buckets(
                        std::move(local_mesh), mat_id, prim.GetPath().GetString());
                    continue;
                }

                const std::string proto_key = proto.GetPath().GetString();
                const std::string inst_root_path = anc.GetPath().GetString();
                const auto proto_prim = prim.GetPrimInPrototype();
                const std::string sub_key =
                    proto_prim ? proto_prim.GetPath().GetString()
                               : prim.GetPath().GetString();

                auto [pg_it, pg_inserted] =
                    proto_groups.try_emplace(proto_key);
                ProtoGroup &pg = pg_it->second;
                if (pg_inserted) {
                    pg.proto_key = proto_key;
                }

                std::size_t inst_idx = 0u;
                if (const auto iit = pg.instance_index_by_path.find(inst_root_path);
                    iit != pg.instance_index_by_path.end()) {
                    inst_idx = iit->second;
                } else {
                    inst_idx = pg.instances.size();
                    pg.instance_index_by_path.emplace(inst_root_path, inst_idx);
                    pg.instances.push_back(ProtoInstanceRec{
                        .inst_root_path = inst_root_path,
                        .world_core = usd_transform_to_core(
                            _space, mat4d_to_core_mat4f(inst_world_gf)),
                        .bucket_slot_overrides = {}});
                }

                if (inst_idx == 0u) {
                    const pxr::GfMatrix4d rel_gf = prim_world_gf * inst_inv;
                    const Mat4f rel_mat = mat4d_to_core_mat4f(rel_gf);
                    contract::TriangleMeshDesc local_mesh;
                    if (!convert_mesh_data(
                            mesh_schema, &rel_mat, world_core, mat_id, resolved_mat.disp, local_mesh)) {
                        continue;
                    }
                    const std::uint64_t ntris = local_mesh.triangles.size();
                    ++out.stats.logical_meshes;
                    out.stats.logical_triangles += ntris;

                    const bool has_normals = !local_mesh.normals.values.empty();
                    const bool has_uvs = !local_mesh.uv.values.empty();
                    const bool has_ptex_face_id = !local_mesh.triangle_ptex_face_id.empty();
                    const bool has_ptex_uv = !local_mesh.ptex_uv.values.empty();
                    const std::size_t max_tris = std::max<std::size_t>(
                        options.static_merge_max_tris, 1u);

                    std::size_t bucket_idx = pg.buckets.size();
                    for (std::size_t bi = 0u; bi < pg.buckets.size(); ++bi) {
                        const auto &cand = pg.buckets[bi];
                        if (cand.has_normals == has_normals &&
                            cand.has_uvs == has_uvs &&
                            cand.has_ptex_face_id == has_ptex_face_id &&
                            cand.has_ptex_uv == has_ptex_uv &&
                            (cand.mesh.triangles.empty() ||
                             cand.mesh.triangles.size() + ntris <= max_tris)) {
                            bucket_idx = bi;
                            break;
                        }
                    }
                    if (bucket_idx == pg.buckets.size()) {
                        pg.buckets.emplace_back();
                        auto &nb = pg.buckets.back();
                        nb.has_normals = has_normals;
                        nb.has_uvs = has_uvs;
                        nb.has_ptex_face_id = has_ptex_face_id;
                        nb.has_ptex_uv = has_ptex_uv;
                        nb.mesh.name = proto.GetName().GetString() +
                                       "_b" + std::to_string(bucket_idx);
                        if (has_normals) {
                            nb.mesh.normals.domain = MeshAttributeDomain::corner;
                        }
                        if (has_uvs) {
                            nb.mesh.uv.domain = MeshAttributeDomain::corner;
                            nb.mesh.default_uv_available = true;
                        }
                        if (has_ptex_uv) {
                            nb.mesh.ptex_uv.domain = MeshAttributeDomain::corner;
                        }
                    }

                    auto &b = pg.buckets[bucket_idx];
                    const std::uint32_t slot_idx =
                        static_cast<std::uint32_t>(b.default_material_slots.size());
                    b.default_material_slots.push_back(mat_id);

                    const std::uint32_t v_off =
                        static_cast<std::uint32_t>(b.mesh.positions.size());
                    b.mesh.positions.insert(
                        b.mesh.positions.end(),
                        local_mesh.positions.begin(),
                        local_mesh.positions.end());
                    b.mesh.triangles.reserve(b.mesh.triangles.size() + ntris);
                    for (const auto &tri : local_mesh.triangles) {
                        b.mesh.triangles.push_back(
                            {v_off + tri[0], v_off + tri[1], v_off + tri[2]});
                    }
                    b.mesh.triangle_material_slots.insert(
                        b.mesh.triangle_material_slots.end(),
                        ntris,
                        slot_idx);
                    b.mesh.triangle_smooth.insert(
                        b.mesh.triangle_smooth.end(),
                        local_mesh.triangle_smooth.begin(),
                        local_mesh.triangle_smooth.end());
                    b.mesh.triangle_ptex_face_data.insert(
                        b.mesh.triangle_ptex_face_data.end(),
                        local_mesh.triangle_ptex_face_data.begin(),
                        local_mesh.triangle_ptex_face_data.end());
                    if (has_ptex_face_id) {
                        b.mesh.triangle_ptex_face_id.insert(
                            b.mesh.triangle_ptex_face_id.end(),
                            local_mesh.triangle_ptex_face_id.begin(),
                            local_mesh.triangle_ptex_face_id.end());
                    }
                    if (has_ptex_uv) {
                        b.mesh.ptex_uv.values.insert(
                            b.mesh.ptex_uv.values.end(),
                            local_mesh.ptex_uv.values.begin(),
                            local_mesh.ptex_uv.values.end());
                    }
                    if (has_normals) {
                        b.mesh.normals.values.insert(
                            b.mesh.normals.values.end(),
                            local_mesh.normals.values.begin(),
                            local_mesh.normals.values.end());
                    }
                    if (has_uvs) {
                        b.mesh.uv.values.insert(
                            b.mesh.uv.values.end(),
                            local_mesh.uv.values.begin(),
                            local_mesh.uv.values.end());
                    }
                    pg.sub_mesh_slots.emplace(
                        sub_key,
                        ProtoSubSlot{
                            .bucket_idx = bucket_idx,
                            .slot_idx = slot_idx,
                            .tri_count = ntris});
                } else {
                    if (const auto sit = pg.sub_mesh_slots.find(sub_key);
                        sit != pg.sub_mesh_slots.end()) {
                        const ProtoSubSlot &ss = sit->second;
                        ++out.stats.logical_meshes;
                        out.stats.logical_triangles += ss.tri_count;
                        const auto default_mat =
                            pg.buckets[ss.bucket_idx].default_material_slots[ss.slot_idx];
                        if (mat_id != default_mat) {
                            pg.instances[inst_idx]
                                .bucket_slot_overrides[ss.bucket_idx][ss.slot_idx] = mat_id;
                        }
                    } else {
                        contract::TriangleMeshDesc local_mesh;
                        if (!convert_mesh_data(
                                mesh_schema, &world_core, world_core, mat_id, resolved_mat.disp, local_mesh)) {
                            continue;
                        }
                        ++out.stats.logical_meshes;
                        out.stats.logical_triangles += local_mesh.triangles.size();
                        append_to_merge_buckets(
                            std::move(local_mesh), mat_id, prim.GetPath().GetString());
                    }
                }
            } else {
                contract::TriangleMeshDesc local_mesh;
                if (!convert_mesh_data(
                        mesh_schema, &world_core, world_core, mat_id, resolved_mat.disp, local_mesh)) {
                    continue;
                }
                ++out.stats.logical_meshes;
                out.stats.logical_triangles += local_mesh.triangles.size();
                append_to_merge_buckets(
                    std::move(local_mesh), mat_id, prim.GetPath().GetString());
            }
        }
    }

    // Flush prototype-merged instance groups before world-space merge_buckets so
    // small singleton instanceable prims can fold into spatial cell buckets.
    auto compact_mesh_material_slots = [](TriangleMeshDesc &mesh,
                                          const std::vector<MaterialId> &slots) {
        mesh.material_slots.clear();
        std::unordered_map<std::uint64_t, std::uint32_t> slot_map;
        std::vector<std::uint32_t> remap(slots.size(), 0u);
        for (std::size_t i = 0u; i < slots.size(); ++i) {
            const MaterialId m = slots[i];
            if (const auto it = slot_map.find(m.value); it != slot_map.end()) {
                remap[i] = it->second;
            } else {
                const auto idx = static_cast<std::uint32_t>(mesh.material_slots.size());
                mesh.material_slots.push_back(m);
                slot_map.emplace(m.value, idx);
                remap[i] = idx;
            }
        }
        for (std::uint32_t &ts : mesh.triangle_material_slots) {
            if (ts < remap.size()) {
                ts = remap[ts];
            } else if (!remap.empty()) {
                ts = 0u;
            }
        }
    };

    for (auto &[proto_key, pg] : proto_groups) {
        static_cast<void>(proto_key);
        if (pg.instances.empty()) {
            continue;
        }
        if (pg.instances.size() == 1u) {
            const auto &inst_rec = pg.instances[0];
            for (std::size_t b_idx = 0u; b_idx < pg.buckets.size(); ++b_idx) {
                auto &b = pg.buckets[b_idx];
                if (b.mesh.triangles.empty()) {
                    continue;
                }
                std::vector<MaterialId> eff_slots = b.default_material_slots;
                if (const auto ov_it = inst_rec.bucket_slot_overrides.find(b_idx);
                    ov_it != inst_rec.bucket_slot_overrides.end()) {
                    for (const auto &[s_idx, mid] : ov_it->second) {
                        if (s_idx < eff_slots.size()) {
                            eff_slots[s_idx] = mid;
                        }
                    }
                }
                compact_mesh_material_slots(b.mesh, eff_slots);
                if (b.has_uvs && b.mesh.uv_layers.empty()) {
                    b.mesh.uv_layers["st"] = b.mesh.uv;
                }

                if (b.mesh.triangles.size() < 65536u) {
                    const Mat4f &xf = inst_rec.world_core;
                    for (auto &p : b.mesh.positions) {
                        p = transform_point_mat4(xf, p);
                    }
                    if (!b.mesh.normals.values.empty()) {
                        const auto nmat = normal_matrix_3x3(xf);
                        for (auto &n : b.mesh.normals.values) {
                            n = transform_normal_3x3(nmat, n);
                        }
                    }
                    if (mat3_determinant_mat4(xf) < 0.0f) {
                        const std::size_t ntris = b.mesh.triangles.size();
                        for (std::size_t ti = 0u; ti < ntris; ++ti) {
                            auto &tri = b.mesh.triangles[ti];
                            std::swap(tri[1], tri[2]);
                            if (b.mesh.normals.domain == MeshAttributeDomain::corner &&
                                ti * 3u + 2u < b.mesh.normals.values.size()) {
                                std::swap(b.mesh.normals.values[ti * 3u + 1u],
                                          b.mesh.normals.values[ti * 3u + 2u]);
                            }
                            if (b.mesh.uv.domain == MeshAttributeDomain::corner &&
                                ti * 3u + 2u < b.mesh.uv.values.size()) {
                                std::swap(b.mesh.uv.values[ti * 3u + 1u],
                                          b.mesh.uv.values[ti * 3u + 2u]);
                            }
                            if (b.mesh.ptex_uv.domain == MeshAttributeDomain::corner &&
                                ti * 3u + 2u < b.mesh.ptex_uv.values.size()) {
                                std::swap(b.mesh.ptex_uv.values[ti * 3u + 1u],
                                          b.mesh.ptex_uv.values[ti * 3u + 2u]);
                            }
                        }
                        if (b.has_uvs) {
                            b.mesh.uv_layers["st"] = b.mesh.uv;
                        }
                    }
                    const MaterialId fb_mat = b.mesh.material_slots.empty()
                                                  ? default_mat_id
                                                  : b.mesh.material_slots[0];
                    append_to_merge_buckets(
                        std::move(b.mesh), fb_mat, inst_rec.inst_root_path);
                } else {
                    const std::uint64_t ntris = b.mesh.triangles.size();
                    out.stats.emitted_triangles += ntris;
                    const contract::GeometryId gid{_next_id++};
                    delta.emplace<contract::UpsertGeometry>(gid, std::move(b.mesh));
                    _geometry_ids.try_emplace(pg.proto_key, gid);
                    ++out.stats.emitted_geometries;

                    contract::InstanceDesc inst;
                    inst.name = inst_rec.inst_root_path;
                    inst.geometry = gid;
                    inst.transform = inst_rec.world_core;
                    const contract::InstanceId iid{_next_id++};
                    delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                    _instance_ids.try_emplace(inst_rec.inst_root_path, iid);
                    ++out.stats.emitted_instances;
                }
            }
            continue;
        }

        for (std::size_t b_idx = 0u; b_idx < pg.buckets.size(); ++b_idx) {
            auto &b = pg.buckets[b_idx];
            if (b.mesh.triangles.empty()) {
                continue;
            }
            struct VariantGroup {
                std::vector<MaterialId> eff_slots;
                std::vector<std::size_t> inst_indices;
            };
            std::map<std::vector<std::uint64_t>, VariantGroup> variants;
            for (std::size_t i_idx = 0u; i_idx < pg.instances.size(); ++i_idx) {
                std::vector<MaterialId> eff = b.default_material_slots;
                if (const auto ov_it = pg.instances[i_idx].bucket_slot_overrides.find(b_idx);
                    ov_it != pg.instances[i_idx].bucket_slot_overrides.end()) {
                    for (const auto &[s_idx, mid] : ov_it->second) {
                        if (s_idx < eff.size()) {
                            eff[s_idx] = mid;
                        }
                    }
                }
                std::vector<std::uint64_t> key;
                key.reserve(eff.size());
                for (const MaterialId m : eff) {
                    key.push_back(m.value);
                }
                auto &vg = variants[key];
                if (vg.eff_slots.empty()) {
                    vg.eff_slots = std::move(eff);
                }
                vg.inst_indices.push_back(i_idx);
            }

            const std::size_t num_variants = variants.size();
            std::size_t v_idx = 0u;
            for (auto &[v_key, vg] : variants) {
                static_cast<void>(v_key);
                TriangleMeshDesc emitted =
                    (v_idx + 1u == num_variants) ? std::move(b.mesh) : b.mesh;
                compact_mesh_material_slots(emitted, vg.eff_slots);
                if (b.has_uvs && emitted.uv_layers.empty()) {
                    emitted.uv_layers["st"] = emitted.uv;
                }
                const std::uint64_t ntris = emitted.triangles.size();
                out.stats.emitted_triangles += ntris;
                const contract::GeometryId gid{_next_id++};
                delta.emplace<contract::UpsertGeometry>(gid, std::move(emitted));
                _geometry_ids.try_emplace(pg.proto_key, gid);
                ++out.stats.emitted_geometries;

                for (const std::size_t i_idx : vg.inst_indices) {
                    const auto &inst_rec = pg.instances[i_idx];
                    contract::InstanceDesc inst;
                    inst.name = inst_rec.inst_root_path;
                    inst.geometry = gid;
                    inst.transform = inst_rec.world_core;
                    const contract::InstanceId iid{_next_id++};
                    delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                    _instance_ids.try_emplace(inst_rec.inst_root_path, iid);
                    ++out.stats.emitted_instances;
                }
                ++v_idx;
            }
        }
    }

    // Flush merged static mesh buckets.
    for (auto &[key, bucket_vec] : merge_buckets) {
        (void)key;
        for (auto &b : bucket_vec) {
            if (b.mesh.triangles.empty()) {
                continue;
            }
            if (b.has_uvs && b.mesh.uv_layers.empty()) {
                b.mesh.uv_layers["st"] = b.mesh.uv;
            }
            out.stats.emitted_triangles += b.mesh.triangles.size();
            const contract::GeometryId gid{_next_id++};
            const contract::InstanceId iid{_next_id++};
            const std::string reg_key =
                (b.prim_count == 1u) ? b.first_prim_path : b.name;
            delta.emplace<contract::UpsertGeometry>(gid, std::move(b.mesh));
            _geometry_ids.emplace(reg_key, gid);
            ++out.stats.emitted_geometries;

            contract::InstanceDesc inst;
            inst.name = reg_key;
            inst.geometry = gid;
            inst.transform = Mat4f{};
            delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
            _instance_ids.try_emplace(reg_key, iid);
            ++out.stats.emitted_instances;
        }
    }

    // Emit dual or single DomeLight world shader.
    if (!domes.empty()) {
        const DomeLightRecord *env_dome = nullptr;
        const DomeLightRecord *cam_dome = nullptr;
        for (const auto &d : domes) {
            const bool looks_cam =
                (d.cam_vis && *d.cam_vis == 1) || d.excludes_root ||
                to_lower_ascii(d.name).find("cam") != std::string::npos;
            const bool looks_env =
                (d.cam_vis && *d.cam_vis == 0) ||
                to_lower_ascii(d.name).find("env") != std::string::npos;
            if (looks_cam && !looks_env && cam_dome == nullptr) {
                cam_dome = &d;
            } else if (env_dome == nullptr) {
                env_dome = &d;
            } else if (cam_dome == nullptr) {
                cam_dome = &d;
            }
        }
        const contract::MaterialId wid{_next_id++};
        if (env_dome != nullptr && cam_dome != nullptr) {
            delta.emplace<contract::UpsertMaterial>(
                wid,
                dmb.build_dual_background(
                    {.name = env_dome->name,
                     .color = env_dome->color,
                     .strength = env_dome->strength,
                     .environment_image = env_dome->image,
                     .environment_is_srgb = env_dome->is_srgb,
                     .environment_rotation_rad = env_dome->rotation_rad},
                    {.name = cam_dome->name,
                     .color = cam_dome->color,
                     .strength = cam_dome->strength,
                     .environment_image = cam_dome->image,
                     .environment_is_srgb = cam_dome->is_srgb,
                     .environment_rotation_rad = cam_dome->rotation_rad}));
        } else {
            const DomeLightRecord &d =
                (env_dome != nullptr) ? *env_dome : domes.front();
            delta.emplace<contract::UpsertMaterial>(
                wid,
                dmb.build_background(
                    {.name = d.name,
                     .color = d.color,
                     .strength = d.strength,
                     .environment_image = d.image,
                     .environment_is_srgb = d.is_srgb,
                     .environment_rotation_rad = d.rotation_rad}));
        }
        delta.emplace<contract::SetWorldShader>(wid);
        const DomeLightRecord *env_src =
            (env_dome != nullptr) ? env_dome : &domes.front();
        if (env_src->image) {
            if (const auto pit = env_previews.find(env_src->image->value);
                pit != env_previews.end() && !pit->second.pixels.empty()) {
                contract::EnvironmentDesc ed;
                ed.name = env_src->name;
                ed.width = pit->second.width;
                ed.height = pit->second.height;
                ed.pixels = pit->second.pixels;
                const Vec3f c = env_src->color;
                if (c.x != 1.0f || c.y != 1.0f || c.z != 1.0f) {
                    for (auto &px : ed.pixels) {
                        px.x *= std::max(c.x, 0.0f);
                        px.y *= std::max(c.y, 0.0f);
                        px.z *= std::max(c.z, 0.0f);
                    }
                }
                delta.emplace<contract::SetEnvironment>(std::move(ed));
            }
        }
    } else {
        const contract::MaterialId wid{_next_id++};
        BackgroundMaterialParams default_bg;
        default_bg.name = "UsdDefaultWorld";
        default_bg.color = {0.03f, 0.03f, 0.03f};
        default_bg.strength = 1.0f;
        delta.emplace<contract::UpsertMaterial>(
            wid, dmb.build_background(default_bg));
        delta.emplace<contract::SetWorldShader>(wid);
    }

    if (preferred_camera) {
        delta.emplace<contract::SetActiveCamera>(*preferred_camera);
    } else if (!options.camera_name.empty()) {
        out.diagnostics.push_back(
            "Requested camera '" + options.camera_name +
            "' not found; falling back to default camera");
        if (first_camera) {
            delta.emplace<contract::SetActiveCamera>(*first_camera);
        }
    } else if (first_camera) {
        delta.emplace<contract::SetActiveCamera>(*first_camera);
    }

    out.stats.unknown_shader_ids.assign(
        unknown_shaders.begin(), unknown_shaders.end());

    const auto apply_res = _database.apply(delta);
    const auto t_end = std::chrono::steady_clock::now();
    out.stats.parse_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (!apply_res.committed) {
        for (const auto &d : apply_res.diagnostics) {
            out.diagnostics.push_back(d.message);
        }
        return out;
    }

    out.ok = true;
    return out;
#endif
}

bool inspect_usd_prims(
    const std::filesystem::path &usd_path,
    std::string_view element_filter,
    std::ostream &out,
    std::string *error) {
#ifndef PSYCLES_HAS_OPENUSD
    (void)usd_path;
    (void)element_filter;
    (void)out;
    if (error != nullptr) {
        *error = "OpenUSD (pxr) support was not enabled at build time";
    }
    return false;
#else
    if (is_apple_double(usd_path)) {
        if (error != nullptr) {
            *error = "Refusing AppleDouble metadata file '" + usd_path.string() + "'";
        }
        return false;
    }
    if (!std::filesystem::exists(usd_path)) {
        if (error != nullptr) {
            *error = "USD file does not exist: '" + usd_path.string() + "'";
        }
        return false;
    }
    const auto stage = pxr::UsdStage::Open(
        usd_path.string(), pxr::UsdStage::LoadAll);
    if (!stage) {
        if (error != nullptr) {
            *error = "OpenUSD failed to open stage '" + usd_path.string() + "'";
        }
        return false;
    }

    const pxr::TfToken up_axis = pxr::UsdGeomGetStageUpAxis(stage);
    const double mpu = pxr::UsdGeomGetStageMetersPerUnit(stage);
    auto root_prim = stage->GetDefaultPrim();
    if (!root_prim) {
        for (const auto &child : stage->GetPseudoRoot().GetChildren()) {
            root_prim = child;
            break;
        }
    }
    const std::string root_path_str =
        root_prim ? root_prim.GetPath().GetString() : std::string{};
    const auto filter_tokens = split_filter_tokens(element_filter);
    bool filter_matches_root = false;
    if (!filter_tokens.empty() && root_prim) {
        const std::string rname = root_prim.GetName().GetString();
        for (const auto &tok : filter_tokens) {
            if (tok == rname) {
                filter_matches_root = true;
                break;
            }
        }
    }

    out << "USD Stage Inspect: " << usd_path.string()
        << " upAxis=" << up_axis.GetString()
        << " metersPerUnit=" << mpu
        << " defaultPrim=" << (root_prim ? root_path_str : "<none>") << '\n';

    struct ElemMeshSummary {
        std::uint64_t meshes{};
        std::uint64_t total_faces{};
        std::map<std::string, std::uint64_t> schemes;
        std::uint64_t with_creases{};
        std::uint64_t with_corners{};
        std::map<std::string, std::uint64_t> normal_sources;
        std::uint64_t with_disp_map{};
        std::set<std::string> disp_examples;
        std::set<std::string> alphas_lt1;
    };
    std::map<std::string, ElemMeshSummary> elem_meshes;
    std::uint64_t total_meshes = 0u;
    std::uint64_t total_curves_prims = 0u;
    std::uint64_t total_curve_strands = 0u;
    std::uint64_t total_pi = 0u;
    std::uint64_t total_pi_instances = 0u;

    auto element_bucket_for_path = [&](const std::string &pstr) -> std::string {
        if (!root_path_str.empty() && pstr.starts_with(root_path_str + "/")) {
            const std::size_t start = root_path_str.size() + 1u;
            const std::size_t slash = pstr.find('/', start);
            return (slash == std::string::npos)
                       ? pstr.substr(start)
                       : pstr.substr(start, slash - start);
        }
        const std::size_t start = pstr.starts_with('/') ? 1u : 0u;
        const std::size_t slash = pstr.find('/', start);
        return (slash == std::string::npos)
                   ? pstr.substr(start)
                   : pstr.substr(start, slash - start);
    };

    auto mat_summary = [&](const pxr::UsdPrim &prim,
                           std::string &out_mat_path,
                           std::optional<float> &out_alpha,
                           std::string &out_disp_map,
                           std::optional<float> &out_disp_scale) {
        const pxr::UsdShadeMaterial mat =
            pxr::UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial();
        if (!mat) {
            out_mat_path = "<unbound>";
            return;
        }
        out_mat_path = mat.GetPrim().GetPath().GetString();
        auto read_alpha = [&](const pxr::UsdShadeInput &in) {
            if (!in) return;
            pxr::VtValue v;
            if (in.Get(&v) && !v.IsEmpty()) {
                if (v.IsHolding<float>()) out_alpha = v.UncheckedGet<float>();
                else if (v.IsHolding<double>()) {
                    out_alpha = static_cast<float>(v.UncheckedGet<double>());
                }
            }
        };
        if (const auto in = mat.GetInput(pxr::TfToken("alpha"))) read_alpha(in);
        if (const auto in = mat.GetInput(pxr::TfToken("opacity"))) read_alpha(in);
        if (const auto in = mat.GetInput(pxr::TfToken("displacementMap"))) {
            pxr::VtValue v;
            if (in.Get(&v) && v.IsHolding<pxr::SdfAssetPath>()) {
                out_disp_map = v.UncheckedGet<pxr::SdfAssetPath>().GetAssetPath();
            }
        }
        if (const auto in = mat.GetInput(pxr::TfToken("dispScale"))) {
            pxr::VtValue v;
            if (in.Get(&v) && !v.IsEmpty()) {
                if (v.IsHolding<float>()) out_disp_scale = v.UncheckedGet<float>();
                else if (v.IsHolding<double>()) {
                    out_disp_scale = static_cast<float>(v.UncheckedGet<double>());
                }
            }
        }
        const pxr::UsdGeomPrimvarsAPI pv_api(prim);
        if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("displacementMap"));
            pv && pv.HasAuthoredValue()) {
            pxr::VtValue v;
            if (pv.Get(&v) && v.IsHolding<pxr::SdfAssetPath>()) {
                out_disp_map = v.UncheckedGet<pxr::SdfAssetPath>().GetAssetPath();
            }
        }
        if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("dispScale"));
            pv && pv.HasAuthoredValue()) {
            pxr::VtValue v;
            if (pv.Get(&v) && !v.IsEmpty()) {
                if (v.IsHolding<float>()) out_disp_scale = v.UncheckedGet<float>();
                else if (v.IsHolding<double>()) {
                    out_disp_scale = static_cast<float>(v.UncheckedGet<double>());
                }
            }
        }
        // Also inspect displacement output connected shader if disp_scale / disp_map missing.
        static const pxr::TfToken kRi("ri");
        pxr::UsdShadeOutput d_out = mat.GetDisplacementOutput(kRi);
        if (!d_out || !d_out.HasConnectedSource()) {
            d_out = mat.GetDisplacementOutput();
        }
        if (d_out && d_out.HasConnectedSource()) {
            pxr::UsdShadeConnectableAPI src;
            pxr::TfToken src_name;
            pxr::UsdShadeAttributeType src_type{};
            if (d_out.GetConnectedSource(&src, &src_name, &src_type) && src.GetPrim()) {
                pxr::UsdShadeShader ds(src.GetPrim());
                if (ds) {
                    for (const auto &din : ds.GetInputs()) {
                        const std::string b = din.GetBaseName().GetString();
                        if ((b == "dispAmount" || b == "scale" || b == "dispScale") && !out_disp_scale) {
                            pxr::VtValue v;
                            if (din.Get(&v) && v.IsHolding<float>()) {
                                out_disp_scale = v.UncheckedGet<float>();
                            }
                        }
                    }
                }
            }
        }
    };

    auto range = pxr::UsdPrimRange::Stage(
        stage, pxr::UsdTraverseInstanceProxies());
    for (auto it = range.begin(); it != range.end(); ++it) {
        const pxr::UsdPrim prim = *it;
        if (prim.IsPseudoRoot()) continue;
        if (!prim.IsActive()) {
            it.PruneChildren();
            continue;
        }
        if (prim.IsA<pxr::UsdGeomImageable>()) {
            const pxr::UsdGeomImageable img(prim);
            pxr::TfToken tok;
            if (img.GetVisibilityAttr().Get(&tok) && tok == pxr::UsdGeomTokens->invisible) {
                it.PruneChildren();
                continue;
            }
            if (img.GetPurposeAttr().Get(&tok) && tok == pxr::UsdGeomTokens->guide) {
                it.PruneChildren();
                continue;
            }
        }
        if (!filter_tokens.empty()) {
            const std::string pstr = prim.GetPath().GetString();
            const bool is_root =
                (!filter_matches_root && !root_path_str.empty() && pstr == root_path_str);
            if (!is_root && !element_tokens_allow_prim(filter_tokens, prim)) {
                it.PruneChildren();
                continue;
            }
        }

        const std::string elem = element_bucket_for_path(prim.GetPath().GetString());
        if (prim.IsA<pxr::UsdGeomPointInstancer>()) {
            const pxr::UsdGeomPointInstancer pi(prim);
            pxr::VtArray<pxr::GfVec3f> pos;
            pi.GetPositionsAttr().Get(&pos);
            pxr::VtArray<std::int64_t> inv;
            pi.GetInvisibleIdsAttr().Get(&inv);
            pxr::SdfPathVector protos;
            pi.GetPrototypesRel().GetTargets(&protos);
            pxr::VtArray<pxr::GfQuath> qh;
            pxr::VtArray<pxr::GfQuatf> qf;
            const bool has_qh = pi.GetOrientationsAttr().Get(&qh) && !qh.empty();
            const bool has_qf = !has_qh && pi.GetOrientationsAttr().Get(&qf) && !qf.empty();
            ++total_pi;
            total_pi_instances += pos.size();
            out << "[PointInstancer] " << prim.GetPath().GetString()
                << " count=" << pos.size()
                << " invisible=" << inv.size()
                << " protos=" << protos.size()
                << " orient=" << (has_qh ? "quath" : (has_qf ? "quatf" : "none"))
                << '\n';
            for (std::size_t pi_i = 0u; pi_i < protos.size(); ++pi_i) {
                const auto pprim = stage->GetPrimAtPath(protos[pi_i]);
                std::uint64_t p_meshes = 0u, p_curves = 0u, p_nested_pi = 0u;
                std::string p_mat;
                std::optional<float> p_alpha;
                std::string p_dm;
                std::optional<float> p_ds;
                if (pprim) {
                    for (const auto &sub : pxr::UsdPrimRange(pprim, pxr::UsdTraverseInstanceProxies())) {
                        if (sub.IsA<pxr::UsdGeomMesh>()) {
                            ++p_meshes;
                            if (p_mat.empty()) mat_summary(sub, p_mat, p_alpha, p_dm, p_ds);
                        } else if (sub.IsA<pxr::UsdGeomBasisCurves>()) {
                            ++p_curves;
                            if (p_mat.empty()) mat_summary(sub, p_mat, p_alpha, p_dm, p_ds);
                        } else if (sub.IsA<pxr::UsdGeomPointInstancer>()) {
                            ++p_nested_pi;
                        }
                    }
                }
                out << "  proto[" << pi_i << "]: " << protos[pi_i].GetString()
                    << " meshes=" << p_meshes << " curves=" << p_curves
                    << " nested_pi=" << p_nested_pi
                    << " mat=" << (p_mat.empty() ? "<none>" : p_mat);
                if (p_alpha) out << " alpha=" << *p_alpha;
                out << '\n';
            }
            it.PruneChildren();
            continue;
        }

        if (prim.IsA<pxr::UsdGeomBasisCurves>()) {
            const pxr::UsdGeomBasisCurves curves(prim);
            pxr::VtArray<int> counts;
            curves.GetCurveVertexCountsAttr().Get(&counts);
            pxr::VtArray<float> widths;
            curves.GetWidthsAttr().Get(&widths);
            pxr::TfToken ctype, basis, wrap;
            curves.GetTypeAttr().Get(&ctype);
            curves.GetBasisAttr().Get(&basis);
            curves.GetWrapAttr().Get(&wrap);
            int min_cv = counts.empty() ? 0 : counts[0], max_cv = min_cv;
            for (int c : counts) {
                min_cv = std::min(min_cv, c);
                max_cv = std::max(max_cv, c);
            }
            float min_w = widths.empty() ? 0.0f : widths[0], max_w = min_w;
            for (float w : widths) {
                min_w = std::min(min_w, w);
                max_w = std::max(max_w, w);
            }
            std::string mat_path, dm;
            std::optional<float> alpha, ds;
            mat_summary(prim, mat_path, alpha, dm, ds);
            ++total_curves_prims;
            total_curve_strands += counts.size();
            out << "[BasisCurves] " << prim.GetPath().GetString()
                << " curves=" << counts.size()
                << " cv=[" << min_cv << "," << max_cv << "]"
                << " type=" << ctype.GetString()
                << " basis=" << basis.GetString()
                << " wrap=" << wrap.GetString()
                << " widths=(" << curves.GetWidthsInterpolation().GetString()
                << ", n=" << widths.size() << ", [" << min_w << "," << max_w << "])"
                << " mat=" << mat_path;
            if (alpha) out << " alpha=" << *alpha;
            out << '\n';
            continue;
        }

        if (prim.IsA<pxr::UsdGeomMesh>()) {
            const pxr::UsdGeomMesh mesh(prim);
            pxr::VtArray<int> fvc;
            mesh.GetFaceVertexCountsAttr().Get(&fvc);
            pxr::TfToken scheme, interp_boundary;
            mesh.GetSubdivisionSchemeAttr().Get(&scheme);
            mesh.GetInterpolateBoundaryAttr().Get(&interp_boundary);
            pxr::VtArray<float> crease_s, corner_s;
            mesh.GetCreaseSharpnessesAttr().Get(&crease_s);
            mesh.GetCornerSharpnessesAttr().Get(&corner_s);

            std::string nsrc = "none";
            const pxr::UsdGeomPrimvarsAPI pv_api(prim);
            if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("normals"));
                pv && pv.HasAuthoredValue()) {
                nsrc = "primvar:" + pv.GetInterpolation().GetString() +
                       (pv.IsIndexed() ? "(indexed)" : "");
            } else {
                pxr::VtArray<pxr::GfVec3f> nrm;
                if (mesh.GetNormalsAttr().HasAuthoredValue() &&
                    mesh.GetNormalsAttr().Get(&nrm) && !nrm.empty()) {
                    nsrc = "attr:" + mesh.GetNormalsInterpolation().GetString();
                }
            }

            std::string mat_path, dm;
            std::optional<float> alpha, ds;
            mat_summary(prim, mat_path, alpha, dm, ds);
            auto &es = elem_meshes[elem];
            ++es.meshes;
            ++total_meshes;
            es.total_faces += fvc.size();
            ++es.schemes[scheme.IsEmpty() ? "default" : scheme.GetString()];
            if (!crease_s.empty()) ++es.with_creases;
            if (!corner_s.empty()) ++es.with_corners;
            ++es.normal_sources[nsrc];
            if (!dm.empty() || (ds && std::abs(*ds) > 0.0f)) {
                ++es.with_disp_map;
                if (es.disp_examples.size() < 4u) {
                    std::ostringstream oss;
                    oss << prim.GetName().GetString()
                        << "(scale=" << (ds ? *ds : 0.0f)
                        << ",map=" << (dm.empty() ? "<none>" : dm) << ")";
                    es.disp_examples.insert(oss.str());
                }
            }
            if (alpha && *alpha < 0.999f) {
                es.alphas_lt1.insert(mat_path + "=" + std::to_string(*alpha));
            }
        }
    }

    for (const auto &[elem, es] : elem_meshes) {
        out << "[ElementMeshes] " << elem
            << " meshes=" << es.meshes
            << " faces=" << es.total_faces
            << " creases=" << es.with_creases
            << " corners=" << es.with_corners
            << " disp=" << es.with_disp_map
            << " schemes={";
        bool first = true;
        for (const auto &[k, v] : es.schemes) {
            if (!first) out << ",";
            out << k << ":" << v;
            first = false;
        }
        out << "} normals={";
        first = true;
        for (const auto &[k, v] : es.normal_sources) {
            if (!first) out << ",";
            out << k << ":" << v;
            first = false;
        }
        out << "}";
        if (!es.disp_examples.empty()) {
            out << " disp_samples=[";
            first = true;
            for (const auto &s : es.disp_examples) {
                if (!first) out << "; ";
                out << s;
                first = false;
            }
            out << "]";
        }
        if (!es.alphas_lt1.empty()) {
            out << " alpha_lt1=[";
            first = true;
            for (const auto &s : es.alphas_lt1) {
                if (!first) out << "; ";
                out << s;
                first = false;
            }
            out << "]";
        }
        out << '\n';
    }
    out << "Inspect Summary: total_meshes=" << total_meshes
        << " total_basis_curves_prims=" << total_curves_prims
        << " total_curve_strands=" << total_curve_strands
        << " total_point_instancers=" << total_pi
        << " total_pi_instances=" << total_pi_instances << '\n';
    return true;
#endif
}

bool inspect_ptex_file(
    const std::filesystem::path &ptex_path,
    std::ostream &out,
    std::string *error) {
#ifndef PSYCLES_HAS_PTEX
    (void)ptex_path;
    (void)out;
    if (error != nullptr) {
        *error = "Ptex support was not enabled at build time";
    }
    return false;
#else
    if (is_apple_double(ptex_path)) {
        if (error != nullptr) {
            *error = "Refusing AppleDouble metadata file '" + ptex_path.string() + "'";
        }
        return false;
    }
    if (!std::filesystem::exists(ptex_path)) {
        if (error != nullptr) {
            *error = "Ptex file does not exist: '" + ptex_path.string() + "'";
        }
        return false;
    }
    Ptex::String ptex_err;
    Ptex::PtexPtr<Ptex::PtexTexture> tex(
        Ptex::PtexTexture::open(ptex_path.string().c_str(), ptex_err, false));
    if (!tex) {
        if (error != nullptr) {
            *error = ptex_err.c_str();
        }
        return false;
    }
    const auto info = tex->getInfo();
    int max_u = 0, max_v = 0;
    int const_faces = 0;
    std::vector<float> pix_buf(static_cast<std::size_t>(std::max(info.numChannels, 1)), 0.0f);
    double c0_sum = 0.0;
    float c0_min = std::numeric_limits<float>::infinity();
    float c0_max = -std::numeric_limits<float>::infinity();
    std::uint64_t sample_count = 0u;
    std::uint64_t total_texels = 0u;
    for (int f = 0; f < info.numFaces; ++f) {
        const auto &fi = tex->getFaceInfo(f);
        const int ures = fi.res.u();
        const int vres = fi.res.v();
        max_u = std::max(max_u, ures);
        max_v = std::max(max_v, vres);
        if (fi.isConstant()) {
            ++const_faces;
            ++total_texels;
        } else {
            total_texels += static_cast<std::uint64_t>(ures) * static_cast<std::uint64_t>(vres);
        }
        if (f < 256 && info.numChannels > 0) {
            const int su = fi.isConstant() ? 1 : std::min(ures, 4);
            const int sv = fi.isConstant() ? 1 : std::min(vres, 4);
            for (int y = 0; y < sv; ++y) {
                for (int x = 0; x < su; ++x) {
                    const int px = fi.isConstant() ? 0 : (x * ures) / su;
                    const int py = fi.isConstant() ? 0 : (y * vres) / sv;
                    tex->getPixel(f, px, py, pix_buf.data(), 0, std::min(info.numChannels, 1));
                    const float val = pix_buf[0];
                    if (std::isfinite(val)) {
                        c0_sum += val;
                        c0_min = std::min(c0_min, val);
                        c0_max = std::max(c0_max, val);
                        ++sample_count;
                    }
                }
            }
        }
    }
    const double c0_mean = sample_count > 0 ? (c0_sum / static_cast<double>(sample_count)) : 0.0;
    out << "Ptex Inspect: " << ptex_path.string()
        << " meshType=" << Ptex::MeshTypeName(info.meshType)
        << " dataType=" << Ptex::DataTypeName(info.dataType)
        << " channels=" << info.numChannels
        << " alpha=" << info.alphaChannel
        << " faces=" << info.numFaces
        << " constFaces=" << const_faces
        << " maxRes=" << max_u << "x" << max_v
        << " totalTexels=" << total_texels
        << " mipmaps=" << (tex->hasMipMaps() ? "yes" : "no")
        << " ch0Range=[" << c0_min << ", " << c0_max << "]"
        << " ch0Mean=" << c0_mean << '\n';
    return true;
#endif
}

}// namespace psycles::frontend_usd
