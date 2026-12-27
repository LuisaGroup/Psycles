#pragma once

#include "../../world/scene_data.h"
#include "../../schedule/memory/vt/cache.h"
#include "../../schedule/memory/vt/cache_lod.h"

namespace psycles::render::detail {

[[nodiscard]] constexpr luisa::compute::SamplerAddress
texture_sampler_address(std::uint32_t extension) noexcept {
    // Surface-program canonical extension codes are Repeat, Clip, Extend,
    // Mirror. This is the same quotient used by Cycles when it creates the
    // backend texture object: wrap, border, clamp, mirror.
    switch (extension) {
        case 0u:
            return luisa::compute::SamplerAddress::REPEAT;
        case 1u:
            return luisa::compute::SamplerAddress::ZERO;
        case 2u:
            return luisa::compute::SamplerAddress::EDGE;
        case 3u:
            return luisa::compute::SamplerAddress::MIRROR;
        default:
            std::abort();
    }
}

template<typename Texture, typename Sample>
[[nodiscard]] Float4 sample_texture_2d_bicubic_with_size(
    const Texture & /*texture*/, Expr<luisa::float2> uv,
    Expr<luisa::uint2> size, const Sample &sample) noexcept {
    // Cycles' fast bicubic reconstruction is a separable cubic B-spline
    // factored into four native bilinear samples. The factorization is exact:
    // g0=w0+w1, g1=w2+w3 and h selects the bilinear coordinate whose two
    // hardware weights reproduce each adjacent cubic pair.
    const auto cubic_w0 = [](Float a) noexcept {
        return (1.0f / 6.0f) *
               (a * (a * (-a + 3.0f) - 3.0f) + 1.0f);
    };
    const auto cubic_w1 = [](Float a) noexcept {
        return (1.0f / 6.0f) *
               (a * a * (3.0f * a - 6.0f) + 4.0f);
    };
    const auto cubic_w2 = [](Float a) noexcept {
        return (1.0f / 6.0f) *
               (a * (a * (-3.0f * a + 3.0f) + 3.0f) + 1.0f);
    };
    const auto cubic_w3 = [](Float a) noexcept {
        return (1.0f / 6.0f) * a * a * a;
    };
    const auto cubic_axis = [&](Float coordinate, Float extent) noexcept {
        const auto x = coordinate * extent - 0.5f;
        const auto px = luisa::compute::floor(x);
        const auto f = x - px;
        const auto w0 = cubic_w0(f);
        const auto w1 = cubic_w1(f);
        const auto w2 = cubic_w2(f);
        const auto w3 = cubic_w3(f);
        const auto g0 = w0 + w1;
        const auto g1 = w2 + w3;
        const auto h0 = w1 / g0 - 1.0f;
        const auto h1 = w3 / g1 + 1.0f;
        return make_float4(
            (px + h0 + 0.5f) / extent,
            (px + h1 + 0.5f) / extent,
            g0,
            g1);
    };
    const auto x = cubic_axis(uv.x, cast<float>(size.x));
    const auto y = cubic_axis(uv.y, cast<float>(size.y));
    return y.z * (x.z * sample(x.x, y.x) +
                  x.w * sample(x.y, y.x)) +
           y.w * (x.z * sample(x.x, y.y) +
                  x.w * sample(x.y, y.y));
}

template<typename Texture, typename Sample>
[[nodiscard]] Float4 sample_texture_2d_bicubic(
    const Texture &texture, Expr<luisa::float2> uv,
    const Sample &sample) noexcept {
    return sample_texture_2d_bicubic_with_size(
        texture, uv, texture.size(), sample);
}

template<typename Texture, typename Sample>
[[nodiscard]] Float4 sample_texture_2d_bicubic_mip(
    const Texture &texture, Expr<luisa::float2> uv,
    Expr<luisa::uint> mip_level, const Sample &sample) noexcept {
    return sample_texture_2d_bicubic_with_size(
        texture, uv, texture.size(mip_level), sample);
}

// Explicit sampler specialization remains useful for independent API tests
// and the private legacy displacement consumer. Native SVM uses the sampler
// already bound to the ImageManager handle, like Cycles' GPU texture object.
template<typename TextureHeap>
[[nodiscard]] Float4 sample_texture_2d(
    const TextureHeap &textures,
    Expr<std::uint32_t> handle,
    Expr<luisa::float2> uv,
    std::uint32_t interpolation,
    std::uint32_t extension) noexcept {
    auto texture = textures->tex2d(handle);
    const auto address = texture_sampler_address(extension);
    if (interpolation == 0u) {
        return texture.sample(
            uv, luisa::compute::SamplerFilter::POINT, address);
    }
    if (interpolation == 1u) {
        return texture.sample(
            uv, luisa::compute::SamplerFilter::LINEAR_POINT, address);
    }
    return sample_texture_2d_bicubic(
        texture, uv, [&](Float u, Float v) noexcept {
            return texture.sample(make_float2(u, v),
                                  luisa::compute::SamplerFilter::LINEAR_POINT,
                                  address);
        });
}

template<typename Texture>
[[nodiscard]] inline Float4 sample_direct_texture_2d_isotropic(
    const Texture &texture,
    Expr<luisa::float2> uv,
    Expr<luisa::float2> duv_dx,
    Expr<luisa::float2> duv_dy,
    Expr<luisa::uint> width,
    Expr<luisa::uint> height,
    Expr<luisa::uint> mip_count,
    Expr<luisa::uint> interpolation,
    VtLodSampleInfo *lod_out = nullptr) noexcept {
    const auto safe_mips = max(mip_count, 1u);
    const auto lod = vt_compute_isotropic_lod(
        duv_dx, duv_dy, width, height, safe_mips);
    const auto sel = vt_select_mip_levels(lod, safe_mips, interpolation == 0u);
    if (lod_out != nullptr) {
        const auto fp_iso = vt_compute_anisotropic_lod_and_axis(
            duv_dx, duv_dy, width, height, safe_mips, 1u);
        const auto req_mip = luisa::compute::select(
            luisa::compute::cast<float>(sel.mip0),
            luisa::compute::cast<float>(sel.mip0) + sel.frac,
            (sel.mip1 != sel.mip0) & (sel.frac > 0.0f));
        lod_out->valid = true;
        lod_out->continuous_lod = fp_iso.unclamped_lod;
        lod_out->requested_mip = req_mip;
        lod_out->sampled_mip = req_mip;
        lod_out->aniso_ratio = 1.0f;
        lod_out->tap_count = 1.0f;
    }
    auto sample_level = [&](const UInt &mip) noexcept {
        Float4 c = make_float4(0.0f);
        $if(interpolation == 2u) {
            c = sample_texture_2d_bicubic_mip(
                texture, uv, mip, [&](Float u, Float v) noexcept {
                    return texture.sample(make_float2(u, v), cast<float>(mip));
                });
        } $else {
            c = texture.sample(uv, cast<float>(mip));
        };
        return c;
    };
    Float4 out = sample_level(sel.mip0);
    $if(sel.mip1 != sel.mip0) {
        const auto c1 = sample_level(sel.mip1);
        out = lerp(out, c1, sel.frac);
    };
    return out;
}

}// namespace psycles::render::detail
