#include "layout.h"

#include <algorithm>
#include <cmath>

namespace psycles::render::detail {

[[nodiscard]] PixelWindow effective_window(
    const RenderSettings &settings) noexcept {
    if (settings.window.width != 0u &&
        settings.window.height != 0u) {
        return settings.window;
    }
    return {
        .x = 0u,
        .y = 0u,
        .width = settings.full_extent.width,
        .height = settings.full_extent.height};
}

[[nodiscard]] std::uint32_t pass_channels(
    const PassRequest &pass) noexcept {
    return std::max(pass.channels, 1u);
}

[[nodiscard]] luisa::float3 safe_divide_even_color(
    const luisa::float4 &numerator,
    const luisa::float4 &denominator) noexcept {
    auto x = denominator.x != 0.0f
                 ? numerator.x / denominator.x
                 : 0.0f;
    auto y = denominator.y != 0.0f
                 ? numerator.y / denominator.y
                 : 0.0f;
    auto z = denominator.z != 0.0f
                 ? numerator.z / denominator.z
                 : 0.0f;
    if (denominator.x == 0.0f) {
        if (denominator.y == 0.0f) {
            x = z;
            y = z;
        } else if (denominator.z == 0.0f) {
            x = y;
            z = y;
        } else {
            x = 0.5f * (y + z);
        }
    } else if (denominator.y == 0.0f) {
        if (denominator.z == 0.0f) {
            y = x;
            z = x;
        } else {
            y = 0.5f * (x + z);
        }
    } else if (denominator.z == 0.0f) {
        z = 0.5f * (x + y);
    }
    return luisa::make_float3(x, y, z);
}

[[nodiscard]] bool supported_pass(PassKind pass) noexcept {
    switch (pass) {
        case PassKind::combined:
        case PassKind::denoised:
        case PassKind::depth:
        case PassKind::normal:
        case PassKind::albedo:
        case PassKind::glossy_color:
        case PassKind::transmission_color:
        case PassKind::emission:
        case PassKind::environment:
        case PassKind::diffuse_direct:
        case PassKind::diffuse_indirect:
        case PassKind::glossy_direct:
        case PassKind::glossy_indirect:
        case PassKind::transmission_direct:
        case PassKind::transmission_indirect:
        case PassKind::volume_direct:
        case PassKind::volume_indirect:
        case PassKind::denoising_normal:
        case PassKind::denoising_albedo:
        case PassKind::sample_count:
        case PassKind::position:
        case PassKind::geometric_normal:
        case PassKind::sppm_caustic:
        case PassKind::sppm_volume_caustic:
        case PassKind::object_id:
            return true;
        default:
            return false;
    }
}

}// namespace psycles::render::detail
