#pragma once

#include <psycles/scene/render.h>
#include <luisa/core/basic_types.h>

#include <cstdint>

namespace psycles::luisa_backend::detail {

using contract::PassKind;
using contract::PassRequest;
using contract::PixelWindow;
using contract::RenderSettings;

[[nodiscard]] PixelWindow effective_window(
    const RenderSettings &settings) noexcept;
[[nodiscard]] std::uint32_t pass_channels(
    const PassRequest &pass) noexcept;
[[nodiscard]] luisa::float3 safe_divide_even_color(
    const luisa::float4 &numerator,
    const luisa::float4 &denominator) noexcept;
[[nodiscard]] bool supported_pass(PassKind pass) noexcept;

}// namespace psycles::luisa_backend::detail
