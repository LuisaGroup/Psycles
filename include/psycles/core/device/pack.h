#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/core/device/pack.h> through the Psycles::luisa target."
#endif

#include <psycles/core/math.h>
#include <luisa/core/basic_types.h>

namespace psycles::core::device {

// Host values for device buffers and launch parameters. Matrices retain
// Psycles' column order. No DSL expressions are created here.
[[nodiscard]] constexpr luisa::float3 pack(Vec3f value) noexcept {
    return luisa::make_float3(value.x, value.y, value.z);
}

[[nodiscard]] constexpr luisa::float2 pack(Vec2f value) noexcept {
    return luisa::make_float2(value.x, value.y);
}

[[nodiscard]] constexpr luisa::float4x4 pack(const Mat4f &value) noexcept {
    const auto &e = value.elements;
    return luisa::make_float4x4(
        luisa::make_float4(e[0u], e[1u], e[2u], e[3u]),
        luisa::make_float4(e[4u], e[5u], e[6u], e[7u]),
        luisa::make_float4(e[8u], e[9u], e[10u], e[11u]),
        luisa::make_float4(e[12u], e[13u], e[14u], e[15u]));
}

[[nodiscard]] constexpr Vec3f unpack(luisa::float3 value) noexcept {
    return {value.x, value.y, value.z};
}

} // namespace psycles::core::device
