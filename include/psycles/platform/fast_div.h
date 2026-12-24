#pragma once

#include <cstdint>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::detail {

[[nodiscard]] inline luisa::compute::UInt fast_div_u32(
    const luisa::compute::UInt &n,
    std::uint32_t mul,
    std::uint32_t shift) noexcept {
    if (mul == 0u) {
        return n >> shift;
    }
    const auto wide =
        n.cast<luisa::ulong>() * static_cast<luisa::ulong>(mul);
    const auto hi = (wide >> 32u).cast<std::uint32_t>();
    const auto t = ((n - hi) >> 1u) + hi;
    return t >> shift;
}

[[nodiscard]] inline luisa::compute::UInt fast_div_u32(
    const luisa::compute::UInt &n,
    const luisa::compute::Expr<std::uint32_t> &mul,
    const luisa::compute::Expr<std::uint32_t> &shift) noexcept {
    const auto wide = n.cast<luisa::ulong>() * mul.cast<luisa::ulong>();
    const auto hi = (wide >> 32u).cast<std::uint32_t>();
    const auto t = ((n - hi) >> 1u) + hi;
    const auto general = t >> shift;
    const auto pow2 = n >> shift;
    return luisa::compute::select(general, pow2, mul == 0u);
}

} // namespace psycles::luisa_backend::detail
