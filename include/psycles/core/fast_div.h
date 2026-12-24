#pragma once

#include <cstdint>

namespace psycles::core {

// Exact unsigned 32-bit division by a runtime-invariant divisor using a
// host-precomputed Granlund-Montgomery magic multiplier. For powers of two
// (including 1), mul == 0 and the device path degrades to a plain shift.
// The caller supplies a nonzero divisor. As in the scheduler, zero maps to 1.
struct FastDivU32 {
    std::uint32_t mul{0u};
    std::uint32_t shift{0u};
};

[[nodiscard]] inline constexpr FastDivU32
make_fast_div_u32(std::uint32_t divisor) noexcept {
    if (divisor <= 1u) {
        return {0u, 0u};
    }
    if ((divisor & (divisor - 1u)) == 0u) {
        std::uint32_t shift = 0u;
        auto v = divisor;
        while (v > 1u) {
            v >>= 1u;
            ++shift;
        }
        return {0u, shift};
    }
    std::uint32_t shift = 0u;
    for (auto v = divisor; v > 1u; v >>= 1u) {
        ++shift;
    }
    // 1ULL << (33 + shift) requires shift <= 30 (divisor < 2^31).
    if (shift > 30u) {
        // For non-power-of-two divisor in [2^31 + 1, 2^32 - 1], 2^64 is not
        // divisible by divisor, so ceil(2^64 / divisor) == floor((2^64 - 1) / divisor) + 1.
        const auto k = (std::uint64_t{0xffffffffffffffffull} / divisor) + 1u;
        return {static_cast<std::uint32_t>(k - (std::uint64_t{1u} << 32u)),
                31u};
    }
    const auto k = ((std::uint64_t{1u} << (33u + shift)) + divisor - 1u) /
                   divisor;
    return {static_cast<std::uint32_t>(k - (std::uint64_t{1u} << 32u)),
            shift};
}

} // namespace psycles::core
