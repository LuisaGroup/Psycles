#include <psycles/core/constants.h>
#include <psycles/core/fast_div.h>
#include <psycles/core/lookup3.h>
#include <psycles/core/transform.h>

#include <cstdint>
#include <iostream>
#include <limits>

namespace {

// Exercise the multiplier as consumed by both device overloads. Compare
// independently with integer division at quotient transitions and extremes.
bool check_divisor(std::uint32_t divisor) {
    constexpr auto max = std::numeric_limits<std::uint32_t>::max();
    const auto [mul, shift] = psycles::core::make_fast_div_u32(divisor);
    if (shift >= 32u) { return false; }
    const auto last = (max / divisor) * divisor;
    for (auto n : {0u, 1u, divisor - 1u, divisor, divisor + 1u, last - 1u, last,
                   last + 1u, max - 1u, max, 0x7fffffffu, 0x80000000u, 0x80000001u}) {
        const auto hi = static_cast<std::uint32_t>((std::uint64_t{n} * mul) >> 32u);
        const auto actual = (mul == 0u ? n : ((n - hi) >> 1u) + hi) >> shift;
        if (actual != n / divisor) {
            std::cerr << n << " / " << divisor << " got " << actual << '\n';
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    using namespace psycles;
    static_assert(core::lookup3::hash(1u) == 0x4ad7c6a0u);
    static_assert(core::lookup3::hash(1u, 0x80000001u) == 0x4dba657fu);
    static_assert(core::lookup3::hash(1u, 0x80000001u, 17u) == 0x4536fa51u);
    static_assert(core::lookup3::hash(1u, 0x80000001u, 17u, 0xfffffffeu) == 0x01beb77eu);
    static_assert(core::pi * 2.0f == core::two_pi);
    static_assert(core::inverse_pi == core::inverse_two_pi * 2.0f);
    for (std::uint32_t d = 1; d <= 65536u; ++d) {
        if (!check_divisor(d)) { return 1; }
    }
    for (auto bit = 1u; bit < 32u; ++bit) {
        const auto pow2 = 1u << bit;
        for (auto d : {pow2 - 1u, pow2, pow2 + 1u, 0u - pow2, 1u - pow2}) {
            if (!check_divisor(d)) { return 2; }
        }
    }
    // Column-major non-uniform scale, reflection, quarter turn and translation.
    const Mat4f transform{{0, 2, 0, 0, -4, 0, 0, 0, 0, 0, -8, 0, 12, 6, 16, 1}};
    const Mat4f expected{{0, -0.25f, 0, 0, 0.5f, 0, 0, 0, 0, 0, -0.125f, 0, -3, 3, 2, 1}};
    if (core::transform::inverse_affine(transform) != expected ||
        core::transform::inverse_affine(expected) != transform) {
        std::cerr << "affine inverse mismatch\n";
        return 3;
    }
    // 3 / 15 and 3 * round(1 / 15) differ by one ULP.
    Mat4f scaled;
    scaled.elements[0] = 5.0f;
    scaled.elements[5] = 3.0f;
    const auto by_division = core::transform::inverse_affine_by_division(scaled);
    const auto reciprocal = core::transform::inverse_affine(scaled);
    if (by_division.elements[0] != 0x1.99999ap-3f ||
        reciprocal.elements[0] != 0x1.99999cp-3f) {
        std::cerr << "affine division convention mismatch\n";
        return 4;
    }
    const auto world = core::transform::point(transform, {1.f, 2.f, 3.f});
    if (world != Vec3f{4.f, 8.f, -8.f} ||
        core::transform::point(expected, world) != Vec3f{1.f, 2.f, 3.f}) {
        std::cerr << "affine point transform mismatch\n";
        return 5;
    }
    return 0;
}
