#pragma once

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_sample_mapping {

inline constexpr float pi = 3.14159265358979323846f;

// This is the Cycles square-to-disk measure-preserving map. The branch
// at |a| == |b| and the center case are part of the mapping definition:
// changing either changes the deterministic pairing between a
// two-dimensional RNG sample and the generated direction even though
// the resulting density stays uniform.
[[nodiscard]] inline luisa::compute::Float2 sample_uniform_disk(
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;
    const auto a = 2.0f * random.x - 1.0f;
    const auto b = 2.0f * random.y - 1.0f;
    const auto x_major = a * a > b * b;
    const auto safe_a = select(1.0f, a, a != 0.0f);
    const auto safe_b = select(1.0f, b, b != 0.0f);
    const auto radius = select(b, a, x_major);
    const auto angle = select(0.5f * pi - 0.25f * pi * (a / safe_b),
        0.25f * pi * (b / safe_a),
        x_major);
    const auto mapped = make_float2(cos(angle), sin(angle)) * radius;
    return select(mapped, make_float2(0.0f), (a == 0.0f) & (b == 0.0f));
}

} // namespace psycles::luisa_backend::cycles_sample_mapping
