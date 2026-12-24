#pragma once

#include <psycles/core/math.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render::lights::equal_area {

// Equal-area octahedral map. Coordinates follow SVM textures (v=0 at the
// bottom). Use the transverse length near the poles: 1-|z| can round to 0
// while a 4K texture still contains several distinct texels in that cap.
[[nodiscard]] inline luisa::compute::Float2
coordinates(luisa::compute::Float3 d) noexcept {
    using namespace luisa::compute;
    const Float r = length(d.xy()) / sqrt(1.0f + abs(d.z));
    Float azimuth = 0.0f;
    $if((d.x != 0.0f) | (d.y != 0.0f)) {
        azimuth = atan2(abs(d.y), abs(d.x));
    };
    const Float v = r * 0.63661977236758134308f * azimuth;
    const Float u = r - v;
    const auto x = copysign(select(u, 1.0f - v, d.z < 0.0f), d.x);
    const auto y = copysign(select(v, 1.0f - u, d.z < 0.0f), d.y);
    return clamp(make_float2(0.5f + 0.5f * x, 0.5f - 0.5f * y), 0.0f, 1.0f);
}

[[nodiscard]] inline luisa::compute::Float3
direction(luisa::compute::Float2 uv) noexcept {
    using namespace luisa::compute;
    const auto x = 2.0f * uv.x - 1.0f;
    const auto y = 1.0f - 2.0f * uv.y;
    const auto d = 1.0f - (abs(x) + abs(y));
    const auto r = 1.0f - abs(d);
    const auto phi = 0.78539816339744830962f *
                     (1.0f + (abs(y) - abs(x)) / max(r, 1.e-20f));
    const auto s = r * sqrt(max(0.0f, 2.0f - r * r));
    return make_float3(copysign(s * cos(phi), x), copysign(s * sin(phi), y),
                       copysign(1.0f - r * r, d));
}

// The proposal is specialized when building the kernel. The frame maps
// local directions to world space. configure_background_sampling checks
// orthogonality, hence this transform preserves solid angle.
[[nodiscard]] inline luisa::compute::Float3
axis(const Mat4f &frame, unsigned i) noexcept {
    const auto &m = frame.elements;
    return luisa::compute::make_float3(m[4u * i], m[4u * i + 1u], m[4u * i + 2u]);
}

[[nodiscard]] inline luisa::compute::Float3
world_direction(const Mat4f &frame, luisa::compute::Float2 uv) noexcept {
    const auto w = direction(uv);
    return normalize(axis(frame, 0u) * w.x + axis(frame, 1u) * w.y + axis(frame, 2u) * w.z);
}

[[nodiscard]] inline luisa::compute::Float2
world_coordinates(const Mat4f &frame, luisa::compute::Float3 w) noexcept {
    using namespace luisa::compute;
    const auto local = make_float3(dot(w, axis(frame, 0u)), dot(w, axis(frame, 1u)),
                                   dot(w, axis(frame, 2u)));
    return coordinates(normalize(local));
}

}// namespace psycles::render::lights::equal_area
