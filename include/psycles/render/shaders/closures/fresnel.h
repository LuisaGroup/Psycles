#pragma once

#include <luisa/dsl/syntax.h>

namespace psycles::render::shaders::closure {

[[nodiscard]] luisa::compute::Float dielectric_reflectance(
    luisa::compute::Float cosine, luisa::compute::Float eta) noexcept;

// The ordinary microfacet, thin-film and layered paths share the same
// normal-incidence reflectance. The albedo-table path also guards its
// denominator and must retain that behavior for nonphysical inputs.
[[nodiscard]] inline luisa::compute::Float f0_from_ior(
    luisa::compute::Expr<float> ior) noexcept {
    const auto ratio = (ior - 1.0f) / (ior + 1.0f);
    return ratio * ratio;
}

[[nodiscard]] luisa::compute::Float guarded_f0_from_ior(
    luisa::compute::Float ior) noexcept;

[[nodiscard]] luisa::compute::Float3 conductor_reflectance_rgb(
    luisa::compute::Float cosine,
    luisa::compute::Float3 ior,
    luisa::compute::Float3 extinction) noexcept;

} // namespace psycles::render::shaders::closure
