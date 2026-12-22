#pragma once

#include "curve_ribbon_component.h"

namespace psycles::luisa_backend::detail {

// Packed with the basis and ribbon subdivision in the existing traversal word.
// A scene mask is evaluated on the host so unused intersectors add no shader code.
inline constexpr std::uint32_t curve_round_flag = 1u << 5u;
inline constexpr std::uint32_t curve_linear_flag = 1u << 6u;
inline constexpr std::uint32_t curve_oriented_flag = 1u << 7u;
inline constexpr std::uint32_t curve_linear_radii_flag = 1u << 8u;
inline constexpr std::uint32_t curve_ray_facing_flag = 1u << 9u;
inline constexpr std::uint32_t curve_linear_normals_flag = 1u << 10u;
inline constexpr std::uint32_t curve_profile_flag = 1u << 11u;
inline constexpr std::uint32_t curve_cylindrical_flag = 1u << 12u;
inline constexpr std::uint32_t curve_ribbons = 1u;
inline constexpr std::uint32_t curve_round_cubics = 2u;
inline constexpr std::uint32_t curve_round_lines = 4u;
inline constexpr std::uint32_t curve_oriented_strips = 8u;
inline constexpr std::uint32_t curve_varying_widths = 16u;
inline constexpr std::uint32_t curve_ray_facing_normals = 32u;
inline constexpr std::uint32_t curve_profiled_ribbons = 64u;
inline constexpr std::uint32_t curve_orientation_slot = 7u;

[[nodiscard]] luisa::compute::Float3 curve_world_normal(
    std::uint32_t models, luisa::compute::Expr<std::uint32_t> tag,
    luisa::compute::Expr<luisa::float3> normal, luisa::compute::Expr<luisa::float3> dpdu,
    luisa::compute::Expr<luisa::float3> incoming) noexcept;

struct CurveFrame {
    luisa::compute::Float3 dpdu;
    luisa::compute::Float3 normal;
};

[[nodiscard]] CurveRibbonIntersection intersect_curve(
    const CurveRibbonComponent &basis, std::uint32_t models,
    const luisa::compute::Var<luisa::compute::Ray> &object_ray,
    const CurveControlPoints &keys, luisa::compute::Expr<std::uint32_t> tag,
    const CurveRibbonProbe *probe = nullptr) noexcept;

// Object-space shading. Transform N by the inverse transpose and dPdu by the
// forward transform before constructing Ng and dPdv in world space.
[[nodiscard]] CurveFrame curve_frame(
    const CurveRibbonComponent &basis, std::uint32_t models,
    const CurveControlPoints &keys, luisa::compute::Expr<std::uint32_t> tag,
    luisa::compute::Expr<float> u, luisa::compute::Expr<float> v,
    luisa::compute::Expr<luisa::float3> position,
    luisa::compute::Expr<luisa::float3> direction) noexcept;

} // namespace psycles::luisa_backend::detail
