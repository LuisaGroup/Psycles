/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::shaders::detail {

void preserve_multi_ggx_glass_energy(
    const KernelGlobals &kernel_globals, ClosurePool &pool,
    const ClosurePool::Allocation &allocation, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, MicrofacetParam &microfacet,
    const FresnelGeneralizedSchlick &fresnel) noexcept;

void preserve_multi_ggx_reflection_energy(
    const KernelGlobals &kernel_globals, ClosurePool &pool,
    const ClosurePool::Allocation &allocation, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, MicrofacetParam &microfacet,
    luisa::compute::Expr<luisa::float3> color) noexcept;

[[nodiscard]] luisa::compute::Float3 maybe_ensure_valid_specular_reflection(
    const ShaderData &shader_data,
    luisa::compute::Expr<luisa::float3> normal) noexcept;

[[nodiscard]] luisa::compute::Float3 rotate_around_axis(
    luisa::compute::Expr<luisa::float3> point,
    luisa::compute::Expr<luisa::float3> axis,
    luisa::compute::Expr<float> angle) noexcept;
/* Exact Cycles Principled dielectric layer transition. The returned albedo
 * includes the post-Multi-GGX closure weight and is therefore ready for
 * closure_layering_weight(). A failed allocation returns zero, matching the
 * source branch that leaves lower-layer weight unchanged. */
[[nodiscard]] luisa::compute::Float3 principled_specular_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    luisa::compute::Expr<luisa::float3> weight,
    luisa::compute::Expr<luisa::float3> normal,
    luisa::compute::Expr<luisa::float3> tangent,
    luisa::compute::Expr<float> alpha_x,
    luisa::compute::Expr<float> alpha_y, luisa::compute::Expr<float> eta,
    luisa::compute::Expr<float> f0,
    luisa::compute::Expr<luisa::float3> specular_tint,
    luisa::compute::Expr<float> thin_film_thickness,
    luisa::compute::Expr<float> thin_film_ior,
    luisa::compute::Expr<bool> preserve_energy,
    bool cursor_is_static = false,
    bool node_static_pure_dielectric = false,
    luisa::compute::Expr<float> specular_ior_level = 0.5f,
    luisa::compute::Expr<bool> rgb_f0 = false) noexcept;

/* Exact Cycles Principled Coat dielectric-GGX transition. This includes
 * bsdf_alloc_maybe_emission, dielectric albedo estimation, and Cycles'
 * unconditional GGX multiple-scattering energy preservation. */
[[nodiscard]] luisa::compute::Float3 principled_coat_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    const PathState &path_state,
    luisa::compute::Expr<luisa::float3> input_weight,
    luisa::compute::Expr<luisa::float3> normal,
    luisa::compute::Expr<luisa::float3> tangent,
    luisa::compute::Expr<float> alpha_x, luisa::compute::Expr<float> alpha_y,
    luisa::compute::Expr<float> ior) noexcept;

void preview_specular_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    luisa::compute::Expr<luisa::float3> weight, luisa::compute::Expr<luisa::float3> normal,
    luisa::compute::Expr<float> roughness, luisa::compute::Expr<luisa::float3> f0,
    luisa::compute::Expr<luisa::float3> f90) noexcept;

/* Exact Cycles Principled Metallic F82-GGX transition. Distribution controls
 * only the Multi-GGX energy-preservation branch; Cycles stores the resulting
 * closure with the ordinary GGX runtime tag. */
void principled_metallic_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    luisa::compute::Expr<luisa::float3> weight,
    luisa::compute::Expr<luisa::float3> normal,
    luisa::compute::Expr<luisa::float3> tangent,
    luisa::compute::Expr<float> alpha_x,
    luisa::compute::Expr<float> alpha_y,
    luisa::compute::Expr<luisa::float3> base_color,
    luisa::compute::Expr<luisa::float3> f82_tint,
    luisa::compute::Expr<float> thin_film_thickness,
    luisa::compute::Expr<float> thin_film_ior,
    luisa::compute::Expr<bool> preserve_energy) noexcept;

/* Exact Cycles thick-walled Principled Transmission generalized-Schlick GGX
 * glass transition. Reflection and refraction caustics independently mask
 * their Fresnel tints while sharing one allocated glass closure. */
void principled_transmission_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    luisa::compute::Expr<luisa::float3> weight,
    luisa::compute::Expr<luisa::float3> normal,
    luisa::compute::Expr<luisa::float3> tangent,
    luisa::compute::Expr<float> alpha_x, luisa::compute::Expr<float> alpha_y,
    luisa::compute::Expr<float> ior,
    luisa::compute::Expr<bool> reflective_caustics,
    luisa::compute::Expr<bool> refractive_caustics,
    luisa::compute::Expr<luisa::float3> specular_tint,
    luisa::compute::Expr<luisa::float3> reflectance_scale,
    luisa::compute::Expr<luisa::float3> transmission_tint,
    luisa::compute::Expr<float> thin_film_thickness,
    luisa::compute::Expr<float> thin_film_ior,
    luisa::compute::Expr<bool> preserve_energy) noexcept;

/* Exact Cycles Principled thin-walled Transmission transition. Cycles first
 * sums the two-interface Fresnel series, then allocates independent GGX
 * reflection and type-22 mirrored-transmission closures. Near-singular
 * non-camera transmission is routed through bsdf_transparent_setup instead. */
void principled_thin_wall_setup(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    const PathState &path_state,
    luisa::compute::Expr<luisa::float3> weight,
    luisa::compute::Expr<luisa::float3> transmitted_weight,
    luisa::compute::Expr<bool> open_pbr_sheet,
    luisa::compute::Expr<bool> dielectric_energy,
    luisa::compute::Expr<bool> default_sheet_energy,
    luisa::compute::Expr<luisa::float3> normal,
    luisa::compute::Expr<luisa::float3> tangent,
    luisa::compute::Expr<float> alpha_x,
    luisa::compute::Expr<float> alpha_y,
    luisa::compute::Expr<float> ior,
    luisa::compute::Expr<float> window_ior,
    luisa::compute::Expr<bool> reflective_caustics,
    luisa::compute::Expr<bool> refractive_caustics,
    luisa::compute::Expr<luisa::float3> specular_tint,
    luisa::compute::Expr<luisa::float3> reflectance_scale,
    luisa::compute::Expr<luisa::float3> transmission_tint,
    luisa::compute::Expr<float> thin_film_thickness,
    luisa::compute::Expr<float> thin_film_ior) noexcept;

}  // namespace psycles::render::shaders::detail
