/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-FileCopyrightText: 2023 Blender Authors
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/shaders/context/shader.h>

namespace psycles::luisa_backend::cycles_svm::detail::microfacet_energy {

// Shared by layered surface setup and standalone microfacet nodes. The
// functions take resolved physical parameters, never stack or bytecode data.
[[nodiscard]] luisa::compute::Float3 generalized_schlick_albedo(
    const KernelGlobals &kernel_globals, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, const MicrofacetParam &microfacet,
    const FresnelGeneralizedSchlick &fresnel, luisa::compute::Expr<bool> eval_reflection,
    luisa::compute::Expr<bool> eval_transmission) noexcept;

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

[[nodiscard]] luisa::compute::Float3 f82_tint_albedo(
    const KernelGlobals &kernel_globals, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, const MicrofacetParam &microfacet,
    const FresnelF82Tint &fresnel) noexcept;

[[nodiscard]] luisa::compute::Float3 conductor_albedo(
    const KernelGlobals &kernel_globals, luisa::compute::Expr<luisa::float3> incoming,
    luisa::compute::Expr<luisa::float3> normal, const FresnelConductor &fresnel) noexcept;

[[nodiscard]] luisa::compute::Float3 fresnel_conductor_fss(
    luisa::compute::Expr<luisa::float3> ior,
    luisa::compute::Expr<luisa::float3> extinction) noexcept;

[[nodiscard]] luisa::compute::Float3 fresnel_f82_fss(
    luisa::compute::Expr<luisa::float3> f0, luisa::compute::Expr<luisa::float3> b) noexcept;

[[nodiscard]] luisa::compute::Float3 fresnel_f82_tint_b(
    luisa::compute::Expr<luisa::float3> f0, luisa::compute::Expr<luisa::float3> tint) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail::microfacet_energy
