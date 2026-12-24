// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cycles_svm_bsdf.h"
#include "../render/shaders/context/evaluation.h"

namespace psycles::luisa_backend::cycles_svm::detail {

void node_scattering(Cursor &cursor, Stack &stack, luisa::compute::Expr<unsigned> type,
                     luisa::compute::Expr<luisa::float3> weight, luisa::compute::Expr<float> mix,
                     ShaderData &sd, luisa::compute::Expr<unsigned> path_flags = 0u) noexcept;

// Directional Cycles Multi-GGX tables evaluated after wavelength lookup.
// No optional model may consume these unless directly requested by the material.
[[nodiscard]] luisa::compute::Float scattering_glass_energy_scale(
    const KernelGlobals &kg, luisa::compute::Float mu, luisa::compute::Float roughness,
    luisa::compute::Float eta) noexcept;
[[nodiscard]] luisa::compute::Float3 scattering_conductor_energy_scale(
    const KernelGlobals &kg, luisa::compute::Float mu, luisa::compute::Float roughness,
    luisa::compute::Float3 n, luisa::compute::Float3 k) noexcept;

// Only the isolated subsurface entry sampler omits the table provider.
[[nodiscard]] BsdfSample scattering_sample(
    const ShaderData &sd, const ShaderClosureCommon &common, const ScatteringParam &p,
    luisa::compute::Expr<luisa::float3> random, ClosureTypeMask types, BsdfTransport transport,
    const KernelGlobals *kg = nullptr) noexcept;
[[nodiscard]] BsdfEvaluation scattering_eval(
    const ShaderData &sd, const ShaderClosureCommon &common, const ScatteringParam &p,
    luisa::compute::Expr<luisa::float3> next, ClosureTypeMask types, BsdfTransport transport,
    const KernelGlobals &kg) noexcept;

void setup_diffusion_exit(ShaderData &sd,const KernelGlobals &kg,luisa::compute::Expr<unsigned> table,
                          luisa::compute::Expr<luisa::float3> normal) noexcept;

// Evaluate the optical functions at the wavelength packet before BSDF
// sampling. BSDF values may far exceed one and are not reflectance colors.
void scattering_sample_spectral(BsdfSpectralSample &result,const KernelGlobals &kg,
    const ShaderData &sd,const ShaderClosureCommon &common,ScatteringParam p,
    luisa::compute::Expr<luisa::float3> random,const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,ClosureTypeMask types,BsdfTransport transport) noexcept;
void scattering_eval_spectral(BsdfSpectralEvaluation &result,const KernelGlobals &kg,
    const ShaderData &sd,const ShaderClosureCommon &common,ScatteringParam p,
    luisa::compute::Expr<luisa::float3> next,const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,ClosureTypeMask types,BsdfTransport transport) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail
