// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "bsdf.h"

namespace psycles::render::shaders::bsdf {

// Only the isolated subsurface entry sampler omits the table provider.
[[nodiscard]] BsdfSample scattering_sample(
    const shaders::ShaderData &sd, const shaders::ShaderClosureCommon &common, const shaders::ScatteringParam &p,
    luisa::compute::Expr<luisa::float3> random, shaders::closure::ClosureTypeMask types, BsdfTransport transport,
    const shaders::KernelGlobals *kg = nullptr) noexcept;
[[nodiscard]] BsdfEvaluation scattering_eval(
    const shaders::ShaderData &sd, const shaders::ShaderClosureCommon &common, const shaders::ScatteringParam &p,
    luisa::compute::Expr<luisa::float3> next, shaders::closure::ClosureTypeMask types, BsdfTransport transport,
    const shaders::KernelGlobals &kg) noexcept;

// Evaluate the optical functions at the wavelength packet before BSDF
// sampling. BSDF values may far exceed one and are not reflectance colors.
void scattering_sample_spectral(BsdfSpectralSample &result,const shaders::KernelGlobals &kg,
    const shaders::ShaderData &sd,const shaders::ShaderClosureCommon &common,shaders::ScatteringParam p,
    luisa::compute::Expr<luisa::float3> random,const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,shaders::closure::ClosureTypeMask types,BsdfTransport transport) noexcept;
void scattering_eval_spectral(BsdfSpectralEvaluation &result,const shaders::KernelGlobals &kg,
    const shaders::ShaderData &sd,const shaders::ShaderClosureCommon &common,shaders::ScatteringParam p,
    luisa::compute::Expr<luisa::float3> next,const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,shaders::closure::ClosureTypeMask types,BsdfTransport transport) noexcept;

} // namespace psycles::render::shaders::bsdf
