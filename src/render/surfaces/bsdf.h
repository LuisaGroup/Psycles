/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "dispatch.h"

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/shaders/closures/parameters.h>
#include <psycles/render/spectra/value.h>
#include <psycles/render/surfaces/transport.h>

#include <cstdint>
#include <optional>

namespace psycles::render {
class SpectrumInstance;
} // namespace psycles::render

namespace psycles::render::shaders {
class KernelGlobals;
struct ShaderData;
} // namespace psycles::render::shaders

namespace psycles::render::surfaces {

/* Direct Luisa projections of the output arguments of Cycles 5.2.1
 * bsdf_eval() and bsdf_sample(). Values remain unweighted here: the surface
 * one-sample-model fold applies ShaderClosure::weight exactly once. */
struct BsdfEvaluation {
  luisa::compute::Float3 value;
  luisa::compute::Float pdf;
};

struct BsdfSample {
  luisa::compute::Float3 value;
  luisa::compute::Float3 wo;
  luisa::compute::Float pdf;
  luisa::compute::Float2 sampled_roughness;
  luisa::compute::Float eta;
  luisa::compute::UInt label;
};

struct BsdfSpectralEvaluation {
  SampledSpectrum value;
  luisa::compute::Float pdf;
  std::optional<SampledSpectrum> lane_pdf{};
};

struct BsdfSpectralSample {
  SampledSpectrum value;
  luisa::compute::Float3 wo;
  luisa::compute::Float pdf;
  luisa::compute::Float2 sampled_roughness;
  luisa::compute::Float eta;
  luisa::compute::UInt label;
  luisa::compute::Bool terminated_secondary;
  std::optional<SampledSpectrum> lane_pdf{};
};

struct BsdfRoughnessEta {
  luisa::compute::Float2 roughness;
  luisa::compute::Float eta;
};


[[nodiscard]] luisa::compute::Float bsdf_get_specular_roughness_squared(
    const shaders::ClosurePool &pool,
    luisa::compute::Expr<std::uint32_t> closure_index) noexcept;

// Cycles' Roughness data pass intentionally differs from transport
// roughness: diffuse closures without an authored roughness are excluded,
// while Oren-Nayar and Rough Translucent expose their node parameter.
[[nodiscard]] luisa::compute::Float bsdf_get_roughness_pass_squared(
    const shaders::ClosurePool &pool,
    luisa::compute::Expr<std::uint32_t> closure_index) noexcept;

[[nodiscard]] BsdfSample bsdf_sample(
    const shaders::KernelGlobals &kernel_globals, shaders::ShaderData &shader_data,
    luisa::compute::Expr<std::uint32_t> closure_index,
    luisa::compute::Expr<luisa::float3> random,
    ClosureTypeMask closure_types = all_closure_types,
    BsdfTransport transport = reduced_radiance) noexcept;

[[nodiscard]] BsdfRoughnessEta bsdf_roughness_eta(
    const shaders::ClosurePool &pool,
    luisa::compute::Expr<std::uint32_t> closure_index,
    luisa::compute::Expr<luisa::float3> wo,
    ClosureTypeMask closure_types = all_closure_types) noexcept;

[[nodiscard]] luisa::compute::UInt bsdf_label(
    const shaders::KernelGlobals &kernel_globals, const shaders::ClosurePool &pool,
    luisa::compute::Expr<std::uint32_t> closure_index,
    luisa::compute::Expr<luisa::float3> wo,
    ClosureTypeMask closure_types = all_closure_types) noexcept;

[[nodiscard]] BsdfEvaluation bsdf_eval(
    const shaders::KernelGlobals &kernel_globals, shaders::ShaderData &shader_data,
    luisa::compute::Expr<std::uint32_t> closure_index,
    luisa::compute::Expr<luisa::float3> wo,
    ClosureTypeMask closure_types = all_closure_types,
    BsdfTransport transport = reduced_radiance) noexcept;

[[nodiscard]] luisa::compute::Float3 bsdf_albedo(
    const shaders::KernelGlobals &kernel_globals, const shaders::ShaderData &shader_data,
    luisa::compute::Expr<std::uint32_t> closure_index,
    luisa::compute::Expr<bool> reflection,
    luisa::compute::Expr<bool> transmission,
    ClosureTypeMask closure_types = all_closure_types) noexcept;

[[nodiscard]] BsdfSpectralSample bsdf_sample_spectral(
    const shaders::KernelGlobals &kernel_globals, shaders::ShaderData &shader_data,
    luisa::compute::Expr<std::uint32_t> closure_index,
    luisa::compute::Expr<luisa::float3> random,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    ClosureTypeMask closure_types = all_closure_types,
    BsdfTransport transport = reduced_radiance) noexcept;

[[nodiscard]] BsdfSpectralEvaluation bsdf_eval_spectral(
    const shaders::KernelGlobals &kernel_globals, shaders::ShaderData &shader_data,
    luisa::compute::Expr<std::uint32_t> closure_index,
    luisa::compute::Expr<luisa::float3> wo,
    const SpectrumInstance &spectrum, const SampledWavelengths &swl,
    ClosureTypeMask closure_types = all_closure_types,
    BsdfTransport transport = reduced_radiance) noexcept;

} // namespace psycles::render::surfaces
