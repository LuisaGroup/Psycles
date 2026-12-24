/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "../../surfaces/bsdf.h"

#include <psycles/render/spectra/spectrum.h>

#include <optional>

namespace psycles::luisa_backend::cycles_svm::detail {

/* Direct Luisa projection of Cycles 5.2.1 film/light_passes.h::BsdfEval.
 * Reflection, transmission and volume are mutually exclusive at one bounce,
 * so Cycles retains only diffuse/glossy components in addition to the sum. */
struct SurfaceShaderBsdfEval {
  luisa::compute::Float3 diffuse;
  luisa::compute::Float3 glossy;
  luisa::compute::Float3 sum;
  luisa::compute::Float pdf;
  luisa::compute::Float average_roughness_squared;
  std::optional<SampledSpectrum> spectral_diffuse{};
  std::optional<SampledSpectrum> spectral_glossy{};
  std::optional<SampledSpectrum> spectral_sum{};
  std::optional<SampledSpectrum> spectral_lane_pdf{};
};

/* Result of Cycles' surface_shader_bsdf_bssrdf_pick(). `random` contains the
 * exact z-coordinate rescaling used to preserve stratification. Cycles returns
 * only the selected closure pointer and mutates random; the pool index is the
 * corresponding pointer-free representation here. */
struct SurfaceShaderClosurePick {
  luisa::compute::UInt index;
  luisa::compute::Float3 random;
};

/* Exact non-guided result of surface_shader_bsdf_sample_closure(). Selection
 * state remains with SurfaceShaderClosurePick instead of being duplicated
 * across a bounce boundary. */
struct SurfaceShaderBsdfSample {
  SurfaceShaderBsdfEval evaluation;
  luisa::compute::Float3 wo;
  luisa::compute::Float2 sampled_roughness;
  luisa::compute::Float eta;
  luisa::compute::UInt label;
  std::optional<luisa::compute::Bool> spectral_terminated_secondary{};
};

/* Exact closure-capacity initialization at the start of Cycles 5.2.1
 * surface_shader_eval(). A terminating, emission-only, or shadow evaluation
 * starts with num_closure_left == 0; bsdf_transparent_setup may temporarily
 * reopen one slot only for a terminating path. */
void surface_shader_initialize_closures(
    ClosurePool &pool,
    luisa::compute::Expr<std::uint32_t> path_visibility,
    luisa::compute::Expr<std::uint32_t> path_flag) noexcept;

/* Cycles 5.2.1 surface_shader_prepare_closures() enters the Filter Glossy
 * closure traversal only for the blur_pdf < 1 path. Surface geometry has
 * already projected that predicate to a strictly-positive blur roughness;
 * zero therefore means that the whole traversal must remain unreachable. */
void surface_shader_prepare_closures(
    ShaderData &shader_data,
    luisa::compute::Expr<float> blur_roughness,
    ClosureTypeMask closure_types = all_closure_types) noexcept;

// Native surface_shader_apply_holdout: mutate the retained closure types and
// flags in place. Counts, payloads, emission and transparent extinction remain
// untouched. The integrator owns eligibility, the film write and termination.
[[nodiscard]] luisa::compute::Float3 surface_shader_apply_holdout(ShaderData &shader_data) noexcept;

[[nodiscard]] SurfaceShaderBsdfEval surface_shader_bsdf_eval(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    luisa::compute::Expr<luisa::float3> wo,
    luisa::compute::Expr<std::uint32_t> light_shader_flags,
    ClosureTypeMask closure_types = all_closure_types,
    BsdfTransport transport = cycles_radiance,
    luisa::compute::UInt *contributing_sides = nullptr) noexcept;

[[nodiscard]] SurfaceShaderClosurePick surface_shader_bsdf_bssrdf_pick(
    const ShaderData &shader_data,
    luisa::compute::Expr<luisa::float3> random,
    ClosureDomain domain = ClosureDomain::All) noexcept;

[[nodiscard]] luisa::compute::Float3 surface_shader_bssrdf_sample_weight(
    const ShaderData &shader_data,
    luisa::compute::Expr<std::uint32_t> closure_index) noexcept;

[[nodiscard]] SampledSpectrum surface_shader_bssrdf_sample_weight_spectral(
    const ShaderData &shader_data,
    luisa::compute::Expr<std::uint32_t> closure_index,
    const SpectrumInstance &spectrum,
    const SampledWavelengths &swl) noexcept;

[[nodiscard]] SurfaceShaderBsdfSample surface_shader_bsdf_sample_closure(
    const KernelGlobals &kernel_globals, ShaderData &shader_data,
    const SurfaceShaderClosurePick &pick,
    ClosureTypeMask closure_types = all_closure_types,
    BsdfTransport transport = cycles_radiance) noexcept;

// Evaluate both shader data sets at the same vertex, from opposite ends
// of the path (including the IOR flip when crossing an interface). This
// captures view-dependent weights, normals, VNDF and lobe probabilities.
// Delta events have zero solid angle density. In physical modes the sampler
// reports their joint discrete mass including the selected closure.
struct BsdfPdfPair {
  luisa::compute::Float forward;
  luisa::compute::Float reverse;
};

[[nodiscard]] BsdfPdfPair surface_shader_bsdf_pdf_pair(
    const KernelGlobals &kg, ShaderData &forward, ShaderData &reverse,
    ClosureTypeMask types = all_closure_types,
    ClosureDomain domain = ClosureDomain::All) noexcept;

// Discrete joint mass of a matched (closure, branch) pair. The caller
// identifies corresponding slots separately because the reverse shader
// can reorder or remove closures. Pass an invalid slot for a missing one.
// These numbers are not solid-angle densities.
[[nodiscard]] BsdfPdfPair surface_shader_bsdf_atom_pair(
    const KernelGlobals &kg, ShaderData &forward, ShaderData &reverse,
    luisa::compute::Expr<unsigned> forward_index, luisa::compute::Expr<unsigned> reverse_index,
    ClosureTypeMask types = all_closure_types,
    ClosureDomain domain = ClosureDomain::All) noexcept;

} // namespace psycles::luisa_backend::cycles_svm::detail
