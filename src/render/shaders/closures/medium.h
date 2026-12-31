/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "allocation.h"
#include "../context/evaluation.h"

#include <psycles/render/shaders/phases/parameters.h>

namespace psycles::render::shaders::detail {

template <typename F>
void with_object_density(const KernelGlobals &kg, ShaderData &sd,
                         const EvaluationTransition &transition,
                         F &&evaluate) noexcept {
  if (const auto density = kg.object_volume_density(sd.object)) {
    evaluate(*density);
  } else {
    // A missing recording service is not permission to assume unit density
    // for an object. World evaluation needs no object table in Cycles.
    $if(sd.object == object_none) { evaluate(luisa::compute::Float{1.0f}); }
    $else { transition.unsupported(); };
  }
}

void extinction_setup(ShaderData &sd, luisa::compute::Expr<luisa::float3> weight,
                      const SampledSpectrum *spec_weight = nullptr) noexcept;

void store_phase(ShaderData &sd, luisa::compute::Expr<std::uint32_t> index,
                 const phase::Closure &phase,
                 const SampledSpectrum *spec_weight) noexcept;

// Both SVM and OSL construct the same typed phase. Read parameters only after
// allocation succeeds. Extinction is independent of available phase slots.
template <typename MakePhase>
void phase_setup(ShaderData &sd, luisa::compute::Expr<luisa::float3> weight,
                 MakePhase &&make_phase,
                 const SampledSpectrum *spec_weight = nullptr) noexcept {
  if (sd.closure == nullptr) {
    return;
  }
  const auto allocation = bsdf_allocate(sd, weight);
  $if(allocation.valid) {
    store_phase(sd, allocation.index, make_phase(), spec_weight);
  };
}

} // namespace psycles::render::shaders::detail
