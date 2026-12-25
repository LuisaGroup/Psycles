/* SPDX-FileCopyrightText: 2011-2024 Blender Foundation
 * SPDX-License-Identifier: Apache-2.0 */

#include "medium.h"

namespace psycles::render::shaders::detail {

using namespace luisa::compute;

void extinction_setup(ShaderData &sd, Expr<luisa::float3> weight,
                      const SampledSpectrum *spec_weight) noexcept {
  const bool write_spec =
      spec_weight != nullptr && sd.spectral_extinction.has_value();
  $if((sd.flag & shader_data_extinction) != 0u) {
    sd.closure_transparent_extinction += weight;
    if (write_spec) {
      *sd.spectral_extinction += *spec_weight;
    }
  }
  $else {
    sd.flag |= shader_data_extinction;
    sd.closure_transparent_extinction = weight;
    if (write_spec) {
      *sd.spectral_extinction = *spec_weight;
    }
  };
}

void store_phase(ShaderData &sd, Expr<std::uint32_t> index,
                 const phase::Closure &closure,
                 const SampledSpectrum *spec_weight) noexcept {
  sd.closure->set_type(index, static_cast<unsigned>(closure.type));
  const auto &p = closure.parameters;
  switch (closure.type) {
    case phase::Type::henyey_greenstein:
      sd.closure->set_volume_henyey_greenstein(index, p.x);
      break;
    case phase::Type::draine:
      sd.closure->set_volume_draine(index, p.x, p.y);
      break;
    case phase::Type::fournier_forand:
      sd.closure->set_volume_fournier_forand(index, p);
      break;
    case phase::Type::rayleigh:
      break;
  }
  sd.flag |= shader_data_scatter;
  if (spec_weight != nullptr && sd.spectral_scatter.has_value()) {
    *sd.spectral_scatter += clamp_nonnegative(*spec_weight);
  }
}

} // namespace psycles::render::shaders::detail
