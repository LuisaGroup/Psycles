#pragma once

#include "manifold.h"
#include "plugin.h"

#include <psycles/scene/render.h>

#include <memory>
#include <string_view>

namespace psycles::luisa_backend::detail {

// Host-polymorphic caustics manifold solver instantiated during Luisa DSL
// kernel recording. Device kernels contain zero virtual dispatch.
class CausticsSolver {
public:
  virtual ~CausticsSolver() noexcept = default;

  [[nodiscard]] virtual std::string_view name() const noexcept = 0;

  [[nodiscard]] virtual luisa::compute::Float3 evaluate(
      const CausticsTaskEvaluator &eval,
      const luisa::compute::Var<CausticTaskCall> &task,
      const luisa::compute::Var<RenderKernelParameters> &parameters,
      luisa::compute::Bool &valid,
      luisa::compute::Float3 *out_diffuse_weight = nullptr,
      luisa::compute::Float3 *out_glossy_weight = nullptr,
      const SampledSpectrum *ext_path_throughput = nullptr,
      const SampledSpectrum *ext_light_shader = nullptr,
      luisa::compute::UInt *vt_miss_page = nullptr,
      luisa::compute::UInt *ooc_miss_geom = nullptr) const noexcept = 0;
};

} // namespace psycles::luisa_backend::detail
