#pragma once

#include "../path_kernel_caustics_manifold.h"

#include <psycles/contract/render.h>

#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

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

class CausticsSolverPlugin {
public:
  virtual ~CausticsSolverPlugin() noexcept = default;

  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual contract::CausticsMethod method() const noexcept = 0;
  [[nodiscard]] virtual std::shared_ptr<const CausticsSolver> create() const = 0;
};

class CausticsSolverRegistry {
public:
  [[nodiscard]] static CausticsSolverRegistry &instance() noexcept;

  void register_plugin(std::shared_ptr<const CausticsSolverPlugin> plugin);

  [[nodiscard]] std::shared_ptr<const CausticsSolverPlugin>
  find(std::string_view name) const noexcept;
  [[nodiscard]] std::shared_ptr<const CausticsSolverPlugin>
  find(contract::CausticsMethod method) const noexcept;

  [[nodiscard]] std::shared_ptr<const CausticsSolver>
  create(contract::CausticsMethod method, const LuisaSceneData *scene) const;

private:
  CausticsSolverRegistry() noexcept;

  mutable std::mutex _mutex;
  std::vector<std::shared_ptr<const CausticsSolverPlugin>> _plugins;
};

[[nodiscard]] std::shared_ptr<const CausticsSolver>
make_caustics_solver(contract::CausticsMethod method,
                     const LuisaSceneData *scene);

} // namespace psycles::luisa_backend::detail
