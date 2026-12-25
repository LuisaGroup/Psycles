#include "builtins.h"

#include <utility>

namespace psycles::render {

IntegratorRegistry::IntegratorRegistry() noexcept {
  register_plugin(detail::make_path_integrator_plugin());
  register_plugin(detail::make_sppm_integrator_plugin());
  register_plugin(detail::make_direct_lighting_integrator_plugin());
  register_plugin(detail::make_debug_albedo_integrator_plugin());
  register_plugin(detail::make_debug_normal_integrator_plugin());
  register_plugin(detail::make_debug_ao_integrator_plugin());
  register_plugin(detail::make_bdpt_integrator_plugin());
  register_plugin(detail::make_pssmlt_integrator_plugin());
  register_plugin(detail::make_mmlt_integrator_plugin());
  register_plugin(detail::make_veach_mlt_integrator_plugin());
  register_plugin(detail::make_gdpt_integrator_plugin());
  register_plugin(detail::make_restir_pt_integrator_plugin());
  register_plugin(detail::make_nrc_integrator_plugin());
}

IntegratorRegistry &IntegratorRegistry::instance() noexcept {
  static IntegratorRegistry registry;
  return registry;
}

IntegratorSelection IntegratorRegistry::select(const scene::PathIntegratorSettings &settings) const {
  auto plugin = find(settings.integrator_config);
  auto photons = std::dynamic_pointer_cast<const PhotonProvider>(plugin);
  // MNEE is the default on a fresh path request. A photon estimator owns
  // the selected caustic paths. Adapters diagnose explicit solver conflicts.
  auto manifold = settings.caustics_solver;
  if (photons && manifold == "mnee") { manifold.clear(); }
  return {std::move(plugin), std::move(photons), std::move(manifold)};
}

std::shared_ptr<IntegratorInstance>
IntegratorRegistry::create(const scene::IntegratorConfig &config) const {
  const auto plugin = find(config);
  if (!plugin) {
    LUISA_ERROR_WITH_LOCATION(
        "Unknown IntegratorPlugin requested: '{}'.", config.plugin_name);
  }
  return plugin->create(config);
}

} // namespace psycles::render
