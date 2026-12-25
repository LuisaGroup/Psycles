#include "builtins.h"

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

std::optional<scene::RenderSettings> IntegratorRegistry::resolve(
    const scene::RenderSettings &request) const {
  const auto &settings = request.integrator;
  if (settings.sppm.enabled) {
    // Older scenes select SPPM through the caustics field on a path request.
    if (settings.integrator_config.plugin_name != "path") { return std::nullopt; }
    auto result = request;
    result.integrator.integrator_config.plugin_name = "sppm";
    return result;
  }
  const auto plugin = find(settings.integrator_config);
  if (dynamic_cast<const PhotonProvider *>(plugin.get()) == nullptr) {
    return std::nullopt;
  }
  auto result = request;
  result.integrator.sppm.enabled = true;
  // PathIntegratorSettings defaults to MNEE. Explicit, conflicting CLI
  // choices are diagnosed by the adapter before reaching this boundary.
  if (settings.caustics_solver == "mnee") { result.integrator.caustics_solver.clear(); }
  return result;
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
