#include <psycles/render/integrators/integrator.h>

#include <utility>

namespace psycles::luisa_backend {

namespace detail {
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_path_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_direct_lighting_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_debug_albedo_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_debug_normal_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_debug_ao_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_bdpt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_pssmlt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_mmlt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_veach_mlt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_gdpt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_restir_pt_integrator_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const IntegratorPlugin>
make_nrc_integrator_plugin() noexcept;
} // namespace detail

IntegratorRegistry::IntegratorRegistry() noexcept {
  register_plugin(detail::make_path_integrator_plugin());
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

std::shared_ptr<IntegratorInstance>
IntegratorRegistry::create(const contract::IntegratorConfig &config) const {
  const auto plugin = find(config);
  if (!plugin) {
    LUISA_ERROR_WITH_LOCATION(
        "Unknown IntegratorPlugin requested: '{}'.", config.plugin_name);
  }
  return plugin->create(config);
}

} // namespace psycles::luisa_backend
