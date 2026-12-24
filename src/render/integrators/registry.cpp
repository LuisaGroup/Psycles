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
  _plugins.push_back(detail::make_path_integrator_plugin());
  _plugins.push_back(detail::make_direct_lighting_integrator_plugin());
  _plugins.push_back(detail::make_debug_albedo_integrator_plugin());
  _plugins.push_back(detail::make_debug_normal_integrator_plugin());
  _plugins.push_back(detail::make_debug_ao_integrator_plugin());
  _plugins.push_back(detail::make_bdpt_integrator_plugin());
  _plugins.push_back(detail::make_pssmlt_integrator_plugin());
  _plugins.push_back(detail::make_mmlt_integrator_plugin());
  _plugins.push_back(detail::make_veach_mlt_integrator_plugin());
  _plugins.push_back(detail::make_gdpt_integrator_plugin());
  _plugins.push_back(detail::make_restir_pt_integrator_plugin());
  _plugins.push_back(detail::make_nrc_integrator_plugin());
}

IntegratorRegistry &IntegratorRegistry::instance() noexcept {
  static IntegratorRegistry registry;
  return registry;
}

void IntegratorRegistry::register_plugin(
    std::shared_ptr<const IntegratorPlugin> plugin) {
  LUISA_ASSERT(plugin != nullptr, "Cannot register null IntegratorPlugin.");
  std::lock_guard lock{_mutex};
  for (auto &existing : _plugins) {
    if (existing->name() == plugin->name()) {
      existing = std::move(plugin);
      return;
    }
  }
  _plugins.push_back(std::move(plugin));
}

std::shared_ptr<const IntegratorPlugin>
IntegratorRegistry::find(std::string_view name) const noexcept {
  std::lock_guard lock{_mutex};
  for (const auto &p : _plugins) {
    if (p->name() == name) {
      return p;
    }
  }
  return nullptr;
}

std::shared_ptr<const IntegratorPlugin>
IntegratorRegistry::find(const contract::IntegratorConfig &config) const noexcept {
  return find(config.plugin_name);
}

std::vector<std::string_view>
IntegratorRegistry::registered_names() const noexcept {
  std::lock_guard lock{_mutex};
  std::vector<std::string_view> names;
  names.reserve(_plugins.size());
  for (const auto &p : _plugins) {
    names.push_back(p->name());
  }
  return names;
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
