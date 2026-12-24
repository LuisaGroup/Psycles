#include <psycles/render/samplers/sampler.h>

#include <utility>

namespace psycles::luisa_backend {

namespace detail {
[[nodiscard]] std::shared_ptr<const SamplerPlugin>
make_tabulated_sobol_sampler_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SamplerPlugin>
make_sobol_burley_sampler_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SamplerPlugin>
make_pmj02bn_sampler_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SamplerPlugin>
make_independent_sampler_plugin() noexcept;
} // namespace detail

SamplerRegistry::SamplerRegistry() noexcept {
  _plugins.push_back(detail::make_tabulated_sobol_sampler_plugin());
  _plugins.push_back(detail::make_sobol_burley_sampler_plugin());
  _plugins.push_back(detail::make_pmj02bn_sampler_plugin());
  _plugins.push_back(detail::make_independent_sampler_plugin());
}

SamplerRegistry &SamplerRegistry::instance() noexcept {
  static SamplerRegistry registry;
  return registry;
}

void SamplerRegistry::register_plugin(
    std::shared_ptr<const SamplerPlugin> plugin) {
  LUISA_ASSERT(plugin != nullptr, "Cannot register null SamplerPlugin.");
  std::lock_guard lock{_mutex};
  for (auto &existing : _plugins) {
    if (existing->name() == plugin->name()) {
      existing = std::move(plugin);
      return;
    }
  }
  _plugins.push_back(std::move(plugin));
}

std::shared_ptr<const SamplerPlugin> SamplerRegistry::find(
    std::string_view name) const noexcept {
  std::lock_guard lock{_mutex};
  for (const auto &p : _plugins) {
    if (p->name() == name) {
      return p;
    }
  }
  return nullptr;
}

std::shared_ptr<const SamplerPlugin> SamplerRegistry::find(
    const contract::SamplerConfig &config) const noexcept {
  if (!config.plugin_name.empty()) {
    return find(config.plugin_name);
  }
  return find(default_sampler_plugin_name(config.kind));
}

std::shared_ptr<SamplerInstance> SamplerRegistry::create(
    luisa::compute::Device &device, luisa::compute::Stream &stream,
    const contract::SamplerConfig &config) const {
  const auto plugin = find(config);
  if (!plugin) {
    LUISA_ERROR_WITH_LOCATION(
        "Unknown SamplerPlugin requested: kind={} plugin_name='{}'.",
        static_cast<unsigned>(config.kind), config.plugin_name);
  }
  return plugin->create(device, stream, config);
}

std::string_view default_sampler_plugin_name(
    contract::SamplerKind kind) noexcept {
  switch (kind) {
    case contract::SamplerKind::tabulated_sobol:
      return "tabulated_sobol";
    case contract::SamplerKind::sobol_burley:
      return "sobol_burley";
    case contract::SamplerKind::pmj02bn:
      return "pmj02bn";
    case contract::SamplerKind::independent:
      return "independent";
    case contract::SamplerKind::custom:
      return "";
  }
  return "tabulated_sobol";
}

} // namespace psycles::luisa_backend
