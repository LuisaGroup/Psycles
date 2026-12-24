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
  register_plugin(detail::make_tabulated_sobol_sampler_plugin());
  register_plugin(detail::make_sobol_burley_sampler_plugin());
  register_plugin(detail::make_pmj02bn_sampler_plugin());
  register_plugin(detail::make_independent_sampler_plugin());
}

SamplerRegistry &SamplerRegistry::instance() noexcept {
  static SamplerRegistry registry;
  return registry;
}

std::shared_ptr<SamplerInstance> SamplerRegistry::create(
    luisa::compute::Device &device, luisa::compute::Stream &stream,
    const contract::SamplerConfig &config) const {
  const auto plugin = find(config);
  if (!plugin) {
    LUISA_ERROR_WITH_LOCATION(
        "Unknown SamplerPlugin requested: '{}'.", config.plugin_name);
  }
  return plugin->create(device, stream, config);
}

} // namespace psycles::luisa_backend
