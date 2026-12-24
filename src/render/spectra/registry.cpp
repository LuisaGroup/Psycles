#include <psycles/render/spectra/spectrum.h>

#include <luisa/core/logging.h>

namespace psycles::render {

namespace detail {
[[nodiscard]] std::shared_ptr<const SpectrumPlugin>
make_srgb_spectrum_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SpectrumPlugin>
make_xyz3_spectrum_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SpectrumPlugin>
make_hero_4_spectrum_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SpectrumPlugin>
make_hero_8_spectrum_plugin() noexcept;
[[nodiscard]] std::shared_ptr<const SpectrumPlugin>
make_one_wavelength_spectrum_plugin() noexcept;
} // namespace detail

SpectrumRegistry::SpectrumRegistry() noexcept {
  register_plugin(detail::make_srgb_spectrum_plugin());
  register_plugin(detail::make_xyz3_spectrum_plugin());
  register_plugin(detail::make_hero_4_spectrum_plugin());
  register_plugin(detail::make_hero_8_spectrum_plugin());
  register_plugin(detail::make_one_wavelength_spectrum_plugin());
}

SpectrumRegistry &SpectrumRegistry::instance() noexcept {
  static SpectrumRegistry registry;
  return registry;
}

std::shared_ptr<SpectrumInstance> SpectrumRegistry::create(
    SpectrumCache &cache,
    const scene::SpectrumConfig &config) const {
  const auto plugin = find(config);
  if (!plugin) {
    LUISA_ERROR_WITH_LOCATION(
        "Unknown SpectrumPlugin requested: '{}'.", config.plugin_name);
  }
  return plugin->create(cache, config);
}

SpectrumSupport SpectrumRegistry::support(
    const scene::SpectrumConfig &config) const noexcept {
  const auto plugin = find(config);
  return plugin ? plugin->support() : SpectrumSupport{};
}

} // namespace psycles::render
