#pragma once

#include "../registry.h"

#include <utility>

namespace psycles::luisa_backend::detail {

// The name always refers to the built-in's static key. The instance owns its
// configuration independently of both the caller and the factory lifetime.
class ConfiguredIntegrator : public IntegratorInstance {
public:
  ConfiguredIntegrator(std::string_view key, contract::IntegratorConfig config) noexcept
      : _config{std::move(config)}, _key{key} {}

  [[nodiscard]] std::string_view name() const noexcept final { return _key; }
  [[nodiscard]] const contract::IntegratorConfig &config() const noexcept final {
    return _config;
  }

protected:
  contract::IntegratorConfig _config;

private:
  std::string_view _key;
};

template<typename Instance>
class BuiltinPlugin : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept final { return Instance::key; }

  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const final {
    return std::make_shared<Instance>(Instance::key, config);
  }
};

// These features belong to the shared path executor. Debug and custom
// estimators opt into the pieces they actually record.
[[nodiscard]] constexpr IntegratorCapabilities independent_stages() noexcept {
  return {.supports_direct_light_queue = false,
          .supports_caustics_queue = false,
          .supports_surface_sorting = false,
          .supports_volume_guiding = false,
          .uses_cycles_stage_partition = false};
}

} // namespace psycles::luisa_backend::detail
