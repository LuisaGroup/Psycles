#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/integrators/integrator.h> through the Psycles::luisa target."
#endif

#include <psycles/core/plugin_registry.h>
#include <psycles/scene/render.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/dsl/builtin.h>
#include <luisa/dsl/var.h>

namespace luisa::compute {
class Stream;
}

namespace psycles::render {

namespace detail {
class PhotonMap;
struct PathKernelConfig;
struct PathKernelDispatch;
struct PathKernelExecutorConfig;
struct PathSampleContext;
enum class PathCoroutineCutPolicy : std::uint8_t;
} // namespace detail

class CustomIntegratorRunner {
public:
  virtual ~CustomIntegratorRunner() noexcept = default;
  virtual void render(luisa::compute::Stream &stream,
                      const detail::PathKernelDispatch &dispatch,
                      bool is_first_batch) = 0;
};

struct IntegratorCapabilities {
  bool supports_direct_light_queue{true};
  bool supports_caustics_queue{true};
  bool supports_surface_sorting{true};
  bool supports_volume_guiding{true};
  bool uses_path_stage_partition{true};
  bool supports_geometry_replay{false};
  // This runner generates its own camera paths with the projective sensor.
  // It cannot replace a lens that requires another projection or weighting.
  bool requires_projective_sensor{false};
};

struct SampleDispatchMilestone {
  std::uint32_t first{};
  std::uint32_t count{};
  bool filter_volume_guiding{false};
};

class IntegratorInstance {
public:
  using SampleCompleteHandler =
      std::function<luisa::compute::Bool(detail::PathSampleContext &,
                                         luisa::compute::UInt &)>;

  virtual ~IntegratorInstance() noexcept = default;

  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual const scene::IntegratorConfig &
  config() const noexcept = 0;
  [[nodiscard]] virtual IntegratorCapabilities capabilities() const noexcept = 0;

  [[nodiscard]] virtual std::vector<SampleDispatchMilestone>
  plan_sample_batches(std::uint32_t sample_first,
                      std::uint32_t sample_count,
                      std::uint32_t rendered_samples,
                      std::uint32_t total_samples,
                      bool volume_guiding_active) const {
    static_cast<void>(rendered_samples);
    static_cast<void>(total_samples);
    static_cast<void>(volume_guiding_active);
    if (sample_count == 0u) {
      return {};
    }
    return {SampleDispatchMilestone{.first = sample_first,
                                    .count = sample_count,
                                    .filter_volume_guiding = false}};
  }

  virtual void emit_sample(
      const detail::PathKernelConfig &config,
      detail::PathSampleContext &sample,
      detail::PathCoroutineCutPolicy cut_policy,
      const SampleCompleteHandler &on_sample_complete = {}) const noexcept = 0;

  [[nodiscard]] virtual std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(
      const detail::PathKernelConfig &config,
      const detail::PathKernelExecutorConfig &executor_config) const {
    static_cast<void>(config);
    static_cast<void>(executor_config);
    return nullptr;
  }
};

// Available during scene and memory planning, before any device program
// or per-session integrator instance is built. Plugins must opt in.
struct IntegratorSupport {
  bool tiled_film{false};
  bool surface_cache{false};
};

class IntegratorPlugin {
public:
  virtual ~IntegratorPlugin() noexcept = default;

  [[nodiscard]] virtual IntegratorSupport support() const noexcept { return {}; }

  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual std::shared_ptr<IntegratorInstance>
  create(const scene::IntegratorConfig &config) const = 0;
};

// Optional host role. The camera executor still owns its normal Coro queues
// and residency handlers when an estimator also requests a photon domain.
class PhotonProvider {
public:
  virtual ~PhotonProvider() noexcept = default;
  [[nodiscard]] virtual std::shared_ptr<detail::PhotonMap> create_map(
      const detail::PathKernelConfig &path, const detail::PathKernelExecutorConfig &options,
      bool record_surface, bool record_volume) const = 0;
};

// Resolve the host roles once for each planning or execution decision.
// Photon settings alone never change the selected estimator.
struct IntegratorSelection {
  std::shared_ptr<const IntegratorPlugin> plugin;
  std::shared_ptr<const PhotonProvider> photons;
  std::string manifold;
};

class IntegratorRegistry final : public core::PluginRegistry<IntegratorPlugin> {
  IntegratorRegistry() noexcept;

public:
  IntegratorRegistry(const IntegratorRegistry &) = delete;
  IntegratorRegistry &operator=(const IntegratorRegistry &) = delete;

  [[nodiscard]] static IntegratorRegistry &instance() noexcept;

  [[nodiscard]] IntegratorSelection select(const scene::PathIntegratorSettings &settings) const;
  using core::PluginRegistry<IntegratorPlugin>::find;
  [[nodiscard]] std::shared_ptr<const IntegratorPlugin>
  find(const scene::IntegratorConfig &config) const noexcept {
    return find(config.plugin_name);
  }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const scene::IntegratorConfig &config) const;
};

} // namespace psycles::render
