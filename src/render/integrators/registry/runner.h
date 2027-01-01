#pragma once

#include "camera_path.h"
#include "plugin.h"
#include "../../schedule/coro/subpath_mode.h"
#include "../../schedule/executor.h"
#include "../../schedule/memory/geometry_replay.h"

#include <luisa/core/logging.h>
#include <psycles/platform/device_execution.h>

namespace psycles::render::detail {

// The scheduler constructs this host runner once per executor signature.
// Global phases (bootstrap, reuse, reconstruction) stay in the runner.
template<typename Runner>
class RunnerInstance final : public ConfiguredIntegrator, public GeometryReplayFactory {
public:
  using ConfiguredIntegrator::ConfiguredIntegrator;
  static constexpr auto key = Runner::key;

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    auto stages = independent_stages();
    stages.requires_projective_sensor = true;
    stages.create_scattered_path = [](const scene::IntegratorConfig &config)
        -> std::shared_ptr<IntegratorInstance> {
      return std::make_shared<CameraPathInstance>("scattered", config);
    };
    return stages;
  }

  [[nodiscard]] bool will_bind_geometry_replay(
      const luisa::compute::Device &device,
      PathScheduler scheduler) const noexcept override {
    return !platform::execution_policy(device).is_cpu() &&
           scheduler::select_subpath_mode(device, scheduler) == scheduler::SubpathMode::staged;
  }

  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(const PathKernelConfig &path,
                       const PathKernelExecutorConfig &executor) const override {
    const auto replay = custom_runner_replay_stages(path, executor);
    prepare_resident_subpath(path, executor, replay);
    auto ready = executor;
    ready.on_before_register_extensions = {};
    return std::make_shared<Runner>(path, ready, _config);
  }

  void emit_sample(const PathKernelConfig &, PathSampleContext &,
                   PathCoroutineCutPolicy, const SampleCompleteHandler &) const noexcept override {
    LUISA_ERROR_WITH_LOCATION("Integrator '{}' requires its runner.", key);
  }
};

template<typename Runner>
using RunnerPlugin = BuiltinPlugin<RunnerInstance<Runner>>;

} // namespace psycles::render::detail
