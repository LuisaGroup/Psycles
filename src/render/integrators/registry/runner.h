#pragma once

#include "plugin.h"
#include "../../schedule/executor.h"

#include <psycles/render/schedule/memory/render_memory.h>

#include <luisa/core/logging.h>

namespace psycles::render::detail {

// The scheduler constructs this host runner once per executor signature.
// Global phases (bootstrap, reuse, reconstruction) stay in the runner.
template<typename Runner>
class RunnerInstance final : public ConfiguredIntegrator {
public:
  using ConfiguredIntegrator::ConfiguredIntegrator;
  static constexpr auto key = Runner::key;

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    auto stages = independent_stages();
    stages.requires_projective_sensor = true;
    return stages;
  }

  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(const PathKernelConfig &path,
                       const PathKernelExecutorConfig &executor) const override {
    // Independent walkers have no page-fault stages. Finish preflight and
    // bind all textures and geometry before even the first kernel is recorded.
    prepare_resident_subpath(path, executor);
    return std::make_shared<Runner>(path, executor, _config);
  }

  void emit_sample(const PathKernelConfig &, PathSampleContext &,
                   PathCoroutineCutPolicy, const SampleCompleteHandler &) const noexcept override {
    LUISA_ERROR_WITH_LOCATION("Integrator '{}' requires its runner.", key);
  }
};

template<typename Runner>
using RunnerPlugin = BuiltinPlugin<RunnerInstance<Runner>>;

// Runners with their own queues have no shared Coro frames. They still
// participate in the same cold and incremental allocation budget.
template<typename Runner, typename Storage>
class QueuedRunnerPlugin final : public RunnerPlugin<Runner>, public RenderMemoryProvider {
public:
  [[nodiscard]] bool uses_wavefront_frames(const RenderMemoryRequest &) const noexcept override {
    return false;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return Storage::cold_plan(request);
  }
};

} // namespace psycles::render::detail
