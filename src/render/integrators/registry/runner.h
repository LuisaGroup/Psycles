#pragma once

#include "plugin.h"

#include <luisa/core/logging.h>

namespace psycles::luisa_backend::detail {

// The scheduler constructs this host runner once per executor signature.
// Global phases (bootstrap, reuse, reconstruction) stay in the runner.
template<typename Runner>
class RunnerInstance final : public ConfiguredIntegrator {
public:
  using ConfiguredIntegrator::ConfiguredIntegrator;
  static constexpr auto key = Runner::key;

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    return independent_stages();
  }

  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(const PathKernelConfig &path,
                       const PathKernelExecutorConfig &executor) const override {
    return std::make_shared<Runner>(path, executor, _config);
  }

  void emit_sample(const PathKernelConfig &, PathSampleContext &,
                   PathCoroutineCutPolicy, const SampleCompleteHandler &) const noexcept override {
    LUISA_ERROR_WITH_LOCATION("Integrator '{}' requires its runner.", key);
  }
};

template<typename Runner>
using RunnerPlugin = BuiltinPlugin<RunnerInstance<Runner>>;

} // namespace psycles::luisa_backend::detail
