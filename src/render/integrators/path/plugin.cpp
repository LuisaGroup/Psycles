#include "../registry/plugin.h"

#include "cache.h"
#include "../../schedule/builder.h"
#include "../../schedule/scheduler_tiling.h"

#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

class PathIntegratorInstance final : public ConfiguredIntegrator {
public:
  using ConfiguredIntegrator::ConfiguredIntegrator;
  static constexpr std::string_view key{"path"};

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    return {};
  }

  [[nodiscard]] std::vector<SampleDispatchMilestone> plan_sample_batches(
      std::uint32_t sample_first, std::uint32_t sample_count,
      std::uint32_t rendered_samples, std::uint32_t total_samples,
      bool volume_guiding_active) const override {
    if (volume_guiding_active) {
      const auto milestones = VspgSampleMilestonePlan::make(
          sample_first, sample_count, rendered_samples, total_samples);
      std::vector<SampleDispatchMilestone> result;
      result.reserve(milestones.size());
      for (const auto &m : milestones) {
        result.push_back(SampleDispatchMilestone{
            .first = m.first,
            .count = m.count,
            .filter_volume_guiding = m.filter_volume_guiding});
      }
      return result;
    }
    return IntegratorInstance::plan_sample_batches(
        sample_first, sample_count, rendered_samples, total_samples,
        volume_guiding_active);
  }

  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(const PathKernelConfig &path,
                       const PathKernelExecutorConfig &execution) const override {
    return make_cached_path_runner(path, execution, _config);
  }

  void emit_sample(
      const PathKernelConfig &config, PathSampleContext &sample,
      PathCoroutineCutPolicy cut_policy,
      const SampleCompleteHandler &on_sample_complete) const noexcept override {
    PathKernelPipeline pipeline{config};
    pipeline.emit(sample, cut_policy, on_sample_complete);
  }
};

class PathIntegratorPlugin final : public BuiltinPlugin<PathIntegratorInstance>, public RenderMemoryProvider {
public:
  [[nodiscard]] IntegratorSupport support() const noexcept override {
    return {.tiled_film = true, .surface_cache = true};
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return plan_cached_path(request);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_path_integrator_plugin() noexcept {
  return std::make_shared<PathIntegratorPlugin>();
}

} // namespace psycles::luisa_backend::detail
