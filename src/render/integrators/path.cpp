#include <psycles/luisa/integrator.h>

#include "../../luisa/path_kernel_builder.h"
#include "../../luisa/scheduler/scheduler_tiling.h"

#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

class CyclesPathIntegratorInstance final : public IntegratorInstance {
private:
  contract::IntegratorConfig _config;

public:
  explicit CyclesPathIntegratorInstance(
      contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "cycles_path";
  }

  [[nodiscard]] const contract::IntegratorConfig &
  config() const noexcept override {
    return _config;
  }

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

  void emit_sample(
      const PathKernelConfig &config, PathSampleContext &sample,
      PathCoroutineCutPolicy cut_policy,
      const SampleCompleteHandler &on_sample_complete) const noexcept override {
    PathKernelPipeline pipeline{config};
    pipeline.emit(sample, cut_policy, on_sample_complete);
  }
};

class CyclesPathIntegratorPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "cycles_path";
  }

  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<CyclesPathIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_cycles_path_integrator_plugin() noexcept {
  return std::make_shared<CyclesPathIntegratorPlugin>();
}

} // namespace psycles::luisa_backend::detail
