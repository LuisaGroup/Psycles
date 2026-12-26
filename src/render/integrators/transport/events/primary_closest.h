#pragma once

#include "../../../schedule/coro/coro_transitions.h"
#include "../../../schedule/stages.h"

#include <psycles/render/integrators/transport/surface/ray.h>

namespace psycles::render::detail {

struct PrimaryOptions {
  bool next_event_estimation{};
  bool require_ao_traversal{};
  bool may_have_emission{true};
  bool may_have_holdout{true};
};

// Primary-only estimators share traversal, surface setup and sample refill.
// The callbacks record only the selected estimator's operations at JIT time.
class PrimaryProgram {
public:
  PrimaryProgram(const PathKernelConfig &config, PrimaryOptions options);

  [[nodiscard]] const PathKernelSceneStagePlan &plan() const noexcept { return _plan; }
  [[nodiscard]] bool has_surface() const noexcept { return _geometry && _shading; }
  [[nodiscard]] const auto &ao_traversal() const noexcept { return _ao_traversal; }

  template<typename Record>
  void emit(PathSampleContext &sample, PathCoroutineCutPolicy policy,
            const IntegratorInstance::SampleCompleteHandler &complete,
            Record &&record) const noexcept {
    UInt path_step = 0u;
    const auto emit_once = [&]() noexcept {
      // No stored subsurface exit or prior analytic light on a primary ray.
      suspend_before_closest_intersection(
          policy, /*has_subsurface=*/false, sample.pending_subsurface_exit);
      auto bounce = _setup->emit(sample, path_step);
      auto event = _closest->emit(bounce, UInt{surface_ray::invalid_primitive});
      record(event);
    };
    if (complete) {
      $loop {
        emit_once();
        $if(complete(sample, path_step)) { $break; };
      };
    } else {
      emit_once();
    }
  }

  // Loops through primary transparent/ray-portal surfaces and pass-through
  // analytic lights while `record(event, previous_analytic_light)` returns true.
  template<typename Record>
  void emit_with_continuation(
      PathSampleContext &sample, PathCoroutineCutPolicy policy,
      const IntegratorInstance::SampleCompleteHandler &complete,
      Record &&record) const noexcept {
    UInt path_step = 0u;
    const auto run_sample = [&]() noexcept {
      UInt previous_analytic_light = surface_ray::invalid_primitive;
      $loop {
        suspend_before_closest_intersection(
            policy, /*has_subsurface=*/false, sample.pending_subsurface_exit);
        auto bounce = _setup->emit(sample, path_step);
        auto event = _closest->emit(bounce, previous_analytic_light);
        const Bool step_continues = record(event, previous_analytic_light);
        $if(!step_continues) { $break; };
      };
    };
    if (complete) {
      $loop {
        run_sample();
        $if(complete(sample, path_step)) { $break; };
      };
    } else {
      run_sample();
    }
  }

  template<typename Shade>
  void shade(ClosestPathEvent &event, PathCoroutineCutPolicy policy, Shade &&consume) const noexcept {
    maybe_suspend(policy, path_transition::shade_surface);
    auto surface = _geometry->emit(event.bounce);
    Bool terminated = false;
    auto shading = _shading->emit(surface, &terminated);
    $if(!terminated) { consume(surface, shading); };
  }

private:
  PathKernelSceneStagePlan _plan;
  std::unique_ptr<PathBounceSetupStage> _setup;
  std::unique_ptr<ClosestEventStage> _closest;
  std::shared_ptr<const SceneTraversalComponent> _ao_traversal;
  std::unique_ptr<SurfaceGeometryStage> _geometry;
  std::unique_ptr<SurfaceShadingStage> _shading;
};

} // namespace psycles::render::detail
