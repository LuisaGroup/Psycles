#pragma once

#include "../../../schedule/coro/coro_transitions.h"
#include "../../../schedule/memory/ooc/accel_cache.h"
#include "../../../schedule/memory/vt/cache.h"
#include "../../../schedule/stages.h"
#include "../volume/path_event.h"

#include <psycles/render/integrators/transport/surface/ray.h>

#include <utility>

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

  template<typename SuspendFn, typename BodyFn>
  static void emit_with_vt_retry(PathSampleContext &sample, SuspendFn &&emit_suspend,
                                 BodyFn &&body) noexcept {
    if (sample.vt_wait_resident) {
      Bool retry = true;
      $while(retry) {
        emit_suspend();
        UInt vt_miss = vt_invalid_page;
        sample.vt_miss_page = &vt_miss;
        body();
        sample.vt_miss_page = nullptr;
        $if(vt_miss != vt_invalid_page) {
          sample.vt_wait_resident(vt_miss);
        }
        $else {
          retry = false;
        };
      };
    } else {
      emit_suspend();
      body();
    }
  }

  template<typename Record>
  void emit(PathSampleContext &sample, PathCoroutineCutPolicy policy,
            const IntegratorInstance::SampleCompleteHandler &complete,
            Record &&record) const noexcept {
    bind_residency(sample, policy);
    UInt path_step = 0u;
    const auto emit_once = [&]() noexcept {
      // No stored subsurface exit or prior analytic light on a primary ray.
      auto bounce = trace_closest_bounce(sample, path_step, policy);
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
    bind_residency(sample, policy);
    UInt path_step = 0u;
    const auto run_sample = [&]() noexcept {
      UInt previous_analytic_light = surface_ray::invalid_primitive;
      Bool step_continues = true;
      $while(step_continues) {
        auto bounce = trace_closest_bounce(sample, path_step, policy);
        auto event = _closest->emit(bounce, previous_analytic_light);
        step_continues = record(event, previous_analytic_light);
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
  void shade(ClosestPathEvent &event, PathCoroutineCutPolicy policy, Shade &&consume,
             Bool *resume = nullptr) const noexcept {
    auto &sample = event.bounce.sample;
    const auto shade_or_cross = [&](Bool *retry, auto &&shade_surface) {
      maybe_suspend(policy, path_transition::shade_surface);
      auto surface = _geometry->emit(event.bounce);
      if (!resume || !sample.invocation.config.volume_state) {
        shade_surface(surface);
        return;
      }
      Bool crossed = false;
      visit_volume_boundary(surface, [&](const auto &next, auto &&commit) {
        crossed = true;
        if (retry) { *retry = false; }
        *resume = next.valid;
        $if(next.valid) { commit(); };
      });
      $if(!crossed) { shade_surface(surface); };
    };
    if (sample.vt_wait_resident || sample.ooc_wait_resident) {
      Bool shading_retry = true;
      $while(shading_retry) {
        shade_or_cross(&shading_retry, [&](auto &surface) {
          Bool terminated = false;
          UInt vt_miss = vt_invalid_page;
          UInt ooc_miss = ooc_invalid_geometry;
          sample.vt_miss_page = sample.vt_wait_resident ? &vt_miss : nullptr;
          sample.ooc_miss_geometry = sample.ooc_wait_resident ? &ooc_miss : nullptr;
          auto shading = _shading->emit(surface, &terminated);
          sample.vt_miss_page = nullptr;
          sample.ooc_miss_geometry = nullptr;
          Bool handled_miss = false;
          if (sample.vt_wait_resident) {
            $if(vt_miss != vt_invalid_page) {
              handled_miss = true;
              sample.vt_wait_resident(vt_miss);
            };
          }
          if (sample.ooc_wait_resident) {
            $if(!handled_miss & (ooc_miss != ooc_invalid_geometry)) {
              handled_miss = true;
              sample.ooc_wait_resident(ooc_miss);
            };
          }
          $if(!handled_miss) {
            shading_retry = false;
            $if(!terminated) { consume(surface, shading); };
          };
        });
      };
    } else {
      shade_or_cross(nullptr, [&](auto &surface) {
        Bool terminated = false;
        auto shading = _shading->emit(surface, &terminated);
        $if(!terminated) { consume(surface, shading); };
      });
    }
  }

private:
  void bind_residency(PathSampleContext &sample, PathCoroutineCutPolicy policy) const noexcept;
  [[nodiscard]] PathBounceContext trace_closest_bounce(
      PathSampleContext &sample, const UInt &path_step,
      PathCoroutineCutPolicy policy) const noexcept;

  PathKernelSceneStagePlan _plan;
  std::unique_ptr<PathBounceSetupStage> _setup;
  std::unique_ptr<ClosestEventStage> _closest;
  std::shared_ptr<const SceneTraversalComponent> _ao_traversal;
  std::unique_ptr<SurfaceGeometryStage> _geometry;
  std::unique_ptr<SurfaceShadingStage> _shading;
};

} // namespace psycles::render::detail
