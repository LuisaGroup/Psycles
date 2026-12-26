#include "../registry/plugin.h"

#include "../../schedule/builder.h"
#include "../transport/manifold/task.h"
#include "../transport/direct/task.h"
#include "../transport/direct/trace.h"
#include "../transport/events/primary_closest.h"
#include "../transport/surface/scatter.h"

#include <psycles/render/integrators/transport/surface/ray.h>
#include <psycles/render/world/lights/distribution.h>

#include <memory>
#include <optional>
#include <utility>

namespace psycles::render::detail {
namespace {

class DirectLightingIntegratorInstance final : public ConfiguredIntegrator {
public:
  using ConfiguredIntegrator::ConfiguredIntegrator;
  static constexpr std::string_view key{"direct_lighting"};

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    auto stages = independent_stages();
    stages.supports_direct_light_queue = true;
    return stages;
  }

  void emit_sample(
      const PathKernelConfig &config, PathSampleContext &sample,
      PathCoroutineCutPolicy cut_policy,
      const SampleCompleteHandler &on_sample_complete) const noexcept override {
    using namespace luisa::compute;
    const bool is_coro = cut_policy == PathCoroutineCutPolicy::staged;
    const PrimaryProgram primary{config, {.next_event_estimation = config.next_event_estimation}};
    const auto bounce_random = make_path_bounce_random_stage();
    const auto forward_light = primary.plan().analytic_light_endpoints
                                   ? make_forward_light_stage()
                                   : nullptr;
    const auto background = make_background_event_stage(
        /*ambient_occlusion_bounce_approximation=*/false);
    std::shared_ptr<const DirectLightTraceRecorder> direct_light_trace;
    DirectLightingStages direct;
    if (primary.has_surface()) {
      direct_light_trace = make_direct_light_trace_recorder(config.path_trace_enabled);
      direct = make_direct_lighting_stages(primary.plan().direct_lighting, config,
                                           direct_light_trace, /*include_light_emission=*/true);
    }

    primary.emit_with_continuation(
        sample, cut_policy, on_sample_complete,
        [&](ClosestPathEvent &event, UInt &previous_analytic_light) noexcept -> Bool {
          Bool step_continues = false;
          const auto emit_surface_or_bg = [&]() noexcept {
            $if(!event.terminated & event.background) {
              maybe_suspend(is_coro, path_transition::shade_background);
              background->emit(event);
            }
            $else {
              if (primary.has_surface()) {
                $if(!event.terminated & event.surface) {
                  previous_analytic_light = surface_ray::invalid_primitive;
                  primary.shade(event, cut_policy, [&](auto &surface, auto &shading) noexcept {
                    auto &bounce = event.bounce;
                    DirectLightingContext lighting{
                        .bounce = bounce, .surface = surface, .shading = shading};
                    const auto transport = emit_direct_light_nee(
                        lighting, *bounce_random, direct.components,
                        direct.transport.get(), nullptr,
                        direct_light_trace.get(), nullptr,
                        /*allow_caustics=*/false);
                    std::optional<DirectLightTransportPreparation> prep;
                    bool defer_direct_light = false;
                    if (direct.transport) {
                      defer_direct_light =
                          direct.transport->defer_until_after_surface_scatter(cut_policy);
                      prep = direct.transport->prepare(lighting, transport);
                      if (!defer_direct_light) {
                        direct.transport->emit(bounce, std::move(*prep), cut_policy);
                      }
                    }
                    if (const auto native = shading.populated_surface
                                                ? shading.populated_surface->native_surface_state()
                                                : std::nullopt) {
                      step_continues =
                          emit_transparent_surface_continuation(lighting, *native);
                    }
                    shading.populated_surface.reset();
                    if (direct.transport && defer_direct_light) {
                      direct.transport->emit(bounce, std::move(*prep), cut_policy);
                    }
                  });
                };
              }
            };
          };

          if (forward_light) {
            $if(!event.terminated & event.analytic_light) {
              maybe_suspend(is_coro, path_transition::shade_light_forward);
              const Bool done = forward_light->emit(event);
              $if(!done) {
                previous_analytic_light = event.light_index;
                step_continues = true;
              };
            }
            $else {
              emit_surface_or_bg();
            };
          } else {
            emit_surface_or_bg();
          }
          return step_continues;
        });
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_direct_lighting_integrator_plugin() noexcept {
  return std::make_shared<BuiltinPlugin<DirectLightingIntegratorInstance>>();
}

} // namespace psycles::render::detail
