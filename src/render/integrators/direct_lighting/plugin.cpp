#include "../shared/plugin.h"

#include "../../schedule/builder.h"
#include "../../transport/caustics/manifold.h"
#include "../../schedule/coro/coro_transitions.h"
#include "../../transport/direct/task.h"
#include "../../transport/direct/trace.h"
#include "../../schedule/transitions.h"
#include "../../shaders/context/surface.h"
#include "../../transport/primary_closest.h"

#include <psycles/render/lights/distribution.h>

#include <memory>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {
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
    const bool is_coro = cut_policy == PathCoroutineCutPolicy::cycles_wavefront;
    const auto &scene = config.scene;
    const auto stage_plan = make_path_kernel_scene_stage_plan(
        config.next_event_estimation,
        scene->environment_in_light_distribution,
        scene->emissive_triangle_count, scene->light_count,
        scene->geometries.size(), scene->curve_geometries.size(),
        scene->intersectable_light_count);
    const auto traversal_plan = stage_plan.traversal;
    const auto primitive_plan = traversal_plan.primitives;

    const auto bounce_setup = make_path_bounce_setup_stage(
        traversal_plan, /*has_subsurface=*/false,
        /*ambient_occlusion_bounce_approximation=*/false);
    const auto bounce_random = make_path_bounce_random_stage();
    const auto closest_event = make_closest_event_stage(
        stage_plan.analytic_light_endpoints, primitive_plan,
        /*ambient_occlusion_bounce_approximation=*/false);
    const auto forward_light = stage_plan.analytic_light_endpoints
                                   ? make_forward_light_stage()
                                   : nullptr;
    const auto background = make_background_event_stage(
        /*ambient_occlusion_bounce_approximation=*/false);

    std::unique_ptr<SurfaceGeometryStage> surface_geometry;
    std::unique_ptr<SurfaceShadingStage> surface_shading;
    std::shared_ptr<const DirectLightTraceRecorder> direct_light_trace;
    DirectLightingStages direct;

    if (!primitive_plan.empty()) {
      surface_geometry = make_surface_geometry_stage(primitive_plan);
      const auto ao_traversal =
          scene->has_ambient_occlusion
              ? std::shared_ptr<const SceneTraversalComponent>{
                    make_scene_traversal_component(traversal_plan)}
              : nullptr;
      std::shared_ptr<const SurfacePopulationComponent> population;
      if (config.surfaces.population) {
        population = make_cycles_svm_surface_population_component(
            scene, CyclesSvmSurfaceBucketSpecialization{});
      }
      surface_shading = make_surface_shading_stage(SurfaceShadingStageOptions{
          .population = std::move(population), .traversal = ao_traversal});
      direct_light_trace =
          make_direct_light_trace_recorder(config.path_trace_enabled);
      direct = make_direct_lighting_stages(stage_plan.direct_lighting, config,
                                           direct_light_trace, /*include_light_emission=*/true);
    }

    auto emit_once = [&](UInt &path_step) noexcept {
      PathBounceContext bounce{
          .sample = sample,
          .path_step = path_step,
          .random_state = nullptr,
          .hit = Var<luisa::compute::CommittedHit>{},
          .subsurface_exit = false};
      auto event = emit_primary_closest(
          bounce, *bounce_setup, *closest_event, cut_policy);

      const auto emit_surface_or_bg = [&]() noexcept {
        $if(!event.terminated & event.background) {
          maybe_suspend(is_coro, path_transition::shade_background);
          background->emit(event);
        }
        $else {
          if (surface_geometry && surface_shading) {
            $if(!event.terminated & event.surface) {
              maybe_suspend(is_coro, path_transition::shade_surface);
              auto surface = surface_geometry->emit(bounce);
              Bool surface_terminated = false;
              auto shading = surface_shading->emit(surface, &surface_terminated);
              $if(!surface_terminated) {
                DirectLightingContext lighting{
                    .bounce = bounce, .surface = surface, .shading = shading};
                const auto transport = emit_direct_light_nee(
                    lighting, *bounce_random, direct.components,
                    direct.transport.get(), nullptr,
                    direct_light_trace.get(), nullptr,
                    /*allow_caustics=*/false);
                if (direct.transport) {
                  auto prep = direct.transport->prepare(lighting, transport);
                  direct.transport->emit(bounce, std::move(prep),
                                               cut_policy);
                }
              };
            };
          }
        };
      };

      if (forward_light) {
        $if(!event.terminated & event.analytic_light) {
          maybe_suspend(is_coro, path_transition::shade_light_forward);
          static_cast<void>(forward_light->emit(event));
        }
        $else {
          emit_surface_or_bg();
        };
      } else {
        emit_surface_or_bg();
      }
    };

    UInt path_step = 0u;
    if (on_sample_complete) {
      $loop {
        emit_once(path_step);
        $if(on_sample_complete(sample, path_step)) { $break; };
      };
    } else {
      emit_once(path_step);
    }
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_direct_lighting_integrator_plugin() noexcept {
  return std::make_shared<BuiltinPlugin<DirectLightingIntegratorInstance>>();
}

} // namespace psycles::luisa_backend::detail
