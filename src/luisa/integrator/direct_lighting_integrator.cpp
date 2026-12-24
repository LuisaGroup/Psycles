#include <psycles/luisa/integrator.h>

#include "../path_kernel_builder.h"
#include "../path_kernel_caustics_manifold.h"
#include "../path_kernel_coro_transitions.h"
#include "../path_kernel_direct_light_task.h"
#include "../path_kernel_direct_light_trace.h"
#include "../film/path_kernel_film_accumulator.h"
#include "../path_kernel_transitions.h"
#include "../path_tracer_cycles_svm_surface.h"

#include <psycles/sampling/light_distribution.h>

#include <memory>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

class DirectLightingIntegratorInstance final : public IntegratorInstance {
private:
  contract::IntegratorConfig _config;

public:
  explicit DirectLightingIntegratorInstance(
      contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "direct_lighting";
  }

  [[nodiscard]] const contract::IntegratorConfig &
  config() const noexcept override {
    return _config;
  }

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    return IntegratorCapabilities{
        .supports_direct_light_queue = true,
        .supports_caustics_queue = false,
        .supports_surface_sorting = false,
        .supports_volume_guiding = false,
        .uses_cycles_stage_partition = false};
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
    std::vector<std::unique_ptr<DirectLightingComponent>> direct_lighting;
    std::unique_ptr<DirectLightTransportStage> direct_light_transport;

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
      const auto &dl_plan = stage_plan.direct_lighting;
      direct_lighting.reserve(dl_plan.size());
      if (dl_plan.environment) {
        direct_lighting.emplace_back(
            make_environment_lighting_component(direct_light_trace));
      }
      if (dl_plan.emissive_mesh) {
        direct_lighting.emplace_back(
            make_emissive_mesh_lighting_component(direct_light_trace));
      }
      if (dl_plan.analytic) {
        direct_lighting.emplace_back(
            make_analytic_lighting_component(direct_light_trace));
      }
      if (dl_plan.transport_stage_count() != 0u) {
        direct_light_transport = make_direct_light_transport_stage(
            direct_light_trace, make_direct_light_task_evaluator(config),
            config.direct_light_task_sink, config.path_trace_enabled);
      }
    }

    auto emit_once = [&](UInt &path_step) noexcept {
      PathBounceContext bounce{
          .sample = sample,
          .path_step = path_step,
          .random_state = nullptr,
          .hit = Var<luisa::compute::CommittedHit>{},
          .subsurface_exit = false};
      maybe_suspend(is_coro, path_transition::intersect_closest);
      const auto next = bounce_setup->emit(sample, path_step);
      bounce.hit = next.hit;
      bounce.subsurface_exit = next.subsurface_exit;
      auto event = closest_event->emit(bounce, UInt{surface_ray::invalid_primitive});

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
                    lighting, *bounce_random, direct_lighting,
                    direct_light_transport.get(), nullptr,
                    direct_light_trace.get(), nullptr,
                    /*allow_caustics=*/false);
                if (direct_light_transport) {
                  auto prep = direct_light_transport->prepare(lighting, transport);
                  direct_light_transport->emit(bounce, std::move(prep),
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

class DirectLightingIntegratorPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "direct_lighting";
  }

  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<DirectLightingIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_direct_lighting_integrator_plugin() noexcept {
  return std::make_shared<DirectLightingIntegratorPlugin>();
}

} // namespace psycles::luisa_backend::detail
