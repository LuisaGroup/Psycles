#include <psycles/render/integrators/integrator.h>

#include "../schedule/builder.h"
#include "../schedule/coro/coro_transitions.h"
#include "../transport/scene_traversal.h"
#include "../schedule/transitions.h"
#include "../shaders/context/surface.h"
#include "../transport/primary_closest.h"

#include <psycles/render/samplers/sample_mapping.h>
#include <psycles/render/samplers/sample_dimensions.h>
#include <psycles/sampling/tabulated_sobol.h>

#include <luisa/dsl/func.h>

#include <algorithm>
#include <memory>
#include <type_traits>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

struct Albedo { static constexpr std::string_view name{"debug_albedo"}; };
struct Normal { static constexpr std::string_view name{"debug_normal"}; };
struct Occlusion { static constexpr std::string_view name{"debug_ao"}; };

template<typename Preview>
class DebugPreviewIntegratorInstance final : public IntegratorInstance {
private:
  contract::IntegratorConfig _config;

public:
  explicit DebugPreviewIntegratorInstance(contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return Preview::name;
  }

  [[nodiscard]] const contract::IntegratorConfig &
  config() const noexcept override {
    return _config;
  }

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    return IntegratorCapabilities{
        .supports_direct_light_queue = false,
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
    constexpr bool is_ao = std::is_same_v<Preview, Occlusion>;
    const bool is_coro = cut_policy == PathCoroutineCutPolicy::cycles_wavefront;
    const auto &scene = config.scene;
    const auto stage_plan = make_path_kernel_scene_stage_plan(
        /*next_event_estimation=*/false,
        scene->environment_in_light_distribution,
        scene->emissive_triangle_count, scene->light_count,
        scene->geometries.size(), scene->curve_geometries.size(),
        scene->intersectable_light_count);
    const auto traversal_plan = stage_plan.traversal;
    const auto primitive_plan = traversal_plan.primitives;

    const auto bounce_setup = make_path_bounce_setup_stage(
        traversal_plan, /*has_subsurface=*/false,
        /*ambient_occlusion_bounce_approximation=*/false);
    const auto closest_event = make_closest_event_stage(
        stage_plan.analytic_light_endpoints, primitive_plan,
        /*ambient_occlusion_bounce_approximation=*/false);

    std::shared_ptr<const SceneTraversalComponent> ao_traversal;
    std::unique_ptr<Callable<bool(luisa::compute::Ray, luisa::uint, luisa::uint)>>
        ao_query_callable;
    if (!primitive_plan.empty() && (is_ao || scene->has_ambient_occlusion)) {
      ao_traversal = make_scene_traversal_component(traversal_plan);
      if constexpr (is_ao) {
        ao_query_callable = std::make_unique<
            Callable<bool(luisa::compute::Ray, luisa::uint, luisa::uint)>>(
            [scene, ao_traversal](Var<luisa::compute::Ray> ao_ray,
                                  UInt obj_idx, UInt prim_idx) noexcept {
              return ao_traversal->ambient_occluded(
                  scene, ao_ray, {.object = obj_idx, .primitive = prim_idx},
                  Bool{false});
            });
      }
    }

    std::unique_ptr<SurfaceGeometryStage> surface_geometry;
    std::unique_ptr<SurfaceShadingStage> surface_shading;
    if (!primitive_plan.empty()) {
      surface_geometry = make_surface_geometry_stage(primitive_plan);
      std::shared_ptr<const SurfacePopulationComponent> population;
      if (config.surfaces.population) {
        population = make_cycles_svm_surface_population_component(
            scene, CyclesSvmSurfaceBucketSpecialization{});
      }
      surface_shading = make_surface_shading_stage(SurfaceShadingStageOptions{
          .population = std::move(population),
          .traversal = ao_traversal,
          .may_have_emission = false,
          .may_have_holdout = false});
    }

    auto emit_once = [&](UInt &path_step) noexcept {
      PathBounceContext bounce{
          .sample = sample,
          .path_step = path_step,
          .random_state = nullptr,
          .hit = Var<luisa::compute::CommittedHit>{},
          .subsurface_exit = false};
      const auto event = emit_primary_closest(
          bounce, *bounce_setup, *closest_event, cut_policy);

      if (surface_geometry && surface_shading) {
        $if(!event.terminated & event.surface) {
          maybe_suspend(is_coro, path_transition::shade_surface);
          auto surface = surface_geometry->emit(bounce);
          Bool surface_terminated = false;
          auto shading = surface_shading->emit(surface, &surface_terminated);
          $if(!surface_terminated) {
            if constexpr (std::is_same_v<Preview, Albedo>) {
              const auto prep = shading.populated_surface->preparation();
              sample.accumulate_radiance(prep.aov.albedo);
            } else if constexpr (std::is_same_v<Preview, Normal>) {
              const auto len2 =
                  dot(shading.shading_normal, shading.shading_normal);
              const auto safe_n =
                  select(make_float3(0.0f, 0.0f, 1.0f),
                         shading.shading_normal / sqrt(max(len2, 1.0e-16f)),
                         len2 > 1.0e-16f);
              sample.accumulate_radiance(safe_n * 0.5f + 0.5f);
            } else if constexpr (is_ao) {
              LUISA_ASSERT(config.sampler != nullptr,
                           "debug_ao requires a SamplerInstance.");
              const auto len2 =
                  dot(shading.shading_normal, shading.shading_normal);
              const auto safe_n =
                  select(make_float3(0.0f, 0.0f, 1.0f),
                         shading.shading_normal / sqrt(max(len2, 1.0e-16f)),
                         len2 > 1.0e-16f);
              const std::uint32_t ao_samples = std::max(1u, _config.ao_samples);
              const float ao_distance = std::max(1.0e-4f, _config.ao_distance);
              Float visible_sum = 0.0f;
              $for(k, ao_samples) {
                const auto dim =
                    cycles_sampler::path_state_dimension(
                        sample.cycles_rng_offset,
                        sampling::tabulated_sobol::surface_ao_dimension) +
                    k * 2u;
                const auto u2 = config.sampler->sample_2d(
                    sample.sample_index, sample.rng_hash, dim);
                const auto hemi =
                    cycles_sample_mapping::sample_cosine_hemisphere(safe_n, u2);
                const auto ao_ray = make_ray(surface.hit_position,
                                             hemi.direction, 0.0f, ao_distance);
                const auto occluded = (*ao_query_callable)(
                    ao_ray, surface.cycles_object_index,
                    surface.cycles_primitive_index);
                visible_sum += select(1.0f, 0.0f, occluded);
              };
              sample.accumulate_radiance(make_float3(
                  visible_sum / static_cast<float>(ao_samples)));
            }
          };
        }
        $else {
          if constexpr (is_ao) {
            $if(event.background) {
              sample.accumulate_radiance(make_float3(1.0f));
            };
          }
        };
      } else if constexpr (is_ao) {
        $if(event.background) {
          sample.accumulate_radiance(make_float3(1.0f));
        };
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

template<typename Preview>
class DebugPreviewIntegratorPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return Preview::name;
  }

  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<DebugPreviewIntegratorInstance<Preview>>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_debug_albedo_integrator_plugin() noexcept {
  return std::make_shared<DebugPreviewIntegratorPlugin<Albedo>>();
}

std::shared_ptr<const IntegratorPlugin> make_debug_normal_integrator_plugin() noexcept {
  return std::make_shared<DebugPreviewIntegratorPlugin<Normal>>();
}

std::shared_ptr<const IntegratorPlugin> make_debug_ao_integrator_plugin() noexcept {
  return std::make_shared<DebugPreviewIntegratorPlugin<Occlusion>>();
}

} // namespace psycles::luisa_backend::detail
