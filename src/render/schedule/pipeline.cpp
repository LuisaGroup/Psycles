#include <psycles/platform/device_execution.h>
#include "../integrators/transport/surface/tasks.h"
#include "../integrators/transport/lighting/links.h"
#include "../integrators/transport/lighting/visibility.h"
#include <psycles/render/shaders/nodes/noise.h>
#include "builder.h"
#include "../integrators/transport/volume/path_event.h"
#include "../integrators/transport/photon/map.h"
#include "../integrators/transport/manifold/task.h"
#include "coro/coro_transitions.h"
#include "coro/residency.h"
#include "../integrators/transport/surface/cache.h"
#include "../integrators/transport/surface/scatter.h"
#include "../integrators/transport/direct/task.h"
#include "../integrators/transport/direct/trace.h"
#include "../sensors/film/accumulator.h"
#include "../integrators/transport/traversal/scene.h"
#include "sorting/surface_buckets.h"
#include "sorting/resume.h"
#include "transitions.h"
#include "../integrators/transport/surface/population.h"
#include "memory/ooc/accel_cache.h"
#include "memory/ooc/instance_partition_cache.h"
#include "memory/vt/cache.h"

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/shaders/context/shader.h>
#include <psycles/render/world/lights/distribution.h>
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/core/logging.h>
#include <luisa/dsl/coro_func.h>

namespace psycles::render::detail {

bool PathKernelConfig::has_paged_textures() const noexcept {
  return enable_virtual_texture_cache && scene && scene->virtual_texture_cache &&
         scene->virtual_texture_cache->has_virtual_images();
}

namespace {

struct LoopControl {
  Bool *outer_break{nullptr};
  Bool *outer_continue{nullptr};
  Bool *sample_done{nullptr};
  Bool *volume_only_skipped{nullptr};

  void emit_break() const noexcept {
    if (sample_done != nullptr) {
      *sample_done = true;
    } else if (outer_break != nullptr) {
      *outer_break = true;
    } else {
      $break;
    }
  }

  void emit_continue() const noexcept {
    if (outer_continue != nullptr) {
      *outer_continue = true;
    } else if (volume_only_skipped == nullptr) {
      $continue;
    }
  }
};

template <typename SuspendFn, typename BodyFn>
void emit_with_vt_retry(PathSampleContext &sample, SuspendFn &&emit_suspend,
                        BodyFn &&body) noexcept {
  if (sample.vt_wait_resident) {
    $loop {
      emit_suspend();
      UInt vt_miss = vt_invalid_page;
      sample.vt_miss_page = &vt_miss;
      body();
      sample.vt_miss_page = nullptr;
      $if(vt_miss != vt_invalid_page) {
        sample.vt_wait_resident(vt_miss);
        $continue;
      };
      $break;
    };
  } else {
    emit_suspend();
    body();
  }
}

} // namespace

class PathKernelPipeline::Impl {
public:
  std::unique_ptr<PathBounceSetupStage> bounce_setup;
  std::unique_ptr<PathBounceRandomStage> bounce_random{
      make_path_bounce_random_stage()};
  std::unique_ptr<ClosestEventStage> closest_event;
  std::unique_ptr<ForwardLightStage> forward_light;
  std::unique_ptr<PathVolumeSegmentStage> volume_segment;
  std::unique_ptr<BackgroundEventStage> background;
  std::unique_ptr<SurfaceGeometryStage> surface_geometry;
  bool uses_surface_keys{};
  std::unique_ptr<SurfaceShadingStage> surface_shading;
  std::vector<std::unique_ptr<SurfaceShadingStage>> bucket_surface_shading;
  PathSurfaceBucketPlan surface_buckets;
  ScenePrimitiveStagePlan primitive_plan{};
  std::shared_ptr<const DirectLightTraceRecorder> direct_light_trace;
  DirectLightingStages direct;
  std::unique_ptr<SurfaceScatterStage> surface_scatter;
  std::unique_ptr<SubsurfaceTransportStage> subsurface_transport;
  std::optional<CausticsTaskEvaluator> caustics_evaluator;

  explicit Impl(const PathKernelConfig &config)
      : direct_light_trace{
            make_direct_light_trace_recorder(config.path_trace_enabled)} {
    const auto stage_plan = make_path_kernel_scene_stage_plan(
        *config.scene, config.next_event_estimation, config.enable_ooc_accel_cache);
    const auto traversal_plan = stage_plan.traversal;
    primitive_plan = traversal_plan.primitives;
    surface_buckets = make_path_surface_bucket_plan(config);
    bounce_setup = make_path_bounce_setup_stage(
        traversal_plan, config.has_subsurface,
        config.ambient_occlusion_bounce_approximation);
    closest_event = make_closest_event_stage(
        stage_plan.analytic_light_endpoints, primitive_plan,
        config.ambient_occlusion_bounce_approximation);
    background = make_background_event_stage(
        config.ambient_occlusion_bounce_approximation);
    if (stage_plan.analytic_light_endpoints) {
      forward_light = make_forward_light_stage();
    }
    if (config.volume_state) {
      volume_segment = make_path_volume_segment_stage(config);
    }
    if (!primitive_plan.empty()) {
      surface_geometry = make_surface_geometry_stage(primitive_plan);
      uses_surface_keys = config.staged_surface_sorting &&
                          surface_key_range(*config.scene) != 0u;
      const auto ao_traversal =
          config.scene->has_ambient_occlusion
              ? std::shared_ptr<const SceneTraversalComponent>{
                    make_scene_traversal_component(traversal_plan)}
              : nullptr;
      surface_shading = make_surface_shading_stage(
          SurfaceShadingStageOptions{.traversal = ao_traversal});
      bucket_surface_shading.reserve(surface_buckets.buckets.size());
      for (const auto &spec : surface_buckets.buckets) {
        if (surface_buckets.native_specialized && config.surfaces.population) {
          auto pop = make_surface_population_component(
              config.scene, SurfaceBucketSpecialization{
                                .active_shader_mask = spec.active_shader_mask,
                                .entry_usage = spec.entry_usage,
                                .max_surface_closures =
                                    spec.max_surface_closures});
          bucket_surface_shading.push_back(make_surface_shading_stage(
              SurfaceShadingStageOptions{.population = std::move(pop),
                                         .traversal = ao_traversal,
                                         .may_have_emission =
                                             spec.may_have_emission,
                                         .may_have_holdout =
                                             spec.may_have_holdout}));
        } else {
          bucket_surface_shading.push_back(make_surface_shading_stage(
              SurfaceShadingStageOptions{.traversal = ao_traversal}));
        }
      }
      surface_scatter = make_surface_scatter_stage();
      direct = make_direct_lighting_stages(
          stage_plan.direct_lighting, config, direct_light_trace);
      if (config.caustics_active()) {
        caustics_evaluator.emplace(make_caustics_task_evaluator(config));
      }
      if (config.has_subsurface) {
        subsurface_transport = make_subsurface_transport_stage();
      }
    }
  }
};

PathKernelPipeline::PathKernelPipeline(const PathKernelConfig &config)
    : _impl{std::make_unique<Impl>(config)} {}

PathKernelPipeline::~PathKernelPipeline() noexcept = default;
PathKernelPipeline::PathKernelPipeline(PathKernelPipeline &&) noexcept = default;
PathKernelPipeline &
PathKernelPipeline::operator=(PathKernelPipeline &&) noexcept = default;

void PathKernelPipeline::emit(
    PathSampleContext &sample, PathCoroutineCutPolicy cut_policy,
    const SampleCompleteHandler &on_sample_complete) const noexcept {
  LUISA_ASSERT(
      !on_sample_complete || cut_policy == PathCoroutineCutPolicy::none,
      "Persistent sample completion handler requires megakernel mode.");
  const bool is_coro = cut_policy == PathCoroutineCutPolicy::staged;
  auto *const prof = cut_policy == PathCoroutineCutPolicy::none
                         ? sample.invocation.stage_profile.get()
                         : nullptr;
  const auto &pipeline_config = sample.invocation.config;
  if (is_coro && pipeline_config.has_paged_textures()) {
    // The faulting operation rechecks residency on replay and publishes its
    // result only on success. Suspend once on this attempt's actual miss.
    sample.vt_wait_resident = scheduler::wait_texture;
  }
  const auto pipeline_ooc =
      (is_coro && pipeline_config.enable_ooc_accel_cache &&
       pipeline_config.scene && pipeline_config.scene->ooc_accel_cache &&
       pipeline_config.scene->ooc_accel_cache->has_ooc_geometries())
          ? pipeline_config.scene->ooc_accel_cache
          : std::shared_ptr<OocAccelCache>{};
  if (pipeline_ooc) {
    sample.ooc_wait_resident = scheduler::wait_geometry;
  }
  const auto pipeline_ooc_part =
      (is_coro && pipeline_config.enable_ooc_instance_partition &&
       pipeline_config.scene &&
       pipeline_config.scene->ooc_instance_partition_cache != nullptr)
          ? pipeline_config.scene->ooc_instance_partition_cache
          : std::shared_ptr<OocInstancePartitionCache>{};
  if (pipeline_ooc_part) {
    sample.part_wait_resident =
        [pipeline_ooc_part](Expr<luisa::uint> cell_index) noexcept {
      scheduler::wait_partition(*pipeline_ooc_part, cell_index);
    };
  }

  auto cache = pipeline_config.surface_cache
                   ? pipeline_config.surface_cache->begin_path() : nullptr;
  UInt path_step = ~0u;
  $loop {
    std::optional<Bool> sample_done;
    std::optional<Bool> volume_only_skipped;
    if (on_sample_complete) {
      sample_done.emplace(false);
      volume_only_skipped.emplace(false);
    }
    if (prof != nullptr) {
      prof->enter(MegakernelStageProfileState::stage_setup_and_film);
    }
    if (sample.invocation.config.path_trace_enabled) {
      path_step += 1u;
    }
    PathBounceContext bounce{.sample = sample,
                             .path_step = path_step,
                             .random_state = nullptr,
                             .hit = Var<luisa::compute::CommittedHit>{},
                             .subsurface_exit = false};
    UInt previous_analytic_light = surface_ray::invalid_primitive;
    Bool search_events = true;
    Bool path_terminated = false;
    Bool volume_scattered = false;
    const bool scene_has_only_volume_shaders = [&]() noexcept {
      if (!pipeline_config.volume_state || !_impl->surface_geometry) {
        return false;
      }
      const auto &sc = pipeline_config.scene;
      if (!sc || !sc->shader_runtime ||
          sc->shader_runtime->compilation.kernel_shaders.empty()) {
        return true;
      }
      return std::any_of(
          sc->shader_runtime->compilation.kernel_shaders.begin(),
          sc->shader_runtime->compilation.kernel_shaders.end(),
          [](const compiler::svm::KernelShader &ks) noexcept {
            return (static_cast<std::uint32_t>(ks.flags) &
                    static_cast<std::uint32_t>(
                        compiler::svm::SD_HAS_ONLY_VOLUME)) != 0u;
          });
    }();
    const bool hoist_volume_only_before_surface =
        is_coro && scene_has_only_volume_shaders &&
        pipeline_config.scene != nullptr &&
        pipeline_config.scene->shader_runtime != nullptr &&
        pipeline_config.scene->shader_runtime->geometry != nullptr &&
        pipeline_config.scene->shader_runtime->kernel_shader_buffer.has_value();
    const bool can_reuse_closest_shader_id =
        (_impl->volume_segment == nullptr) && !sample.vt_wait_resident &&
        !sample.ooc_wait_resident && !sample.part_wait_resident &&
        (pipeline_config.scene != nullptr) &&
        (pipeline_config.scene->shader_runtime != nullptr) &&
        (pipeline_config.scene->shader_runtime->geometry != nullptr) &&
        pipeline_config.scene->shader_runtime->kernel_shader_buffer.has_value();
    UInt cached_surface_shader_id = 0u;
    std::function<luisa::compute::CoroSuspendExtensionPtr()> main_ray_annotation;
    if (pipeline_config.staged_main_ray_order) {
      main_ray_annotation = [&] {
        return make_main_ray_sort_annotation(spatial_ray_key(
            *pipeline_config.staged_main_ray_order, sample.ray->origin(), sample.ray->direction()));
      };
    }
    $while(search_events & !path_terminated) {
      const auto before_closest_trace = [&]() noexcept {
        emit_closest_intersection_cut(cut_policy, main_ray_annotation);
        if (prof != nullptr) {
          prof->enter(MegakernelStageProfileState::stage_closest_trace);
        }
      };
      const auto next = _impl->bounce_setup->emit(
          sample, path_step, before_closest_trace);
      bounce.hit = next.hit;
      bounce.subsurface_exit = next.subsurface_exit;
      if (pipeline_config.scene &&
          pipeline_config.scene->ooc_instance_partition_cache) {
        // Reset the placement and its three transform rows at the query.
        // A new search, including a retry, never borrows the previous winner.
        bounce.partition_hit.emplace();
      }
      $if(bounce.subsurface_exit) { $break; };
      if (pipeline_config.scene &&
          pipeline_config.scene->ooc_instance_partition_cache) {
        const auto &part_cache =
            *pipeline_config.scene->ooc_instance_partition_cache;
        if (is_coro && part_cache.split_partition_trace()) {
          maybe_suspend(true, path_transition::intersect_partitions);
        }
        const Float limit = select(next.effective_tmax.value_or(sample.ray->t_max()),
                                   bounce.hit->committed_ray_t, !bounce.hit->miss());
        const auto candidate = part_cache.trace_closest(
            sample.ray, sample.traversal_ray_visibility(),
            sample.ray_source_object, sample.ray_source_primitive,
            limit, sample.part_wait_resident);
        candidate.commit_template(bounce.hit, *bounce.partition_hit);
      }
      if (prof != nullptr) {
        prof->bump(MegakernelStageProfileState::count_closest_traces);
      }
      auto event = _impl->closest_event->emit(bounce, previous_analytic_light);
      if (can_reuse_closest_shader_id) {
        $if(event.surface) {
          cached_surface_shader_id = event.surface_shader_id;
        };
      }
      if (prof != nullptr) {
        prof->enter(MegakernelStageProfileState::stage_volume_and_background);
      }
      path_terminated = path_terminated | event.terminated;
      if (_impl->volume_segment) {
        const auto volume = integrate_path_volume(
            event, *_impl->volume_segment, *_impl->bounce_random, path_terminated, is_coro);
        path_terminated = path_terminated | volume.terminated;
        volume_scattered = volume_scattered | volume.scattered;
        search_events = search_events & !volume.scattered & !volume.terminated;
      }
      $if(search_events & !path_terminated) {
        // Only the surviving surface event is evidence: an analytic light or
        // volume scatter may be nearer than the closest triangle candidate.
        if (pipeline_config.off_camera_partition_witness && bounce.partition_hit) {
          using W = OffCameraPartitionWitness;
          const auto &witness = *pipeline_config.off_camera_partition_witness;
          $if(event.surface & bounce.partition_hit->is_partitioned() & (sample.path_depth > 0u) &
              ((sample.path_visibility & integrators::transport::state::visibility_camera) == 0u)) {
            const auto p = sample.ray->origin() + sample.ray->direction() * bounce.hit->committed_ray_t;
            const auto clip = sample.invocation.parameters.camera_world_to_ndc * make_float4(p, 1.0f);
            // The final-render projection maps the frame to [0,1]^2. A one
            // percent margin excludes edge jitter and projection roundoff.
            $if((clip.w > 0.0f) & ((clip.x < -0.01f * clip.w) | (clip.x > 1.01f * clip.w) |
                                    (clip.y < -0.01f * clip.w) | (clip.y > 1.01f * clip.w))) {
              $if(witness->atomic(static_cast<luisa::uint>(W::claimed)).compare_exchange(0u, 1u) == 0u) {
                witness->write(static_cast<luisa::uint>(W::placement), bounce.partition_hit->global_part_id);
                witness->write(static_cast<luisa::uint>(W::primitive), bounce.hit->prim);
                witness->write(static_cast<luisa::uint>(W::depth), sample.path_depth);
                witness->write(static_cast<luisa::uint>(W::pixel_x), sample.invocation.full_x);
                witness->write(static_cast<luisa::uint>(W::pixel_y), sample.invocation.full_y);
                witness->write(static_cast<luisa::uint>(W::sample_index), sample.sample_index);
                witness->write(static_cast<luisa::uint>(W::world_x), as<luisa::uint>(p.x));
                witness->write(static_cast<luisa::uint>(W::world_y), as<luisa::uint>(p.y));
                witness->write(static_cast<luisa::uint>(W::world_z), as<luisa::uint>(p.z));
                witness->write(static_cast<luisa::uint>(W::ndc_x), as<luisa::uint>(clip.x / clip.w));
                witness->write(static_cast<luisa::uint>(W::ndc_y), as<luisa::uint>(clip.y / clip.w));
                witness->write(static_cast<luisa::uint>(W::camera_depth), as<luisa::uint>(clip.w));
              };
            };
          };
        }
        auto emit_background_stage = [&]() noexcept {
          search_events = false;
          $if(event.background) {
            if (pipeline_config.inline_constant_background()) {
              _impl->background->emit(event);
            } else {
              emit_with_vt_retry(
                  sample,
                  [&]() noexcept {
                    maybe_suspend(is_coro, path_transition::shade_background);
                  },
                  [&]() noexcept { _impl->background->emit(event); });
            }
            path_terminated = true;
          }
          $else {
            if (hoist_volume_only_before_surface) {
              // Handle SD_HAS_ONLY_VOLUME boundaries before suspending to
              // shade_surface so coincident-boundary volume_boundary_accel
              // traversal stays in the ray-tracing continuation (intersect_closest
              // / shade_volume) and never leaks OptiX raytracing into surface
              // shading kernels or shade_light_forward.
              $if(event.surface) {
                const auto &sc = pipeline_config.scene;
                const UInt vol_shader_id =
                    can_reuse_closest_shader_id
                        ? cached_surface_shader_id
                        : surface_shader_key(*sc, bounce.hit, _impl->primitive_plan);
                const UInt vol_shader_flags =
                    (*sc->shader_runtime->kernel_shader_buffer)
                        ->read(vol_shader_id)
                        .flags.cast<unsigned>();
                $if((vol_shader_flags &
                     static_cast<unsigned>(
                         compiler::svm::SD_HAS_ONLY_VOLUME)) != 0u) {
                  auto vol_surface = _impl->surface_geometry->emit(bounce);
                  visit_volume_boundary(
                      vol_surface,
                      [&](const auto &vnext, auto &&commit_volume_continue) {
                        $if(!vnext.valid) { path_terminated = true; }
                        $else {
                          commit_volume_continue();
                          volume_scattered = true;
                        };
                      });
                };
              };
            }
          };
        };
        if (_impl->forward_light) {
          $if(event.analytic_light) {
            emit_with_vt_retry(
                sample,
                [&]() noexcept {
                  maybe_suspend(is_coro, path_transition::shade_light_forward);
                },
                [&]() noexcept {
                  path_terminated = _impl->forward_light->emit(event);
                });
            previous_analytic_light = event.light_index;
          }
          $else {
            emit_background_stage();
          };
        } else {
          emit_background_stage();
        }
      };
    };

    if (!on_sample_complete) {
      $if(path_terminated) { $break; };
      $if(volume_scattered) { $continue; };
    } else {
      *sample_done = path_terminated;
    }

    if (_impl->surface_geometry) {
      const auto &config = sample.invocation.config;
      const auto &scene = config.scene;
      const auto &bucket_plan = _impl->surface_buckets;
      const bool fast_post_closure =
          config.tuning.post_closure_order.value_or(true) &&
          !config.path_trace_enabled &&
          config.surfaces.population != nullptr;
      const bool cpu_post_closure_bssrdf = platform::execution_policy(scene->device).is_cpu();
      const bool force_post_closure_on_bssrdf =
          config.tuning.post_closure_order.value_or(cpu_post_closure_bssrdf);
      const bool use_multi_bucket =
          is_coro && config.staged_surface_sort_annotation &&
          _impl->uses_surface_keys && bucket_plan.multi_bucket();
      const bool use_post_substage =
          is_coro && fast_post_closure && bucket_plan.post_closure_substage;

      const auto emit_volume_only_skip = [&](SurfaceGeometryContext &surface,
                                             const LoopControl &ctrl) noexcept {
        visit_volume_boundary(surface, [&](const auto &next, auto &&commit_volume_continue) {
          if (ctrl.sample_done != nullptr) {
            *ctrl.volume_only_skipped = true;
            $if(!next.valid) { *ctrl.sample_done = true; }
            $else { commit_volume_continue(); };
          } else {
            $if(!next.valid) { ctrl.emit_break(); }
            $else {
              commit_volume_continue();
              ctrl.emit_continue();
            };
          }
        });
      };

      const auto emit_nee_closure_eval =
          [&](DirectLightingContext &lighting) noexcept {
        if (config.photon_map) {
          // The receiver need not be linked to the emitter. The first
          // surface illuminated by the light is the specular caster.
          config.photon_map->gather(lighting);
        }
        return emit_direct_light_nee(
            lighting, *_impl->bounce_random, _impl->direct.components,
            _impl->direct.transport.get(),
            _impl->caustics_evaluator ? &(*_impl->caustics_evaluator) : nullptr,
            _impl->direct_light_trace.get(), prof, /*allow_caustics=*/true);
      };

      // Resolve both consumers of the closure pool in the shading continuation.
      // Only a surviving shadow ray can justify a separate visibility task.
      const bool split_surface = is_coro && config.parallel_surface_tasks &&
          fast_post_closure && _impl->direct.transport;
      const bool shared_visibility =
          split_surface && bucket_plan.share_visibility(config);
      const auto prepare_vertex = [&](DirectLightingContext &lighting,
                                      bool with_subsurface,
                                      DirectLightTransportState &transport,
                                      PreparedSurfaceScatter &scatter) noexcept {
        const auto native = lighting.shading.populated_surface->native_surface_state();
        LUISA_ASSERT(native.has_value(), "Expected a populated surface.");
        transport.accept(emit_nee_closure_eval(lighting));
        if (prof) { prof->enter(MegakernelStageProfileState::stage_bsdf_scatter); }
        scatter.accept(sample_surface_continuation(lighting, *native, with_subsurface),
                       with_subsurface);
        lighting.shading.populated_surface.reset();
      };

      const auto emit_scatter_and_subsurface_exit =
          [&](Expr<bool> valid, Expr<bool> subsurface,
              const std::optional<SubsurfaceTransportPreparation>
                  &subsurface_preparation,
              bool may_have_bssrdf, bool outline_subsurface,
              const LoopControl &ctrl) noexcept {
        const bool has_subsurface =
            may_have_bssrdf && _impl->subsurface_transport != nullptr;
        const auto run_subsurface_body = [&](bool suspend_subsurface,
                                             bool break_on_done) noexcept {
          $if(!subsurface_preparation->valid) {
            if (break_on_done) {
              ctrl.emit_break();
            } else {
              *ctrl.sample_done = true;
            }
          }
          $else {
            maybe_suspend(suspend_subsurface,
                          path_transition::intersect_subsurface);
            if (prof != nullptr) {
              prof->enter(MegakernelStageProfileState::stage_subsurface_trace);
              prof->bump(MegakernelStageProfileState::count_subsurface_traces);
            }
            Bool transported = false;
            $outline_when_with_name(outline_subsurface,
                                    "path_subsurface_transport") {
              transported = _impl->subsurface_transport->emit(
                  sample, subsurface_preparation->state);
            };
            if (break_on_done) {
              $if(transported) { ctrl.emit_continue(); }
              $else { ctrl.emit_break(); };
            } else {
              $if(!transported) { *ctrl.sample_done = true; };
            }
          };
        };
        if (ctrl.sample_done != nullptr) {
          $if(!valid) { *ctrl.sample_done = true; }
          $else {
            if (has_subsurface) {
              $if(subsurface) {
                run_subsurface_body(/*suspend_subsurface=*/false,
                                    /*break_on_done=*/false);
              };
            }
          };
          return;
        }
        if (ctrl.outer_break != nullptr) {
          $if(!valid) { ctrl.emit_break(); }
          $else {
            if (has_subsurface) {
              $if(subsurface) {
                run_subsurface_body(is_coro, /*break_on_done=*/true);
              };
            }
          };
          return;
        }
        $if(!valid) { $break; };
        if (has_subsurface) {
          $if(subsurface) {
            run_subsurface_body(is_coro, /*break_on_done=*/true);
          };
        }
      };

      const auto emit_post_closure_tail =
          [&](DirectLightingContext &lighting,
              const DirectLightTransportState &transport,
              const PreparedSurfaceScatter &prepared_scatter,
              bool may_have_bssrdf, const LoopControl &ctrl) noexcept {
        std::optional<DirectLightTransportPreparation> direct_light_preparation;
        bool defer_direct_light = false;
        const bool terminal_shadow_query =
            config.intersect_shadow && config.intersect_shadow->occlusion_only();
        bool defer_volume_shadow = false;
        if (_impl->direct.transport) {
          if (prof != nullptr) {
            prof->enter(MegakernelStageProfileState::stage_shadow_light_nee);
          }
          defer_direct_light =
              _impl->direct.transport->defer_until_after_surface_scatter(
                  cut_policy);
          defer_volume_shadow =
              is_coro && shared_visibility && defer_direct_light &&
              sample.volume.enabled() && !terminal_shadow_query;
          direct_light_preparation =
              _impl->direct.transport->prepare(lighting, transport,
                                               defer_volume_shadow);
          if (!defer_direct_light) {
            _impl->direct.transport->emit(
                bounce, std::move(*direct_light_preparation), cut_policy);
          }
        }
        if (prof != nullptr) {
          prof->enter(MegakernelStageProfileState::stage_bsdf_scatter);
        }
        std::optional<SubsurfaceTransportPreparation> subsurface_preparation;
        if (may_have_bssrdf && _impl->subsurface_transport != nullptr) {
          subsurface_preparation.emplace();
        }
        std::optional<DeferredContinuationMedium> deferred_medium;
        if (defer_volume_shadow) {
          deferred_medium.emplace();
        }
        Bool valid = false;
        Bool subsurface = false;
        const auto advance = [&] {
          const auto scatter = commit_surface_continuation(
              lighting, prepared_scatter, may_have_bssrdf,
              defer_volume_shadow,
              deferred_medium ? &*deferred_medium : nullptr);
          valid = scatter.valid;
          if (subsurface_preparation) {
            subsurface = scatter.subsurface;
            $if(valid & subsurface) {
              *subsurface_preparation =
                  _impl->subsurface_transport->prepare(lighting, scatter.sample);
            };
          }
        };
        const auto visibility = [&] {
          if (prof != nullptr) {
            prof->enter(MegakernelStageProfileState::stage_shadow_trace);
          }
          _impl->direct.transport->emit(
              bounce, std::move(*direct_light_preparation), cut_policy,
              shared_visibility);
        };
        if (split_surface && defer_direct_light) {
          $if(direct_light_preparation->valid) {
            // Commit consumes the prepared scatter in this continuation.
            // Its temporary state need not survive a separate admission cut.
            await_surface_tasks(cut_policy, {.advance = scheduler::TaskPlacement::inline_parent},
                                "material_commit", advance, visibility);
          }
          $else { advance(); };
        } else if (defer_direct_light) {
          // The serial control retains every visibility and residency cut.
          await_surface_tasks(cut_policy, inline_surface_tasks,
                              "material_commit", advance, visibility);
        } else {
          advance();
        }
        if (deferred_medium) {
          $if(valid & !subsurface) {
            apply_deferred_continuation_medium(config, sample, *deferred_medium);
          };
        }
        emit_scatter_and_subsurface_exit(valid, subsurface, subsurface_preparation,
                                         may_have_bssrdf, false, ctrl);
      };

      // Invoke only on committed, resident shader data. A hit replaces
      // both NEE and scatter, including the split post-closure variant.
      // No cache means no additional device branch or per-lane storage.
      const auto commit_surface = [&](SurfaceGeometryContext &surface,
                                      SurfaceShadingState &shading,
                                      const LoopControl &ctrl, auto &&body) noexcept {
        if (!cache) {
          body(surface, shading, ctrl);
          return;
        }
        $if(cache->replace_suffix(surface, shading)) { ctrl.emit_break(); }
        $else { body(surface, shading, ctrl); };
      };

      const bool surface_stage_may_volume_skip =
          scene_has_only_volume_shaders && !hoist_volume_only_before_surface;
      const auto run_surface_stage_with_vt =
          [&](std::size_t b, auto &&emit_suspend, auto &&commit_body,
              const LoopControl &vt_ctrl) noexcept {
        if (sample.vt_wait_resident || sample.ooc_wait_resident) {
          $loop {
            emit_suspend();
            *vt_ctrl.outer_break = false;
            if (vt_ctrl.outer_continue != nullptr) {
              *vt_ctrl.outer_continue = false;
            }
            auto surface = _impl->surface_geometry->emit(bounce);
            if (surface_stage_may_volume_skip) {
              emit_volume_only_skip(surface, vt_ctrl);
            }
            const auto skip_surface =
                (surface_stage_may_volume_skip && vt_ctrl.outer_continue != nullptr)
                    ? (*vt_ctrl.outer_break | *vt_ctrl.outer_continue)
                    : *vt_ctrl.outer_break;
            $if(!skip_surface) {
              UInt vt_miss = vt_invalid_page;
              UInt ooc_miss = ooc_invalid_geometry;
              sample.vt_miss_page =
                  sample.vt_wait_resident ? &vt_miss : nullptr;
              sample.ooc_miss_geometry =
                  sample.ooc_wait_resident ? &ooc_miss : nullptr;
              auto shading = _impl->bucket_surface_shading[b]->emit(
                  surface, vt_ctrl.outer_break);
              sample.vt_miss_page = nullptr;
              sample.ooc_miss_geometry = nullptr;
              if (sample.vt_wait_resident) {
                $if(vt_miss != vt_invalid_page) {
                  *vt_ctrl.outer_break = false;
                  sample.vt_wait_resident(vt_miss);
                  $continue;
                };
              }
              if (sample.ooc_wait_resident) {
                $if(ooc_miss != ooc_invalid_geometry) {
                  *vt_ctrl.outer_break = false;
                  sample.ooc_wait_resident(ooc_miss);
                  $continue;
                };
              }
              $if(!*vt_ctrl.outer_break) {
                commit_surface(surface, shading, vt_ctrl, commit_body);
              };
            };
            $break;
          };
        } else {
          emit_suspend();
          auto surface = _impl->surface_geometry->emit(bounce);
          if (surface_stage_may_volume_skip) {
            emit_volume_only_skip(surface, LoopControl{});
          }
          auto shading = _impl->bucket_surface_shading[b]->emit(surface);
          commit_surface(surface, shading, LoopControl{}, commit_body);
        }
      };

      const auto emit_surface_shader_id = [&]() noexcept -> UInt {
        if (can_reuse_closest_shader_id) {
          if (_impl->subsurface_transport != nullptr) {
            UInt resolved = cached_surface_shader_id;
            $if(bounce.subsurface_exit) {
              resolved = surface_shader_key(*scene, bounce.hit, _impl->primitive_plan);
            };
            return resolved;
          }
          return cached_surface_shader_id;
        }
        return surface_shader_key(*scene, bounce.hit, _impl->primitive_plan);
      };

      const auto emit_single_surface_suspend = [&]() noexcept {
        if (!is_coro) {
          return;
        }
        if (_impl->uses_surface_keys) {
          const auto shader_key = emit_surface_shader_id();
          if (config.staged_surface_sort_annotation) {
            const auto dense_key =
                bucket_plan.emit_dense_sort_key(0u, shader_key);
            const auto key_range =
                bucket_plan.native_specialized && !bucket_plan.buckets.empty()
                    ? bucket_plan.buckets[0u].key_count
                    : surface_key_range(*scene);
            $suspend(path_transition::shade_surface,
                     make_surface_sort_annotation(
                         dense_key, key_range,
                         true, config.tuning.surface_sort_min_frames));
          } else {
            $suspend(path_transition::shade_surface,
                     coro_frame_export(path_transition::scheduler_hint,
                                       shader_key));
          }
        } else {
          $suspend(path_transition::shade_surface);
        }
      };

      const auto emit_bucket_suspend = [&](std::size_t b,
                                           const UInt &shader_id) noexcept {
        const auto &spec = bucket_plan.buckets[b];
        const auto dense_key = bucket_plan.emit_dense_sort_key(b, shader_id);
        $suspend(spec.continuation_name,
                 make_surface_sort_annotation(
                     dense_key, spec.key_count, true,
                     config.tuning.surface_sort_min_frames));
      };

      const auto dispatch_bucket_tree =
          [&](auto &&self, const UInt &bucket_idx, std::size_t lo,
              std::size_t hi, auto &&leaf) noexcept -> void {
        if (hi - lo <= 1u) {
          leaf(lo);
          return;
        }
        const std::size_t mid = lo + (hi - lo) / 2u;
        $if(bucket_idx < static_cast<std::uint32_t>(mid)) {
          self(self, bucket_idx, lo, mid, leaf);
        }
        $else { self(self, bucket_idx, mid, hi, leaf); };
      };

      if (use_post_substage || shared_visibility) {
        const bool any_bssrdf = bucket_plan.any_may_have_bssrdf();
        Float3 merged_hit_position = make_float3(0.0f);
        Float3 merged_geometric_normal = make_float3(0.0f, 0.0f, 1.0f);
        Float3 merged_shadow_shading_normal = make_float3(0.0f, 0.0f, 1.0f);
        Float3 merged_shading_normal = make_float3(0.0f, 0.0f, 1.0f);
        Float3 merged_incoming = make_float3(0.0f);
        Float merged_differential_radius = 0.0f;
        Float merged_shadow_terminator_offset = 0.0f;
        Float merged_point_time = 0.5f;
        UInt merged_object_index = 0u;
        UInt merged_primitive_index = 0u;
        Bool merged_is_curve = false;
        Bool merged_transform_applied = false;
        Bool merged_triangle_smooth = false;
        Bool merged_back_facing = false;
        VolumeStackEntry merged_volume_entry{};
        Bool merged_surface_has_volume = false;
        auto merged_transport =
            DirectLightTransportState::empty(config.spectrum.get());
        auto merged_scatter = PreparedSurfaceScatter::empty(config);
        Bool vt_outer_break = false;
        Bool vt_outer_continue = false;
        LoopControl vt_ctrl{
            .outer_break = &vt_outer_break,
            .outer_continue = surface_stage_may_volume_skip ? &vt_outer_continue
                                                            : nullptr};

        const auto commit_phase_a = [&](std::size_t b,
                                        SurfaceGeometryContext &surface,
                                        SurfaceShadingState &shading,
                                        const LoopControl &) noexcept {
          DirectLightingContext lighting{
              .bounce = bounce, .surface = surface, .shading = shading};
          prepare_vertex(lighting, bucket_plan.buckets[b].may_have_bssrdf,
                         merged_transport, merged_scatter);

          merged_hit_position = surface.hit_position;
          merged_geometric_normal = surface.geometric_normal;
          merged_shadow_shading_normal = surface.shadow_shading_normal;
          merged_shading_normal = shading.shading_normal;
          if (any_bssrdf) { merged_incoming = surface.point.incoming; }
          merged_differential_radius = surface.differential_radius;
          merged_shadow_terminator_offset =
              surface.shadow_terminator_geometry_offset;
          merged_point_time = surface.point.time;
          merged_object_index = surface.source_object_index;
          merged_primitive_index = surface.source_primitive_index;
          merged_is_curve = surface.is_curve;
          merged_transform_applied = surface.static_transform_applied;
          merged_triangle_smooth = surface.triangle_smooth;
          merged_back_facing = surface.point.back_facing;
          if (config.volume_state) {
            merged_volume_entry = surface.volume_stack_entry;
            merged_surface_has_volume = surface.surface_has_volume;
          }
        };

        if (use_multi_bucket) {
          const auto shader_id = emit_surface_shader_id();
          const auto bucket_idx = bucket_plan.emit_bucket_index(shader_id);
          dispatch_bucket_tree(
              dispatch_bucket_tree, bucket_idx, 0u, bucket_plan.buckets.size(),
              [&](std::size_t b) noexcept {
                run_surface_stage_with_vt(
                    b, [&]() noexcept { emit_bucket_suspend(b, shader_id); },
                    [&](SurfaceGeometryContext &surface,
                        SurfaceShadingState &shading,
                        const LoopControl &ctrl) noexcept {
                      commit_phase_a(b, surface, shading, ctrl);
                    },
                    vt_ctrl);
              });
        } else {
          run_surface_stage_with_vt(
              0u, emit_single_surface_suspend,
              [&](SurfaceGeometryContext &surface, SurfaceShadingState &shading,
                  const LoopControl &ctrl) noexcept {
                commit_phase_a(0u, surface, shading, ctrl);
              },
              vt_ctrl);
        }
        if (sample.vt_wait_resident || sample.ooc_wait_resident) {
          $if(vt_outer_break) { $break; };
          if (surface_stage_may_volume_skip) {
            $if(vt_outer_continue) { $continue; };
          }
        }

        // Merging control flow does not require spilling the vertex.
        // Each material continuation reaches the same await site.
        if (use_post_substage) {
          $suspend(path_transition::shade_surface_post);
        }

        SurfacePoint post_point{};
        // Subsurface entry samples the original incident direction. With
        // media, the next ray also needs the hit instance for self exclusion.
        if (any_bssrdf) { post_point.incoming = merged_incoming; }
        if (config.volume_state) {
          post_point.instance_id = merged_volume_entry.instance_id;
        }
        post_point.position = merged_hit_position;
        post_point.geometric_normal = merged_geometric_normal;
        post_point.shading_normal = merged_shading_normal;
        post_point.time = merged_point_time;
        post_point.back_facing = merged_back_facing;
        post_point.is_curve = merged_is_curve;
        post_point.triangle_smooth = merged_triangle_smooth;

        SurfaceGeometryContext post_surface{
            .bounce = bounce,
            .primitive_plan = _impl->primitive_plan,
            .geometric_normal = merged_geometric_normal,
            .hit_position = merged_hit_position,
            .differential_radius = merged_differential_radius,
            .is_curve = merged_is_curve,
            .static_transform_applied = merged_transform_applied,
            .triangle_smooth = merged_triangle_smooth,
            .shadow_shading_normal = merged_shadow_shading_normal,
            .source_object_index = merged_object_index,
            .source_primitive_index = merged_primitive_index,
            .volume_stack_entry = merged_volume_entry,
            .surface_has_volume = merged_surface_has_volume,
            .point = std::move(post_point),
            .shadow_terminator_geometry_offset =
                merged_shadow_terminator_offset};
        SurfaceShadingState post_shading{
            .surface_runtime_flags = 0u,
            .bsdf_sample = make_float3(0.0f),
            .shading_normal = merged_shading_normal,
            .populated_surface = nullptr};
        DirectLightingContext post_lighting{
            .bounce = bounce, .surface = post_surface, .shading = post_shading};
        emit_post_closure_tail(post_lighting, merged_transport, merged_scatter,
                               any_bssrdf, LoopControl{});
      } else {
        const auto emit_complete_surface_body =
            [&](std::size_t b, SurfaceGeometryContext &surface,
                SurfaceShadingState &shading,
                const LoopControl &ctrl) noexcept {
          const auto &spec = bucket_plan.buckets[b];
          DirectLightingContext lighting{
              .bounce = bounce, .surface = surface, .shading = shading};
          if (fast_post_closure &&
              (split_surface || !spec.may_have_bssrdf || force_post_closure_on_bssrdf)) {
            auto transport = DirectLightTransportState::empty(config.spectrum.get());
            auto prepared_scatter = PreparedSurfaceScatter::empty(config);
            prepare_vertex(lighting, spec.may_have_bssrdf, transport, prepared_scatter);
            emit_post_closure_tail(lighting, transport, prepared_scatter,
                                   spec.may_have_bssrdf, ctrl);
            return;
          }
          std::optional<DirectLightTransportPreparation>
              direct_light_preparation;
          bool defer_direct_light = false;
          if (_impl->direct.transport) {
            direct_light_preparation.emplace();
            defer_direct_light =
                _impl->direct.transport
                    ->defer_until_after_surface_scatter(cut_policy);
            const auto transport = emit_nee_closure_eval(lighting);
            if (prof != nullptr) {
              prof->enter(MegakernelStageProfileState::stage_shadow_trace);
            }
            *direct_light_preparation =
                _impl->direct.transport->prepare(lighting, transport);
            if (!defer_direct_light) {
              _impl->direct.transport->emit(
                  bounce, std::move(*direct_light_preparation), cut_policy);
            }
          } else if (config.photon_map) {
            // All emitters can be photon-only. In that case the scene has
            // no direct-light distribution and never schedules an NEE task.
            config.photon_map->gather(lighting);
          }
          if (prof != nullptr) {
            prof->enter(MegakernelStageProfileState::stage_bsdf_scatter);
          }
          const auto scatter = _impl->surface_scatter->emit(lighting);
          std::optional<SubsurfaceTransportPreparation> subsurface_preparation;
          if (spec.may_have_bssrdf && _impl->subsurface_transport != nullptr) {
            subsurface_preparation.emplace();
            $if(scatter.valid & scatter.subsurface) {
              *subsurface_preparation = _impl->subsurface_transport->prepare(
                  lighting, scatter.sample);
            };
          }
          if (_impl->direct.transport && defer_direct_light) {
            if (prof != nullptr) {
              prof->enter(MegakernelStageProfileState::stage_shadow_trace);
            }
            _impl->direct.transport->emit(
                bounce, std::move(*direct_light_preparation), cut_policy);
          }
          const bool outline_subsurface =
              !use_multi_bucket && scene != nullptr &&
              platform::execution_policy(scene->device).is_wide_cpu();
          emit_scatter_and_subsurface_exit(scatter.valid, scatter.subsurface,
                                           subsurface_preparation, spec.may_have_bssrdf,
                                           outline_subsurface, ctrl);
        };

        if (use_multi_bucket) {
          const auto shader_id = emit_surface_shader_id();
          const auto bucket_idx = bucket_plan.emit_bucket_index(shader_id);
          Bool vt_outer_break = false;
          Bool vt_outer_continue = false;
          LoopControl vt_ctrl{.outer_break = &vt_outer_break,
                              .outer_continue = &vt_outer_continue};
          dispatch_bucket_tree(
              dispatch_bucket_tree, bucket_idx, 0u, bucket_plan.buckets.size(),
              [&](std::size_t b) noexcept {
                run_surface_stage_with_vt(
                    b, [&]() noexcept { emit_bucket_suspend(b, shader_id); },
                    [&](SurfaceGeometryContext &surface,
                        SurfaceShadingState &shading,
                        const LoopControl &ctrl) noexcept {
                      emit_complete_surface_body(b, surface, shading, ctrl);
                    },
                    vt_ctrl);
              });
          if (sample.vt_wait_resident || sample.ooc_wait_resident) {
            $if(vt_outer_break) { $break; };
            $if(vt_outer_continue) { $continue; };
          }
        } else if (sample.vt_wait_resident || sample.ooc_wait_resident) {
          Bool vt_outer_break = false;
          Bool vt_outer_continue = false;
          LoopControl vt_ctrl{.outer_break = &vt_outer_break,
                              .outer_continue = &vt_outer_continue};
          run_surface_stage_with_vt(
              0u, emit_single_surface_suspend,
              [&](SurfaceGeometryContext &surface, SurfaceShadingState &shading,
                  const LoopControl &ctrl) noexcept {
                emit_complete_surface_body(0u, surface, shading, ctrl);
              },
              vt_ctrl);
          $if(vt_outer_break) { $break; };
          $if(vt_outer_continue) { $continue; };
        } else {
          emit_single_surface_suspend();
          const auto emit_megakernel_surface = [&]() noexcept {
            if (prof != nullptr) {
              prof->enter(MegakernelStageProfileState::stage_surface_geometry);
            }
            auto surface = _impl->surface_geometry->emit(bounce);
            LoopControl mk_ctrl{
                .sample_done = sample_done ? &(*sample_done) : nullptr,
                .volume_only_skipped =
                    volume_only_skipped ? &(*volume_only_skipped) : nullptr};
            if (scene_has_only_volume_shaders) {
              emit_volume_only_skip(surface, mk_ctrl);
            }
            const auto emit_after_volume_skip = [&]() noexcept {
              if (prof != nullptr) {
                prof->enter(
                    MegakernelStageProfileState::stage_surface_svm_shading);
                prof->bump(MegakernelStageProfileState::count_surface_shades);
              }
              auto shading = _impl->bucket_surface_shading.front()->emit(
                  surface, sample_done ? &(*sample_done) : nullptr);
              const auto commit = [&](auto &geometry, auto &state, const auto &control) {
                emit_complete_surface_body(0u, geometry, state, control);
              };
              if (!on_sample_complete) {
                commit_surface(surface, shading, LoopControl{}, commit);
              } else {
                $if(!*sample_done) {
                  commit_surface(surface, shading, mk_ctrl, commit);
                };
              }
            };
            if (!on_sample_complete) {
              emit_after_volume_skip();
            } else {
              $if(!*volume_only_skipped) { emit_after_volume_skip(); };
            }
          };
          if (!on_sample_complete) {
            emit_megakernel_surface();
          } else {
            $if(!*sample_done & !volume_scattered) {
              emit_megakernel_surface();
            };
          }
        }
      }
    }
    if (on_sample_complete) {
      Bool all_samples_done = false;
      $if(*sample_done) {
        all_samples_done = on_sample_complete(sample, path_step);
      };
      $if(all_samples_done) { $break; };
    }
  };
  if (cache) { cache->complete(sample); }
  sample.vt_wait_resident = {};
}

} // namespace psycles::render::detail
