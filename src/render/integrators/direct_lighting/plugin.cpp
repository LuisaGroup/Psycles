#include "../registry/plugin.h"

#include "../../schedule/builder.h"
#include "../transport/manifold/task.h"
#include "../transport/direct/task.h"
#include "../transport/direct/trace.h"
#include "../transport/events/environment_light.h"
#include "../transport/events/primary_closest.h"
#include "../transport/volume/path_event.h"
#include "../transport/lighting/links.h"
#include "../transport/surface/scatter.h"
#include "../transport/surface/tasks.h"

#include <psycles/render/integrators/transport/lighting/limits.h>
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
    stages.supports_surface_tasks = true;
    stages.supports_geometry_replay = true;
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
    const auto volume_segment = config.volume_state ? make_path_volume_segment_stage(config) : nullptr;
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
                                           direct_light_trace);
    }
    const bool has_undistributed_env =
        primary.has_surface() && config.scene != nullptr &&
        config.scene->background_shader_id != ~0u &&
        !config.scene->environment_in_light_distribution &&
        !config.scene->environment_emission_is_zero &&
        (config.scene->world_visibility_mask &
         (scene::visibility_bit(scene::RayVisibility::diffuse) |
          scene::visibility_bit(scene::RayVisibility::glossy) |
          scene::visibility_bit(scene::RayVisibility::transmission))) != 0u;
    std::shared_ptr<const EnvironmentLightComponent> undistributed_env_light;
    std::unique_ptr<DirectLightTransportStage> undistributed_env_transport;
    if (has_undistributed_env) {
      undistributed_env_light = make_environment_light_component();
      auto env_eval = make_direct_light_task_evaluator(
          config, !config.scene->environment_emission_is_constant);
      env_eval.nee_ris_table = {};
      undistributed_env_transport = make_direct_light_transport_stage(
          make_direct_light_trace_recorder(false), std::move(env_eval),
          /*path_trace_enabled=*/false);
    }

    primary.emit_with_continuation(
        sample, cut_policy, on_sample_complete,
        [&](ClosestPathEvent &event, UInt &previous_analytic_light) noexcept -> Bool {
          Bool step_continues = false;
          if (volume_segment) {
            // Single scattering includes direct illumination at the collision.
            // Only unscattered rays can still reach this surface or light.
            const auto volume = integrate_path_volume(
                event, *volume_segment, *bounce_random, event.terminated, is_coro);
            event.terminated |= volume.scattered | volume.terminated;
          }
          const auto emit_surface_or_bg = [&]() noexcept {
            $if(!event.terminated & event.background) {
              if (config.inline_constant_background()) {
                background->emit(event);
              } else {
                PrimaryProgram::emit_with_vt_retry(
                    sample,
                    [&]() noexcept {
                      maybe_suspend(is_coro, path_transition::shade_background);
                    },
                    [&]() noexcept { background->emit(event); });
              }
            }
            $else {
              if (primary.has_surface()) {
                $if(!event.terminated & event.surface) {
                  previous_analytic_light = surface_ray::invalid_primitive;
                  primary.shade(event, cut_policy, [&](auto &surface, auto &shading) noexcept {
                    auto &bounce = event.bounce;
                    DirectLightingContext lighting{
                        .bounce = bounce, .surface = surface, .shading = shading};
                    const auto native = shading.populated_surface
                                            ? shading.populated_surface->native_surface_state()
                                            : std::nullopt;
                    const bool through = native && has_transparent_continuation(*native);
                    std::optional<DirectLightTransportPreparation> prep;
                    bool defer_direct_light = false;
                    const auto transport = emit_direct_light_nee(
                        lighting, *bounce_random, direct.components,
                        direct.transport.get(), nullptr,
                        direct_light_trace.get(), nullptr,
                        /*allow_caustics=*/false, /*allow_bsdf_mis=*/false);
                    if (direct.transport) {
                      defer_direct_light =
                          direct.transport->defer_until_after_surface_scatter(cut_policy);
                      prep = direct.transport->prepare(lighting, transport);
                      if (!defer_direct_light) {
                        direct.transport->emit(bounce, std::move(*prep), cut_policy);
                      }
                    }

                    std::optional<TransparentSelection> selection;
                    if (through) { selection.emplace(); }
                    std::optional<DirectLightTransportState> environment;
                    if (undistributed_env_transport) {
                      environment.emplace(DirectLightTransportState::empty(config.spectrum.get()));
                    }
                    const auto material = [&] {
                      if (selection) {
                        select_transparent_continuation(lighting, *native, *selection);
                      }
                      if (!environment) { return; }
                      auto &env_transport = *environment;
                      const auto bsdf_u = config.path_trace_enabled
                                              ? shading.bsdf_sample
                                              : sample.surface_bsdf_sample();
                      auto bs = shading.sample(
                          sample.invocation, surface.surface_tag, surface.point,
                          bsdf_u.z, bsdf_u.xy(), surface.path_surface_query);
                      constexpr std::uint32_t non_env_events =
                          static_cast<std::uint32_t>(scene::event_transparent) |
                          static_cast<std::uint32_t>(scene::event_subsurface);
                      const Bool valid_scatter =
                          bs.valid & (bs.evaluation.pdf > 0.0f) &
                          ((bs.evaluation.events & non_env_events) == 0u);
                      const UInt lobe_vis = select(
                          select(UInt{scene::visibility_bit(scene::RayVisibility::glossy)},
                                 UInt{scene::visibility_bit(scene::RayVisibility::diffuse)},
                                 (bs.evaluation.events &
                                  static_cast<std::uint32_t>(scene::event_diffuse)) != 0u),
                          UInt{scene::visibility_bit(scene::RayVisibility::transmission)},
                          (bs.evaluation.events &
                           static_cast<std::uint32_t>(scene::event_transmission)) != 0u);
                      Bool env_allowed =
                          valid_scatter &
                          ((UInt{config.scene->world_visibility_mask} & lobe_vis) != 0u) &
                          !lighting::select_reached_max_bounces(
                              sample.path_depth, config.scene->world_max_bounces);
                      if (config.scene->has_receiver_links) {
                        env_allowed &= !excludes_light_path(
                            *config.scene, config.scene->source_background_object_index,
                            surface.source_object_index, false);
                      }
                      $if(env_allowed) {
                        if (config.scene->light_contributions) {
                          const auto w = light_contribution_weights(
                              *config.scene, config.scene->source_background_object_index);
                          bs.evaluation.f += bs.evaluation.diffuse_f * (w.x - 1.f) +
                                             bs.evaluation.glossy_f * (w.y - 1.f);
                          bs.evaluation.diffuse_f *= w.x;
                          bs.evaluation.glossy_f *= w.y;
                          if (bs.evaluation.spectral_f && bs.evaluation.spectral_diffuse_f &&
                              bs.evaluation.spectral_glossy_f) {
                            *bs.evaluation.spectral_f +=
                                *bs.evaluation.spectral_diffuse_f * (w.x - 1.f) +
                                *bs.evaluation.spectral_glossy_f * (w.y - 1.f);
                            *bs.evaluation.spectral_diffuse_f *= w.x;
                            *bs.evaluation.spectral_glossy_f *= w.y;
                          }
                        }
                        const Float3 dir = normalize(bs.wi);
                        const Bool const_env =
                            Bool{config.scene->environment_emission_is_constant};
                        const Float inv_pdf = 1.0f / max(bs.evaluation.pdf, 1.0e-30f);
                        if (config.is_spectral()) {
                          const auto &spec = sample.spectrum();
                          const auto eval_spec = sample.spectrum_from_eval(
                              bs.evaluation.spectral_f.value_or(spec.zero()));
                          auto weighted_spec = eval_spec * inv_pdf;
                          if (config.scene->environment_emission_is_constant) {
                            weighted_spec *= sample.spectrum_from_eval(
                                undistributed_env_light->evaluate_constant_emission_spectral(
                                    sample));
                          }
                          $if(any_nonzero(weighted_spec)) {
                            const auto deferred_spec =
                                config.scene->environment_emission_is_constant
                                    ? spec.one()
                                    : spec.zero();
                            env_transport.accept(
                                bs.evaluation, weighted_spec, deferred_spec, dir, -dir,
                                Bool{true},
                                UInt{config.scene->source_background_object_index},
                                UInt{config.scene->light_count},
                                config.scene->background_shader_flags, const_env, &sample);
                            env_transport.light_terminate_sample =
                                sample.continuation_terminate_sample();
                          };
                        } else {
                          auto weighted_rgb = bs.evaluation.f * inv_pdf;
                          if (config.scene->environment_emission_is_constant) {
                            weighted_rgb *=
                                undistributed_env_light->evaluate_constant_emission(sample);
                          }
                          $if(any(weighted_rgb != 0.0f)) {
                            const auto deferred_rgb =
                                config.scene->environment_emission_is_constant
                                    ? make_float3(1.0f)
                                    : make_float3(0.0f);
                            env_transport.accept(
                                bs.evaluation, weighted_rgb, deferred_rgb, dir, -dir,
                                Bool{true},
                                UInt{config.scene->source_background_object_index},
                                UInt{config.scene->light_count},
                                config.scene->background_shader_flags, const_env);
                            env_transport.light_terminate_sample =
                                sample.continuation_terminate_sample();
                          };
                        }
                      };
                    };
                    material();

                    std::optional<DirectLightTransportPreparation> env_prep;
                    if (environment) {
                      env_prep = undistributed_env_transport->prepare(lighting, *environment);
                    }
                    if (selection) {
                      step_continues = commit_transparent_continuation(lighting, *native, *selection);
                    }
                    if (env_prep.has_value()) {
                      env_prep->valid &= !step_continues;
                    }
                    shading.populated_surface.reset();
                    const auto visibility = [&] {
                      direct.transport->emit(bounce, *prep, cut_policy);
                    };
                    const auto environment_visibility = [&] {
                      undistributed_env_transport->emit(bounce, *env_prep, cut_policy);
                    };
                    // Transparent and portal continuation still need the closure
                    // pool. Only the two independent shadow segments can fork.
                    if (defer_direct_light && env_prep && is_coro &&
                        config.parallel_surface_tasks) {
                      $if(prep->valid & env_prep->valid) {
                        await_surface_tasks(cut_policy, {},
                                            "environment_visibility", environment_visibility,
                                            visibility);
                      }
                      $else {
                        $if(prep->valid) { visibility(); };
                        $if(env_prep->valid) { environment_visibility(); };
                      };
                    } else if (defer_direct_light && env_prep) {
                      await_surface_tasks(cut_policy, inline_surface_tasks,
                                          "environment_visibility", environment_visibility,
                                          visibility);
                    } else {
                      if (defer_direct_light) { visibility(); }
                      if (env_prep) { environment_visibility(); }
                    }
                  }, &step_continues);
                };
              }
            };
          };

          if (forward_light) {
            $if(!event.terminated & event.analytic_light) {
              Bool done = false;
              PrimaryProgram::emit_with_vt_retry(
                  sample,
                  [&]() noexcept {
                    maybe_suspend(is_coro, path_transition::shade_light_forward);
                  },
                  [&]() noexcept { done = forward_light->emit(event); });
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
  class DirectLightingPlugin final : public BuiltinPlugin<DirectLightingIntegratorInstance> {
  public:
    [[nodiscard]] IntegratorSupport support() const noexcept override {
      return {.spectral = true, .denoising_guides = true};
    }
  };
  return std::make_shared<DirectLightingPlugin>();
}

} // namespace psycles::render::detail
