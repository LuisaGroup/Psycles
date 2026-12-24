#include <psycles/luisa/device_execution.h>
#include "../render/lights/light_links.h"
#include "../render/lights/light_visibility.h"
#include <psycles/luisa/cycles_noise.h>
#include <psycles/luisa/cycles_sample_mapping.h>
#include "../render/schedule/builder.h"
#include "path_kernel_volume_boundary.h"
#include "../render/passes/sppm/pass.h"
#include "../render/transport/caustics/manifold.h"
#include "../render/schedule/coro/coro_transitions.h"
#include "path_kernel_cycles_svm_surface_scatter.h"
#include "path_kernel_direct_light_task.h"
#include "path_kernel_direct_light_trace.h"
#include "../render/film/film_accumulator.h"
#include "../render/transport/scene_traversal.h"
#include "../render/schedule/queues/surface_buckets.h"
#include "../render/schedule/queues/surface_queue.h"
#include "../render/schedule/transitions.h"
#include "../render/shaders/context/surface.h"
#include "../render/schedule/memory/ooc/accel_cache.h"
#include "../render/schedule/memory/ooc/instance_partition_cache.h"
#include "../render/schedule/memory/vt/cache.h"

#include <psycles/luisa/cycles_closure.h>
#include <psycles/luisa/cycles_svm.h>
#include <psycles/luisa/cycles_volume_boundary.h>
#include <psycles/sampling/light_distribution.h>
#include "../render/math/fast_u32_div.h"
#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/core/logging.h>
#include <luisa/dsl/coro_func.h>

namespace psycles::luisa_backend::detail {

// Shadow-linked lamps need a BSDF connection with their own visibility
// test. Unlinked lights retain the normal continuation and NEE paths.
static void prepare_linked_direction(DirectLightingContext &lighting,
                                     PathBounceRandomState &random,
                                     Bool has_continuous_lobe,
                                     const Float3 *override_bsdf_xi = nullptr) noexcept {
  auto &sample = lighting.bounce.sample;
  const auto &config = sample.invocation.config;
  const auto &scene = *config.scene;
  auto &linked = lighting.linked
      ? *lighting.linked
      : lighting.linked.emplace(config.spectrum.get(),
                                scene.has_dispersive_materials);
  linked.active = false;
  linked.sample_bsdf = false;
  linked.candidate_probability = 1.0f;
  linked.keep_probability = 1.0f;
  linked.valid = false;
  linked.use_delta = false;
  const auto &selected = random.selected_light;
  using Emitter = sampling::LightDistributionEmitterKind;
  if (scene.light_count != 0u) {
    $if(selected.kind == static_cast<unsigned>(Emitter::analytic_light)) {
      const Var<LightGpu> light = scene.light_buffer->read(selected.index);
      const auto separate = uses_linked_shadows(scene, light.cycles_object_index);
      linked.active = separate & ((light.flags & light_flag_use_mis) != 0u);
      if (config.caustics_active()) {
        linked.active &= (light.flags & light_flag_caustics) == 0u;
      }
    };
  }
  if (scene.has_shadow_links && scene.environment_in_light_distribution &&
      (scene.cycles_background_shader_flags & cycles_svm::shader_use_mis) != 0u) {
    $if(selected.kind == static_cast<unsigned>(Emitter::environment)) {
      linked.active = uses_linked_shadows(scene, scene.cycles_background_object_index);
    };
  }
  $if(linked.active) {
    const auto xi = override_bsdf_xi != nullptr ? *override_bsdf_xi
                                                : sample.surface_bsdf_sample();
    const auto bs = lighting.shading.sample(
        sample.invocation, lighting.surface.surface_tag,
        lighting.surface.point, xi.z, xi.xy(),
        lighting.surface.path_surface_query);
    // A transparent skip does not start a new link. A subsurface event
    // must exit the medium before it can connect to an emitter.
    constexpr auto skip = static_cast<unsigned>(
        contract::event_transparent | contract::event_subsurface);
    linked.valid = bs.valid & (bs.evaluation.pdf > 0.0f) &
                   ((bs.evaluation.events & skip) == 0u);
    linked.scatter = bs.evaluation;
    linked.direction = bs.wi;
    // The two proposals will compete only if the sampled BSDF ray
    // reaches this emitter. Remap an independent random variate first.
    // Retain both proposals' support even for very sharp highlights.
    $if(linked.valid) {
      // Pure delta surfaces have no continuous lamp proposal.
      linked.sample_bsdf = true;
      $if(has_continuous_lobe) {
        // Favor sharp lobes above the cosine hemisphere reference density.
        // Keep at least 1/8 for the independently sampled light direction.
        const Float u = random.light_sample.x;
        const Float p = 0.5f + 0.375f *
            (bs.evaluation.pdf / (bs.evaluation.pdf + cycles_sample_mapping::inverse_pi));
        linked.sample_bsdf = u < p;
        linked.candidate_probability = select(1.f - p, p, linked.sample_bsdf);
        random.light_sample.x = select((u - p) / (1.f - p), u / p, linked.sample_bsdf);
      };
    };
  };
}

DirectLightTransportState emit_direct_light_nee(
    DirectLightingContext &lighting, const PathBounceRandomStage &bounce_random,
    std::span<const std::unique_ptr<DirectLightingComponent>> direct_lighting,
    const DirectLightTransportStage *direct_light_transport,
    const CausticsTaskEvaluator *caustics_evaluator,
    const DirectLightTraceRecorder *direct_light_trace,
    MegakernelStageProfileState *prof, bool allow_caustics) noexcept {
  auto &bounce = lighting.bounce;
  auto &sample = bounce.sample;
  const auto &config = sample.invocation.config;
  auto transport = DirectLightTransportState::empty(config.spectrum.get());
  if (direct_light_transport == nullptr) {
    return transport;
  }
  if (prof != nullptr) {
    prof->enter(MegakernelStageProfileState::stage_nee_light_and_bsdf_eval);
  }
  const auto has_evaluable_bsdf =
      (lighting.shading.cycles_surface_runtime_flags &
       cycles_closure::runtime_bsdf_has_eval) != 0u;
  Bool sample_lighting = has_evaluable_bsdf;
  if (config.scene->has_shadow_links) {
    sample_lighting |= (lighting.shading.cycles_surface_runtime_flags &
                        cycles_closure::runtime_bsdf) != 0u;
  }
  const bool use_nee_ris = config.nee_ris_table.enabled() &&
                           !config.caustics_active() &&
                           !config.path_trace_enabled;
  bounce_random.with_active_state(
      sample, sample_lighting, [&](PathBounceRandomState &random) {
        bounce.random_state = &random;
        if (!config.path_trace_enabled && lighting.shading.populated_surface) {
          const auto guard =
              lighting.shading.populated_surface->opaque_upper_hemisphere();
          lighting.opaque_upper_hemisphere_only = guard.valid;
          lighting.opaque_upper_hemisphere_normal = guard.normal;
        }
        auto direct_light = DirectLightSampleState::empty(config.spectrum.get());
        std::vector<std::unique_ptr<DirectLightProvider>> light_providers;
        light_providers.reserve(direct_lighting.size());
        for (const auto &component : direct_lighting) {
          light_providers.emplace_back(
              component->make_light_provider(lighting, direct_light));
        }
        const auto run_single_candidate = [&](DirectLightTransportState &cand_transport,
                                              bool count_shadow_bump,
                                              Float *out_ris_y = nullptr) noexcept {
        for (const auto &provider : light_providers) {
          provider->sample();
        }
        // Keep the original proposal density. Sampling an unlinked receiver
        // has zero contribution, even for the caustic path below.
        if (config.scene->has_receiver_links) {
          direct_light.valid &= !excludes_light_path(
              *config.scene, direct_light.light_object,
              lighting.surface.cycles_object_index, false);
        }
        if (lighting.linked) {
          direct_light.valid &= has_evaluable_bsdf | lighting.linked->use_delta;
        }
        if (config.scene->has_shadow_links) {
          // Shadow-only exclusions can expose a light the ordinary BSDF ray
          // cannot reach. Use the linked NEE estimator for competing paths.
          direct_light.apply_mis &= !uses_linked_shadows(
              *config.scene, direct_light.light_object);
        }

        Bool cand_photon_conn = false;
        Float cand_shadow_mis = 1.0f;
        if (allow_caustics && config.photon_map) {
          if (config.sppm.environment_only) {
            cand_photon_conn = direct_light.valid &
                (direct_light.emitter_kind == static_cast<unsigned>(
                    sampling::LightDistributionEmitterKind::environment));
          } else {
            $if(direct_light.valid &
                (direct_light.emitter_kind == static_cast<unsigned>(
                    sampling::LightDistributionEmitterKind::analytic_light))) {
              const auto l = config.scene->light_buffer->read(direct_light.emitter_index);
              cand_photon_conn =
                  (l.flags & (light_flag_caustics | light_flag_caustics_shadow)) != 0u;
            };
          }
          // A light sample on an interface following a visible point is
          // covered by the same light-side estimator as a forward escape.
          $if(cand_photon_conn) {
            const auto parent = (sample.path_flags &
                                 (cycles_path_state::flag_caustic_receiver_parent |
                                  cycles_path_state::flag_caustic_caster_chain)) != 0u;
            const auto flags = lighting.surface.cycles_object_flags
                ? *lighting.surface.cycles_object_flags
                : config.scene->cycles_svm->objects->object_flag_buffer
                      ->read(lighting.surface.cycles_object_index);
            const auto caster = (flags & unsigned(
                compiler::cycles_svm::SD_OBJECT_CAUSTICS_CASTER)) != 0u;
            // Retain diffuse contributions on mixed materials.
            $if(parent & caster) {
              direct_light.shader_flags |= cycles_svm::shader_exclude_glossy |
                                           cycles_svm::shader_exclude_transmit;
              if (lighting.linked) {
                direct_light.valid &= !lighting.linked->use_delta;
              }
            };
          };
          if (out_ris_y == nullptr) {
            cand_transport.photon_connection = cand_photon_conn;
          }
        }
        if (!use_nee_ris && allow_caustics && config.caustics_active()) {
          $if(direct_light.valid &
              (direct_light.emitter_kind ==
               static_cast<std::uint32_t>(
                   sampling::LightDistributionEmitterKind::analytic_light))) {
            const Var<LightGpu> caustic_light =
                config.scene->light_buffer->read(direct_light.emitter_index);
            const auto is_caustic_light =
                (caustic_light.flags & light_flag_caustics) != 0u;
            const auto surface_object_flags =
                lighting.surface.cycles_object_flags
                    ? *lighting.surface.cycles_object_flags
                    : config.scene->cycles_svm->objects->object_flag_buffer
                          ->read(lighting.surface.cycles_object_index);
            const auto on_caster =
                (surface_object_flags &
                 static_cast<std::uint32_t>(
                     compiler::cycles_svm::SD_OBJECT_CAUSTICS_CASTER)) != 0u;
            const auto on_receiver =
                ((surface_object_flags &
                  static_cast<std::uint32_t>(
                      compiler::cycles_svm::SD_OBJECT_CAUSTICS_RECEIVER)) !=
                 0u) &
                !lighting.surface.is_curve;
            const auto in_caster_chain =
                (sample.path_flags &
                 cycles_path_state::flag_caustic_caster_chain) != 0u;
            const auto from_receiver_parent =
                (sample.path_flags &
                 cycles_path_state::flag_caustic_receiver_parent) != 0u;
            const auto sms_eligible =
                (config.caustics_is_sms() &&
                 lighting.shading.populated_surface)
                    ? lighting.shading.populated_surface
                          ->has_sms_eligible_closure()
                    : Bool{false};
            const auto suppress_nee =
                is_caustic_light & on_caster &
                (config.caustics_is_sms()
                     ? ((in_caster_chain | from_receiver_parent) & sms_eligible)
                     : in_caster_chain);
            $if(suppress_nee) { direct_light.valid = false; };
            const auto emit_caustic =
                on_receiver & is_caustic_light & direct_light.valid &
                !(on_caster & in_caster_chain) &
                (sample.path_depth < sample.invocation.parameters.max_bounces);
            $if(emit_caustic) {
              Var<CausticTaskCall> caustic_task{};
              caustic_task.path_throughput =
                  config.is_xyz3()
                      ? make_float4(sample.throughput.vec3(),
                                    sample.hero_caustic_factor())
                      : sample.throughput.chunk_at(0u);
              caustic_task.light_shader =
                  (config.is_spectral() &&
                   direct_light.spectral_light_shader.has_value())
                      ? direct_light.spectral_light_shader->chunk_at(0u)
                      : make_float4(direct_light.light_shader, 0.0f);
              caustic_task.receiver_p = lighting.surface.hit_position;
              caustic_task.ray_time = lighting.surface.point.time;
              caustic_task.receiver_wi = lighting.surface.point.incoming;
              caustic_task.ray_dP = lighting.surface.differential_radius;
              caustic_task.receiver_ng = lighting.surface.geometric_normal;
              caustic_task.ray_dD = sample.ray_dD;
              caustic_task.light_p = direct_light.target_position;
              caustic_task.light_dir = direct_light.direction;
              const auto cos_l =
                  abs(dot(direct_light.direction, direct_light.light_normal));
              const auto dist_sq =
                  max(direct_light.distance * direct_light.distance, 1.0e-20f);
              caustic_task.light_area_pdf = select(
                  direct_light.pdf * cos_l / dist_sq, direct_light.pdf,
                  direct_light.distant);
              caustic_task.light_normal = direct_light.light_normal;
              caustic_task.light_distance = direct_light.distance;
              caustic_task.path_diffuse_weight = sample.path_diffuse_weight;
              caustic_task.path_glossy_weight = sample.path_glossy_weight;
              caustic_task.receiver_bary = lighting.surface.point.barycentric;
              caustic_task.light_uv = direct_light.light_uv;
              caustic_task.receiver_inst = lighting.surface.point.instance_id;
              caustic_task.receiver_prim = lighting.surface.point.primitive_id;
              caustic_task.receiver_cycles_object =
                  lighting.surface.cycles_object_index;
              caustic_task.receiver_cycles_shader =
                  lighting.surface.cycles_surface_shader;
              caustic_task.light_index = direct_light.emitter_index;
              caustic_task.light_cycles_object = direct_light.light_object;
              caustic_task.light_shader_flags = direct_light.shader_flags;
              caustic_task.light_constant_shader =
                  direct_light.constant_light_shader.cast<luisa::uint>();
              caustic_task.pixel = sample.invocation.pixel;
              caustic_task.path_depth = sample.path_depth;
              caustic_task.path_flags = sample.path_flags;
              caustic_task.path_visibility = sample.cycles_path_visibility;
              caustic_task.diffuse_depth = sample.diffuse_depth;
              caustic_task.glossy_depth = sample.glossy_depth;
              caustic_task.transmission_depth = sample.transmission_depth;
              caustic_task.transparent_depth = sample.transparent_depth;
              caustic_task.portal_depth = sample.portal_depth;
              caustic_task.sample_index = sample.sample_index;
              caustic_task.rng_hash = sample.rng_hash;
              caustic_task.rng_offset = sample.cycles_rng_offset;
              caustic_task.u_lambda =
                  (config.is_spectral() &&
                   sample.spectrum_state.u_lambda.has_value())
                      ? *sample.spectrum_state.u_lambda
                      : Float{0.0f};
              const SampledSpectrum *ext_tp =
                  config.is_spectral() ? &sample.throughput : nullptr;
              const SampledSpectrum *ext_ls =
                  (config.is_spectral() &&
                   direct_light.spectral_light_shader.has_value())
                      ? &*direct_light.spectral_light_shader
                      : nullptr;
              if (config.caustics_task_sink) {
                config.caustics_task_sink->emit(
                    caustic_task,
                    sample.invocation.parameters.wavefront_frame_capacity,
                    ext_tp, ext_ls);
              } else if (caustics_evaluator != nullptr) {
                if (sample.vt_miss_page != nullptr) {
                  LUISA_ERROR_WITH_LOCATION(
                      "inline MNEE/SMS caustics do not support strict "
                      "VirtualTextureCache replay; use the staged caustics "
                      "queue");
                }
                caustics_evaluator->evaluate_and_accumulate_sample(
                    sample, caustic_task, sample.invocation.parameters, ext_tp,
                    ext_ls);
              }
            };
          };
        }

        auto evaluation = SurfaceEvaluation::zero(
            config.spectrum.get(),
            config.scene && config.scene->has_dispersive_materials);
        const auto eval_active =
            !config.path_trace_enabled
                ? (direct_light.valid &
                   !(lighting.opaque_upper_hemisphere_only &
                     (dot(direct_light.direction,
                          lighting.opaque_upper_hemisphere_normal) < 0.0f)))
                : direct_light.valid;
        $if(eval_active) {
          if (prof != nullptr) {
            prof->bump(MegakernelStageProfileState::count_nee_evals);
          }
          const auto evaluate_continuous = [&] {
            evaluation = lighting.shading.evaluate_light(
                sample.invocation, lighting.surface.surface_tag,
                lighting.surface.point, direct_light.direction,
                lighting.surface.path_surface_query, direct_light.shader_flags);
          };
          if (lighting.linked) {
            $if(lighting.linked->use_delta) {
              // Delta events have probability mass only in the sampled
              // direction. A directional BSDF evaluation would return zero.
              namespace path = cycles_path_state;
              const auto &picked = lighting.linked->scatter;
              const auto transmits =
                  (picked.events & static_cast<unsigned>(contract::event_transmission)) != 0u;
              const UInt visibility = path::visibility_glossy |
                  select(0u, path::visibility_transmit, transmits);
              const UInt flags = select(path::flag_reflect, 0u, transmits);
              $if(cycles_light_shader_visible(direct_light.shader_flags, visibility, flags)) {
                evaluation = picked;
              };
            }
            $else { evaluate_continuous(); };
          } else {
            evaluate_continuous();
          }
          if (config.scene->light_contributions) {
            const auto w = light_contribution_weights(*config.scene, direct_light.light_object);
            evaluation.f += evaluation.diffuse_f * (w.x - 1.f) +
                            evaluation.glossy_f * (w.y - 1.f);
            evaluation.diffuse_f *= w.x;
            evaluation.glossy_f *= w.y;
            if (evaluation.spectral_f && evaluation.spectral_diffuse_f &&
                evaluation.spectral_glossy_f) {
              *evaluation.spectral_f += *evaluation.spectral_diffuse_f * (w.x - 1.f) +
                                        *evaluation.spectral_glossy_f * (w.y - 1.f);
              *evaluation.spectral_diffuse_f *= w.x;
              *evaluation.spectral_glossy_f *= w.y;
            }
          }
        };
        $if(eval_active) {
          if (lighting.linked) {
            $if(lighting.linked->active) {
              // Both densities are in solid angle conditional on the
              // selected emitter. The light PDF already includes selection.
              const auto delta = lighting.linked->use_delta;
              const auto lamp_pdf = select(direct_light.pdf, 0.0f, delta);
              const auto bsdf_pdf = select(evaluation.pdf, lighting.linked->scatter.pdf, delta);
              direct_light.normalization_pdf = lighting.linked->keep_probability *
                  (lamp_pdf + random.selected_light.selection_pdf * bsdf_pdf);
            };
          }
          const auto cycles_mis_weight =
              config.light_transport.nee_light_weight(
                  direct_light.pdf,
                  sample.mis_pdf(evaluation.pdf,
                                 evaluation.spectral_lane_pdf));
          Float mis_weight = select(1.0f, cycles_mis_weight, direct_light.apply_mis);
          if (direct_light_trace != nullptr) {
            direct_light_trace->record_evaluation(
                bounce, {.distance = direct_light.distance,
                         .bsdf_pdf = evaluation.pdf,
                         .mis_weight = mis_weight,
                         .bsdf = evaluation.f,
                         .diffuse = evaluation.diffuse_f,
                         .glossy = evaluation.glossy_f});
          }
          if (config.scene->needs_shadow_mis()) {
            // Ordinary cutouts and volume boundaries retain MIS. Delay it
            // until we know whether this connection has a forward proposal.
            // Never divide by the weight after roulette or underflow.
            cand_shadow_mis = mis_weight;
            if (out_ris_y == nullptr) {
              cand_transport.shadow_mis_weight = cand_shadow_mis;
            }
            mis_weight = 1.f;
          }
          Float ris_w_norm = 0.0f;
          Bool ris_cand_valid = false;
          if (config.is_spectral()) {
            const auto &spec = sample.spectrum();
            const auto eval_spec = sample.spectrum_from_eval(
                evaluation.spectral_f.value_or(spec.zero()));
            const auto rad_spec =
                direct_light.spectral_radiometric_weight.value_or(spec.one());
            const auto shader_spec =
                direct_light.spectral_light_shader.value_or(spec.zero());
            const auto constant_emission_factor_spec = spec_select(
                spec.one(), shader_spec, direct_light.constant_light_shader);
            const auto weighted_bsdf_spec =
                eval_spec * rad_spec * constant_emission_factor_spec *
                (mis_weight / direct_light.normalization_pdf);
            const auto trace_w =
                weighted_bsdf_spec.is_vec3()
                    ? weighted_bsdf_spec.vec3()
                    : (weighted_bsdf_spec.is_scalar()
                           ? make_float3(weighted_bsdf_spec.scalar())
                           : weighted_bsdf_spec.chunk_at(0u).xyz());
            if (direct_light_trace != nullptr) {
              direct_light_trace->record_weighted_bsdf(bounce, trace_w);
            }
            $if(any_nonzero(weighted_bsdf_spec)) {
              if (out_ris_y != nullptr) {
                ris_cand_valid = true;
                for (std::uint32_t k = 0u; k < weighted_bsdf_spec.dim(); ++k) {
                  ris_w_norm += abs(weighted_bsdf_spec.lane(k));
                }
              } else {
                if (count_shadow_bump && prof != nullptr) {
                  prof->bump(MegakernelStageProfileState::count_shadow_traces);
                }
                const auto deferred_light_shader_spec =
                    spec_select(shader_spec, spec.one(),
                                direct_light.constant_light_shader);
                cand_transport.accept(
                    evaluation, weighted_bsdf_spec, deferred_light_shader_spec,
                    direct_light.direction, direct_light.target_position,
                    direct_light.distant, direct_light.light_object,
                    direct_light.light_primitive, direct_light.shader_flags,
                    direct_light.constant_light_shader, &sample);
                cand_transport.light_terminate_sample = random.light_terminate_sample;
              }
            };
          } else {
            const auto constant_emission_factor =
                select(make_float3(1.0f), direct_light.light_shader,
                       direct_light.constant_light_shader);
            const auto weighted_bsdf =
                evaluation.f * direct_light.radiometric_weight *
                constant_emission_factor *
                (mis_weight / direct_light.normalization_pdf);
            if (direct_light_trace != nullptr) {
              direct_light_trace->record_weighted_bsdf(bounce, weighted_bsdf);
            }
            $if(any(weighted_bsdf != 0.0f)) {
              if (out_ris_y != nullptr) {
                ris_cand_valid = true;
                ris_w_norm = abs(weighted_bsdf.x) + abs(weighted_bsdf.y) + abs(weighted_bsdf.z);
              } else {
                if (count_shadow_bump && prof != nullptr) {
                  prof->bump(MegakernelStageProfileState::count_shadow_traces);
                }
                const auto deferred_light_shader =
                    select(direct_light.light_shader, make_float3(1.0f),
                           direct_light.constant_light_shader);
                cand_transport.accept(
                    evaluation, weighted_bsdf, deferred_light_shader,
                    direct_light.direction, direct_light.target_position,
                    direct_light.distant, direct_light.light_object,
                    direct_light.light_primitive, direct_light.shader_flags,
                    direct_light.constant_light_shader);
                cand_transport.light_terminate_sample = random.light_terminate_sample;
              }
            };
          }
          if (out_ris_y != nullptr) {
            const Float eff_mis =
                config.scene->needs_shadow_mis()
                    ? max(cand_shadow_mis, 1.0e-4f)
                    : Float{1.0f};
            Float nonconst_scale = 1.0f;
            $if(ris_cand_valid & !direct_light.constant_light_shader) {
              $if(direct_light.emitter_kind ==
                  static_cast<std::uint32_t>(
                      sampling::LightDistributionEmitterKind::environment)) {
                Float env_flux = 1.0f;
                if (config.scene->light_tree_emitter_count > 0u) {
                  const auto dist_idx = min(
                      random.selected_light.emitter_id,
                      std::max(config.scene->light_distribution_count, 1u) - 1u);
                  const auto map_idx =
                      config.scene->light_tree_emitter_mapping_buffer->read(dist_idx).x;
                  const auto emitter =
                      config.scene->light_tree_emitter_buffer->read(map_idx);
                  env_flux = 4.0f * max(emitter.bounds_min_energy.w, 1.0e-4f);
                } else {
                  env_flux = 4.0f * cycles_sample_mapping::pi *
                             std::max(config.scene->background_map_weight +
                                          config.scene->background_guided_sun_weight,
                                      0.25f);
                }
                nonconst_scale =
                    (direct_light.normalization_pdf /
                     max(random.selected_light.selection_pdf, 1.0e-20f)) *
                    env_flux;
              }
              $elif(direct_light.emitter_kind ==
                    static_cast<std::uint32_t>(
                        sampling::LightDistributionEmitterKind::emissive_triangle)) {
                if (config.scene->light_tree_emitter_count > 0u &&
                    config.scene->light_tree_node_count > 0u &&
                    config.scene->emissive_triangle_count > 0u) {
                  const auto dist_idx = min(
                      random.selected_light.emitter_id,
                      std::max(config.scene->light_distribution_count, 1u) - 1u);
                  const auto top =
                      config.scene->light_tree_emitter_mapping_buffer->read(dist_idx);
                  const auto top_emit =
                      config.scene->light_tree_emitter_buffer->read(top.x);
                  const auto top_kind =
                      (top_emit.identity.y & light_tree_emitter_kind_mask) >>
                      light_tree_emitter_kind_shift;
                  const auto tri_idx = min(
                      direct_light.emitter_index,
                      std::max(config.scene->emissive_triangle_count, 1u) - 1u);
                  Float tri_energy = top_emit.bounds_min_energy.w;
                  $if(top_kind == static_cast<std::uint32_t>(
                                      LightTreeEmitterKind::mesh_instance)) {
                    const auto local =
                        config.scene->light_tree_triangle_emitter_mapping_buffer
                            ->read(tri_idx);
                    const auto local_emit =
                        config.scene->light_tree_emitter_buffer->read(local.x);
                    const auto root_node =
                        config.scene->light_tree_node_buffer->read(
                            top_emit.identity.z);
                    tri_energy = local_emit.bounds_min_energy.w *
                                 (top_emit.bounds_min_energy.w /
                                  max(root_node.bounds_min_energy.w, 1.0e-20f));
                  };
                  Float inv_area = 1.0f;
                  if (config.scene->emissive_triangle_geometry_buffer.has_value()) {
                    const auto geom =
                        (*config.scene->emissive_triangle_geometry_buffer)
                            ->read(tri_idx);
                    inv_area = 1.0f / max(as<float>(geom.p0_area.w), 1.0e-20f);
                  } else {
                    inv_area =
                        (direct_light.normalization_pdf /
                         max(random.selected_light.selection_pdf, 1.0e-20f)) *
                        (max(abs(dot(direct_light.direction,
                                     direct_light.light_normal)),
                             1.0e-3f) /
                         max(direct_light.distance * direct_light.distance,
                             1.0e-8f));
                  }
                  nonconst_scale = clamp(tri_energy * inv_area, 1.0e-3f, 1.0e6f);
                }
              };
            };
            *out_ris_y = select(
                0.0f, max(ris_w_norm * eff_mis * nonconst_scale, 1.0e-30f),
                ris_cand_valid & (ris_w_norm > 0.0f));
          }
        };
        };

        const auto run_baseline_single = [&]() noexcept {
          if (config.use_light_tree) {
            random.selected_light = config.light_tree.surface_sample(
                random.light_sample.z, lighting.surface.hit_position,
                lighting.shading.shading_normal, 0.0f,
                (lighting.shading.cycles_surface_runtime_flags &
                 cycles_closure::runtime_bsdf_has_transmission) != 0u);
          }
          if (config.scene->has_shadow_links) {
            prepare_linked_direction(lighting, random, has_evaluable_bsdf);
          }
          run_single_candidate(transport, true);
        };
        const auto run_streaming_ris = [&](const UInt &tile_m) noexcept {
          const auto base_light_sample = random.light_sample;
          const auto base_selected_light = random.selected_light;
          const auto base_terminate = random.light_terminate_sample;
          const auto has_transmissive =
              (lighting.shading.cycles_surface_runtime_flags &
               cycles_closure::runtime_bsdf_has_transmission) != 0u;
          const UInt m = luisa::compute::clamp(tile_m, 2u, 64u);
          const Float mf = m.cast<float>();
          const Float inv_m = 1.0f / mf;
          Float3 win_light_sample = base_light_sample;
          Bool win_is_zero = true;
          Float3 win_xi_linked = make_float3(0.0f);
          Float y_sum = 0.0f;
          Float win_y = 0.0f;
          Float ess_scale = 0.0f;
          Float ess_s1 = 0.0f;
          Float ess_s2 = 0.0f;
          Bool has_win = false;

          $for(ris_i, m) {
            Float3 cand_light_sample = base_light_sample;
            $if(ris_i == 0u) {
              cand_light_sample = base_light_sample;
              random.light_sample = base_light_sample;
              if (!config.use_light_tree) {
                random.selected_light = base_selected_light;
              }
            }
            $else {
              const auto u_raw = base_light_sample.z +
                                 ris_i.cast<float>() * inv_m;
              const auto uz = min(u_raw - floor(u_raw), 0.99999994f);
              const UInt ris_key = sample.cycles_rng_offset * 977u + ris_i * 2u;
              const auto hx = cycles_noise::hash_uint3(
                  sample.rng_hash, sample.sample_index, ris_key);
              const auto hy = cycles_noise::hash_uint3(
                  sample.rng_hash, sample.sample_index, ris_key + 1u);
              const auto ux = (hx >> 8u).cast<float>() * 0x1p-24f;
              const auto uy = (hy >> 8u).cast<float>() * 0x1p-24f;
              cand_light_sample = make_float3(ux, uy, uz);
              random.light_sample = cand_light_sample;
              if (!config.use_light_tree) {
                random.selected_light = config.light_distribution_sample(uz);
              }
            };
            if (config.use_light_tree) {
              random.selected_light = config.light_tree.surface_sample(
                  random.light_sample.z, lighting.surface.hit_position,
                  lighting.shading.shading_normal, 0.0f, has_transmissive);
            }
            Float3 xi_linked = make_float3(0.0f);
            if (config.scene->has_shadow_links) {
              const UInt lkey = sample.cycles_rng_offset * 977u + 300u + ris_i * 3u;
              const auto lx = (cycles_noise::hash_uint3(sample.rng_hash, sample.sample_index, lkey) >> 8u).cast<float>() * 0x1p-24f;
              const auto ly = (cycles_noise::hash_uint3(sample.rng_hash, sample.sample_index, lkey + 1u) >> 8u).cast<float>() * 0x1p-24f;
              const auto lz = (cycles_noise::hash_uint3(sample.rng_hash, sample.sample_index, lkey + 2u) >> 8u).cast<float>() * 0x1p-24f;
              xi_linked = make_float3(lx, ly, lz);
              prepare_linked_direction(lighting, random, has_evaluable_bsdf, &xi_linked);
            }
            direct_light = DirectLightSampleState::empty(config.spectrum.get());
            Float cand_y = 0.0f;
            run_single_candidate(transport, false, &cand_y);

            const auto h_coin = cycles_noise::hash_uint3(
                sample.rng_hash, sample.sample_index,
                sample.cycles_rng_offset * 977u + 900u + ris_i);
            const auto u_coin = (h_coin >> 8u).cast<float>() * 0x1p-24f;
            y_sum += cand_y;
            $if(cand_y > 0.0f) {
              $if(cand_y > ess_scale) {
                const auto r = select(0.0f, ess_scale / cand_y, ess_scale > 0.0f);
                ess_s1 = ess_s1 * r + 1.0f;
                ess_s2 = ess_s2 * (r * r) + 1.0f;
                ess_scale = cand_y;
              }
              $else {
                const auto r = cand_y / ess_scale;
                ess_s1 += r;
                ess_s2 += r * r;
              };
              $if(!has_win | (u_coin * y_sum < cand_y)) {
                has_win = true;
                win_y = cand_y;
                win_light_sample = cand_light_sample;
                win_is_zero = (ris_i == 0u);
                if (config.scene->has_shadow_links) {
                  win_xi_linked = xi_linked;
                }
              };
            };
          };

          $if(has_win & (win_y > 0.0f) & (y_sum > 0.0f)) {
            random.light_sample = win_light_sample;
            if (config.use_light_tree) {
              random.selected_light = config.light_tree.surface_sample(
                  random.light_sample.z, lighting.surface.hit_position,
                  lighting.shading.shading_normal, 0.0f, has_transmissive);
            } else {
              $if(win_is_zero) {
                random.selected_light = base_selected_light;
              }
              $else {
                random.selected_light =
                    config.light_distribution_sample(win_light_sample.z);
              };
            }
            if (config.scene->has_shadow_links) {
              prepare_linked_direction(lighting, random, has_evaluable_bsdf, &win_xi_linked);
            }
            direct_light = DirectLightSampleState::empty(config.spectrum.get());
            run_single_candidate(transport, true, nullptr);
            $if(transport.valid) {
              const Float ris_weight = y_sum / (mf * win_y);
              transport.weighted_bsdf *= ris_weight;
              if (transport.spectral_weighted_bsdf.has_value()) {
                *transport.spectral_weighted_bsdf *= ris_weight;
              }
              transport.light_terminate_sample = base_terminate;
              $if(sample.invocation.parameters.nee_ris_probe_active != 0u) {
                const Float ess_norm = clamp(
                    (ess_s1 * ess_s1) * inv_m / max(ess_s2, 1.0e-30f),
                    0.0f, 1.0f);
                config.nee_ris_table.record_eval(
                    sample.invocation.full_x, sample.invocation.full_y,
                    sample.path_depth, ess_norm, sample.invocation.parameters);
              };
            };
          };
          random.light_sample = base_light_sample;
          random.selected_light = base_selected_light;
        };
        if (!use_nee_ris) {
          run_baseline_single();
        } else {
          UInt tile_m = 1u;
          $if(sample.invocation.parameters.nee_ris_max_candidates > 1u) {
            tile_m = config.nee_ris_table.read_tile_m(
                sample.invocation.full_x, sample.invocation.full_y,
                sample.path_depth, sample.invocation.parameters);
          };
          if (config.scene->has_shadow_links) {
            lighting.linked.emplace(config.spectrum.get(),
                                    config.scene->has_dispersive_materials);
            $if(!has_evaluable_bsdf | (tile_m <= 1u)) { run_baseline_single(); }
            $else { run_streaming_ris(tile_m); };
          } else {
            $if(tile_m <= 1u) { run_baseline_single(); }
            $else { run_streaming_ris(tile_m); };
          }
        }
        bounce.random_state = nullptr;
      });
  return transport;
}

} // namespace psycles::luisa_backend::detail
