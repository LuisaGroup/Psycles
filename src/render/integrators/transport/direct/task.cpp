#include "task.h"
#include "../../../lights/light_links.h"
#include "../../../schedule/builder.h"
#include "../../../sensors/film/film.h"
#include "../../../sensors/film/accumulator.h"
#include "../../../schedule/transitions.h"
#include "../../../schedule/memory/ooc/accel_cache.h"
#include "../../../schedule/memory/ooc/instance_partition_cache.h"
#include "../../../schedule/memory/vt/cache.h"
#include "../../../shaders/context/light.h"

#include <psycles/render/integrators/transport/surface/ray.h>
#include <luisa/dsl/coro_func.h>

#include <utility>

namespace psycles::render::detail {

ShadowTraceEmitter make_resident_shadow_trace(const PathSampleContext &sample,
                                              bool volume) noexcept {
  const auto &config = sample.invocation.config;
  const auto photons = volume && config.photon_map && config.sppm.volume &&
                       (config.sppm.environment_only || config.scene->has_caustics_lights ||
                        config.scene->photon_only_light_count != 0u) &&
                       config.scene->needs_shadow_mis()
      ? config.scene : nullptr;
  if (!sample.ooc_wait_resident && photons) {
    auto trace = make_fused_shadow_trace_emitter(config.intersect_shadow, config.shade_shadow_surface,
                                                static_cast<bool>(sample.vt_wait_resident), {}, {}, photons);
    if (!sample.vt_wait_resident) { return trace; }
    return [trace, wait_texture = sample.vt_wait_resident](auto &&...args) {
      Var<ShadowTraceResultCall> result;
      $loop {
        result = trace(args...);
        $if(result->vt_miss_page == vt_invalid_page) { $break; };
        wait_texture(result->vt_miss_page);
      };
      return result;
    };
  }
  if (!sample.vt_wait_resident && !sample.ooc_wait_resident) {
    return [trace = config.trace_shadow](auto &&...args) { return trace(args...); };
  }
  if (!sample.ooc_wait_resident) {
    return [trace = config.trace_shadow, wait_texture = sample.vt_wait_resident](auto &&...args) {
      Var<ShadowTraceResultCall> result;
      $loop {
        result = trace(args...);
        $if(result->vt_miss_page == vt_invalid_page) { $break; };
        wait_texture(result->vt_miss_page);
      };
      return result;
    };
  }
  return make_fused_shadow_trace_emitter(config.intersect_shadow, config.shade_shadow_surface,
                                         static_cast<bool>(sample.vt_wait_resident),
                                         sample.ooc_wait_resident, sample.vt_wait_resident, photons);
}

Float3 finalize_direct_light_sample(
    const LightSampleRouletteCallable &light_sample_roulette,
    Float3 local_unshadowed, Float3 path_throughput,
    Float light_terminate_sample, Float inverse_threshold) noexcept {
  const auto roulette_weight = light_sample_roulette(
      local_unshadowed, light_terminate_sample, inverse_threshold);
  return path_throughput * local_unshadowed * roulette_weight;
}

SampledSpectrum finalize_direct_light_sample_spectral(
    const LightSampleRouletteCallable &light_sample_roulette,
    const SampledSpectrum &local_unshadowed,
    const SampledSpectrum &path_throughput, Bool secondary_terminated,
    Float light_terminate_sample, Float inverse_threshold) noexcept {
  const auto max_val =
      max_abs_component(local_unshadowed, secondary_terminated);
  const auto roulette_weight = light_sample_roulette(
      make_float3(max_val, 0.0f, 0.0f), light_terminate_sample,
      inverse_threshold);
  return path_throughput * local_unshadowed * roulette_weight;
}

Var<ShadowTraceResultCall> DirectLightTaskEvaluator::trace(
    const Var<DirectLightTaskCall> &task,
    const Var<RenderKernelParameters> &parameters,
    const PathSampleContext *sample) const noexcept {
  Var<luisa::compute::Ray> shadow_ray = make_ray(
      task.ray_origin, task.ray_direction, task.ray_minimum, task.ray_maximum);
  const auto evaluate = [&](const auto &trace) { return trace(
      shadow_ray, task.ray_dP, task.ray_dD, task.source_object,
      task.source_primitive, task.light_object, task.light_primitive,
      parameters.transparent_max_bounces,
      parameters.shadow_storage_capacity,
      parameters.shadow_storage_block_size,
      task.shadow_throughput,
      make_shadow_shader_context(
          pack_shader_evaluation_state(integrators::transport::state::shadow_shader_state(
              task.path_depth, task.diffuse_depth.cast<unsigned>(), task.glossy_depth.cast<unsigned>(),
              task.transparent_depth.cast<unsigned>(), task.transmission_depth,
              task.portal_depth.cast<unsigned>())),
          task.ray_time, task.sample_index, task.rng_hash, task.rng_offset,
          task.volume_bounds_bounce),
      parameters); };
  return sample ? evaluate(make_resident_shadow_trace(*sample)) : evaluate(trace_shadow);
}

void DirectLightTaskEvaluator::trace_shadow_loop(
    Var<DirectLightTaskCall> &task,
    const Var<RenderKernelParameters> &parameters, Bool &active,
    Bool &visible, bool is_coro,
    const std::function<void(Expr<luisa::uint>)> &vt_wait_resident,
    DirectLightSpectrumExtension *spectral,
    const std::function<void(Expr<luisa::uint>)> &ooc_wait_resident,
    const std::function<void(Expr<luisa::uint>)> &part_wait_resident)
    const noexcept {
  luisa::compute::UInt4 part_tested_lo = luisa::compute::make_uint4(0u);
  luisa::compute::UInt4 part_tested_hi = luisa::compute::make_uint4(0u);
  Bool part_cleared = false;
  UInt2 previous_triangle = luisa::compute::make_uint2(~0u);
  $while(active) {
    maybe_suspend(is_coro, path_transition::intersect_shadow);
    const auto shadow_batch = intersect(task, parameters, previous_triangle, ooc_wait_resident);
    const auto run_shade = [&]() noexcept {
      if (vt_wait_resident) {
        $loop {
          maybe_suspend(is_coro, path_transition::shade_shadow);
          UInt vt_miss = vt_invalid_page;
          const auto step =
              shade_shadow(task, shadow_batch, parameters, &vt_miss, spectral, &previous_triangle);
          $if(vt_miss != vt_invalid_page) {
            vt_wait_resident(vt_miss);
            $continue;
          };
          active = step.continue_shadow;
          visible |= step.visible;
          $break;
        };
      } else {
        maybe_suspend(is_coro, path_transition::shade_shadow);
        const auto step =
            shade_shadow(task, shadow_batch, parameters, nullptr, spectral, &previous_triangle);
        active = step.continue_shadow;
        visible |= step.visible;
      }
    };
    const auto run_part_and_shade = [&]() noexcept {
      if (ooc_part_cache) {
        Bool part_occluded = false;
        $if(!part_cleared) {
          const auto shadow_ray = make_ray(
              task.ray_origin, task.ray_direction,
              task.ray_minimum, task.ray_maximum);
          $loop {
            const auto pstep = ooc_part_cache->emit_trace_shadow_any_step(
                shadow_ray, shadow_visibility,
                task.source_object, task.source_primitive,
                part_tested_lo, part_tested_hi, task.light_object);
            $if(pstep.occluded) {
              part_occluded = true;
              $break;
            };
            $if(pstep.miss_cell != ooc_part_invalid_id) {
              if (part_wait_resident) {
                part_wait_resident(pstep.miss_cell);
                $continue;
              } else {
                $break;
              }
            };
            $break;
          };
          part_cleared = true;
        };
        $if(part_occluded) { active = false; }
        $else { run_shade(); };
      } else {
        run_shade();
      }
    };
    // Cycles integrator_intersect_shadow terminates opaque paths here. An
    // empty, unblocked batch still needs SHADE_SHADOW for film output.
    $if(shadow_batch.blocked != 0u) { active = false; }
    $else { run_part_and_shade(); };
  };
}

void DirectLightTaskEvaluator::trace_spectral(
    Var<DirectLightTaskCall> &task, DirectLightSpectrumExtension &spectral,
    const Var<RenderKernelParameters> &parameters, Bool &visible,
    const std::function<void(Expr<luisa::uint>)> &vt_wait_resident)
    const noexcept {
  Bool active = true;
  trace_shadow_loop(task, parameters, active, visible, false, vt_wait_resident,
                    &spectral);
}

void DirectLightTaskEvaluator::trace_staged(
    Var<DirectLightTaskCall> &task,
    const Var<RenderKernelParameters> &parameters, Bool &active,
    Bool &visible,
    const std::function<void(Expr<luisa::uint>)> &vt_wait_resident,
    DirectLightSpectrumExtension *spectral,
    const std::function<void(Expr<luisa::uint>)> &ooc_wait_resident,
    const std::function<void(Expr<luisa::uint>)> &part_wait_resident)
    const noexcept {
  trace_shadow_loop(task, parameters, active, visible, true, vt_wait_resident,
                    spectral, ooc_wait_resident, part_wait_resident);
}

Bool DirectLightTaskEvaluator::shade_light_nee(
    Var<DirectLightTaskCall> &task,
    const Var<RenderKernelParameters> &parameters,
    UInt *vt_miss_page,
    DirectLightSpectrumExtension *spectral) const noexcept {
  const bool use_spectral = spectral != nullptr && is_spectral();
  Float3 evaluated_shader = task.light_shader;
  std::optional<SampledSpectrum> evaluated_spec;
  std::optional<SampledWavelengths> swl;
  if (use_spectral) {
    swl.emplace(spectrum->reconstruct_wavelengths_from_u(spectral->u_lambda,
                                                         task.path_flags));
    evaluated_spec.emplace(spectral->light_shader);
    if (light_emission) {
      *evaluated_spec = spectrum->from_eval_order(
          light_emission->evaluate_spectral(task, parameters, *spectrum, *swl,
                                            vt_miss_page),
          *swl);
    }
  } else {
    if (light_emission) {
      evaluated_shader = light_emission->evaluate(task, parameters, vt_miss_page);
    }
  }
  const auto commit_nee = [&]() noexcept {
    if (use_spectral) {
      spectral->light_shader = *evaluated_spec;
      task.light_shader = evaluated_spec->chunk_at(0u).xyz();
      const auto local_unshadowed =
          spectral->unshadowed_contribution * *evaluated_spec;
      const auto secondary_terminated =
          (task.path_flags &
           integrators::transport::state::flag_spectral_secondary_terminated) != 0u;
      const auto final_spec = finalize_direct_light_sample_spectral(
          light_sample_roulette, local_unshadowed,
          spectral->nee_path_throughput, secondary_terminated,
          task.light_terminate_sample, parameters.light_inv_rr_threshold);
      spectral->unshadowed_contribution = final_spec;
      spectral->shadow_throughput = final_spec;
      task.unshadowed_contribution = final_spec.chunk_at(0u).xyz();
      task.shadow_throughput = task.unshadowed_contribution;
      return any_nonzero(final_spec);
    }
    task.light_shader = evaluated_shader;
    const auto local_unshadowed =
        task.unshadowed_contribution * task.light_shader;
    task.unshadowed_contribution = finalize_direct_light_sample(
        light_sample_roulette, local_unshadowed, task.nee_path_throughput,
        task.light_terminate_sample, parameters.light_inv_rr_threshold);
    task.shadow_throughput = task.unshadowed_contribution;
    return any(task.unshadowed_contribution != 0.0f);
  };
  if (vt_miss_page != nullptr) {
    Bool active = false;
    $if(*vt_miss_page == vt_invalid_page) {
      active = commit_nee();
    };
    return active;
  }
  return commit_nee();
}

Var<ShadowIntersectionBatchCall> DirectLightTaskEvaluator::intersect(
    const Var<DirectLightTaskCall> &task,
    const Var<RenderKernelParameters> &parameters, Expr<luisa::uint2> previous_triangle,
    const ShadowCacheWait &wait_geometry) const noexcept {
  LUISA_ASSERT(intersect_shadow != nullptr,
               "Split shadow traversal requires an intersection component.");
  const auto ray = make_ray(task.ray_origin, task.ray_direction,
                            task.ray_minimum, task.ray_maximum);
  const auto remaining =
      parameters.transparent_max_bounces -
      min(task.transparent_depth.cast<unsigned>(), parameters.transparent_max_bounces);
  if (wait_geometry) {
    return intersect_shadow->collect_paged(ray, task.source_object, task.source_primitive,
                                           task.light_object, task.light_primitive,
                                           previous_triangle, remaining, wait_geometry);
  }
  return intersect_shadow->collect(
      ray, task.source_object, task.source_primitive, task.light_object,
      task.light_primitive, previous_triangle, remaining, parameters.shadow_storage_capacity,
      parameters.shadow_storage_block_size);
}

DirectLightShadowStep DirectLightTaskEvaluator::shade_shadow(
    Var<DirectLightTaskCall> &task,
    const Var<ShadowIntersectionBatchCall> &shadow_batch,
    const Var<RenderKernelParameters> &parameters,
    UInt *vt_miss_page,
    DirectLightSpectrumExtension *spectral, UInt2 *previous_triangle) const noexcept {
  const bool use_spectral = spectral != nullptr && is_spectral();
  Bool continue_shadow = false;
  Bool visible = false;
  Bool vt_missed = false;

  $if(shadow_batch.blocked == 0u) {
    auto ordered_batch = def(shadow_batch);
    sort_shadow_intersection_batch(ordered_batch);
    Bool carries_light = true;
    Float last_distance = task.ray_minimum;
    const auto ray = make_ray(task.ray_origin, task.ray_direction,
                              task.ray_minimum, task.ray_maximum);
    auto context = make_shadow_shader_context(
        pack_shader_evaluation_state(integrators::transport::state::shadow_shader_state(
            task.path_depth, task.diffuse_depth.cast<unsigned>(), task.glossy_depth.cast<unsigned>(),
            task.transparent_depth.cast<unsigned>(), task.transmission_depth,
            task.portal_depth.cast<unsigned>())),
        task.ray_time, task.sample_index, task.rng_hash, task.rng_offset,
        task.volume_bounds_bounce);
    auto throughput = def(task.shadow_throughput);
    std::optional<SampledSpectrum> throughput_spec;
    std::optional<SampledWavelengths> swl;
    if (use_spectral) {
      throughput_spec.emplace(spectral->shadow_throughput);
      swl.emplace(spectrum->reconstruct_wavelengths_from_u(spectral->u_lambda,
                                                           task.path_flags));
    }
    Float mis = task.shadow_mis_weight;
    $for(index, ordered_batch->count) {
      $if(!carries_light) { $break; };
      const auto hit = ordered_batch->hits[index];
      const auto surface = shade_shadow_surface(
          ray, hit, task.ray_dP, task.ray_dD, context, parameters);
      if (vt_miss_page != nullptr) {
        $if(surface->vt_miss_page != vt_invalid_page) {
          *vt_miss_page = ite(*vt_miss_page == vt_invalid_page,
                              surface->vt_miss_page, *vt_miss_page);
          vt_missed = true;
          carries_light = false;
          $break;
        };
      }
      if (defer_mis) {
        $if(surface->shadow_only_skip != 0u) {
          mis = 1.f;
          if (photon_scene) {
            // Retain direct light that misses a marked caster, including
            // partial coverage by the caster and ordinary alpha cutouts.
            $if((task.path_flags & integrators::transport::state::flag_photon_visible_point) != 0u) {
              const auto mask = shadow_skip_mask(photon_scene, surface->shadow_only_skip,
                                                 surface->object, task.light_object);
              $if((mask & shadow_skip_caustic) != 0u) { carries_light = false; $break; };
            };
          }
        };
      }
      if (use_spectral) {
        context.volume_bounds_bounce =
            (context.volume_bounds_bounce + surface->volume_boundary) & 0xffffu;
        const auto t = surface->transmittance;
        auto trans = spectrum->decode_reflectance(t, *swl);
        trans = spec_select(trans, spectrum->one(),
                            (t.x == 1.0f) & (t.y == 1.0f) & (t.z == 1.0f));
        trans = spec_select(trans, spectrum->zero(),
                            (t.x == 0.0f) & (t.y == 0.0f) & (t.z == 0.0f));
        const auto next = *throughput_spec * trans;
        const auto nonzero = any_nonzero(next);
        $if(nonzero) {
          *throughput_spec = next;
          context.path.transparent_depth =
              (context.path.transparent_depth + 1u) & 0xffffu;
          context.rng_offset =
              (context.rng_offset + integrators::transport::state::bounce_dimension_count) &
              0xffffu;
        };
        carries_light =
            nonzero & (context.volume_bounds_bounce <= shadow_volume_bounds_max);
      } else {
        carries_light =
            advance_shadow_surface_state(context, throughput, surface);
      }
      $if(carries_light) {
        last_distance = max(last_distance, hit.distance);
      };
    };
    const auto commit_shadow = [&]() noexcept {
      if (defer_mis) { task.shadow_mis_weight = mis; }
      if (use_spectral) {
        spectral->shadow_throughput = *throughput_spec;
        task.shadow_throughput = throughput_spec->chunk_at(0u).xyz();
      } else {
        task.shadow_throughput = throughput;
      }
      task.transparent_depth =
          context.path.transparent_depth.cast<std::uint16_t>();
      task.rng_offset = context.rng_offset;
      task.volume_bounds_bounce = context.volume_bounds_bounce;
      carries_light &= context.volume_bounds_bounce <= shadow_volume_bounds_max;
      $if(carries_light) {
        const auto has_remaining =
            ordered_batch->count ==
            static_cast<luisa::uint>(shadow_intersection_batch_capacity);
        $if(has_remaining) {
          if (previous_triangle != nullptr) {
            *previous_triangle = shadow_continuation_triangle(
                ordered_batch->hits[static_cast<luisa::uint>(shadow_intersection_batch_capacity) - 1u]);
          }
          task.ray_minimum =
              surface_ray::intersection_t_offset(last_distance);
          continue_shadow = true;
        }
        $else { visible = true; };
      };
    };
    if (vt_miss_page != nullptr) {
      $if(!vt_missed) {
        commit_shadow();
      };
    } else {
      commit_shadow();
    }
  };
  return {.continue_shadow = std::move(continue_shadow),
          .visible = std::move(visible)};
}

Float3 DirectLightTaskEvaluator::contribution(
    const Var<DirectLightTaskCall> &task, Float3 throughput,
    const Var<RenderKernelParameters> &parameters,
    const DirectLightSpectrumExtension *spectral) const noexcept {
  if (spectral != nullptr && is_spectral()) {
    const auto swl = spectrum->reconstruct_wavelengths_from_u(
        spectral->u_lambda, task.path_flags);
    auto rgb = spectrum->to_rgb(spectral->shadow_throughput, swl);
    if (defer_mis) { rgb *= task.shadow_mis_weight; }
    return clamp_contribution(rgb, task.path_depth,
                              parameters.sample_clamp_direct,
                              parameters.sample_clamp_indirect);
  }
  if (defer_mis) { throughput *= task.shadow_mis_weight; }
  return clamp_contribution(throughput,
                            task.path_depth, parameters.sample_clamp_direct,
                            parameters.sample_clamp_indirect);
}

DirectLightTaskEvaluator
make_direct_light_task_evaluator(const PathKernelConfig &config,
                                 bool include_light_emission) noexcept {
  return {.intersect_shadow = config.intersect_shadow,
          .shade_shadow_surface = config.shade_shadow_surface,
          .trace_shadow = config.trace_shadow,
          .light_sample_roulette =
              config.light_transport.light_sample_roulette_weight,
          .clamp_contribution = config.light_transport.clamp_light_contribution,
          .light_emission = include_light_emission
                                ? make_light_emission_component(
                                      config.scene, config.camera.projection,
                                      config.reflective_caustics,
                                      config.refractive_caustics)
                                : nullptr,
          .spectrum = config.spectrum,
          .ooc_part_cache =
              config.scene ? config.scene->ooc_instance_partition_cache
                           : nullptr,
          .defer_mis = config.scene && config.scene->needs_shadow_mis(),
          .photon_scene = config.photon_map ? config.scene : nullptr,
          .volume_guiding = config.volume_state != nullptr,
          .nee_ris_table = config.nee_ris_table};
}

} // namespace psycles::render::detail
