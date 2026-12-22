#include <psycles/luisa/device_execution.h>
#include "path_light_links.h"
#include "cycles_light_visibility.h"
#include <psycles/luisa/cycles_noise.h>
#include <psycles/luisa/cycles_sample_mapping.h>
#include "path_kernel_builder.h"
#include "path_kernel_volume_boundary.h"
#include "caustics/sppm.h"
#include "path_kernel_caustics_manifold.h"
#include "path_kernel_coro_transitions.h"
#include "path_kernel_cycles_svm_surface_scatter.h"
#include "path_kernel_direct_light_task.h"
#include "path_kernel_direct_light_trace.h"
#include "path_kernel_film_accumulator.h"
#include "path_kernel_scene_traversal.h"
#include "path_kernel_surface_buckets.h"
#include "path_kernel_surface_queue.h"
#include "path_kernel_transitions.h"
#include "path_tracer_cycles_svm_surface.h"
#include "ooc_accel_cache.h"
#include "ooc_instance_partition_cache.h"
#include "virtual_texture_cache.h"

#include <psycles/luisa/cycles_closure.h>
#include <psycles/luisa/cycles_svm.h>
#include <psycles/luisa/cycles_volume_boundary.h>
#include <psycles/sampling/light_distribution.h>
#include "detail/fast_u32_div.h"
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

  [[nodiscard]] PathKernelInvocation make_path_invocation(
      const PathKernelConfig &config, PathFilmAccumulation film_accumulation,
      UInt local_x, UInt local_y, UInt pixel,
      const BufferFloat4 &combined, const BufferFloat4 &normal,
      const BufferFloat4 &albedo, const BufferFloat4 &light_passes,
      const BufferUInt &sample_count, const BufferFloat4 &volume_guiding_raw,
      const BufferUInt &volume_guiding_denoised, const BufferFloat4 &path_trace,
      const BufferFloat4 &diagnostic_aovs,
      const UInt &sample_first, const BufferFloat &filter_table,
      const Var<RenderKernelParameters> &parameters) noexcept {
    return begin_path_kernel(
        config, film_accumulation, std::move(local_x), std::move(local_y),
        std::move(pixel), combined, normal, albedo, light_passes,
        sample_count, volume_guiding_raw, volume_guiding_denoised, path_trace,
        diagnostic_aovs, sample_first, filter_table, parameters);
  }

void emit_path_sample(const PathKernelConfig &config,
                      PathKernelInvocation &invocation,
                      const UInt &sub_spp_index,
                      PathCoroutineCutPolicy cut_policy) noexcept {
  auto sample = begin_path_sample(invocation, sub_spp_index);
  if (config.integrator) {
    config.integrator->emit_sample(config, sample, cut_policy);
  } else {
    PathKernelPipeline pipeline{config};
    pipeline.emit(sample, cut_policy);
  }
  if (invocation.stage_profile != nullptr) {
    invocation.stage_profile->enter(
        MegakernelStageProfileState::stage_setup_and_film);
  }
  accumulate_path_sample(sample);
}

void emit_serial_path_program(
    const PathKernelConfig &config, const BufferFloat4 &combined,
    const BufferFloat4 &normal, const BufferFloat4 &albedo,
    const BufferFloat4 &light_passes, const BufferUInt &sample_count,
    const BufferFloat4 &volume_guiding_raw,
    const BufferUInt &volume_guiding_denoised, const BufferFloat4 &path_trace,
    const BufferFloat4 &diagnostic_aovs,
    const UInt &sample_first, const UInt &samples,
    const BufferFloat &filter_table,
    const Var<RenderKernelParameters> &parameters) noexcept {
  const auto initial_t0 = config.megakernel_stage_profile_buffer != nullptr
                              ? luisa::compute::device_clock()
                              : luisa::compute::ULong{};
  const bool sample_parallel = simd_sample_parallel_enabled(config);
  const auto local_x = sample_parallel
                           ? (luisa::compute::dispatch_x() >> 3u)
                           : luisa::compute::dispatch_x();
  const auto local_y = luisa::compute::dispatch_y();
  const auto pixel =
      sample_parallel
          ? (local_y * (luisa::compute::dispatch_size().x >> 3u) + local_x)
          : (local_y * luisa::compute::dispatch_size().x + local_x);
  auto invocation = make_path_invocation(
      config,
      sample_parallel ? PathFilmAccumulation::warp_reduce
                      : PathFilmAccumulation::serial,
      local_x, local_y, pixel, combined, normal, albedo, light_passes,
      sample_count, volume_guiding_raw, volume_guiding_denoised, path_trace,
      diagnostic_aovs, sample_first, filter_table, parameters);
  if (config.megakernel_stage_profile_buffer != nullptr) {
    auto state = std::make_shared<MegakernelStageProfileState>();
    for (std::uint32_t i = 0u; i < MegakernelStageProfileState::stage_count;
         ++i) {
      state->cycles[i] = 0ull;
    }
    for (std::uint32_t i = 0u; i < MegakernelStageProfileState::counter_count;
         ++i) {
      state->counts[i] = 0ull;
    }
    state->t_last = initial_t0;
    state->current_stage = MegakernelStageProfileState::stage_setup_and_film;
    invocation.stage_profile = std::move(state);
  }
  const bool persistent_simd_samples =
      !sample_parallel && config.scene && execution_policy(config.scene->device).is_vector_cpu() &&
      config.tuning.simd_persistent_samples;
  if (sample_parallel) {
    UInt sub_spp_index = luisa::compute::dispatch_x() & 7u;
    $while(sub_spp_index < samples) {
      emit_path_sample(config, invocation, sub_spp_index,
                       PathCoroutineCutPolicy::none);
      sub_spp_index += 8u;
    };
  } else if (persistent_simd_samples) {
    $if(samples != 0u) {
      UInt sub_spp_index = 0u;
      auto sample = begin_path_sample(invocation, sub_spp_index);
      const auto persistent_cb = [&](PathSampleContext &active_sample,
                                     UInt &path_step) noexcept -> Bool {
        if (invocation.stage_profile != nullptr) {
          invocation.stage_profile->enter(
              MegakernelStageProfileState::stage_setup_and_film);
        }
        accumulate_path_sample(active_sample);
        sub_spp_index += 1u;
        const Bool done = sub_spp_index >= samples;
        $if(!done) {
          reset_path_sample(active_sample, sub_spp_index);
          path_step = ~0u;
        };
        return done;
      };
      if (config.integrator) {
        config.integrator->emit_sample(
            config, sample, PathCoroutineCutPolicy::none, persistent_cb);
      } else {
        PathKernelPipeline pipeline{config};
        pipeline.emit(sample, PathCoroutineCutPolicy::none, persistent_cb);
      }
    };
  } else {
    $for(sub_spp_index, samples) {
      emit_path_sample(config, invocation, sub_spp_index,
                       PathCoroutineCutPolicy::none);
    };
  }
  invocation.write_film();
  if (config.megakernel_stage_profile_buffer != nullptr &&
      invocation.stage_profile != nullptr) {
    auto &prof = *invocation.stage_profile;
    const auto now = luisa::compute::device_clock();
    prof.cycles[prof.current_stage] += now - prof.t_last;
    const auto stripe_base =
        ((luisa::compute::block_x() + luisa::compute::block_y() * 257u) &
         (MegakernelStageProfileState::stripe_count - 1u)) *
        MegakernelStageProfileState::stripe_stride;
    for (std::uint32_t i = 0u; i < MegakernelStageProfileState::stage_count;
         ++i) {
      (*config.megakernel_stage_profile_buffer)
          ->atomic(stripe_base + i)
          .fetch_add(prof.cycles[i]);
    }
    for (std::uint32_t i = 0u; i < MegakernelStageProfileState::counter_count;
         ++i) {
      (*config.megakernel_stage_profile_buffer)
          ->atomic(stripe_base + MegakernelStageProfileState::stage_count + i)
          .fetch_add(prof.counts[i]);
    }
  }
}

void emit_per_sample_path_program(
    const PathKernelConfig &config, PathCoroutineCutPolicy cut_policy, WavefrontPixelOrder order,
    const BufferFloat4 &combined, const BufferFloat4 &normal,
    const BufferFloat4 &albedo, const BufferFloat4 &light_passes,
    const BufferUInt &sample_count, const BufferFloat4 &volume_guiding_raw,
    const BufferUInt &volume_guiding_denoised, const BufferFloat4 &path_trace,
    const BufferFloat4 &diagnostic_aovs,
    const UInt &sample_first, const BufferFloat &filter_table,
    const Var<RenderKernelParameters> &parameters) noexcept {
  const bool same_pixel_adjacent =
      order.mode == WavefrontPixelOrder::tile_spp ||
      order.mode == WavefrontPixelOrder::drain_spp;
  const ScopedFilmAtomicWarpAggGuard film_atomic_agg_guard{
      same_pixel_adjacent ? 2u : 0u};
    UInt local_x = 0u;
  UInt local_y = 0u;
  UInt pixel = 0u;
  UInt sub_spp_index = 0u;
  if (order.edge) {
    const auto size = luisa::compute::dispatch_size();
    UInt tile_x_local = 0u;
    UInt tile_y_local = 0u;
    UInt sample = 0u;
    if (order.mode == WavefrontPixelOrder::drain_spp) {
      const UInt pixels = size.x * size.y;
      const UInt linear = luisa::compute::dispatch_z() * pixels +
                          luisa::compute::dispatch_y() * size.x + dispatch_x();
      const auto local_pixel = fast_div_u32(
          linear, parameters.soft_samples_div_mul,
          parameters.soft_samples_div_shift);
      sample = linear - local_pixel * size.z;
      const auto ly = fast_div_u32(
          local_pixel, parameters.wavefront_tile_width_div_mul,
          parameters.wavefront_tile_width_div_shift);
      tile_x_local = local_pixel - ly * size.x;
      tile_y_local = ly;
    } else {
      tile_x_local = dispatch_x();
      tile_y_local = luisa::compute::dispatch_y();
      sample = luisa::compute::dispatch_z();
    }
    const auto reverse = parameters.wavefront_tile_reverse != 0u;
    const auto x = ite(reverse, size.x - 1u - tile_x_local, tile_x_local);
    const auto stride = parameters.window_width;
    const auto origin_x = parameters.wavefront_tile_origin_x;
    const auto origin_y = parameters.wavefront_tile_origin_y;
    pixel = (origin_y + tile_y_local) * stride + origin_x + x;
    local_x = origin_x + x;
    local_y = origin_y + tile_y_local;
    sub_spp_index = sample;
  } else if (order.mode == WavefrontPixelOrder::tile_spp ||
             (order.mode == WavefrontPixelOrder::current &&
              cut_policy == PathCoroutineCutPolicy::cycles_wavefront &&
              !config.path_trace_enabled)) {
    const unsigned edge = soft_tile_edge_host();
    const bool edge_is_pow2 = edge != 0u && (edge & (edge - 1u)) == 0u;
    std::uint32_t edge_shift = 0u;
    for (auto v = edge; v > 1u; v >>= 1u) { ++edge_shift; }
    const std::uint32_t edge_pixels = edge * edge;
    const auto w = luisa::compute::dispatch_size().x;
    const auto h = luisa::compute::dispatch_size().y;
    const auto s = luisa::compute::dispatch_size().z;
    const auto linear =
        dispatch_x() + luisa::compute::dispatch_y() * w + luisa::compute::dispatch_z() * (w * h);
    const auto tile_h_nom = min(UInt(edge), h);
    const auto tile_w_nom = min(UInt(edge), w);
    const auto band_size = w * tile_h_nom * s;
    const auto band = fast_div_u32(
        linear, parameters.soft_band_div_mul,
        parameters.soft_band_div_shift);
    const auto rem = linear - band * band_size;
    const auto y0 = band * tile_h_nom;
    const auto bh = min(tile_h_nom, h - y0);
    UInt tx_raw = 0u;
    UInt rem2 = 0u;
    if (edge_is_pow2) {
      $if((bh == UInt(edge)) & (tile_w_nom == UInt(edge))) {
        const auto col_tile_size = UInt(edge_pixels) * s;
        tx_raw = fast_div_u32(
            rem >> (edge_shift + edge_shift), parameters.soft_samples_div_mul,
            parameters.soft_samples_div_shift);
        rem2 = rem - tx_raw * col_tile_size;
      } $else {
        const auto col_tile_size = tile_w_nom * bh * s;
        tx_raw = rem / col_tile_size;
        rem2 = rem - tx_raw * col_tile_size;
      };
    } else {
      const auto col_tile_size = tile_w_nom * bh * s;
      tx_raw = rem / col_tile_size;
      rem2 = rem - tx_raw * col_tile_size;
    };
    const auto x0 = tx_raw * tile_w_nom;
    const auto tw = min(tile_w_nom, w - x0);
    const auto tile_pixels = tw * bh;
    auto set_tile_entry = [&](const auto &p_in_tile, const auto &sub_spp) {
      UInt ly = 0u;
      UInt lx = 0u;
      if (edge_is_pow2) {
        $if(tw == UInt(edge)) {
          ly = p_in_tile >> edge_shift;
          lx = p_in_tile & (edge - 1u);
        } $else {
          ly = p_in_tile / tw;
          lx = p_in_tile - ly * tw;
        };
      } else {
        ly = p_in_tile / tw;
        lx = p_in_tile - ly * tw;
      };
      const auto px_raw = x0 + lx;
      const auto px = ite((band & 1u) != 0u, (w - 1u) - px_raw, px_raw);
      const auto py = y0 + ly;
      pixel = py * w + px;
      local_x = px;
      local_y = py;
      sub_spp_index = sub_spp;
    };
    if (order.mode == WavefrontPixelOrder::tile_spp) {
      const auto p_in_tile = fast_div_u32(
          rem2, parameters.soft_samples_div_mul,
          parameters.soft_samples_div_shift);
      const auto sub_spp = rem2 - p_in_tile * s;
      set_tile_entry(p_in_tile, sub_spp);
    } else {
      UInt sub_spp = 0u;
      UInt p_in_tile = 0u;
      if (edge_is_pow2) {
        $if(tile_pixels == UInt(edge_pixels)) {
          sub_spp = rem2 >> (edge_shift + edge_shift);
          p_in_tile = rem2 & (edge_pixels - 1u);
        } $else {
          sub_spp = rem2 / tile_pixels;
          p_in_tile = rem2 - sub_spp * tile_pixels;
        };
      } else {
        sub_spp = rem2 / tile_pixels;
        p_in_tile = rem2 - sub_spp * tile_pixels;
      };
      set_tile_entry(p_in_tile, sub_spp);
    };
  } else {
    pixel = luisa::compute::dispatch_y() * luisa::compute::dispatch_size().x +
            dispatch_x();
    local_x = dispatch_x();
    local_y = luisa::compute::dispatch_y();
    sub_spp_index = luisa::compute::dispatch_z();
  }
  auto invocation = make_path_invocation(
      config, PathFilmAccumulation::atomic, local_x, local_y, pixel, combined,
      normal, albedo, light_passes, sample_count, volume_guiding_raw,
      volume_guiding_denoised, path_trace, diagnostic_aovs, sample_first,
      filter_table, parameters);
  emit_path_sample(config, invocation, sub_spp_index, cut_policy);
  invocation.write_film();
  if (config.scene && config.scene->ooc_instance_partition_cache &&
      config.scene->ooc_instance_partition_cache->sample_milestones_enabled()) {
    config.scene->ooc_instance_partition_cache->change_sample_credit(
        sample_first + sub_spp_index, pixel, false);
  }
}

[[nodiscard]] luisa::uint3 resolve_megakernel_block_size(
    const PathKernelConfig &config, bool vector_cpu = false) noexcept {
  const auto default_block =
      vector_cpu ? luisa::make_uint3(4u, 8u, 1u)
                             : luisa::make_uint3(8u, 8u, 1u);
  if (config.tuning.megakernel_block_size.has_value()) {
    const auto &b = *config.tuning.megakernel_block_size;
    if (b[0] > 0u && b[1] > 0u && b[2] > 0u && b[0] * b[1] * b[2] <= 1024u) {
      return luisa::make_uint3(b[0], b[1], b[2]);
    }
  }
  return default_block;
}

} // namespace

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
          if (direct_light_trace != nullptr) {
            direct_light_trace->record_evaluation(
                bounce, {.distance = direct_light.distance,
                         .bsdf_pdf = evaluation.pdf,
                         .mis_weight = cycles_mis_weight,
                         .bsdf = evaluation.f,
                         .diffuse = evaluation.diffuse_f,
                         .glossy = evaluation.glossy_f});
          }
          Float mis_weight = select(1.0f, cycles_mis_weight, direct_light.apply_mis);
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
  std::unique_ptr<SurfaceQueueKeyStage> surface_queue_key;
  std::unique_ptr<SurfaceShadingStage> surface_shading;
  std::vector<std::unique_ptr<SurfaceShadingStage>> bucket_surface_shading;
  PathSurfaceBucketPlan surface_buckets;
  ScenePrimitiveStagePlan primitive_plan{};
  std::shared_ptr<const DirectLightTraceRecorder> direct_light_trace;
  std::vector<std::unique_ptr<DirectLightingComponent>> direct_lighting;
  std::unique_ptr<DirectLightTransportStage> direct_light_transport;
  std::unique_ptr<SurfaceScatterStage> surface_scatter;
  std::unique_ptr<SubsurfaceTransportStage> subsurface_transport;
  std::optional<CausticsTaskEvaluator> caustics_evaluator;

  explicit Impl(const PathKernelConfig &config)
      : direct_light_trace{
            make_direct_light_trace_recorder(config.path_trace_enabled)} {
    const auto stage_plan = make_path_kernel_scene_stage_plan(
        config.next_event_estimation,
        config.scene->environment_in_light_distribution,
        config.scene->emissive_triangle_count, config.scene->light_count,
        config.scene->geometries.size(), config.scene->curve_geometries.size(),
        config.scene->intersectable_light_count,
        config.enable_ooc_accel_cache);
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
      if (config.staged_surface_sorting &&
          surface_queue_key_range(*config.scene) != 0u) {
        surface_queue_key = make_surface_queue_key_stage(primitive_plan);
      }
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
          auto pop = make_cycles_svm_surface_population_component(
              config.scene, CyclesSvmSurfaceBucketSpecialization{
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
      const auto &direct_lighting_plan = stage_plan.direct_lighting;
      direct_lighting.reserve(direct_lighting_plan.size());
      if (direct_lighting_plan.environment) {
        direct_lighting.emplace_back(
            make_environment_lighting_component(direct_light_trace));
      }
      if (direct_lighting_plan.emissive_mesh) {
        direct_lighting.emplace_back(
            make_emissive_mesh_lighting_component(direct_light_trace));
      }
      if (direct_lighting_plan.analytic) {
        direct_lighting.emplace_back(
            make_analytic_lighting_component(direct_light_trace));
      }
      if (direct_lighting_plan.transport_stage_count() != 0u) {
        direct_light_transport = make_direct_light_transport_stage(
            direct_light_trace,
            make_direct_light_task_evaluator(
                config, !static_cast<bool>(config.direct_light_task_sink)),
            config.direct_light_task_sink, config.path_trace_enabled);
      }
      if (config.caustics_active() && !config.caustics_task_sink) {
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
  const bool is_coro = cut_policy == PathCoroutineCutPolicy::cycles_wavefront;
  auto *const prof = cut_policy == PathCoroutineCutPolicy::none
                         ? sample.invocation.stage_profile.get()
                         : nullptr;
  const auto &pipeline_config = sample.invocation.config;
  const auto pipeline_vt =
      (is_coro && pipeline_config.enable_virtual_texture_cache &&
       pipeline_config.scene && pipeline_config.scene->virtual_texture_cache &&
       pipeline_config.scene->virtual_texture_cache->has_virtual_images())
          ? pipeline_config.scene->virtual_texture_cache
          : std::shared_ptr<VirtualTextureCache>{};
  if (pipeline_vt) {
    // The faulting operation rechecks residency on replay and publishes its
    // result only on success. Suspend once on this attempt's actual miss.
    sample.vt_wait_resident = [](Expr<luisa::uint> page_id) noexcept {
      $suspend(path_transition::texture_cache,
               luisa::compute::coro_stage(luisa::string{vt_extension_schema})
                   .read(luisa::string{vt_extension_binding}, page_id)
                   .blocking_async()
                   .async_domain(luisa::string{vt_extension_schema}));
    };
  }
  const auto pipeline_ooc =
      (is_coro && pipeline_config.enable_ooc_accel_cache &&
       pipeline_config.scene && pipeline_config.scene->ooc_accel_cache &&
       pipeline_config.scene->ooc_accel_cache->has_ooc_geometries())
          ? pipeline_config.scene->ooc_accel_cache
          : std::shared_ptr<OocAccelCache>{};
  if (pipeline_ooc) {
    sample.ooc_wait_resident = [](Expr<luisa::uint> geometry_index) noexcept {
      $suspend(path_transition::accel_cache,
               luisa::compute::coro_stage(luisa::string{ooc_accel_extension_schema})
                   .read(luisa::string{ooc_accel_extension_binding}, geometry_index));
    };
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
      UInt missed_cell = cell_index;
      pipeline_ooc_part->record_main_wait(missed_cell, true);
      $suspend(
          path_transition::accel_part_cache,
          luisa::compute::coro_stage(luisa::string{ooc_part_extension_schema})
              .read(luisa::string{ooc_part_extension_binding}, missed_cell));
      pipeline_ooc_part->record_main_wait(missed_cell, false);
    };
  }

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
    if (pipeline_config.scene &&
        pipeline_config.scene->ooc_instance_partition_cache) {
      bounce.partition_hit = PartitionHitPayload{
          .global_part_id = ooc_part_invalid_id,
          .o2w_r0 = make_float4(1.0f, 0.0f, 0.0f, 0.0f),
          .o2w_r1 = make_float4(0.0f, 1.0f, 0.0f, 0.0f),
          .o2w_r2 = make_float4(0.0f, 0.0f, 1.0f, 0.0f)};
    }
    UInt previous_analytic_light = surface_ray::invalid_primitive;
    Bool search_events = true;
    Bool path_terminated = false;
    Bool volume_scattered = false;
    const bool can_reuse_closest_shader_id =
        (_impl->volume_segment == nullptr) && !sample.vt_wait_resident &&
        !sample.ooc_wait_resident && !sample.part_wait_resident &&
        (pipeline_config.scene != nullptr) &&
        (pipeline_config.scene->cycles_svm != nullptr) &&
        (pipeline_config.scene->cycles_svm->geometry != nullptr) &&
        pipeline_config.scene->cycles_svm->kernel_shader_buffer.has_value();
    UInt cached_surface_shader_id = 0u;
    std::function<luisa::compute::CoroSuspendExtensionPtr()> main_ray_annotation;
    if (pipeline_config.staged_main_ray_order) {
      main_ray_annotation = [&] {
        return make_main_ray_sort_annotation(spatial_ray_key(
            *pipeline_config.staged_main_ray_order, sample.ray->origin(), sample.ray->direction()));
      };
    }
    $while(search_events & !path_terminated) {
      suspend_before_closest_intersection(
          cut_policy, static_cast<bool>(_impl->subsurface_transport),
          sample.pending_subsurface_exit, main_ray_annotation);
      if (prof != nullptr) {
        prof->enter(MegakernelStageProfileState::stage_closest_trace);
      }
      const auto next = _impl->bounce_setup->emit(sample, path_step);
      bounce.hit = next.hit;
      bounce.subsurface_exit = next.subsurface_exit;
      if (pipeline_config.scene &&
          pipeline_config.scene->ooc_instance_partition_cache) {
        const auto &part_cache =
            *pipeline_config.scene->ooc_instance_partition_cache;
        bounce.partition_hit->global_part_id = ooc_part_invalid_id;
        $if(!bounce.subsurface_exit) {
          // Preserve the primary candidate across the cut, but keep bank
          // traversal state and query callbacks local to the next kernel.
          maybe_suspend(is_coro && cut_policy == PathCoroutineCutPolicy::cycles_wavefront &&
                            part_cache.split_partition_trace(),
                        path_transition::intersect_partitions);
          Float best_t = select(next.effective_tmax.value_or(sample.ray->t_max()),
                                bounce.hit->committed_ray_t,
                                !bounce.hit->miss());
          luisa::compute::UInt4 tested_lo = luisa::compute::make_uint4(0u);
          luisa::compute::UInt4 tested_hi = luisa::compute::make_uint4(0u);
          Bool hit_is_part = false;
          UInt part_tpl_inst = 0u;
          UInt part_prim = 0u;
          UInt part_gid = ooc_part_invalid_id;
          Float2 part_bary = make_float2(0.0f);
          Float4 r0 = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
          Float4 r1 = make_float4(0.0f, 1.0f, 0.0f, 0.0f);
          Float4 r2 = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
          part_cache.emit_trace_closest_step(
              sample.ray, sample.traversal_ray_visibility(),
              sample.ray_source_object, sample.ray_source_primitive,
              tested_lo, tested_hi, best_t, hit_is_part, part_tpl_inst,
              part_prim, part_gid, part_bary, r0, r1, r2,
              sample.part_wait_resident);
          $if(hit_is_part) {
            bounce.hit->inst = part_tpl_inst;
            bounce.hit->prim = part_prim;
            bounce.hit->bary = part_bary;
            bounce.hit->hit_type =
                static_cast<std::uint32_t>(luisa::compute::HitType::Surface);
            bounce.hit->committed_ray_t = best_t;
            bounce.partition_hit->global_part_id = part_gid;
            bounce.partition_hit->o2w_r0 = r0;
            bounce.partition_hit->o2w_r1 = r1;
            bounce.partition_hit->o2w_r2 = r2;
          };
        };
      }
      $if(bounce.subsurface_exit) { $break; };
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
        VolumeSegmentEvent volume{.scattered = false, .terminated = false};
        $if(!path_terminated & !sample.volume.stack->empty()) {
          maybe_suspend(is_coro, path_transition::shade_volume);
          auto volume_random_state = _impl->bounce_random->emit(sample);
          bounce.random_state = &volume_random_state;
          // Keep the volume state in the continuation that owns it. Outlining
          // a suspended segment can leave the next closest-hit resume stalled.
          if (is_coro) {
            volume = _impl->volume_segment->emit(event);
          } else {
            $outline_with_name("path_volume_segment") {
              volume = _impl->volume_segment->emit(event);
            };
          }
          bounce.random_state = nullptr;
        };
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
              ((sample.cycles_path_visibility & cycles_path_state::visibility_camera) == 0u)) {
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
      const bool has_portal =
          scene->cycles_svm != nullptr &&
          (scene->cycles_svm->kernel_features &
           cycles_svm::kernel_feature_node_portal) != 0u;
      const bool fast_post_closure =
          config.tuning.post_closure_order.value_or(true) &&
          !config.path_trace_enabled && !has_portal &&
          config.surfaces.population != nullptr;
      const bool cpu_post_closure_bssrdf = execution_policy(scene->device).is_cpu();
      const bool force_post_closure_on_bssrdf =
          config.tuning.post_closure_order.value_or(cpu_post_closure_bssrdf);
      const bool use_multi_bucket =
          is_coro && config.staged_surface_sort_annotation &&
          _impl->surface_queue_key && bucket_plan.multi_bucket();
      const bool use_post_substage =
          is_coro && fast_post_closure && bucket_plan.post_closure_substage;

      const auto emit_volume_only_skip = [&](SurfaceGeometryContext &surface,
                                             const LoopControl &ctrl) noexcept {
        if (!config.volume_state) {
          return;
        }
        namespace abi = compiler::cycles_svm;
        const UInt shader_flags =
            surface.cycles_shader_flags
                ? *surface.cycles_shader_flags
                : (*scene->cycles_svm->kernel_shader_buffer)
                      ->read(surface.cycles_surface_shader &
                             cycles_svm::shader_mask)
                      .flags.cast<unsigned>();
        $if((shader_flags &
             static_cast<unsigned>(abi::SD_HAS_ONLY_VOLUME)) != 0u) {
          const auto next = cycles_volume_boundary::advance(
              sample.throughput, sample.volume_bounds_bounce,
              sample.cycles_rng_offset, sample.ray->t_min(),
              max(sample.ray->t_min(), bounce.hit->committed_ray_t),
              sample.continuation_probability, sample.path_flags);
          sample.throughput = next.throughput;
          sample.volume_bounds_bounce = next.bounds_bounce;
          sample.cycles_rng_offset = next.rng_offset;
          const auto commit_volume_continue = [&]() noexcept {
            cross_coincident_volume_boundaries(
                scene, *sample.volume.stack, sample.ray,
                sample.traversal_ray_visibility(),
                surface.volume_stack_entry.instance_id, bounce.hit->committed_ray_t);
            sample.ray = make_ray(sample.ray->origin(), sample.ray->direction(),
                                  next.ray_tmin, sample.ray->t_max());
            sample.ray_source_object = surface.traversal_source_object();
            sample.ray_source_primitive = surface.cycles_primitive_index;
            if (scene->volume_metadata.outgoing_medium) {
              assign_outgoing_medium(*sample.volume.stack, surface, sample.ray->direction());
            } else {
              config.volume_state->cross_surface(
                  sample.volume, surface.volume_stack_entry,
                  surface.point.back_facing, surface.surface_has_volume,
                  cycles_closure::label_transmit |
                      cycles_closure::label_transparent);
            }
          };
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
        };
      };

      const auto emit_nee_closure_eval =
          [&](DirectLightingContext &lighting) noexcept {
        if (config.photon_map) {
          // The receiver need not be linked to the emitter. The first
          // surface illuminated by the light is the specular caster.
          config.photon_map->gather(lighting);
        }
        return emit_direct_light_nee(
            lighting, *_impl->bounce_random, _impl->direct_lighting,
            _impl->direct_light_transport.get(),
            _impl->caustics_evaluator ? &(*_impl->caustics_evaluator) : nullptr,
            _impl->direct_light_trace.get(), prof, /*allow_caustics=*/true);
      };

      const auto emit_scatter_and_subsurface_exit =
          [&](const SurfaceScatterStage::Result &scatter,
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
          $if(!scatter.valid) { *ctrl.sample_done = true; }
          $else {
            if (has_subsurface) {
              $if(scatter.subsurface) {
                run_subsurface_body(/*suspend_subsurface=*/false,
                                    /*break_on_done=*/false);
              };
            }
          };
          return;
        }
        if (ctrl.outer_break != nullptr) {
          $if(!scatter.valid) { ctrl.emit_break(); }
          $else {
            if (has_subsurface) {
              $if(scatter.subsurface) {
                run_subsurface_body(is_coro, /*break_on_done=*/true);
              };
            }
          };
          return;
        }
        $if(!scatter.valid) { $break; };
        if (has_subsurface) {
          $if(scatter.subsurface) {
            run_subsurface_body(is_coro, /*break_on_done=*/true);
          };
        }
      };

      const auto emit_post_closure_tail =
          [&](DirectLightingContext &lighting,
              const DirectLightTransportState &transport,
              const PreparedCyclesSvmSurfaceScatter &prepared_scatter,
              bool may_have_bssrdf, const LoopControl &ctrl) noexcept {
        std::optional<DirectLightTransportPreparation> direct_light_preparation;
        bool defer_direct_light = false;
        if (_impl->direct_light_transport) {
          if (prof != nullptr) {
            prof->enter(MegakernelStageProfileState::stage_shadow_light_nee);
          }
          defer_direct_light =
              _impl->direct_light_transport->defer_until_after_surface_scatter(
                  cut_policy);
          direct_light_preparation =
              _impl->direct_light_transport->prepare(lighting, transport);
          if (!defer_direct_light) {
            _impl->direct_light_transport->emit(
                bounce, std::move(*direct_light_preparation), cut_policy);
          }
        }
        if (prof != nullptr) {
          prof->enter(MegakernelStageProfileState::stage_bsdf_scatter);
        }
        const auto scatter = commit_cycles_svm_surface_continuation(
            lighting, prepared_scatter, may_have_bssrdf);
        std::optional<SubsurfaceTransportPreparation> subsurface_preparation;
        if (may_have_bssrdf && _impl->subsurface_transport != nullptr) {
          subsurface_preparation.emplace();
          $if(scatter.valid & scatter.subsurface) {
            *subsurface_preparation =
                _impl->subsurface_transport->prepare(lighting, scatter.sample);
          };
        }
        if (_impl->direct_light_transport && defer_direct_light) {
          if (prof != nullptr) {
            prof->enter(MegakernelStageProfileState::stage_shadow_trace);
          }
          _impl->direct_light_transport->emit(
              bounce, std::move(*direct_light_preparation), cut_policy);
        }
        emit_scatter_and_subsurface_exit(scatter, subsurface_preparation,
                                         may_have_bssrdf, false, ctrl);
      };

      const auto run_surface_stage_with_vt =
          [&](std::size_t b, auto &&emit_suspend, auto &&commit_body,
              const LoopControl &vt_ctrl) noexcept {
        if (sample.vt_wait_resident || sample.ooc_wait_resident) {
          $loop {
            emit_suspend();
            *vt_ctrl.outer_break = false;
            *vt_ctrl.outer_continue = false;
            auto surface = _impl->surface_geometry->emit(bounce);
            emit_volume_only_skip(surface, vt_ctrl);
            $if(!*vt_ctrl.outer_break & !*vt_ctrl.outer_continue) {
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
                commit_body(surface, shading, vt_ctrl);
              };
            };
            $break;
          };
        } else {
          emit_suspend();
          auto surface = _impl->surface_geometry->emit(bounce);
          emit_volume_only_skip(surface, LoopControl{});
          auto shading = _impl->bucket_surface_shading[b]->emit(surface);
          commit_body(surface, shading, LoopControl{});
        }
      };

      const auto emit_surface_shader_id = [&]() noexcept -> UInt {
        if (can_reuse_closest_shader_id) {
          if (_impl->subsurface_transport != nullptr) {
            UInt resolved = cached_surface_shader_id;
            $if(bounce.subsurface_exit) {
              resolved = _impl->surface_queue_key->emit(scene, bounce.hit);
            };
            return resolved;
          }
          return cached_surface_shader_id;
        }
        return _impl->surface_queue_key->emit(scene, bounce.hit);
      };

      const auto emit_single_surface_suspend = [&]() noexcept {
        if (!is_coro) {
          return;
        }
        if (_impl->surface_queue_key) {
          const auto surface_queue_key = emit_surface_shader_id();
          if (config.staged_surface_sort_annotation) {
            $suspend(path_transition::shade_surface,
                     make_surface_sort_annotation(
                         surface_queue_key, surface_queue_key_range(*scene),
                         true, config.tuning.surface_sort_min_frames));
          } else {
            $suspend(path_transition::shade_surface,
                     coro_frame_export(path_transition::scheduler_hint,
                                       surface_queue_key));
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

      if (use_post_substage) {
        const bool any_bssrdf = bucket_plan.any_may_have_bssrdf();
        Float3 merged_hit_position = make_float3(0.0f);
        Float3 merged_geometric_normal = make_float3(0.0f, 0.0f, 1.0f);
        Float3 merged_shadow_shading_normal = make_float3(0.0f, 0.0f, 1.0f);
        Float3 merged_shading_normal = make_float3(0.0f, 0.0f, 1.0f);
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
        auto merged_scatter = PreparedCyclesSvmSurfaceScatter::empty(config);
        Bool vt_outer_break = false;
        Bool vt_outer_continue = false;
        LoopControl vt_ctrl{.outer_break = &vt_outer_break,
                            .outer_continue = &vt_outer_continue};

        const auto commit_phase_a = [&](std::size_t b,
                                        SurfaceGeometryContext &surface,
                                        SurfaceShadingState &shading,
                                        const LoopControl &) noexcept {
          DirectLightingContext lighting{
              .bounce = bounce, .surface = surface, .shading = shading};
          const auto local_transport = emit_nee_closure_eval(lighting);
          const auto native_state =
              shading.populated_surface->native_surface_state();
          LUISA_ASSERT(native_state.has_value(),
                       "Expected native Cycles SVM surface state.");
          const auto local_scatter = sample_cycles_svm_surface_continuation(
              lighting, *native_state, bucket_plan.buckets[b].may_have_bssrdf);
          shading.populated_surface.reset();

          merged_hit_position = surface.hit_position;
          merged_geometric_normal = surface.geometric_normal;
          merged_shadow_shading_normal = surface.shadow_shading_normal;
          merged_shading_normal = shading.shading_normal;
          merged_differential_radius = surface.differential_radius;
          merged_shadow_terminator_offset =
              surface.shadow_terminator_geometry_offset;
          merged_point_time = surface.point.time;
          merged_object_index = surface.cycles_object_index;
          merged_primitive_index = surface.cycles_primitive_index;
          merged_is_curve = surface.is_curve;
          merged_transform_applied = surface.cycles_transform_applied;
          merged_triangle_smooth = surface.triangle_smooth;
          merged_back_facing = surface.point.back_facing;
          if (config.volume_state) {
            merged_volume_entry = surface.volume_stack_entry;
            merged_surface_has_volume = surface.surface_has_volume;
          }
          merged_transport.accept(local_transport);
          merged_scatter.accept(local_scatter, any_bssrdf);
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
          $if(vt_outer_continue) { $continue; };
        }

        $suspend(path_transition::shade_surface_post);

        SurfacePoint post_point{};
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
            .cycles_transform_applied = merged_transform_applied,
            .triangle_smooth = merged_triangle_smooth,
            .shadow_shading_normal = merged_shadow_shading_normal,
            .cycles_object_index = merged_object_index,
            .cycles_primitive_index = merged_primitive_index,
            .volume_stack_entry = merged_volume_entry,
            .surface_has_volume = merged_surface_has_volume,
            .point = std::move(post_point),
            .shadow_terminator_geometry_offset =
                merged_shadow_terminator_offset};
        SurfaceShadingState post_shading{
            .cycles_surface_runtime_flags = 0u,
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
              (!spec.may_have_bssrdf || force_post_closure_on_bssrdf)) {
            const auto transport = emit_nee_closure_eval(lighting);
            if (prof != nullptr) {
              prof->enter(MegakernelStageProfileState::stage_bsdf_scatter);
            }
            const auto native_state =
                shading.populated_surface->native_surface_state();
            LUISA_ASSERT(native_state.has_value(),
                         "Expected native Cycles SVM surface state.");
            const auto prepared_scatter = sample_cycles_svm_surface_continuation(
                lighting, *native_state, spec.may_have_bssrdf);
            shading.populated_surface.reset();
            emit_post_closure_tail(lighting, transport, prepared_scatter,
                                   spec.may_have_bssrdf, ctrl);
            return;
          }
          std::optional<DirectLightTransportPreparation>
              direct_light_preparation;
          bool defer_direct_light = false;
          if (_impl->direct_light_transport) {
            direct_light_preparation.emplace();
            defer_direct_light =
                _impl->direct_light_transport
                    ->defer_until_after_surface_scatter(cut_policy);
            const auto transport = emit_nee_closure_eval(lighting);
            if (prof != nullptr) {
              prof->enter(MegakernelStageProfileState::stage_shadow_trace);
            }
            *direct_light_preparation =
                _impl->direct_light_transport->prepare(lighting, transport);
            if (!defer_direct_light) {
              _impl->direct_light_transport->emit(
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
          if (_impl->direct_light_transport && defer_direct_light) {
            if (prof != nullptr) {
              prof->enter(MegakernelStageProfileState::stage_shadow_trace);
            }
            _impl->direct_light_transport->emit(
                bounce, std::move(*direct_light_preparation), cut_policy);
          }
          const bool outline_subsurface =
              !use_multi_bucket && scene != nullptr &&
              execution_policy(scene->device).is_wide_cpu();
          emit_scatter_and_subsurface_exit(scatter, subsurface_preparation,
                                           spec.may_have_bssrdf,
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
            emit_volume_only_skip(surface, mk_ctrl);
            const auto emit_after_volume_skip = [&]() noexcept {
              if (prof != nullptr) {
                prof->enter(
                    MegakernelStageProfileState::stage_surface_svm_shading);
                prof->bump(MegakernelStageProfileState::count_surface_shades);
              }
              auto shading = _impl->bucket_surface_shading.front()->emit(
                  surface, sample_done ? &(*sample_done) : nullptr);
              if (!on_sample_complete) {
                emit_complete_surface_body(0u, surface, shading, LoopControl{});
              } else {
                $if(!*sample_done) {
                  emit_complete_surface_body(0u, surface, shading, mk_ctrl);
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
  sample.vt_wait_resident = {};
}

RenderSerialKernel
build_path_serial_kernel(const PathKernelConfig &config) noexcept {
  const auto block_size = resolve_megakernel_block_size(
      config, config.scene && execution_policy(config.scene->device).is_vector_cpu());
  RenderSerialKernel kernel =
      [&config, block_size](
          BufferFloat4 combined, BufferFloat4 normal, BufferFloat4 albedo,
          BufferFloat4 light_passes, BufferUInt sample_count,
          BufferFloat4 volume_guiding_raw, BufferUInt volume_guiding_denoised,
          BufferFloat4 path_trace, BufferFloat4 diagnostic_aovs,
          UInt sample_first, UInt samples,
          BufferFloat filter_table,
          Var<RenderKernelParameters> parameters) noexcept {
        set_block_size(block_size.x, block_size.y, block_size.z);
        emit_serial_path_program(config, combined, normal, albedo, light_passes,
                                 sample_count, volume_guiding_raw,
                                 volume_guiding_denoised, path_trace,
                                 diagnostic_aovs, sample_first, samples,
                                 filter_table, parameters);
      };
  return kernel;
}

RenderSampleKernel
build_path_sample_kernel(const PathKernelConfig &config) noexcept {
  const auto block_size = resolve_megakernel_block_size(config);
  RenderSampleKernel kernel =
      [&config, block_size](
          BufferFloat4 combined, BufferFloat4 normal, BufferFloat4 albedo,
          BufferFloat4 light_passes, BufferUInt sample_count,
          BufferFloat4 volume_guiding_raw, BufferUInt volume_guiding_denoised,
          BufferFloat4 path_trace, BufferFloat4 diagnostic_aovs,
          UInt sample_first, UInt,
          BufferFloat filter_table,
          Var<RenderKernelParameters> parameters) noexcept {
        set_block_size(block_size.x, block_size.y, block_size.z);
        emit_per_sample_path_program(
            config, PathCoroutineCutPolicy::none, {}, combined, normal, albedo,
            light_passes, sample_count, volume_guiding_raw,
            volume_guiding_denoised, path_trace, diagnostic_aovs,
            sample_first, filter_table, parameters);
      };
  return kernel;
}

RenderCoroutine build_path_coroutine(const PathKernelConfig &config,
                                     PathCoroutineCutPolicy cut_policy,
                                     WavefrontPixelOrder order) {
  LUISA_ASSERT(cut_policy != PathCoroutineCutPolicy::none,
               "A path coroutine requires at least one suspension policy.");
  return RenderCoroutine{
      [&config, cut_policy, order](
          BufferFloat4 combined, BufferFloat4 normal, BufferFloat4 albedo,
          BufferFloat4 light_passes, BufferUInt sample_count,
          BufferFloat4 volume_guiding_raw, BufferUInt volume_guiding_denoised,
          BufferFloat4 path_trace, BufferFloat4 diagnostic_aovs,
          UInt sample_first, UInt samples,
          BufferFloat filter_table,
          Var<RenderKernelParameters> parameters) noexcept {
        static_cast<void>(samples);
        emit_per_sample_path_program(
            config, cut_policy, order, combined, normal, albedo, light_passes,
            sample_count, volume_guiding_raw, volume_guiding_denoised,
            path_trace, diagnostic_aovs, sample_first, filter_table,
            parameters);
      }};
}

} // namespace psycles::luisa_backend::detail
