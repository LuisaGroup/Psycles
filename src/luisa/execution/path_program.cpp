#include "../path_kernel_builder.h"
#include "../path_kernel_transitions.h"
#include "../detail/fast_u32_div.h"
#include "../film/path_kernel_film.h"
#include "../ooc_instance_partition_cache.h"

#include <psycles/luisa/device_execution.h>
#include <psycles/luisa/integrator.h>
#include <luisa/ast/function_builder.h>
#include <luisa/core/logging.h>
#include <luisa/dsl/coro_func.h>

#include <cstdint>
#include <memory>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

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
    // An inline estimator may have no ray queues. Give only such programs
    // a continuation at the handoff to film, so staged compilation keeps
    // the same coroutine lowering path even for a constant sample.
    if (cut_policy == PathCoroutineCutPolicy::cycles_wavefront &&
        !config.integrator->capabilities().uses_cycles_stage_partition &&
        !luisa::compute::detail::FunctionBuilder::current()->may_suspend()) {
      $suspend(path_transition::resolve_sample);
    }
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
