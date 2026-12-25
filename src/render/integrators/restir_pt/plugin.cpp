#include "../../schedule/queues/buffer_clear.h"
#include "../../schedule/coro/wavefront_step.h"
#include "candidates.h"
#include "../../schedule/queues/command_batch.h"
#include "buffers.h"
#include "../../sensors/raster_layout.h"
#include "../transport/ris/init.h"
#include <psycles/platform/device_execution.h>
#include "../transport/ris/replay.h"
#include "../transport/ris/reuse.h"

#include "../../schedule/builder.h"
#include "../../schedule/executor.h"
#include "../../schedule/host_profiler_hook.h"

#include <psycles/core/fast_div.h>
#include <psycles/compiler/svm/closure_usage.h>
#include <psycles/render/shaders/closures/closure.h>
#include "../registry/runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>

namespace psycles::render::detail {
namespace {

using namespace bidir;
using namespace ris;

[[nodiscard]] inline std::uint32_t host_hash32(std::uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

[[nodiscard]] RestirSpatialOffsetsGpu make_spatial_xor_offsets(
    std::uint32_t seed,
    std::uint32_t k_count,
    float rad_px) noexcept {
  RestirSpatialOffsetsGpu out{};
  const std::uint32_t K = std::clamp(k_count, 1u, kRestirMaxNeighbors);
  out.k_count = K;
  std::uint32_t rng = host_hash32(seed ^ 0x243f6a88u);
  auto next_u32 = [&]() noexcept -> std::uint32_t {
    rng = host_hash32(rng + 0x9e3779b9u);
    return rng;
  };
  out.ox = next_u32() & 0xfffu;
  out.oy = next_u32() & 0xfffu;

  const std::uint32_t max_r = std::max(1u, static_cast<std::uint32_t>(std::round(rad_px)));
  std::uint32_t pow2 = 1u;
  while (pow2 < max_r && pow2 < 256u) {
    pow2 <<= 1u;
  }
  const std::uint32_t mask_bound = std::max(1u, pow2 - 1u);

  std::uint32_t mxs[kRestirMaxNeighbors]{};
  std::uint32_t mys[kRestirMaxNeighbors]{};
  for (std::uint32_t k = 0u; k < K; ++k) {
    std::uint32_t mx = 1u;
    std::uint32_t my = 0u;
    for (std::uint32_t attempt = 0u; attempt < 64u; ++attempt) {
      const float frac = (static_cast<float>(k) + 0.5f) / static_cast<float>(K);
      const std::uint32_t local_r =
          std::max(1u, static_cast<std::uint32_t>(std::ceil(frac * static_cast<float>(max_r))));
      std::uint32_t p2 = 1u;
      while (p2 < local_r && p2 < 256u) {
        p2 <<= 1u;
      }
      const std::uint32_t mb = std::min(mask_bound, std::max(1u, p2 * 2u - 1u));
      mx = next_u32() & mb;
      my = next_u32() & mb;
      if (mx == 0u && my == 0u) {
        continue;
      }
      if (static_cast<float>(mx * mx + my * my) > static_cast<float>(max_r * max_r) * 2.25f &&
          attempt < 48u) {
        continue;
      }
      bool dup = false;
      for (std::uint32_t j = 0u; j < k; ++j) {
        if (mxs[j] == mx && mys[j] == my) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        break;
      }
    }
    mxs[k] = mx;
    mys[k] = my;
  }
  out.mx0 = mxs[0]; out.my0 = mys[0];
  out.mx1 = mxs[1]; out.my1 = mys[1];
  out.mx2 = mxs[2]; out.my2 = mys[2];
  out.mx3 = mxs[3]; out.my3 = mys[3];
  out.mx4 = mxs[4]; out.my4 = mys[4];
  out.mx5 = mxs[5]; out.my5 = mys[5];
  out.mx6 = mxs[6]; out.my6 = mys[6];
  out.mx7 = mxs[7]; out.my7 = mys[7];
  return out;
}

class RestirPtRunner final : public CustomIntegratorRunner, public RenderMemoryProvider {
public:
  static constexpr std::string_view key{"restir_pt"};

  RestirPtRunner(const PathKernelConfig &config,
                 const PathKernelExecutorConfig &exec_cfg,
                 scene::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera.projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)} {
    if (_scene->shader_runtime) {
      const auto smask = _scene->shader_runtime->compilation.surface_closure_usage.surface_closure_mask;
      const auto diff_bit = compiler::svm::ClosureUsage::bit(shaders::closure::type_diffuse);
      const bool pure_diff_only =
          (smask != 0ull) && ((smask & ~diff_bit) == 0ull) && _scene->curve_geometries.empty();
      _has_non_lambertian = !pure_diff_only;
    }
    const char *prof_env = std::getenv("PSYCLES_RESTIR_PROFILE");
    _profile = (prof_env != nullptr && prof_env[0] == '1');

    const bool is_cpu = platform::execution_policy(_scene->device).is_scalar_cpu();
    _clear_counts.compile(_scene->device, _enable_cache);
    _clear_values.compile(_scene->device, _enable_cache);
    compile_kernels(is_cpu);
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return _buffers.plan(restir_pt::Shape::for_render(request));
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    maybe_register_host_profile_dump();
    [[maybe_unused]] auto _hp = detail::host_profile_zone("psycles.restir_pt.render");
    const std::uint32_t width = std::max(dispatch.width, 1u);
    const std::uint32_t height = std::max(dispatch.height, 1u);
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const auto shape = restir_pt::Shape::for_render(
        _int_cfg, pixel_count, dispatch.parameters.max_bounces);
    const auto max_depth = shape.depth;
    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const bool is_cpu = platform::execution_policy(_scene->device).is_scalar_cpu();

    const std::uint32_t spatial_rounds = std::min(_int_cfg.restir_spatial_rounds, 4u);
    const auto spatial_k = shape.neighbors;
    const float spatial_radius = std::max(_int_cfg.restir_spatial_radius, 1.0f);
    const float m_cap = static_cast<float>(std::max(_int_cfg.restir_m_cap, 1u));
    const bool use_temporal = shape.temporal;
    const float tau_r = std::clamp(_int_cfg.restir_roughness_threshold, 0.0f, 1.0f);
    const float d_min = std::max(_int_cfg.restir_min_distance, 0.0f);

    auto &b = _buffers;
    const auto growth = b.reserve(_scene->device, shape);
    if (growth.film) { _accum_passes = 0u; }
    if (growth.film || growth.history) { _has_prev_pass = false; }
    const auto deep_cap = static_cast<std::uint32_t>(shape.deep());

    if (is_first_batch || _accum_passes == 0u) {
      _clear_values(stream, b.accum_rgb, pixel_count * 3u);
      _accum_passes = 0u;
      _has_prev_pass = false;
    }

    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const auto vis_cap = static_cast<std::uint32_t>(shape.visibility());
    const std::uint32_t init_gs = is_cpu ? pixel_count : std::min(pixel_count, 65536u);
    const std::uint32_t deep_disp = is_cpu ? deep_cap : std::min(deep_cap, 131072u);
    const auto di_cap = static_cast<std::uint32_t>(shape.direct());
    const std::uint32_t di_disp = is_cpu ? di_cap : std::min(di_cap, 131072u);
    const std::uint32_t vis_gs = is_cpu ? vis_cap : std::min(vis_cap, 131072u);
    const std::uint32_t x2_gs = is_cpu ? vis_cap : std::min(vis_cap, 65536u);
    constexpr std::uint32_t kTemporalEpoch = 8u;

    double prof_init_ms = 0.0, prof_cam_ms = 0.0, prof_tr1_ms = 0.0, prof_pr1_ms = 0.0;
    double prof_vis1_ms = 0.0, prof_trd_ms = 0.0, prof_indd_ms = 0.0, prof_visd_ms = 0.0;
    double prof_fin_ms = 0.0, prof_acc_ms = 0.0;
    double prof_sp_lam_ms = 0.0, prof_sp_nl_ms = 0.0, prof_sp_vis_ms = 0.0;
    double prof_sp_x2_ms = 0.0, prof_sp_res_ms = 0.0;
    const auto layout = sensors::RasterLayout::from(dispatch.parameters);
    const auto cam_wdiv = core::make_fast_div_u32(cam_params.window_w);
    const auto spatial_wdiv = core::make_fast_div_u32(width);

    for (std::uint32_t s = 0u; s < total_samples; ++s) {
      const std::uint32_t pass_id = dispatch.sample_first + s;
      const bool do_temporal =
          use_temporal && _has_prev_pass && ((_accum_passes % kTemporalEpoch) != 0u);
      // An empty queue for one sample says nothing about later paths.
      // Only the compiled closure set can eliminate a phase for all samples.
      scheduler::CommandBatch batch{stream, luisa::compute::CommandList{}, !_profile};
      auto prof_stamp = [&]() -> double {
        batch.flush();
        stream << synchronize();
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
      };

      const double t0 = _profile ? prof_stamp() : 0.0;

      {
      [[maybe_unused]] auto _hp_init = detail::host_profile_zone("psycles.restir_pt.init");
      // ------------------------------------------------------------------
      // Phase 1: Ultra-Lean Coalesced SoA Initial Candidate Generation
      // ------------------------------------------------------------------
      batch.push((*_aux_kernels.init_cam_k)(b.closest.active_a, b.closest.trace_rays,
                                           b.current.di_fw, b.di_em_fw, b.current.gi_fw, b.current.m_pair, b.primary.fb,
                                           b.gi_init_wsum, b.gi_init_rng, b.rc_meta_valid, b.rc_sum_F, b.rc_sum_Ltail,
                                           b.current.x2_nee, b.direct_emit, b.counters,
                                           dispatch.filter_table, dispatch.has_pixel_filter() ? 1u : 0u,
                                           dispatch.parameters, cam_params, pixel_count, pass_id,
                                           cam_wdiv.mul, cam_wdiv.shift)
                    .dispatch(pixel_count));
      const double t_cam = _profile ? prof_stamp() : 0.0;
      if (_profile) prof_cam_ms += t_cam - t0;

      // Primary trace, then the initial direct-light reservoir.
      batch.push((*_aux_kernels.trace_closest_gs_k)(
                     b.closest.trace_rays, b.closest.trace_hits, b.counters, 0u, kInvalidId, pixel_count)
                     .dispatch(pixel_count));
      const double t_tr1 = _profile ? prof_stamp() : 0.0;
      if (_profile) prof_tr1_ms += t_tr1 - t_cam;

      batch.push((*_candidates.primary)(b.closest.trace_rays, b.closest.trace_hits, b.init_walks,
                                    b.primary.ng_depth, b.primary.p_flags, b.primary.ns_scale,
                                    b.primary.alb, b.primary.beta, b.primary.wi_bu, b.primary.ip_bv,
                                    b.primary.fb, b.current.m_pair, b.direct_emit, b.closest.active_b, b.trace_rays_b,
                                    b.init_di_rays, b.init_di_fw_pl, b.init_di_geom_pl,
                                    b.counters, pixel_count,
                                    dispatch.parameters, max_depth, pass_id, tau_r)
                     .dispatch(pixel_count));
      std::swap(b.closest.trace_rays, b.trace_rays_b);
      const double t_pr1 = _profile ? prof_stamp() : 0.0;
      if (_profile) prof_pr1_ms += t_pr1 - t_tr1;

      batch.push((*_aux_kernels.init_di_vis_k)(b.init_di_rays, b.init_di_fw_pl, b.init_di_geom_pl,
                                              b.counters, 2u, di_cap,
                                              b.direct_emit, b.current.di_fw, b.current.di_geom)
                     .dispatch(di_disp));
      batch.flush(); // end of init primary+vis batch
      if (_profile) prof_vis1_ms += prof_stamp() - t_pr1;

      // The primary shader wrote B. Indirect candidates resume there and
      // trace_closest clears the opposite counter in the same dispatch.
      const scheduler::WavefrontRange indirect{
          .first_depth = 2u, .end_depth = max_depth + 2u, .completed = 1u};
      scheduler::record_wavefront_steps(b.closest.active_a, b.closest.active_b, indirect,
                                         [&](std::uint32_t d, auto queues) {
        auto [in_act, out_act, in_off, out_off] = queues;
        const double td0 = _profile ? prof_stamp() : 0.0;
        batch.push((*_aux_kernels.trace_closest_gs_k)(
                       b.closest.trace_rays, b.closest.trace_hits, b.counters, in_off, out_off, pixel_count)
                       .dispatch(init_gs));
        const double td1 = _profile ? prof_stamp() : 0.0;
        if (_profile) prof_trd_ms += td1 - td0;

        const bool run_smooth_vis = d <= max_depth;
        if (run_smooth_vis) {
          batch.flush(); // order counter[2] clear after prior dispatches
          _clear_counts(stream, b.counters.view(2u, 1u), 1u);
        }

        batch.push((*_candidates.indirect)(b.init_walks, in_act, b.closest.trace_hits,
                                      b.primary.ng_depth, b.primary.p_flags, b.primary.ns_scale,
                                      b.primary.alb, b.primary.beta, b.primary.wi_bu, b.primary.ip_bv,
                                      b.primary.fb, b.current.m_pair, b.direct_emit, b.di_em_fw, b.di_em_geom,
                                      b.current.gi_fw, b.current.gi_geom, b.gi_init_wsum, b.gi_init_rng,
                                      b.rc_meta, b.rc_meta_valid, b.rc_sum_F, b.rc_sum_Ltail,
                                      out_act, b.closest.trace_rays,
                                      b.init_deep_rays, b.init_deep_payloads,
                                      b.init_smooth_rays, b.init_smooth_payloads,
                                      b.init_delayed_di_rays, b.init_delayed_di_fw_pl, b.init_delayed_di_geom_pl,
                                      b.counters,
                                      in_off, out_off, pixel_count, deep_cap, di_cap,
                                      dispatch.parameters, d, max_depth, pass_id, tau_r, d_min)
                       .dispatch(init_gs));
        const double td2 = _profile ? prof_stamp() : 0.0;
        if (_profile) prof_indd_ms += td2 - td1;

        if (run_smooth_vis) {
          batch.push((*_aux_kernels.init_deep_vis_k)(b.init_smooth_rays, b.init_smooth_payloads,
                                                     b.counters, 2u, pixel_count,
                                                     b.direct_emit, b.current.gi_fw, b.current.gi_geom, b.gi_init_wsum, b.gi_init_rng,
                                                     b.rc_sum_F, b.rc_sum_Ltail, b.current.x2_nee)
                         .dispatch(init_gs));
          batch.flush(); // one submit per indirect bounce
          if (_profile) prof_visd_ms += prof_stamp() - td2;
        } else {
          batch.flush();
        }
      });

      // Drain reconnected and delayed direct visibility after all bounces.
      const double tvd0 = _profile ? prof_stamp() : 0.0;
      if (max_depth >= 2u) {
        batch.push((*_aux_kernels.init_deep_vis_k)(b.init_deep_rays, b.init_deep_payloads,
                                                  b.counters, 3u, deep_cap,
                                                  b.direct_emit, b.current.gi_fw, b.current.gi_geom, b.gi_init_wsum, b.gi_init_rng,
                                                  b.rc_sum_F, b.rc_sum_Ltail, b.current.x2_nee)
                       .dispatch(deep_disp));
        if (_has_non_lambertian) {
          batch.push((*_aux_kernels.init_di_vis_k)(b.init_delayed_di_rays, b.init_delayed_di_fw_pl, b.init_delayed_di_geom_pl,
                                                  b.counters, 4u, di_cap,
                                                  b.direct_emit, b.current.di_fw, b.current.di_geom)
                         .dispatch(di_disp));
        }
      }
      batch.flush();
      const double tvd1 = _profile ? prof_stamp() : 0.0;
      if (_profile) prof_visd_ms += tvd1 - tvd0;

      const double tf0 = _profile ? prof_stamp() : 0.0;
      batch.push((*_aux_kernels.init_finalize_k)(b.current.di_fw, b.current.di_geom, b.di_em_fw, b.di_em_geom,
                                                b.current.gi_fw, b.current.gi_geom, b.gi_init_wsum, b.gi_init_rng, b.current.m_pair,
                                                b.rc_meta, b.rc_meta_valid, b.rc_sum_F, b.rc_sum_Ltail,
                                                b.current.x2_nee, pixel_count, pass_id, layout)
                     .dispatch(pixel_count));
      batch.flush();
      const double tf1 = _profile ? prof_stamp() : 0.0;
      if (_profile) {
        prof_fin_ms += tf1 - tf0;
        prof_init_ms += tf1 - t0;
      }
      } // psycles.restir_pt.init

      // ------------------------------------------------------------------
      // Phase 2: Optional Offline Pass-to-Pass Temporal Reuse (DI + GI)
      // ------------------------------------------------------------------
      if (do_temporal && _reuse_kernels.temporal_prep_k && _reuse_kernels.temporal_merge_k) {
        [[maybe_unused]] auto _hp_temporal = detail::host_profile_zone("psycles.restir_pt.temporal");
        batch.flush();
        _clear_counts(stream, b.counters, 3u);
        batch.push((*_reuse_kernels.temporal_prep_k)(
                       b.primary.ng_depth, b.primary.p_flags, b.primary.ns_scale,
                       b.primary.alb, b.primary.beta, b.primary.wi_bu, b.primary.ip_bv,
                       b.previous.ng_depth, b.primary.fb, b.previous.fb,
                       b.history.di_fw, b.history.di_geom, b.history.gi_fw, b.history.gi_geom,
                       b.shift_di, b.shift_gi, b.rc_vis_items, b.counters,
                       vis_cap, pixel_count, 0u, dispatch.parameters, tau_r, d_min)
                       .dispatch(pixel_count));
        batch.push((*_shift_kernels.trace_rc_vis_k)(
                       b.rc_vis_items, b.counters, 0u, 1u, vis_cap, b.x2_svm_queue,
                       b.history.di_geom, b.history.gi_geom, b.shift_di, b.shift_gi)
                       .dispatch(vis_gs));
        if (_has_non_lambertian) {
          batch.push((*_shift_kernels.eval_x2_svm_k)(
                         b.rc_vis_items, b.x2_svm_queue, b.counters, 1u, vis_cap,
                         b.history.gi_geom, b.history.x2_nee, b.shift_gi, dispatch.parameters, tau_r)
                         .dispatch(x2_gs));
        }
        batch.flush(); // order counter clear after first temporal direction
        _clear_counts(stream, b.counters, 3u);
        batch.push((*_reuse_kernels.temporal_prep_k)(
                       b.previous.ng_depth, b.previous.p_flags, b.previous.ns_scale,
                       b.previous.alb, b.previous.beta, b.previous.wi_bu, b.previous.ip_bv,
                       b.primary.ng_depth, b.previous.fb, b.primary.fb,
                       b.current.di_fw, b.current.di_geom, b.current.gi_fw, b.current.gi_geom,
                       b.shift_di, b.shift_gi, b.rc_vis_items, b.counters,
                       vis_cap, pixel_count, 1u, dispatch.parameters, tau_r, d_min)
                       .dispatch(pixel_count));
        batch.push((*_shift_kernels.trace_rc_vis_k)(
                       b.rc_vis_items, b.counters, 0u, 1u, vis_cap, b.x2_svm_queue,
                       b.current.di_geom, b.current.gi_geom, b.shift_di, b.shift_gi)
                       .dispatch(vis_gs));
        if (_has_non_lambertian) {
          batch.push((*_shift_kernels.eval_x2_svm_k)(
                         b.rc_vis_items, b.x2_svm_queue, b.counters, 1u, vis_cap,
                         b.current.gi_geom, b.current.x2_nee, b.shift_gi, dispatch.parameters, tau_r)
                         .dispatch(x2_gs));
        }

        const std::uint32_t t_seed = host_hash32(dispatch.parameters.seed ^ (pass_id * 0x85ebca6bu + 17u));
        batch.push((*_reuse_kernels.temporal_merge_k)(
                       b.primary.ng_depth, b.previous.ng_depth,
                       b.current.di_fw, b.current.di_geom, b.history.di_fw, b.history.di_geom,
                       b.current.gi_fw, b.current.gi_geom, b.history.gi_fw, b.history.gi_geom,
                       b.current.x2_nee, b.history.x2_nee, b.current.m_pair, b.history.m_pair,
                       b.primary.fb, b.previous.fb,
                       b.shift_di, b.shift_gi,
                       b.next.di_fw, b.next.di_geom, b.next.gi_fw, b.next.gi_geom, b.next.x2_nee, b.next.m_pair,
                       pixel_count, std::min(m_cap, 12.0f), t_seed, layout)
                       .dispatch(pixel_count));
        std::swap(b.current, b.next);
        batch.flush();
      }

      // ------------------------------------------------------------------
      // Phase 3: Fused Lambertian Hardware-RT + Compacted Non-Lambertian Spatial Reuse
      // ------------------------------------------------------------------
      const std::uint32_t eff_rounds =
          (do_temporal && spatial_rounds > 1u) ? 1u : spatial_rounds;

      {
      [[maybe_unused]] auto _hp_spatial = detail::host_profile_zone("psycles.restir_pt.spatial");
      for (std::uint32_t r = 0u; r < eff_rounds; ++r) {
        const float rad_r = std::max(2.0f, spatial_radius * std::pow(0.5f, static_cast<float>(r)));
        const std::uint32_t r_seed = host_hash32(
            dispatch.parameters.seed ^ (pass_id * 0x9e3779b9u) ^ (r * 0x7f4a7c15u + 31u));
        const auto off = make_spatial_xor_offsets(r_seed, spatial_k, rad_r);

        const double tl0 = _profile ? prof_stamp() : 0.0;
        batch.flush();
        _clear_counts(stream, b.counters, 3u);
        batch.push((*_shift_kernels.spatial_shift_lambert_k)(
                       b.primary.ng_depth, b.primary.p_flags, b.primary.ns_scale,
                       b.primary.alb, b.primary.beta, b.primary.ip_bv,
                       b.current.di_fw, b.current.di_geom, b.current.gi_fw, b.current.gi_geom, b.current.m_pair, b.primary.fb,
                       b.shift_di, b.shift_gi, b.rc_vis_items, b.x2_svm_queue,
                       b.nonlamb_queue, b.counters, vis_cap, width, height, off, d_min,
                       spatial_wdiv.mul, spatial_wdiv.shift)
                       .dispatch(pixel_count));
        batch.flush();
        if (_profile) prof_sp_lam_ms += prof_stamp() - tl0;

        if (_has_non_lambertian) {
          const double tn0 = _profile ? prof_stamp() : 0.0;
          batch.push((*_reuse_kernels.spatial_prep_nonlamb_k)(
                         b.nonlamb_queue, b.primary.ng_depth, b.primary.p_flags,
                         b.primary.beta, b.primary.wi_bu, b.primary.ip_bv,
                         b.current.di_fw, b.current.di_geom, b.current.gi_fw, b.current.gi_geom, b.primary.fb,
                         b.rc_vis_items, b.counters, vis_cap, dispatch.parameters,
                         width, height, off, tau_r, d_min,
                         spatial_wdiv.mul, spatial_wdiv.shift)
                         .dispatch(init_gs));
          const double tn1 = _profile ? prof_stamp() : 0.0;
          if (_profile) prof_sp_nl_ms += tn1 - tn0;

          batch.push((*_shift_kernels.trace_rc_vis_k)(
                         b.rc_vis_items, b.counters, 0u, 1u, vis_cap, b.x2_svm_queue,
                         b.current.di_geom, b.current.gi_geom, b.shift_di, b.shift_gi)
                         .dispatch(vis_gs));
          batch.flush();
          if (_profile) prof_sp_vis_ms += prof_stamp() - tn1;

          const double tx0 = _profile ? prof_stamp() : 0.0;
          batch.push((*_shift_kernels.eval_x2_svm_k)(
                         b.rc_vis_items, b.x2_svm_queue, b.counters, 1u, vis_cap,
                         b.current.gi_geom, b.current.x2_nee, b.shift_gi, dispatch.parameters, tau_r)
                         .dispatch(x2_gs));
          batch.flush();
          if (_profile) prof_sp_x2_ms += prof_stamp() - tx0;
        }

        const double tr0 = _profile ? prof_stamp() : 0.0;
        const std::uint32_t copy_geom = ((r + 1u < eff_rounds) || use_temporal) ? 1u : 0u;
        batch.push((*_reuse_kernels.spatial_resample_k)(
                       b.primary.ng_depth, b.current.di_fw, b.current.di_geom,
                       b.current.gi_fw, b.current.gi_geom, b.current.x2_nee, b.current.m_pair, b.primary.fb,
                       b.shift_di, b.shift_gi,
                       b.next.di_fw, b.next.di_geom, b.next.gi_fw, b.next.gi_geom, b.next.x2_nee, b.next.m_pair,
                       width, height, off, m_cap, r_seed ^ 0x517cc1b7u, copy_geom, layout)
                       .dispatch(pixel_count));
        std::swap(b.current, b.next);
        batch.flush();
        if (_profile) prof_sp_res_ms += prof_stamp() - tr0;
      }
      } // psycles.restir_pt.spatial

      // ------------------------------------------------------------------
      // Phase 4: Accumulate Pass Estimate (direct_emit + DI + GI)
      // ------------------------------------------------------------------
      _accum_passes += 1u;
      const double ta0 = _profile ? prof_stamp() : 0.0;
      batch.push((*_aux_kernels.accum_k)(b.direct_emit, b.current.di_fw, b.current.gi_fw, b.accum_rgb,
                                        dispatch.combined, dispatch.sample_count,
                                        pixel_count, _accum_passes)
                     .dispatch(pixel_count));
      batch.flush();
      if (_profile) prof_acc_ms += prof_stamp() - ta0;

      if (use_temporal) {
        std::swap(b.history, b.current);
        std::swap(b.previous, b.primary);
        _has_prev_pass = true;
      }
    }

    if (_profile) {
      const double inv = 1.0 / static_cast<double>(total_samples);
      std::cout << "[ReSTIR Profile v5] passes=" << total_samples
                << " non_lambertian=" << _has_non_lambertian
                << " | init=" << prof_init_ms * inv
                << "ms (cam=" << prof_cam_ms * inv
                << " tr1=" << prof_tr1_ms * inv
                << " pr1=" << prof_pr1_ms * inv
                << " vis1=" << prof_vis1_ms * inv
                << " trd=" << prof_trd_ms * inv
                << " indd=" << prof_indd_ms * inv
                << " visd=" << prof_visd_ms * inv
                << " fin=" << prof_fin_ms * inv
                << ") acc=" << prof_acc_ms * inv
                << "ms | sp_lam=" << prof_sp_lam_ms * inv
                << "ms sp_nl=" << prof_sp_nl_ms * inv
                << "ms sp_vis=" << prof_sp_vis_ms * inv
                << "ms sp_x2=" << prof_sp_x2_ms * inv
                << "ms sp_res=" << prof_sp_res_ms * inv << "ms\n";
    }
  }

private:
  void compile_kernels(bool is_cpu) {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    ShaderOption opt{};
    opt.enable_cache = _enable_cache;

    restir_compile_init_aux_kernels(scene, is_cpu, opt, _aux_kernels);
    restir_compile_shift_kernels(scene, proj, is_cpu, _has_non_lambertian,
                                 opt, _shift_kernels);
    restir_compile_reuse_kernels(scene, proj, is_cpu, _int_cfg.restir_temporal_reuse,
                                 _has_non_lambertian, opt, _reuse_kernels);
    _candidates.compile(scene, proj, is_cpu, _has_non_lambertian, opt);
  }

  std::shared_ptr<SceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  scene::IntegratorConfig _int_cfg;
  restir_pt::CandidateKernels _candidates;
  scheduler::BufferClear<luisa::uint> _clear_counts;
  scheduler::BufferClear<float> _clear_values;
  RestirInitAuxKernels _aux_kernels;
  RestirShiftKernels _shift_kernels;
  RestirReuseKernels _reuse_kernels;

  std::uint32_t _accum_passes{0u};
  bool _has_prev_pass{false};
  bool _has_non_lambertian{true};
  bool _profile{false};

  restir_pt::Buffers _buffers;
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_restir_pt_integrator_plugin() noexcept {
  return std::make_shared<QueuedRunnerPlugin<RestirPtRunner, restir_pt::Buffers>>();
}

} // namespace psycles::render::detail
