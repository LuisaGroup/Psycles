#include "restir_pt_init_aux.h"
#include "restir_pt_replay.h"
#include "restir_pt_reuse.h"

#include "../path_kernel_builder.h"
#include "../path_kernel_executor.h"
#include "../detail/host_profiler_hook.h"
#include "../path_tracer_light_tree.h"

#include <psycles/compiler/cycles_svm_closure_usage.h>
#include <psycles/compiler/cycles_svm_types.h>
#include <psycles/luisa/cycles_closure.h>
#include <psycles/luisa/integrator.h>
#include <psycles/sampling/pixel_filter.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;
using namespace restir_pt;
using luisa::compute::isinf;
using luisa::compute::isnan;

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

// Accumulates kernel dispatches into a single CommandList for one phase and submits
// once at phase boundaries. When disabled (profiling or probe passes), dispatches go
// straight to the stream exactly as before. Buffer handles are captured by value at
// `push` time, and `flush` is called before any stream-side clear or readback.
struct RestirBatchSubmitter {
  Stream &stream;
  bool enabled{true};
  luisa::compute::CommandList cmd;

  RestirBatchSubmitter(Stream &s, bool en) : stream{s}, enabled{en} {}

  template<typename CmdT>
  void push(CmdT &&c) noexcept {
    if (enabled) {
      cmd << std::forward<CmdT>(c);
    } else {
      stream << std::forward<CmdT>(c);
    }
  }

  void flush() {
    if (!cmd.empty()) {
      stream << cmd.commit();
    }
  }
};

class RestirPtRunner final : public CustomIntegratorRunner {
public:
  RestirPtRunner(const PathKernelConfig &config,
                 const PathKernelExecutorConfig &exec_cfg,
                 contract::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera_projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(*config.scene)} {
    if (_scene->cycles_svm) {
      _shader_count = static_cast<std::uint32_t>(
          std::max<std::size_t>(1u, _scene->cycles_svm->compilation.kernel_shaders.size()));
      for (const auto &ks : _scene->cycles_svm->compilation.kernel_shaders) {
        if ((ks.flags & static_cast<int>(compiler::cycles_svm::SD_HAS_EMISSION)) != 0 &&
            (ks.flags & static_cast<int>(compiler::cycles_svm::SD_HAS_CONSTANT_EMISSION)) == 0) {
          _has_nonconst_emission = true;
          break;
        }
      }
      const auto smask = _scene->cycles_svm->compilation.surface_closure_usage.surface_closure_mask;
      const auto diff_bit = compiler::cycles_svm::ClosureUsage::bit(cycles_closure::type_diffuse);
      const bool pure_diff_only =
          (smask != 0ull) && ((smask & ~diff_bit) == 0ull) && _scene->curve_geometries.empty();
      _has_non_lambertian = !pure_diff_only;
    }
    _use_light_tree =
        (_scene->light_tree_node_count > 0u) &&
        (_scene->light_tree_emitter_count > 0u) &&
        (_scene->light_tree_root != ~std::uint32_t{0u}) &&
        (_light_meta.light_dist_count >= 8u);
    _di_ris_candidates = _use_light_tree
                             ? std::min<std::uint32_t>(_light_meta.light_dist_count, 8u)
                             : ((_light_meta.light_dist_count >= 4u)
                                    ? std::min<std::uint32_t>(_light_meta.light_dist_count, 16u)
                                    : 1u);
    _gi_ris_candidates = 1u;
    const char *prof_env = std::getenv("PSYCLES_RESTIR_PROFILE");
    _profile = (prof_env != nullptr && prof_env[0] == '1');

    const bool is_cpu = _scene->device.backend_name() == "fallback";
    _tracer.initialize(_scene, _enable_cache);
    ensure_kernels(is_cpu);
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    maybe_register_host_profile_dump();
    [[maybe_unused]] auto _hp = detail::host_profile_zone("psycles.restir_pt.render");
    const std::uint32_t width = std::max(dispatch.width, 1u);
    const std::uint32_t height = std::max(dispatch.height, 1u);
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t max_depth = std::clamp(dispatch.parameters.max_bounces, 1u, kRestirMaxDepth);
    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const bool is_cpu = _scene->device.backend_name() == "fallback";

    const std::uint32_t spatial_rounds = std::min(_int_cfg.restir_spatial_rounds, 4u);
    const std::uint32_t spatial_k = std::clamp(_int_cfg.restir_spatial_neighbors, 1u, kRestirMaxNeighbors);
    const float spatial_radius = std::max(_int_cfg.restir_spatial_radius, 1.0f);
    const float m_cap = static_cast<float>(std::max(_int_cfg.restir_m_cap, 1u));
    const bool use_temporal = _int_cfg.restir_temporal_reuse;
    const float tau_r = std::clamp(_int_cfg.restir_roughness_threshold, 0.0f, 1.0f);
    const float d_min = std::max(_int_cfg.restir_min_distance, 0.0f);

    const std::uint32_t max_k = std::max(spatial_k, 2u);
    const std::uint32_t deep_cap = pixel_count * std::max<std::uint32_t>(max_depth, 4u);
    ensure_buffers(pixel_count, max_k, deep_cap, use_temporal);

    if (!_baked_shader_em) {
      if (_has_nonconst_emission && _aux_kernels.bake_shader_em_k) {
        stream << (*_aux_kernels.bake_shader_em_k)(_shader_const_em, dispatch.parameters, _shader_count)
                      .dispatch(_shader_count);
      }
      _baked_shader_em = true;
    }

    if (is_first_batch || _accum_passes == 0u) {
      _tracer.clear_f32(stream, _accum_rgb, pixel_count * 3u);
      _accum_passes = 0u;
      _has_prev_pass = false;
      _probed_scene = false;
      _skip_nonlamb_prep = !_has_non_lambertian;
      _skip_x2_svm = !_has_non_lambertian;
      _skip_smooth_nee = false;
      _skip_delayed_di = !_has_non_lambertian;
    }

    const PixelWindow win{.x = 0u, .y = 0u, .width = width, .height = height};
    const auto cam_params = build_bidir_camera_params(dispatch.parameters, _camera_projection, win);
    const bool has_filter =
        dispatch.filter_table.size() >= sampling::pixel_filter_table_size;
    auto filter_view = has_filter ? dispatch.filter_table : _dummy_filter.view();

    const std::uint32_t shift_cap = pixel_count * max_k;
    const std::uint32_t vis_cap = shift_cap * 2u;
    const std::uint32_t init_gs = is_cpu ? pixel_count : std::min(pixel_count, 65536u);
    const std::uint32_t deep_disp = is_cpu ? deep_cap : std::min(deep_cap, 131072u);
    const std::uint32_t di_cap = pixel_count * 2u;
    const std::uint32_t di_disp = is_cpu ? di_cap : std::min(di_cap, 131072u);
    const std::uint32_t vis_gs = is_cpu ? vis_cap : std::min(vis_cap, 131072u);
    const std::uint32_t x2_gs = is_cpu ? vis_cap : std::min(vis_cap, 65536u);
    constexpr std::uint32_t kTemporalEpoch = 8u;

    double prof_init_ms = 0.0, prof_cam_ms = 0.0, prof_tr1_ms = 0.0, prof_pr1_ms = 0.0;
    double prof_vis1_ms = 0.0, prof_trd_ms = 0.0, prof_indd_ms = 0.0, prof_visd_ms = 0.0;
    double prof_fin_ms = 0.0, prof_acc_ms = 0.0;
    double prof_sp_lam_ms = 0.0, prof_sp_nl_ms = 0.0, prof_sp_vis_ms = 0.0;
    double prof_sp_x2_ms = 0.0, prof_sp_res_ms = 0.0;
    const auto cam_wdiv = psycles::luisa_backend::detail::make_fast_div_u32(cam_params.window_w);
    const auto spatial_wdiv = psycles::luisa_backend::detail::make_fast_div_u32(width);

    RestirBatchSubmitter batch{stream, false};
    auto prof_stamp = [&]() -> double {
      batch.flush();
      stream << synchronize();
      return std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now().time_since_epoch())
          .count();
    };

    for (std::uint32_t s = 0u; s < total_samples; ++s) {
      const std::uint32_t pass_id = dispatch.sample_first + s;
      const bool do_temporal =
          use_temporal && _has_prev_pass && ((_accum_passes % kTemporalEpoch) != 0u);
      const bool do_probe_init = !is_cpu && !_probed_scene;
      batch.enabled = !_profile && !do_probe_init;

      const double t0 = _profile ? prof_stamp() : 0.0;

      {
      [[maybe_unused]] auto _hp_init = detail::host_profile_zone("psycles.restir_pt.init");
      // ------------------------------------------------------------------
      // Phase 1: Ultra-Lean Coalesced SoA Initial Candidate Generation
      // ------------------------------------------------------------------
      batch.push((*_aux_kernels.init_cam_k)(_active_a, _trace_rays,
                                           _di_fw_a, _di_em_fw, _gi_fw_a, _m_pair_a, _prim_fb_cur,
                                           _gi_init_wsum, _gi_init_rng, _rc_meta_valid, _rc_sum_F, _rc_sum_Ltail,
                                           _x2_nee_a, _direct_emit, _counters,
                                           filter_view, has_filter ? 1u : 0u,
                                           dispatch.parameters, cam_params, pixel_count, pass_id,
                                           cam_wdiv.mul, cam_wdiv.shift)
                    .dispatch(pixel_count));
      const double t_cam = _profile ? prof_stamp() : 0.0;
      if (_profile) prof_cam_ms += t_cam - t0;

      // d == 1: hardware RT primary trace + primary shade (M_di=32 fast-proxy RIS, 1 BSDF eval!)
      batch.push((*_shift_kernels.trace_closest_gs_k)(
                     _trace_rays, _trace_hits, _counters, 0u, kInvalidId, pixel_count)
                     .dispatch(pixel_count));
      const double t_tr1 = _profile ? prof_stamp() : 0.0;
      if (_profile) prof_tr1_ms += t_tr1 - t_cam;

      batch.push((*_init_primary_k)(_trace_rays, _trace_hits, _init_walks,
                                    _prim_ng_depth_cur, _prim_p_flags_cur, _prim_ns_scale_cur,
                                    _prim_alb_cur, _prim_beta_cur, _prim_wi_bu_cur, _prim_ip_bv_cur,
                                    _prim_fb_cur, _m_pair_a, _direct_emit, _active_b, _trace_rays_b,
                                    _init_di_rays, _init_di_fw_pl, _init_di_geom_pl,
                                    _shader_const_em, _counters, pixel_count,
                                    dispatch.parameters, max_depth, pass_id, tau_r)
                     .dispatch(pixel_count));
      std::swap(_trace_rays, _trace_rays_b);
      const double t_pr1 = _profile ? prof_stamp() : 0.0;
      if (_profile) prof_pr1_ms += t_pr1 - t_tr1;

      batch.push((*_aux_kernels.init_di_vis_k)(_init_di_rays, _init_di_fw_pl, _init_di_geom_pl,
                                              _counters, 2u, di_cap,
                                              _direct_emit, _di_fw_a, _di_geom_a)
                     .dispatch(di_disp));
      batch.flush(); // end of init primary+vis batch
      if (_profile) prof_vis1_ms += prof_stamp() - t_pr1;

      // d = 2 .. max_depth + 1: indirect GI bounces + primary specular chain (MistBox/Water/Glass!)
      for (std::uint32_t d = 2u; d <= max_depth + 1u; ++d) {
        const bool flip = ((d - 1u) & 1u) != 0u;
        auto &in_act = flip ? _active_b : _active_a;
        auto &out_act = flip ? _active_a : _active_b;
        const std::uint32_t in_off = flip ? 1u : 0u;
        const std::uint32_t out_off = flip ? 0u : 1u;

        const double td0 = _profile ? prof_stamp() : 0.0;
        batch.push((*_shift_kernels.trace_closest_gs_k)(
                       _trace_rays, _trace_hits, _counters, in_off, out_off, pixel_count)
                       .dispatch(init_gs));
        const double td1 = _profile ? prof_stamp() : 0.0;
        if (_profile) prof_trd_ms += td1 - td0;

        const bool run_smooth_vis = !_skip_smooth_nee && (d <= max_depth);
        if (run_smooth_vis) {
          batch.flush(); // order counter[2] clear after prior dispatches
          _tracer.clear_u32(stream, _counters.view(2u, 1u), 1u);
        }

        batch.push((*_init_indirect_k)(_init_walks, in_act, _trace_hits,
                                      _prim_ng_depth_cur, _prim_p_flags_cur, _prim_ns_scale_cur,
                                      _prim_alb_cur, _prim_beta_cur, _prim_wi_bu_cur, _prim_ip_bv_cur,
                                      _prim_fb_cur, _m_pair_a, _direct_emit, _di_em_fw, _di_em_geom,
                                      _gi_fw_a, _gi_geom_a, _gi_init_wsum, _gi_init_rng,
                                      _rc_meta, _rc_meta_valid, _rc_sum_F, _rc_sum_Ltail,
                                      out_act, _trace_rays,
                                      _init_deep_rays, _init_deep_payloads,
                                      _init_smooth_rays, _init_smooth_payloads,
                                      _init_delayed_di_rays, _init_delayed_di_fw_pl, _init_delayed_di_geom_pl,
                                      _shader_const_em, _counters,
                                      in_off, out_off, pixel_count, deep_cap, di_cap,
                                      dispatch.parameters, d, max_depth, pass_id, tau_r, d_min,
                                      _skip_smooth_nee ? 0u : 1u, _skip_delayed_di ? 0u : 1u)
                       .dispatch(init_gs));
        const double td2 = _profile ? prof_stamp() : 0.0;
        if (_profile) prof_indd_ms += td2 - td1;

        if (run_smooth_vis) {
          batch.push((*_aux_kernels.init_deep_vis_k)(_init_smooth_rays, _init_smooth_payloads,
                                                     _counters, 2u, pixel_count,
                                                     _direct_emit, _gi_fw_a, _gi_geom_a, _gi_init_wsum, _gi_init_rng,
                                                     _rc_sum_F, _rc_sum_Ltail, _x2_nee_a)
                         .dispatch(init_gs));
          batch.flush(); // one submit per indirect bounce
          if (_profile) prof_visd_ms += prof_stamp() - td2;
        } else {
          batch.flush();
        }
      }

      // Single batched visibility trace for ALL d >= 2 reconnected NEE (GiSum + X2Nee) + delayed DI!
      const double tvd0 = _profile ? prof_stamp() : 0.0;
      if (max_depth >= 2u) {
        batch.push((*_aux_kernels.init_deep_vis_k)(_init_deep_rays, _init_deep_payloads,
                                                  _counters, 3u, deep_cap,
                                                  _direct_emit, _gi_fw_a, _gi_geom_a, _gi_init_wsum, _gi_init_rng,
                                                  _rc_sum_F, _rc_sum_Ltail, _x2_nee_a)
                       .dispatch(deep_disp));
        if (!_skip_delayed_di) {
          batch.push((*_aux_kernels.init_di_vis_k)(_init_delayed_di_rays, _init_delayed_di_fw_pl, _init_delayed_di_geom_pl,
                                                  _counters, 5u, di_cap,
                                                  _direct_emit, _di_fw_a, _di_geom_a)
                         .dispatch(di_disp));
        }
      }
      batch.flush();
      const double tvd1 = _profile ? prof_stamp() : 0.0;
      if (_profile) prof_visd_ms += tvd1 - tvd0;

      if (do_probe_init) {
        std::uint32_t probe_c[6]{};
        batch.flush();
        stream << _counters.view(0u, 6u).copy_to(probe_c) << synchronize();
        if (probe_c[4] == 0u) _skip_smooth_nee = true;
        if (probe_c[5] == 0u) _skip_delayed_di = true;
      }

      const double tf0 = _profile ? prof_stamp() : 0.0;
      batch.push((*_aux_kernels.init_finalize_k)(_di_fw_a, _di_geom_a, _di_em_fw, _di_em_geom,
                                                _gi_fw_a, _gi_geom_a, _gi_init_wsum, _gi_init_rng, _m_pair_a,
                                                _rc_meta, _rc_meta_valid, _rc_sum_F, _rc_sum_Ltail,
                                                _x2_nee_a, pixel_count, pass_id)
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
        _tracer.clear_u32(stream, _counters, 3u);
        batch.push((*_reuse_kernels.temporal_prep_k)(
                       _prim_ng_depth_cur, _prim_p_flags_cur, _prim_ns_scale_cur,
                       _prim_alb_cur, _prim_beta_cur, _prim_wi_bu_cur, _prim_ip_bv_cur,
                       _prim_ng_depth_prev, _prim_fb_cur, _prim_fb_prev,
                       _di_fw_prev, _di_geom_prev, _gi_fw_prev, _gi_geom_prev,
                       _shift_di, _shift_gi, _rc_vis_items, _counters,
                       vis_cap, pixel_count, 0u, dispatch.parameters, tau_r, d_min)
                       .dispatch(pixel_count));
        batch.push((*_shift_kernels.trace_rc_vis_k)(
                       _rc_vis_items, _counters, 0u, 1u, vis_cap, _x2_svm_queue,
                       _di_geom_prev, _gi_geom_prev, _shift_di, _shift_gi)
                       .dispatch(vis_gs));
        if (!_skip_x2_svm) {
          batch.push((*_shift_kernels.eval_x2_svm_k)(
                         _rc_vis_items, _x2_svm_queue, _counters, 1u, vis_cap,
                         _gi_geom_prev, _x2_nee_prev, _shift_gi, dispatch.parameters, tau_r)
                         .dispatch(x2_gs));
        }
        batch.flush(); // order counter clear after first temporal direction
        _tracer.clear_u32(stream, _counters, 3u);
        batch.push((*_reuse_kernels.temporal_prep_k)(
                       _prim_ng_depth_prev, _prim_p_flags_prev, _prim_ns_scale_prev,
                       _prim_alb_prev, _prim_beta_prev, _prim_wi_bu_prev, _prim_ip_bv_prev,
                       _prim_ng_depth_cur, _prim_fb_prev, _prim_fb_cur,
                       _di_fw_a, _di_geom_a, _gi_fw_a, _gi_geom_a,
                       _shift_di, _shift_gi, _rc_vis_items, _counters,
                       vis_cap, pixel_count, 1u, dispatch.parameters, tau_r, d_min)
                       .dispatch(pixel_count));
        batch.push((*_shift_kernels.trace_rc_vis_k)(
                       _rc_vis_items, _counters, 0u, 1u, vis_cap, _x2_svm_queue,
                       _di_geom_a, _gi_geom_a, _shift_di, _shift_gi)
                       .dispatch(vis_gs));
        if (!_skip_x2_svm) {
          batch.push((*_shift_kernels.eval_x2_svm_k)(
                         _rc_vis_items, _x2_svm_queue, _counters, 1u, vis_cap,
                         _gi_geom_a, _x2_nee_a, _shift_gi, dispatch.parameters, tau_r)
                         .dispatch(x2_gs));
        }

        const std::uint32_t t_seed = host_hash32(dispatch.parameters.seed ^ (pass_id * 0x85ebca6bu + 17u));
        batch.push((*_reuse_kernels.temporal_merge_k)(
                       _prim_ng_depth_cur, _prim_ng_depth_prev,
                       _di_fw_a, _di_geom_a, _di_fw_prev, _di_geom_prev,
                       _gi_fw_a, _gi_geom_a, _gi_fw_prev, _gi_geom_prev,
                       _x2_nee_a, _x2_nee_prev, _m_pair_a, _m_pair_prev,
                       _prim_fb_cur, _prim_fb_prev,
                       _shift_di, _shift_gi,
                       _di_fw_b, _di_geom_b, _gi_fw_b, _gi_geom_b, _x2_nee_b, _m_pair_b,
                       pixel_count, std::min(m_cap, 12.0f), t_seed)
                       .dispatch(pixel_count));
        std::swap(_di_fw_a, _di_fw_b);
        std::swap(_di_geom_a, _di_geom_b);
        std::swap(_gi_fw_a, _gi_fw_b);
        std::swap(_gi_geom_a, _gi_geom_b);
        std::swap(_x2_nee_a, _x2_nee_b);
        std::swap(_m_pair_a, _m_pair_b);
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
        _tracer.clear_u32(stream, _counters, 3u);
        batch.push((*_shift_kernels.spatial_shift_lambert_k)(
                       _prim_ng_depth_cur, _prim_p_flags_cur, _prim_ns_scale_cur,
                       _prim_alb_cur, _prim_beta_cur, _prim_ip_bv_cur,
                       _di_fw_a, _di_geom_a, _gi_fw_a, _gi_geom_a, _m_pair_a, _prim_fb_cur,
                       _shift_di, _shift_gi, _rc_vis_items, _x2_svm_queue,
                       _nonlamb_queue, _counters, vis_cap, width, height, off, d_min,
                       _skip_nonlamb_prep ? 0u : 1u, spatial_wdiv.mul, spatial_wdiv.shift)
                       .dispatch(pixel_count));
        batch.flush(); // flush before probe readback (and keep lambert phase boundary clean)
        if (_profile) prof_sp_lam_ms += prof_stamp() - tl0;

        const bool do_probe_sp = !is_cpu && !_probed_scene && (r == 0u);
        if (do_probe_sp) {
          std::uint32_t sp_c[3]{};
          stream << _counters.view(0u, 3u).copy_to(sp_c) << synchronize();
          if (sp_c[2] == 0u) _skip_nonlamb_prep = true;
        }

        if (!_skip_nonlamb_prep) {
          const double tn0 = _profile ? prof_stamp() : 0.0;
          batch.push((*_reuse_kernels.spatial_prep_nonlamb_k)(
                         _nonlamb_queue, _prim_ng_depth_cur, _prim_p_flags_cur,
                         _prim_beta_cur, _prim_wi_bu_cur, _prim_ip_bv_cur,
                         _di_fw_a, _di_geom_a, _gi_fw_a, _gi_geom_a, _prim_fb_cur,
                         _rc_vis_items, _counters, vis_cap, dispatch.parameters,
                         width, height, off, tau_r, d_min,
                         spatial_wdiv.mul, spatial_wdiv.shift)
                         .dispatch(init_gs));
          const double tn1 = _profile ? prof_stamp() : 0.0;
          if (_profile) prof_sp_nl_ms += tn1 - tn0;

          batch.push((*_shift_kernels.trace_rc_vis_k)(
                         _rc_vis_items, _counters, 0u, 1u, vis_cap, _x2_svm_queue,
                         _di_geom_a, _gi_geom_a, _shift_di, _shift_gi)
                         .dispatch(vis_gs));
          batch.flush();
          if (_profile) prof_sp_vis_ms += prof_stamp() - tn1;
        }

        if (do_probe_sp) {
          std::uint32_t sp_c[3]{};
          batch.flush();
          stream << _counters.view(0u, 3u).copy_to(sp_c) << synchronize();
          if (sp_c[1] == 0u) _skip_x2_svm = true;
          _probed_scene = true;
        }

        if (!_skip_x2_svm) {
          const double tx0 = _profile ? prof_stamp() : 0.0;
          batch.push((*_shift_kernels.eval_x2_svm_k)(
                         _rc_vis_items, _x2_svm_queue, _counters, 1u, vis_cap,
                         _gi_geom_a, _x2_nee_a, _shift_gi, dispatch.parameters, tau_r)
                         .dispatch(x2_gs));
          batch.flush();
          if (_profile) prof_sp_x2_ms += prof_stamp() - tx0;
        }

        const double tr0 = _profile ? prof_stamp() : 0.0;
        const std::uint32_t copy_geom = ((r + 1u < eff_rounds) || use_temporal) ? 1u : 0u;
        batch.push((*_reuse_kernels.spatial_resample_k)(
                       _prim_ng_depth_cur, _di_fw_a, _di_geom_a,
                       _gi_fw_a, _gi_geom_a, _x2_nee_a, _m_pair_a, _prim_fb_cur,
                       _shift_di, _shift_gi,
                       _di_fw_b, _di_geom_b, _gi_fw_b, _gi_geom_b, _x2_nee_b, _m_pair_b,
                       width, height, off, m_cap, r_seed ^ 0x517cc1b7u, copy_geom,
                       spatial_wdiv.mul, spatial_wdiv.shift)
                       .dispatch(pixel_count));
        std::swap(_di_fw_a, _di_fw_b);
        std::swap(_di_geom_a, _di_geom_b);
        std::swap(_gi_fw_a, _gi_fw_b);
        std::swap(_gi_geom_a, _gi_geom_b);
        std::swap(_x2_nee_a, _x2_nee_b);
        std::swap(_m_pair_a, _m_pair_b);
        batch.flush();
        if (_profile) prof_sp_res_ms += prof_stamp() - tr0;
      }
      } // psycles.restir_pt.spatial
      if (do_probe_init && eff_rounds == 0u) {
        _probed_scene = true;
      }

      // ------------------------------------------------------------------
      // Phase 4: Accumulate Pass Estimate (direct_emit + DI + GI)
      // ------------------------------------------------------------------
      _accum_passes += 1u;
      const double ta0 = _profile ? prof_stamp() : 0.0;
      batch.push((*_aux_kernels.accum_k)(_direct_emit, _di_fw_a, _gi_fw_a, _accum_rgb,
                                        dispatch.combined, dispatch.sample_count,
                                        pixel_count, _accum_passes)
                     .dispatch(pixel_count));
      batch.flush();
      if (_profile) prof_acc_ms += prof_stamp() - ta0;

      if (use_temporal) {
        std::swap(_di_fw_prev, _di_fw_a);
        std::swap(_di_geom_prev, _di_geom_a);
        std::swap(_gi_fw_prev, _gi_fw_a);
        std::swap(_gi_geom_prev, _gi_geom_a);
        std::swap(_x2_nee_prev, _x2_nee_a);
        std::swap(_m_pair_prev, _m_pair_a);
        std::swap(_prim_ng_depth_prev, _prim_ng_depth_cur);
        std::swap(_prim_p_flags_prev, _prim_p_flags_cur);
        std::swap(_prim_ns_scale_prev, _prim_ns_scale_cur);
        std::swap(_prim_alb_prev, _prim_alb_cur);
        std::swap(_prim_beta_prev, _prim_beta_cur);
        std::swap(_prim_wi_bu_prev, _prim_wi_bu_cur);
        std::swap(_prim_ip_bv_prev, _prim_ip_bv_cur);
        std::swap(_prim_fb_prev, _prim_fb_cur);
        _has_prev_pass = true;
      }
    }

    if (_profile) {
      const double inv = 1.0 / static_cast<double>(total_samples);
      std::cout << "[ReSTIR Profile v5] passes=" << total_samples
                << " skip(sm=" << _skip_smooth_nee << ",ddi=" << _skip_delayed_di
                << ",nl=" << _skip_nonlamb_prep << ",x2=" << _skip_x2_svm << ")"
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
  void ensure_buffers(std::uint32_t pixel_count, std::uint32_t max_k,
                      std::uint32_t deep_cap, bool need_temporal) {
    const std::size_t shift_sz = static_cast<std::size_t>(pixel_count) * max_k;
    const std::size_t vis_sz = shift_sz * 2u;

    if (!_counters || _counters.size() < 6u) {
      _counters = _scene->device.create_buffer<luisa::uint>(6u);
    }
    if (!_dummy_filter) {
      _dummy_filter = _scene->device.create_buffer<float>(4u);
    }
    if (!_shader_const_em || _shader_const_em.size() < _shader_count) {
      _shader_const_em = _scene->device.create_buffer<luisa::float4>(_shader_count);
      _baked_shader_em = false;
    }
    if (!_accum_rgb || _accum_rgb.size() < static_cast<std::size_t>(pixel_count) * 3u) {
      _accum_rgb = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
      _direct_emit = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);

      _prim_ng_depth_cur = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_p_flags_cur = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_ns_scale_cur = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_alb_cur = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_beta_cur = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_wi_bu_cur = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_ip_bv_cur = _scene->device.create_buffer<luisa::uint4>(pixel_count);
      _prim_fb_cur = _scene->device.create_buffer<luisa::uint>(pixel_count);

      _di_fw_a = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _di_fw_b = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _di_em_fw = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _di_geom_a = _scene->device.create_buffer<RestirDiGeomGpu>(pixel_count);
      _di_geom_b = _scene->device.create_buffer<RestirDiGeomGpu>(pixel_count);
      _di_em_geom = _scene->device.create_buffer<RestirDiGeomGpu>(pixel_count);

      _gi_fw_a = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _gi_fw_b = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _gi_geom_a = _scene->device.create_buffer<RestirGiGeomGpu>(pixel_count);
      _gi_geom_b = _scene->device.create_buffer<RestirGiGeomGpu>(pixel_count);
      _gi_init_wsum = _scene->device.create_buffer<float>(pixel_count);
      _gi_init_rng = _scene->device.create_buffer<luisa::uint>(pixel_count);

      _m_pair_a = _scene->device.create_buffer<luisa::float2>(pixel_count);
      _m_pair_b = _scene->device.create_buffer<luisa::float2>(pixel_count);

      _x2_nee_a = _scene->device.create_buffer<RestirX2NeeGpu>(pixel_count);
      _x2_nee_b = _scene->device.create_buffer<RestirX2NeeGpu>(pixel_count);

      _rc_meta = _scene->device.create_buffer<RestirRcMetaGpu>(pixel_count);
      _rc_meta_valid = _scene->device.create_buffer<luisa::uint>(pixel_count);
      _rc_sum_F = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
      _rc_sum_Ltail = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);

      _init_walks = _scene->device.create_buffer<RestirInitWalkGpu>(pixel_count);
      _init_di_rays = _scene->device.create_buffer<RestirShadowRayGpu>(static_cast<std::size_t>(pixel_count) * 2u);
      _init_di_fw_pl = _scene->device.create_buffer<luisa::float4>(static_cast<std::size_t>(pixel_count) * 2u);
      _init_di_geom_pl = _scene->device.create_buffer<RestirDiGeomGpu>(static_cast<std::size_t>(pixel_count) * 2u);
      _init_delayed_di_rays = _scene->device.create_buffer<RestirShadowRayGpu>(static_cast<std::size_t>(pixel_count) * 2u);
      _init_delayed_di_fw_pl = _scene->device.create_buffer<luisa::float4>(static_cast<std::size_t>(pixel_count) * 2u);
      _init_delayed_di_geom_pl = _scene->device.create_buffer<RestirDiGeomGpu>(static_cast<std::size_t>(pixel_count) * 2u);

      _init_smooth_rays = _scene->device.create_buffer<RestirShadowRayGpu>(pixel_count);
      _init_smooth_payloads = _scene->device.create_buffer<RestirDeepNeePayloadGpu>(pixel_count);

      _nonlamb_queue = _scene->device.create_buffer<luisa::uint>(pixel_count);
      _active_a = _scene->device.create_buffer<luisa::uint>(pixel_count);
      _active_b = _scene->device.create_buffer<luisa::uint>(pixel_count);
      _trace_rays = _scene->device.create_buffer<WfTraceRayGpu>(pixel_count);
      _trace_rays_b = _scene->device.create_buffer<WfTraceRayGpu>(pixel_count);
      _trace_hits = _scene->device.create_buffer<WfTraceHitGpu>(pixel_count);
      _accum_passes = 0u;
      _has_prev_pass = false;
    }
    // Temporal history buffers are only touched when temporal reuse is enabled
    // (do_temporal and the end-of-pass swaps are both gated on use_temporal).
    if (need_temporal &&
        (!_prim_ng_depth_prev || _prim_ng_depth_prev.size() < pixel_count)) {
      _prim_ng_depth_prev = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_p_flags_prev = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_ns_scale_prev = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_alb_prev = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_beta_prev = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_wi_bu_prev = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _prim_ip_bv_prev = _scene->device.create_buffer<luisa::uint4>(pixel_count);
      _prim_fb_prev = _scene->device.create_buffer<luisa::uint>(pixel_count);
      _di_fw_prev = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _di_geom_prev = _scene->device.create_buffer<RestirDiGeomGpu>(pixel_count);
      _gi_fw_prev = _scene->device.create_buffer<luisa::float4>(pixel_count);
      _gi_geom_prev = _scene->device.create_buffer<RestirGiGeomGpu>(pixel_count);
      _m_pair_prev = _scene->device.create_buffer<luisa::float2>(pixel_count);
      _x2_nee_prev = _scene->device.create_buffer<RestirX2NeeGpu>(pixel_count);
      _has_prev_pass = false;
    }
    if (!_init_deep_rays || _init_deep_rays.size() < deep_cap) {
      _init_deep_rays = _scene->device.create_buffer<RestirShadowRayGpu>(deep_cap);
      _init_deep_payloads = _scene->device.create_buffer<RestirDeepNeePayloadGpu>(deep_cap);
    }
    if (!_shift_di || _shift_di.size() < shift_sz) {
      _shift_di = _scene->device.create_buffer<luisa::float4>(shift_sz);
      _shift_gi = _scene->device.create_buffer<luisa::float4>(shift_sz);
      _rc_vis_items = _scene->device.create_buffer<RestirRcVisItemGpu>(vis_sz);
      _x2_svm_queue = _scene->device.create_buffer<luisa::uint>(vis_sz);
    }
  }

  void ensure_kernels(bool is_cpu) {
    if (_aux_kernels.accum_k) {
      return;
    }
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const bool has_nonconst_em = _has_nonconst_emission;
    const bool use_lt = _use_light_tree;
    const std::uint32_t m_di_cands = _di_ris_candidates;
    const std::uint32_t m_gi_cands = _gi_ris_candidates;
    const std::uint32_t block_sz = is_cpu ? 64u : 128u;
    std::optional<LightTreeCallables> lt_callables;
    if (use_lt) {
      lt_callables = make_light_tree_callables(scene, false);
    }
    ShaderOption opt{};
    opt.enable_cache = _enable_cache;

    restir_compile_init_aux_kernels(scene, is_cpu, has_nonconst_em, opt, _aux_kernels);
    restir_compile_shift_kernels(scene, proj, is_cpu, opt, _shift_kernels);
    restir_compile_reuse_kernels(scene, proj, is_cpu, _int_cfg.restir_temporal_reuse,
                                 _has_non_lambertian, opt, _reuse_kernels);

    auto resolve_li_em = [has_nonconst_em](
                             const BufferVar<luisa::float4> &shader_const_em,
                             Var<BidirLightLiSample> &li) noexcept {
      if (has_nonconst_em) {
        $if(li.valid & !li.is_infinite & (li.shader_id != kInvalidId)) {
          const UInt sidx = li.shader_id & cycles_svm::shader_mask;
          const Float4 baked = shader_const_em.read(sidx);
          $if(baked.w > 0.5f) {
            li.Le = baked.xyz();
          };
        };
      }
    };

    // Helper: emit DI NEE (Light-Tree / Fast-Proxy RIS + 1 exact BSDF eval) at first rough vertex
    auto emit_di_nee_at_primary = [scene, light_meta, m_di_cands, use_lt, lt_callables, resolve_li_em](
                                      const BidirSurfaceContext &surf_ctx,
                                      cycles_svm::ShaderData &sd,
                                      const cycles_svm::ClosurePool &pool,
                                      Float3 sp, Float3 ng, Float3 ns,
                                      UInt hit_inst, UInt hit_prim,
                                      Float3 prim_beta,
                                      Bool is_rough_diff, Bool is_pure_rough,
                                      Float3 diff_albedo, Float diff_pdf_scale,
                                      UInt pix, UInt path_seed, UInt pass_id,
                                      const Var<RenderKernelParameters> &params,
                                      Float tau_r,
                                      const BufferVar<luisa::float4> &shader_const_em,
                                      BufferVar<RestirShadowRayGpu> &di_rays,
                                      BufferFloat4 &di_fw_pl,
                                      BufferVar<RestirDiGeomGpu> &di_geom_pl,
                                      BufferUInt &counters,
                                      UInt cnt_idx,
                                      UInt di_cap) noexcept {
      const Bool pure_diff_surface = is_rough_diff & is_pure_rough;
      UInt di_rng = dsl_mix_seed(path_seed ^ 0x3c6ef372u, pass_id + 3u);
      Float di_wsum = 0.0f;
      Float best_q = 0.0f;
      Float best_unif_pdf_s = 0.0f;
      Var<BidirLightLiSample> best_li{};
      best_li.valid = false;

      if (m_di_cands == 1u) {
        const Float u_l = restir_next_u(di_rng);
        const Float2 u_2d = restir_r2_2d(params.seed, pix, pass_id, 0x2468ace0u);
        auto li = bidir_light_sample_li(scene, light_meta, sp, u_l, u_2d);
        resolve_li_em(shader_const_em, li);
        $if(li.valid & (li.pdf_solid > 0.0f)) {
          best_li = li;
          best_unif_pdf_s = li.pdf_solid;
          best_q = 1.0f;
          di_wsum = 1.0f;
        };
      } else {
        UInt mi = 0u;
        $while(mi < m_di_cands) {
          const Float u_l = restir_next_u(di_rng);
          const Float2 u_2d = make_float2(restir_next_u(di_rng), restir_next_u(di_rng));
          Float unif_ps = 0.0f;
          Var<BidirLightLiSample> li{};
          if (use_lt) {
            const auto sel = lt_callables->surface_sample(u_l, sp, ns, 0.0f, !pure_diff_surface);
            li = bidir_light_sample_li_selected(scene, light_meta, sp, sel, u_2d, unif_ps);
          } else {
            li = bidir_light_sample_li(scene, light_meta, sp, u_l, u_2d);
            unif_ps = li.pdf_solid;
          }
          resolve_li_em(shader_const_em, li);
          $if(li.valid & (li.pdf_solid > 0.0f)) {
            const Float ndl = dot(ns, li.wi);
            const Float cos_p = select(max(ndl, 0.05f), max(ndl, 0.0f), pure_diff_surface);
            const Float q = cos_p * restir_target_pdf(li.Le) / max(li.pdf_solid, 1.0e-20f);
            $if(q > 0.0f) {
              di_wsum += q;
              $if(restir_next_u(di_rng) * di_wsum < q) {
                best_li = li;
                best_unif_pdf_s = unif_ps;
                best_q = q;
              };
            };
          };
          mi += 1u;
        };
      }

      $if(best_li.valid & (best_q > 0.0f)) {
        const Float W_ris = (m_di_cands == 1u)
                                ? Float{1.0f}
                                : ((di_wsum / static_cast<float>(m_di_cands)) /
                                   max(best_q, 1.0e-20f));
        const Float unif_p = max(best_unif_pdf_s, 1.0e-20f);
        Float3 f_r = make_float3(0.0f);
        Float pdf_r = 0.0f;
        Float3 f_s = make_float3(0.0f);
        Float pdf_s = 0.0f;
        $if(pure_diff_surface) {
          const Float cos_o = max(dot(ns, best_li.wi), 0.0f);
          f_r = diff_albedo * (kInvPi * cos_o);
          pdf_r = diff_pdf_scale * (kInvPi * cos_o);
        }
        $else {
          const auto ev_b = gdpt::gdpt_bsdf_eval_both(surf_ctx, sd, pool, best_li.wi, tau_r);
          f_r = ev_b.f_rough;
          pdf_r = ev_b.pdf_rough;
          f_s = ev_b.f_smooth;
          pdf_s = ev_b.pdf_smooth;
        };

        Float3 base_ro = offset_ray_origin_dir(sp, ng, best_li.wi);
        Float3 base_rd = best_li.wi;
        Float base_tmax = kInfDist;
        $if(!best_li.is_infinite) {
          restir_make_segment_ray(
              sp, ng, best_li.light_p, best_li.light_ng, !best_li.is_delta,
              base_ro, base_rd, base_tmax);
        };

        $if(!is_black(f_s)) {
          const Float mis_s = select(
              unif_p / max(unif_p + pdf_s, 1.0e-20f),
              1.0f, best_li.is_delta);
          const Float3 F_s = sanitize_radiance(
              prim_beta * f_s * (best_li.Le * mis_s * W_ris / best_li.pdf_solid));
          $if(!is_black(F_s)) {
            const UInt nslot = counters.atomic(cnt_idx).fetch_add(1u);
            $if(nslot < di_cap) {
              Var<RestirShadowRayGpu> sr{};
              sr.origin_tmax = make_float4(base_ro, base_tmax);
              sr.dir_pix = make_float4(base_rd, as<float>(pix));
              sr.skip = make_uint4(hit_inst, hit_prim, best_li.light_obj, best_li.light_prim);
              di_rays.write(nslot, sr);
              di_fw_pl.write(nslot, make_float4(F_s, -1.0f));
            };
          };
        };

        $if(!is_black(f_r)) {
          const Float mis_r = select(
              unif_p / max(unif_p + pdf_r, 1.0e-20f),
              1.0f, best_li.is_delta);
          const Float3 F_r = sanitize_radiance(
              prim_beta * f_r * (best_li.Le * mis_r / unif_p));
          const Float W_di = W_ris * (unif_p / max(best_li.pdf_solid, 1.0e-20f));
          $if(!is_black(F_r) & (W_di > 0.0f)) {
            const UInt nslot = counters.atomic(cnt_idx).fetch_add(1u);
            $if(nslot < di_cap) {
              Var<RestirShadowRayGpu> sr{};
              sr.origin_tmax = make_float4(base_ro, base_tmax);
              sr.dir_pix = make_float4(base_rd, as<float>(pix));
              sr.skip = make_uint4(hit_inst, hit_prim, best_li.light_obj, best_li.light_prim);
              di_rays.write(nslot, sr);
              di_fw_pl.write(nslot, make_float4(F_r, W_di));

              Float3 pl_rc_p = make_float3(0.0f);
              Float pl_rc_pdf = 0.0f;
              Float3 pl_l_tail = make_float3(0.0f);
              $if(best_li.is_infinite) {
                pl_rc_p = best_li.wi;
                pl_rc_pdf = unif_p;
                pl_l_tail = sanitize_radiance(best_li.Le / unif_p);
              }
              $elif(best_li.is_delta) {
                pl_rc_p = best_li.light_p;
                pl_rc_pdf = 0.0f;
                pl_l_tail = sanitize_radiance(
                    (best_li.Le / unif_p) * (best_li.dist * best_li.dist));
              }
              $else {
                const Float cos_l = select(
                    max(dot(best_li.light_ng, -best_li.wi), 0.0f),
                    abs(dot(best_li.light_ng, -best_li.wi)),
                    best_li.two_sided);
                const Float eff_pdf =
                    unif_p * cos_l / max(best_li.dist * best_li.dist, 1.0e-20f);
                pl_rc_p = best_li.light_p;
                pl_rc_pdf = eff_pdf;
                pl_l_tail = sanitize_radiance(best_li.Le / max(eff_pdf, 1.0e-20f));
              };
              Var<RestirDiGeomGpu> dg_pl{};
              dg_pl.rc_p_pdf = make_float4(pl_rc_p, pl_rc_pdf);
              dg_pl.rc_ng_inst = make_float4(best_li.light_ng, as<float>(best_li.light_obj));
              dg_pl.L_tail_prim = make_float4(pl_l_tail, as<float>(best_li.light_prim));
              dg_pl.flags_pad = make_uint4(
                  kRcFlagIsNee | select(0u, kRcFlagIsInfinite, best_li.is_infinite) |
                      select(0u, kRcFlagIsDeltaLight, best_li.is_delta) |
                      select(0u, kRcFlagTwoSided, best_li.two_sided),
                  0u, 0u, 0u);
              di_geom_pl.write(nslot, dg_pl);
            };
          };
        };
      };
    };

    // 2a. Lean Primary Shade Kernel (d == 1, writes coalesced SoA PrimaryHit + walks!)
    {
      Kernel1D k = [scene, proj, light_meta, block_sz, emit_di_nee_at_primary](
                       BufferVar<WfTraceRayGpu> cam_rays,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferVar<RestirInitWalkGpu> walks,
                       BufferFloat4 prim_ng_depth,
                       BufferFloat4 prim_p_flags,
                       BufferFloat4 prim_ns_scale,
                       BufferFloat4 prim_alb,
                       BufferFloat4 prim_beta,
                       BufferFloat4 prim_wi_bu,
                       BufferUInt4 prim_ip_bv,
                       BufferUInt prim_fb,
                       BufferFloat2 m_pair,
                       BufferFloat direct_emit,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferVar<RestirShadowRayGpu> di_rays,
                       BufferFloat4 di_fw_pl,
                       BufferVar<RestirDiGeomGpu> di_geom_pl,
                       BufferFloat4 shader_const_em,
                       BufferUInt counters,
                       UInt pixel_count,
                       Var<RenderKernelParameters> params,
                       UInt max_depth,
                       UInt pass_id,
                       Float tau_r) noexcept {
        set_block_size(block_sz);
        const UInt pix = dispatch_x();
        $if(pix < pixel_count) {
          const auto cr = cam_rays.read(pix);
          const auto hit = trace_hits.read(pix);
          const UInt path_seed = restir_path_seed(params.seed, pix, pass_id);

          const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
          const auto al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, cr.origin, cr.dir, tri_t);

          $if(al_hit.valid) {
            const Float3 c0 = sanitize_radiance(al_hit.Le);
            direct_emit.write(pix * 3u + 0u, c0.x);
            direct_emit.write(pix * 3u + 1u, c0.y);
            direct_emit.write(pix * 3u + 2u, c0.z);
          }
          $elif(hit.hit == 0u) {
            if (light_meta.has_background) {
              const Float3 c0 = sanitize_radiance(bidir_eval_env_radiance(scene, light_meta, cr.dir));
              direct_emit.write(pix * 3u + 0u, c0.x);
              direct_emit.write(pix * 3u + 1u, c0.y);
              direct_emit.write(pix * 3u + 2u, c0.z);
            }
          }
          $else {
            const Float3 hit_p_est = cr.origin + cr.dir * hit.t;
            const Float3 wi = -cr.dir;
            BidirSurfaceContext surf_ctx{scene, params, proj};
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, hit_p_est, hit.inst, hit.prim, hit.bary, wi,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &transforms,
                    const cycles_svm::TriangleVertices &verts,
                    const cycles_svm::TriangleNormals &norms,
                    Bool backfacing) noexcept {
                  const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                  const Float3 sp = dg.p;
                  const Bool is_curve =
                      (sd.type & static_cast<unsigned>(compiler::cycles_svm::PRIMITIVE_CURVE)) != 0u;

                  const Float3 em = sanitize_radiance(bidir_shader_emission_radiance(sd));
                  $if(!is_black(em)) {
                    direct_emit.write(pix * 3u + 0u, em.x);
                    direct_emit.write(pix * 3u + 1u, em.y);
                    direct_emit.write(pix * 3u + 2u, em.z);
                  };

                  Bool has_bsdf = false;
                  Bool has_bssrdf = false;
                  Bool is_pure_rough = false;
                  gdpt::gdpt_pool_classify_surface(pool, tau_r, has_bsdf, has_bssrdf, is_pure_rough);

                  Bool is_rough_diff = false;
                  Float3 diff_albedo = make_float3(0.0f);
                  Float diff_pdf_scale = 0.0f;
                  restir_detect_rough_diffuse(
                      pool, dg.ng, dg.ns, tau_r, is_rough_diff, diff_albedo, diff_pdf_scale);

                  Bool has_rough = is_pure_rough | is_rough_diff;
                  $if(!has_rough & has_bsdf) {
                    UInt ci = 0u;
                    $while(ci < pool.count()) {
                      $if(gdpt::gdpt_closure_is_rough(pool, ci, tau_r)) {
                        has_rough = true;
                      };
                      ci += 1u;
                    };
                  };

                  // If d==1 has rough lobes, record PrimaryHit right here; otherwise defer to d==2..3 (MistBox/Water/Glass)!
                  UInt prim_bounce = 0u;
                  $if(has_rough) {
                    prim_bounce = 1u;
                    const UInt pflags = kPrimValid |
                                        select(0u, kPrimPureLambert, is_rough_diff) |
                                        kPrimHasRough |
                                        select(0u, kPrimPureRough, is_pure_rough) |
                                        select(0u, kPrimIsCurve, is_curve);
                    const UInt fb = restir_pack_prim_fb(pflags, 1u);
                    prim_ng_depth.write(pix, make_float4(dg.ng, hit.t));
                    prim_p_flags.write(pix, make_float4(sp, 0.0f));
                    prim_ns_scale.write(pix, make_float4(dg.ns, diff_pdf_scale));
                    prim_alb.write(pix, make_float4(diff_albedo, 0.0f));
                    prim_beta.write(pix, make_float4(1.0f, 1.0f, 1.0f, 0.0f));
                    prim_wi_bu.write(pix, make_float4(wi, hit.bary.x));
                    prim_ip_bv.write(pix, make_uint4(hit.inst, hit.prim, as<luisa::uint>(hit.bary.y), fb));
                    prim_fb.write(pix, fb);
                    m_pair.write(pix, make_float2(1.0f, 1.0f));
                  };

                  $if(has_bsdf) {
                    emit_di_nee_at_primary(
                        surf_ctx, sd, pool, sp, dg.ng, dg.ns, hit.inst, hit.prim,
                        make_float3(1.0f), is_rough_diff, is_pure_rough, diff_albedo, diff_pdf_scale,
                        pix, path_seed, pass_id, params, tau_r, shader_const_em,
                        di_rays, di_fw_pl, di_geom_pl, counters, 2u, pixel_count * 2u);

                    const auto bs = gdpt::gdpt_bsdf_sample(
                        surf_ctx, sd, pool, restir_rand_bsdf(path_seed, 1u), tau_r);
                    $if(bs.valid & !bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                      const Float3 nb = sanitize_radiance(bs.weight);
                      $if(!is_black(nb)) {
                        const Float3 no = offset_ray_origin_dir(sp, dg.ng, bs.wo);
                        Var<RestirInitWalkGpu> ws{};
                        ws.ray_o_pdf = make_float4(no, bs.pdf_w);
                        ws.ray_d_skip_inst = make_float4(bs.wo, as<float>(hit.inst));
                        ws.beta_skip_prim = make_float4(nb, as<float>(hit.prim));
                        ws.beta_after_rc_seed = make_float4(make_float3(1.0f), as<float>(path_seed));
                        ws.rc_p_q0 = make_float4(0.0f); // rc_p = 0, rc_q0_times_pgen = 0
                        ws.rc_ng_inst = make_float4(make_float3(0.0f), as<float>(kInvalidId));
                        ws.rc_wo_prim = make_float4(make_float3(0.0f), as<float>(kInvalidId));
                        ws.bary_flags_dist = make_float4(0.0f, 0.0f, 0.0f, hit.t); // bary=0, rc_flags=0
                        ws.bounce_flags_pad = make_uint4(
                            0u,
                            select(0u, kWalkPrevDelta, bs.is_delta) |
                                select(0u, kWalkPrevRough, bs.is_rough),
                            prim_bounce, 0u);
                        walks.write(pix, ws);

                        const UInt oslot = counters.atomic(1u).fetch_add(1u);
                        $if(oslot < pixel_count) {
                          active_out.write(oslot, pix);
                          Var<WfTraceRayGpu> tr{};
                          tr.origin = no;
                          tr.t_max = kInfDist;
                          tr.dir = bs.wo;
                          tr.skip_inst = hit.inst;
                          tr.skip_prim = hit.prim;
                          trace_rays.write(oslot, tr);
                        };
                      };
                    };
                  };
                });
          };
        };
      };
      k.function()->set_name("restir_pt_init_primary");
      _init_primary_k = _scene->device.compile(k, opt);
    }

    // 2b. Lean Indirect Bounce Kernel (d >= 2 + Primary Specular Chain + Light Tree RIS!)
    {
      Kernel1D k = [scene, proj, light_meta, m_gi_cands, use_lt, lt_callables, block_sz, resolve_li_em, emit_di_nee_at_primary](
                       BufferVar<RestirInitWalkGpu> walks,
                       BufferUInt active_in,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferFloat4 prim_ng_depth,
                       BufferFloat4 prim_p_flags,
                       BufferFloat4 prim_ns_scale,
                       BufferFloat4 prim_alb,
                       BufferFloat4 prim_beta,
                       BufferFloat4 prim_wi_bu,
                       BufferUInt4 prim_ip_bv,
                       BufferUInt prim_fb,
                       BufferFloat2 m_pair,
                       BufferFloat direct_emit,
                       BufferFloat4 di_em_fw,
                       BufferVar<RestirDiGeomGpu> di_em_geom,
                       BufferFloat4 gi_fw,
                       BufferVar<RestirGiGeomGpu> gi_geom,
                       BufferFloat gi_init_wsum,
                       BufferUInt gi_init_rng,
                       BufferVar<RestirRcMetaGpu> rc_meta,
                       BufferUInt rc_meta_valid,
                       BufferFloat rc_sum_F,
                       BufferFloat rc_sum_Ltail,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferVar<RestirShadowRayGpu> deep_nee_rays,
                       BufferVar<RestirDeepNeePayloadGpu> deep_nee_payloads,
                       BufferVar<RestirShadowRayGpu> smooth_nee_rays,
                       BufferVar<RestirDeepNeePayloadGpu> smooth_nee_payloads,
                       BufferVar<RestirShadowRayGpu> delayed_di_rays,
                       BufferFloat4 delayed_di_fw_pl,
                       BufferVar<RestirDiGeomGpu> delayed_di_geom_pl,
                       BufferFloat4 shader_const_em,
                       BufferUInt counters,
                       UInt in_off,
                       UInt out_off,
                       UInt pixel_count,
                       UInt deep_cap,
                       UInt di_cap,
                       Var<RenderKernelParameters> params,
                       UInt depth,
                       UInt max_depth,
                       UInt pass_id,
                       Float tau_r,
                       Float d_min,
                       UInt enable_smooth_nee,
                       UInt enable_delayed_di) noexcept {
        set_block_size(block_sz);
        const UInt active_n = min(counters.read(in_off), pixel_count);
        UInt tid = dispatch_x();
        $while(tid < active_n) {
          const UInt pix = active_in.read(tid);
          const auto hit = trace_hits.read(tid);
          auto ws = walks.read(pix);
          const UInt prev_flags = ws.bounce_flags_pad.y;
          const UInt prim_bounce = ws.bounce_flags_pad.z;
          const UInt rc_bounce = ws.bounce_flags_pad.x;
          const UInt path_seed = as<luisa::uint>(ws.beta_after_rc_seed.w);
          const Bool prev_is_delta = (prev_flags & kWalkPrevDelta) != 0u;
          const Bool prev_is_rough = (prev_flags & kWalkPrevRough) != 0u;

          const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
          const auto al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, ws.ray_o_pdf.xyz(), ws.ray_d_skip_inst.xyz(), tri_t);

          auto handle_em_hit = [&](Float3 Le, Float l_pdf_w, Float3 hp, Float3 hng, Float ht,
                                   UInt em_inst, UInt em_prim,
                                   Bool is_env, Bool two_sided, Float em_pdf_pos) noexcept {
            Float mis_w = 1.0f;
            $if(!prev_is_delta & (l_pdf_w > 0.0f)) {
              mis_w = ws.ray_o_pdf.w / max(ws.ray_o_pdf.w + l_pdf_w, 1.0e-20f);
            };
            const Float3 F_em = sanitize_radiance(ws.beta_skip_prim.xyz() * Le * mis_w);
            $if(!is_black(F_em)) {
              $if(prim_bounce == 0u) {
                // Still in primary specular chain (e.g. direct sky/light seen through glass/MistBox!)
                wf_atomic_add_rgb3(direct_emit, pix, F_em);
              }
              $elif(depth == prim_bounce + 1u) {
                // First rough bounce emission hit -> merge into ReSTIR DI for spatial reuse!
                const Float cos_l = abs(dot(hng, -ws.ray_d_skip_inst.xyz()));
                const Bool to_di = prev_is_rough & (is_env | ((ht > 1.0e-4f) & (cos_l > kRestirCosMin)));
                $if(to_di) {
                  di_em_fw.write(pix, make_float4(F_em, 1.0f));
                  Float3 em_rc_p;
                  Float em_pdf = 0.0f;
                  Float3 em_lt;
                  $if(is_env) {
                    em_rc_p = ws.ray_d_skip_inst.xyz();
                    em_pdf = l_pdf_w;
                    em_lt = sanitize_radiance(Le / max(ws.ray_o_pdf.w, 1.0e-20f));
                  }
                  $else {
                    const Float q0 = ws.ray_o_pdf.w * cos_l / max(ht * ht, 1.0e-20f);
                    em_rc_p = hp;
                    em_pdf = em_pdf_pos;
                    em_lt = sanitize_radiance(Le / max(q0, 1.0e-20f));
                  };
                  Var<RestirDiGeomGpu> dg_em{};
                  dg_em.rc_p_pdf = make_float4(em_rc_p, em_pdf);
                  dg_em.rc_ng_inst = make_float4(hng, as<float>(em_inst));
                  dg_em.L_tail_prim = make_float4(em_lt, as<float>(em_prim));
                  dg_em.flags_pad = make_uint4(
                      select(0u, kRcFlagIsInfinite, is_env) |
                          select(0u, kRcFlagTwoSided, two_sided),
                      0u, 0u, 0u);
                  di_em_geom.write(pix, dg_em);
                }
                $else {
                  wf_atomic_add_rgb3(direct_emit, pix, F_em);
                };
              }
              $else {
                $if(rc_bounce == 0u) {
                  Float4 gfw = gi_fw.read(pix);
                  Float wsum = gi_init_wsum.read(pix);
                  UInt grng = gi_init_rng.read(pix);
                  auto gg = gi_geom.read(pix);
                  Bool won = false;
                  const UInt meta = restir_pack_meta(kRcPureReplay, 0u, depth - 1u);
                  const UInt flags = select(0u, kRcFlagTargetIsEnv, is_env);
                  restir_init_ris_update_soa(
                      gfw, wsum, grng, gg, F_em, make_float3(0.0f), make_float3(0.0f),
                      make_float3(0.0f), make_float3(0.0f), make_float2(0.0f), 0.0f,
                      kInvalidId, kInvalidId, flags, meta, path_seed, won);
                  gi_init_wsum.write(pix, wsum);
                  gi_init_rng.write(pix, grng);
                  $if(won) {
                    gi_fw.write(pix, gfw);
                    gi_geom.write(pix, gg);
                  };
                }
                $else {
                  const UInt ws_rc_flags = as<luisa::uint>(ws.bary_flags_dist.z);
                  const Bool is_lamb = (ws_rc_flags & kRcFlagX2Lambert) != 0u;
                  const Bool one_after_rc = (depth == rc_bounce + 1u);
                  $if(one_after_rc & !is_lamb & (l_pdf_w > 0.0f)) {
                    Float4 gfw = gi_fw.read(pix);
                    Float wsum = gi_init_wsum.read(pix);
                    UInt grng = gi_init_rng.read(pix);
                    auto gg = gi_geom.read(pix);
                    Bool won = false;
                    const Float3 lt = sanitize_radiance(Le / max(ws.rc_p_q0.w, 1.0e-20f));
                    restir_init_ris_update_soa(
                        gfw, wsum, grng, gg, F_em, lt,
                        ws.rc_p_q0.xyz(), ws.rc_ng_inst.xyz(), ws.rc_wo_prim.xyz(), ws.bary_flags_dist.xy(),
                        l_pdf_w, as<luisa::uint>(ws.rc_ng_inst.w), as<luisa::uint>(ws.rc_wo_prim.w),
                        ws_rc_flags | kRcFlagX2NextBsdfLight,
                        restir_pack_meta(kRcDirectSurface, rc_bounce, 0u), path_seed, won);
                    gi_init_wsum.write(pix, wsum);
                    gi_init_rng.write(pix, grng);
                    $if(won) {
                      gi_fw.write(pix, gfw);
                      gi_geom.write(pix, gg);
                    };
                  }
                  $else {
                    const Float3 lt = sanitize_radiance(
                        ws.beta_after_rc_seed.xyz() * Le * mis_w / max(ws.rc_p_q0.w, 1.0e-20f));
                    wf_atomic_add_rgb3(rc_sum_F, pix, F_em);
                    wf_atomic_add_rgb3(rc_sum_Ltail, pix, lt);
                  };
                };
              };
            };
          };

          $if(al_hit.valid) {
            const Float cos_l = max(abs(dot(al_hit.ng, -ws.ray_d_skip_inst.xyz())), 1.0e-6f);
            const Float l_pdf_w = al_hit.pdf_pos * (al_hit.t * al_hit.t) / cos_l;
            handle_em_hit(al_hit.Le, l_pdf_w, al_hit.hit_p, al_hit.ng, al_hit.t,
                          kInvalidId, kInvalidId, Bool{false}, Bool{false}, al_hit.pdf_pos);
          }
          $elif(hit.hit == 0u) {
            if (light_meta.has_background) {
              const Float3 env_L = bidir_eval_env_radiance(scene, light_meta, ws.ray_d_skip_inst.xyz());
              const Float l_pdf_w = (light_meta.has_env_in_dist != 0u)
                                        ? (std::max(light_meta.light_selection_pdf, 0.0f) * kInv4Pi)
                                        : 0.0f;
              handle_em_hit(env_L, l_pdf_w, ws.ray_o_pdf.xyz(), -ws.ray_d_skip_inst.xyz(), kInfDist,
                            kInvalidId, kInvalidId, Bool{true}, Bool{false}, 0.0f);
            }
          }
          $else {
            const Float3 hit_p_est = ws.ray_o_pdf.xyz() + ws.ray_d_skip_inst.xyz() * hit.t;
            const Float3 wi = -ws.ray_d_skip_inst.xyz();
            BidirSurfaceContext surf_ctx{scene, params, proj};
            bidir_with_surface_svm_at(
                scene, surf_ctx, params, hit_p_est, hit.inst, hit.prim, hit.bary, wi,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &transforms,
                    const cycles_svm::TriangleVertices &verts,
                    const cycles_svm::TriangleNormals &norms,
                    Bool backfacing) noexcept {
                  const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                  const Float3 sp = dg.p;
                  const Bool is_curve =
                      (sd.type & static_cast<unsigned>(compiler::cycles_svm::PRIMITIVE_CURVE)) != 0u;

                  const Float3 em = bidir_shader_emission_radiance(sd);
                  $if(!is_black(em)) {
                    const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                    const Float l_pdf_w =
                        (light_meta.triangle_area_pdf > 0.0f)
                            ? (light_meta.triangle_area_pdf * (hit.t * hit.t) / cos_l)
                            : 0.0f;
                    handle_em_hit(em, l_pdf_w, sp, dg.ng, hit.t,
                                  hit.inst, hit.prim, Bool{false}, Bool{true},
                                  std::max(light_meta.triangle_area_pdf, 0.0f));
                  };

                  $if(depth <= max_depth) {
                    Bool has_bsdf = false;
                    Bool has_bssrdf = false;
                    Bool is_pure_rough = false;
                    gdpt::gdpt_pool_classify_surface(pool, tau_r, has_bsdf, has_bssrdf, is_pure_rough);

                    Bool has_rough = is_pure_rough;
                    $if(!has_rough & has_bsdf) {
                      UInt ci = 0u;
                      $while(ci < pool.count()) {
                        $if(gdpt::gdpt_closure_is_rough(pool, ci, tau_r)) {
                          has_rough = true;
                        };
                        ci += 1u;
                      };
                    };

                    $if(has_bsdf) {
                      // ---- Case A: Primary Specular Chain Landing (d == 2..3 behind MistBox/Water/Glass!) ----
                      const Bool landing_primary =
                          (prim_bounce == 0u) & (depth <= kRestirMaxPrimBounce) & has_rough;
                      $if(landing_primary) {
                        Bool is_rough_diff = false;
                        Float3 diff_albedo = make_float3(0.0f);
                        Float diff_pdf_scale = 0.0f;
                        restir_detect_rough_diffuse(
                            pool, dg.ng, dg.ns, tau_r, is_rough_diff, diff_albedo, diff_pdf_scale);
                        const UInt pflags = kPrimValid |
                                            select(0u, kPrimPureLambert, is_rough_diff) |
                                            kPrimHasRough |
                                            select(0u, kPrimPureRough, is_pure_rough) |
                                            select(0u, kPrimIsCurve, is_curve);
                        const UInt fb = restir_pack_prim_fb(pflags, depth);
                        const Float cum_d = ws.bary_flags_dist.w + hit.t;
                        prim_ng_depth.write(pix, make_float4(dg.ng, cum_d));
                        prim_p_flags.write(pix, make_float4(sp, 0.0f));
                        prim_ns_scale.write(pix, make_float4(dg.ns, diff_pdf_scale));
                        prim_alb.write(pix, make_float4(diff_albedo, 0.0f));
                        prim_beta.write(pix, make_float4(ws.beta_skip_prim.xyz(), 0.0f));
                        prim_wi_bu.write(pix, make_float4(wi, hit.bary.x));
                        prim_ip_bv.write(pix, make_uint4(hit.inst, hit.prim, as<luisa::uint>(hit.bary.y), fb));
                        prim_fb.write(pix, fb);
                        m_pair.write(pix, make_float2(1.0f, 1.0f));

                        $if(enable_delayed_di != 0u) {
                          emit_di_nee_at_primary(
                              surf_ctx, sd, pool, sp, dg.ng, dg.ns, hit.inst, hit.prim,
                              ws.beta_skip_prim.xyz(), is_rough_diff, is_pure_rough, diff_albedo, diff_pdf_scale,
                              pix, path_seed, pass_id, params, tau_r, shader_const_em,
                              delayed_di_rays, delayed_di_fw_pl, delayed_di_geom_pl,
                              counters, 5u, di_cap);
                        };

                        ws.bounce_flags_pad.z = depth; // prim_bounce = depth
                      }
                      $else {
                        // ---- Case B: Standard Indirect GI Bounce ----
                        Bool is_pure_lambert = false;
                        Float3 lambert_albedo = make_float3(0.0f);
                        restir_detect_pure_lambert(pool, dg.ng, dg.ns, is_pure_lambert, lambert_albedo);

                        const Bool trigger_surf_rc =
                            (prim_bounce > 0u) & (depth == prim_bounce + 1u) &
                            (rc_bounce == 0u) & prev_is_rough & has_rough & !is_curve &
                            (hit.t >= d_min) & (abs(dot(dg.ng, wi)) > kRestirCosMin);
                        const Float cos_kx = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                        const Float q0_xk = ws.ray_o_pdf.w * cos_kx / max(hit.t * hit.t, 1.0e-20f);

                        // Light-Tree / Fast-proxy M_gi pre-shadow RIS + 1 exact BSDF eval
                        const Bool use_multi_nee =
                            (m_gi_cands > 1u) & ((rc_bounce > 0u) | trigger_surf_rc);
                        const UInt n_cands = select(1u, m_gi_cands, use_multi_nee);
                        UInt nee_rng = dsl_mix_seed(path_seed ^ (depth * 0x9e3779b9u), 71u);
                        Float nee_wsum = 0.0f;
                        Float best_q = 0.0f;
                        Float best_unif_pdf_s = 0.0f;
                        Var<BidirLightLiSample> best_li{};
                        best_li.valid = false;

                        $if(!use_multi_nee) {
                          const Float u_l = restir_rand_nee_light(path_seed, depth);
                          const Float2 u_2d = restir_rand_nee_2d(path_seed, depth);
                          Float unif_ps = 0.0f;
                          Var<BidirLightLiSample> li{};
                          if (use_lt) {
                            const auto sel = lt_callables->surface_sample(u_l, sp, dg.ns, 0.0f, !is_pure_lambert);
                            li = bidir_light_sample_li_selected(scene, light_meta, sp, sel, u_2d, unif_ps);
                          } else {
                            li = bidir_light_sample_li(scene, light_meta, sp, u_l, u_2d);
                            unif_ps = li.pdf_solid;
                          }
                          resolve_li_em(shader_const_em, li);
                          $if(li.valid & (li.pdf_solid > 0.0f)) {
                            best_li = li;
                            best_unif_pdf_s = unif_ps;
                            best_q = 1.0f;
                            nee_wsum = 1.0f;
                          };
                        }
                        $else {
                          UInt mi = 0u;
                          $while(mi < n_cands) {
                            const Float u_l = restir_next_u(nee_rng);
                            const Float2 u_2d = make_float2(restir_next_u(nee_rng), restir_next_u(nee_rng));
                            Float unif_ps = 0.0f;
                            Var<BidirLightLiSample> li{};
                            if (use_lt) {
                              const auto sel = lt_callables->surface_sample(u_l, sp, dg.ns, 0.0f, !is_pure_lambert);
                              li = bidir_light_sample_li_selected(scene, light_meta, sp, sel, u_2d, unif_ps);
                            } else {
                              li = bidir_light_sample_li(scene, light_meta, sp, u_l, u_2d);
                              unif_ps = li.pdf_solid;
                            }
                            resolve_li_em(shader_const_em, li);
                            $if(li.valid & (li.pdf_solid > 0.0f)) {
                              const Float ndl = dot(dg.ns, li.wi);
                              const Float cos_p = select(max(ndl, 0.05f), max(ndl, 0.0f), is_pure_lambert);
                              const Float q = cos_p * restir_target_pdf(li.Le) / max(li.pdf_solid, 1.0e-20f);
                              $if(q > 0.0f) {
                                nee_wsum += q;
                                $if(restir_next_u(nee_rng) * nee_wsum < q) {
                                  best_li = li;
                                  best_unif_pdf_s = unif_ps;
                                  best_q = q;
                                };
                              };
                            };
                            mi += 1u;
                          };
                        };

                        $if(best_li.valid & (best_q > 0.0f)) {
                          const Float W_nee = select(
                              1.0f,
                              (nee_wsum / cast<float>(n_cands)) / max(best_q, 1.0e-20f),
                              use_multi_nee);
                          const Float unif_p = max(best_unif_pdf_s, 1.0e-20f);
                          Float3 f_r = make_float3(0.0f);
                          Float pdf_r = 0.0f;
                          Float3 f_s = make_float3(0.0f);
                          Float pdf_s = 0.0f;
                          $if(is_pure_lambert) {
                            const Float cos_o = max(dot(dg.ns, best_li.wi), 0.0f);
                            f_r = lambert_albedo * (kInvPi * cos_o);
                            pdf_r = cos_o * kInvPi;
                          }
                          $else {
                            const auto ev_b = gdpt::gdpt_bsdf_eval_both(
                                surf_ctx, sd, pool, best_li.wi, tau_r);
                            f_r = ev_b.f_rough;
                            pdf_r = ev_b.pdf_rough;
                            f_s = ev_b.f_smooth;
                            pdf_s = ev_b.pdf_smooth;
                          };
                          const Float mis_r = select(
                              unif_p / max(unif_p + pdf_r, 1.0e-20f),
                              1.0f, best_li.is_delta);
                          const Float mis_s = select(
                              unif_p / max(unif_p + pdf_s, 1.0e-20f),
                              1.0f, best_li.is_delta);
                          const Float3 beta_v = ws.beta_skip_prim.xyz();
                          const Float3 F_r = sanitize_radiance(
                              beta_v * f_r * (best_li.Le * mis_r * W_nee / best_li.pdf_solid));
                          const Float3 F_s = sanitize_radiance(
                              beta_v * f_s * (best_li.Le * mis_s * W_nee / best_li.pdf_solid));
                          const Bool ok_r = !is_black(F_r);
                          const Bool ok_s = !is_black(F_s);

                          $if(ok_r | ok_s) {
                            Float3 sr_ro = offset_ray_origin_dir(sp, dg.ng, best_li.wi);
                            Float3 sr_rd = best_li.wi;
                            Float sr_tmax = kInfDist;
                            $if(!best_li.is_infinite) {
                              restir_make_segment_ray(
                                  sp, dg.ng, best_li.light_p, best_li.light_ng, !best_li.is_delta,
                                  sr_ro, sr_rd, sr_tmax);
                            };
                            Var<RestirShadowRayGpu> sr{};
                            sr.origin_tmax = make_float4(sr_ro, sr_tmax);
                            sr.dir_pix = make_float4(sr_rd, as<float>(pix));
                            sr.skip = make_uint4(hit.inst, hit.prim, best_li.light_obj, best_li.light_prim);

                            $if(ws.bounce_flags_pad.x > 0u) {
                              Var<RestirDeepNeePayloadGpu> pl{};
                              const Float3 unit_L = sanitize_radiance(
                                  (f_r * mis_r + f_s * mis_s) *
                                  (best_li.Le * W_nee / best_li.pdf_solid));
                              const Float3 lt = sanitize_radiance(
                                  ws.beta_after_rc_seed.xyz() * unit_L / max(ws.rc_p_q0.w, 1.0e-20f));
                              pl.F0_pdf = make_float4(sanitize_radiance(F_r + F_s), 0.0f);
                              pl.L_tail_mode = make_float4(lt, as<float>(kInitNeeToGiSum));
                              pl.wo_seed = make_float4(0.0f);
                              const UInt nslot = counters.atomic(3u).fetch_add(1u);
                              $if(nslot < deep_cap) {
                                deep_nee_rays.write(nslot, sr);
                                deep_nee_payloads.write(nslot, pl);
                              };
                            }
                            $elif(trigger_surf_rc) {
                              $if(ok_r) {
                                Var<RestirDeepNeePayloadGpu> pl{};
                                $if(is_pure_lambert) {
                                  const Float3 lt = sanitize_radiance(
                                      (f_r * mis_r * best_li.Le * W_nee) /
                                      max(q0_xk * best_li.pdf_solid, 1.0e-20f));
                                  pl.F0_pdf = make_float4(F_r, 0.0f);
                                  pl.L_tail_mode = make_float4(lt, as<float>(kInitNeeToGiSum));
                                  pl.wo_seed = make_float4(0.0f);
                                }
                                $else {
                                  const Float3 lt = sanitize_radiance(
                                      (best_li.Le * W_nee) / max(q0_xk * best_li.pdf_solid, 1.0e-20f));
                                  pl.F0_pdf = make_float4(F_r, unif_p);
                                  pl.L_tail_mode = make_float4(
                                      lt, as<float>(kInitNeeToX2Nee |
                                                    ((1u | select(0u, 2u, best_li.is_delta)) << 4u)));
                                  pl.wo_seed = make_float4(best_li.wi, 0.0f);
                                };
                                const UInt nslot = counters.atomic(3u).fetch_add(1u);
                                $if(nslot < deep_cap) {
                                  deep_nee_rays.write(nslot, sr);
                                  deep_nee_payloads.write(nslot, pl);
                                };
                              };
                              $if(ok_s & (enable_smooth_nee != 0u)) {
                                Var<RestirDeepNeePayloadGpu> pl{};
                                pl.F0_pdf = make_float4(F_s, 0.0f);
                                pl.L_tail_mode = make_float4(
                                    make_float3(0.0f),
                                    as<float>(kInitNeeToGiRes | (kRcFlagTargetIsNee << 4u)));
                                pl.wo_seed = make_float4(
                                    make_float3(0.0f),
                                    as<float>(restir_pack_meta(kRcPureReplay, 0u, depth)));
                                counters.atomic(4u).fetch_add(1u);
                                const UInt nslot = counters.atomic(2u).fetch_add(1u);
                                $if(nslot < pixel_count) {
                                  smooth_nee_rays.write(nslot, sr);
                                  smooth_nee_payloads.write(nslot, pl);
                                };
                              };
                            }
                            $else {
                              $if(prim_bounce == 0u) {
                                // Still in primary specular chain -> goes straight to direct_emit!
                                Var<RestirDeepNeePayloadGpu> pl{};
                                pl.F0_pdf = make_float4(sanitize_radiance(F_r + F_s), 0.0f);
                                pl.L_tail_mode = make_float4(
                                    make_float3(0.0f), as<float>(kInitNeeToDirectEmit));
                                pl.wo_seed = make_float4(0.0f);
                                const UInt nslot = counters.atomic(3u).fetch_add(1u);
                                $if(nslot < deep_cap) {
                                  deep_nee_rays.write(nslot, sr);
                                  deep_nee_payloads.write(nslot, pl);
                                };
                              }
                              $else {
                                $if(enable_smooth_nee != 0u) {
                                  Var<RestirDeepNeePayloadGpu> pl{};
                                  pl.F0_pdf = make_float4(sanitize_radiance(F_r + F_s), 0.0f);
                                  pl.L_tail_mode = make_float4(
                                      make_float3(0.0f),
                                      as<float>(kInitNeeToGiRes | (kRcFlagTargetIsNee << 4u)));
                                  pl.wo_seed = make_float4(
                                      make_float3(0.0f),
                                      as<float>(restir_pack_meta(kRcPureReplay, 0u, depth)));
                                  counters.atomic(4u).fetch_add(1u);
                                  const UInt nslot = counters.atomic(2u).fetch_add(1u);
                                  $if(nslot < pixel_count) {
                                    smooth_nee_rays.write(nslot, sr);
                                    smooth_nee_payloads.write(nslot, pl);
                                  };
                                };
                              };
                            };
                          };
                        };

                        // Record rc_meta ONCE deterministically when trigger_surf_rc fires!
                        $if(trigger_surf_rc) {
                          Var<RestirRcMetaGpu> rm{};
                          rm.rc_p_inst = make_float4(sp, as<float>(hit.inst));
                          rm.rc_ng_prim = make_float4(dg.ng, as<float>(hit.prim));
                          rm.rc_wo_meta = make_float4(
                              make_float3(0.0f),
                              as<float>(restir_pack_meta(kRcDirectSurface, depth, 0u)));
                          rm.bary_flags_seed = make_float4(
                              hit.bary, as<float>(select(0u, kRcFlagX2Lambert, is_pure_lambert)),
                              as<float>(path_seed | 1u));
                          rc_meta.write(pix, rm);
                          rc_meta_valid.write(pix, 1u);
                        };
                      };

                      // ---- BSDF continuation (shared by Case A and Case B!) ----
                      const auto bs = gdpt::gdpt_bsdf_sample(
                          surf_ctx, sd, pool, restir_rand_bsdf(path_seed, depth), tau_r);
                      $if(bs.valid & !bs.is_bssrdf & (bs.pdf_w > 0.0f)) {
                        // Use live bounce_flags_pad values: landing_primary may update prim_bounce above.
                        const UInt cur_prim_bounce = ws.bounce_flags_pad.z;
                        const UInt cur_rc_bounce = ws.bounce_flags_pad.x;
                        const Bool trigger_surf_rc_cont =
                            !landing_primary & (cur_prim_bounce > 0u) &
                            (depth == cur_prim_bounce + 1u) & (cur_rc_bounce == 0u) &
                            prev_is_rough & has_rough & !is_curve &
                            (hit.t >= d_min) & (abs(dot(dg.ng, wi)) > kRestirCosMin) &
                            bs.is_rough;

                        Float3 nb = sanitize_radiance(ws.beta_skip_prim.xyz() * bs.weight);
                        Float3 nb_after = ws.beta_after_rc_seed.xyz();
                        UInt next_rc_bounce = cur_rc_bounce;
                        UInt next_rc_flags = as<luisa::uint>(ws.bary_flags_dist.z);
                        Float3 next_rc_p = ws.rc_p_q0.xyz();
                        Float3 next_rc_ng = ws.rc_ng_inst.xyz();
                        Float3 next_rc_wo = ws.rc_wo_prim.xyz();
                        Float2 next_rc_bary = ws.bary_flags_dist.xy();
                        UInt next_rc_inst = as<luisa::uint>(ws.rc_ng_inst.w);
                        UInt next_rc_prim = as<luisa::uint>(ws.rc_wo_prim.w);
                        Float next_rc_q0p = ws.rc_p_q0.w;

                        $if(trigger_surf_rc_cont) {
                          Bool is_pl = false;
                          Float3 pl_alb = make_float3(0.0f);
                          restir_detect_pure_lambert(pool, dg.ng, dg.ns, is_pl, pl_alb);
                          const Float cos_kx = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                          const Float q0_xk = ws.ray_o_pdf.w * cos_kx / max(hit.t * hit.t, 1.0e-20f);
                          next_rc_bounce = depth;
                          next_rc_p = sp;
                          next_rc_ng = dg.ng;
                          next_rc_wo = bs.wo;
                          next_rc_bary = hit.bary;
                          next_rc_inst = hit.inst;
                          next_rc_prim = hit.prim;
                          next_rc_q0p = q0_xk * bs.pdf_w;
                          auto rm = rc_meta.read(pix);
                          rm.rc_wo_meta = make_float4(bs.wo, rm.rc_wo_meta.w);
                          rc_meta.write(pix, rm);
                          $if(is_pl) {
                            next_rc_flags = kRcFlagX2Lambert;
                            nb_after = bs.f_cos;
                          }
                          $else {
                            next_rc_flags = 0u;
                            nb_after = make_float3(1.0f);
                          };
                        }
                        $elif(cur_rc_bounce > 0u) {
                          nb_after = sanitize_radiance(nb_after * bs.weight);
                        };

                        Bool alive = !is_black(nb);
                        $if(alive & (depth >= 3u) & (cur_prim_bounce > 0u)) {
                          const Float q_rr = clamp(max(nb.x, max(nb.y, nb.z)), 0.1f, 0.95f);
                          $if(restir_rand_rr(path_seed, depth) < q_rr) {
                            nb = nb / q_rr;
                            $if(next_rc_bounce > 0u) {
                              nb_after = nb_after / q_rr;
                            };
                          }
                          $else {
                            alive = false;
                          };
                        };

                        $if(alive) {
                          const Float3 no = offset_ray_origin_dir(sp, dg.ng, bs.wo);
                          ws.ray_o_pdf = make_float4(no, bs.pdf_w);
                          ws.ray_d_skip_inst = make_float4(bs.wo, as<float>(hit.inst));
                          ws.beta_skip_prim = make_float4(nb, as<float>(hit.prim));
                          ws.beta_after_rc_seed = make_float4(nb_after, ws.beta_after_rc_seed.w);
                          ws.rc_p_q0 = make_float4(next_rc_p, next_rc_q0p);
                          ws.rc_ng_inst = make_float4(next_rc_ng, as<float>(next_rc_inst));
                          ws.rc_wo_prim = make_float4(next_rc_wo, as<float>(next_rc_prim));
                          ws.bary_flags_dist = make_float4(
                              next_rc_bary, as<float>(next_rc_flags), ws.bary_flags_dist.w + hit.t);
                          ws.bounce_flags_pad = make_uint4(
                              next_rc_bounce,
                              select(0u, kWalkPrevDelta, bs.is_delta) |
                                  select(0u, kWalkPrevRough, bs.is_rough),
                              cur_prim_bounce, 0u);
                          walks.write(pix, ws);

                          const UInt oslot = counters.atomic(out_off).fetch_add(1u);
                          $if(oslot < pixel_count) {
                            active_out.write(oslot, pix);
                            Var<WfTraceRayGpu> tr{};
                            tr.origin = no;
                            tr.t_max = kInfDist;
                            tr.dir = bs.wo;
                            tr.skip_inst = hit.inst;
                            tr.skip_prim = hit.prim;
                            trace_rays.write(oslot, tr);
                          };
                        };
                      };
                    };
                  };
                });
          };
          tid += dispatch_size_x();
        };
      };
      k.function()->set_name("restir_pt_init_indirect");
      _init_indirect_k = _scene->device.compile(k, opt);
    }
  }

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirWavefrontTracer _tracer;
  RestirInitAuxKernels _aux_kernels;
  RestirShiftKernels _shift_kernels;
  RestirReuseKernels _reuse_kernels;

  std::uint32_t _accum_passes{0u};
  std::uint32_t _shader_count{1u};
  std::uint32_t _di_ris_candidates{1u};
  std::uint32_t _gi_ris_candidates{1u};
  bool _has_prev_pass{false};
  bool _has_nonconst_emission{false};
  bool _use_light_tree{false};
  bool _baked_shader_em{false};
  bool _has_non_lambertian{true};
  bool _probed_scene{false};
  bool _skip_nonlamb_prep{false};
  bool _skip_x2_svm{false};
  bool _skip_smooth_nee{false};
  bool _skip_delayed_di{false};
  bool _profile{false};

  Buffer<luisa::uint> _counters;
  Buffer<float> _dummy_filter;
  Buffer<luisa::float4> _shader_const_em;
  Buffer<float> _accum_rgb;
  Buffer<float> _direct_emit;

  Buffer<luisa::float4> _prim_ng_depth_cur, _prim_p_flags_cur, _prim_ns_scale_cur;
  Buffer<luisa::float4> _prim_alb_cur, _prim_beta_cur, _prim_wi_bu_cur;
  Buffer<luisa::uint4> _prim_ip_bv_cur;
  Buffer<luisa::uint> _prim_fb_cur;

  Buffer<luisa::float4> _prim_ng_depth_prev, _prim_p_flags_prev, _prim_ns_scale_prev;
  Buffer<luisa::float4> _prim_alb_prev, _prim_beta_prev, _prim_wi_bu_prev;
  Buffer<luisa::uint4> _prim_ip_bv_prev;
  Buffer<luisa::uint> _prim_fb_prev;

  Buffer<luisa::float4> _di_fw_a, _di_fw_b, _di_fw_prev, _di_em_fw;
  Buffer<RestirDiGeomGpu> _di_geom_a, _di_geom_b, _di_geom_prev, _di_em_geom;

  Buffer<luisa::float4> _gi_fw_a, _gi_fw_b, _gi_fw_prev;
  Buffer<float> _gi_init_wsum;
  Buffer<luisa::uint> _gi_init_rng;
  Buffer<RestirGiGeomGpu> _gi_geom_a, _gi_geom_b, _gi_geom_prev;

  Buffer<luisa::float2> _m_pair_a, _m_pair_b, _m_pair_prev;
  Buffer<RestirX2NeeGpu> _x2_nee_a, _x2_nee_b, _x2_nee_prev;

  Buffer<RestirRcMetaGpu> _rc_meta;
  Buffer<luisa::uint> _rc_meta_valid;
  Buffer<float> _rc_sum_F, _rc_sum_Ltail;

  Buffer<RestirInitWalkGpu> _init_walks;
  Buffer<RestirShadowRayGpu> _init_di_rays, _init_delayed_di_rays;
  Buffer<luisa::float4> _init_di_fw_pl, _init_delayed_di_fw_pl;
  Buffer<RestirDiGeomGpu> _init_di_geom_pl, _init_delayed_di_geom_pl;

  Buffer<RestirShadowRayGpu> _init_deep_rays, _init_smooth_rays;
  Buffer<RestirDeepNeePayloadGpu> _init_deep_payloads, _init_smooth_payloads;

  Buffer<luisa::float4> _shift_di, _shift_gi;
  Buffer<RestirRcVisItemGpu> _rc_vis_items;
  Buffer<luisa::uint> _x2_svm_queue, _nonlamb_queue;
  Buffer<luisa::uint> _active_a, _active_b;
  Buffer<WfTraceRayGpu> _trace_rays, _trace_rays_b;
  Buffer<WfTraceHitGpu> _trace_hits;

  std::optional<Shader1D<
      Buffer<WfTraceRayGpu>, Buffer<WfTraceHitGpu>, Buffer<RestirInitWalkGpu>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::uint4>,
      Buffer<luisa::uint>, Buffer<luisa::float2>, Buffer<float>, Buffer<luisa::uint>, Buffer<WfTraceRayGpu>,
      Buffer<RestirShadowRayGpu>, Buffer<luisa::float4>, Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, std::uint32_t, std::uint32_t, float>> _init_primary_k;

  std::optional<Shader1D<
      Buffer<RestirInitWalkGpu>, Buffer<luisa::uint>, Buffer<WfTraceHitGpu>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>,
      Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::float4>, Buffer<luisa::uint4>,
      Buffer<luisa::uint>, Buffer<luisa::float2>, Buffer<float>, Buffer<luisa::float4>, Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, Buffer<RestirGiGeomGpu>, Buffer<float>, Buffer<luisa::uint>,
      Buffer<RestirRcMetaGpu>, Buffer<luisa::uint>, Buffer<float>, Buffer<float>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>,
      Buffer<RestirShadowRayGpu>, Buffer<RestirDeepNeePayloadGpu>,
      Buffer<RestirShadowRayGpu>, Buffer<RestirDeepNeePayloadGpu>,
      Buffer<RestirShadowRayGpu>, Buffer<luisa::float4>, Buffer<RestirDiGeomGpu>,
      Buffer<luisa::float4>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, std::uint32_t, std::uint32_t, std::uint32_t, float, float,
      std::uint32_t, std::uint32_t>>
      _init_indirect_k;
};

class RestirPtIntegratorInstance final : public IntegratorInstance {
public:
  explicit RestirPtIntegratorInstance(contract::IntegratorConfig config)
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override { return "restir_pt"; }
  [[nodiscard]] const contract::IntegratorConfig &config() const noexcept override { return _config; }

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    return {.supports_direct_light_queue = false,
            .supports_caustics_queue = false,
            .supports_surface_sorting = false,
            .supports_volume_guiding = false,
            .uses_cycles_stage_partition = false};
  }

  void emit_sample(const PathKernelConfig &,
                   PathSampleContext &,
                   PathCoroutineCutPolicy,
                   const SampleCompleteHandler &) const noexcept override {}

  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(const PathKernelConfig &config,
                       const PathKernelExecutorConfig &executor_config) const override {
    return std::make_shared<RestirPtRunner>(config, executor_config, _config);
  }

private:
  contract::IntegratorConfig _config;
};

class RestirPtIntegratorPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override { return "restir_pt"; }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<RestirPtIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_restir_pt_integrator_plugin() noexcept {
  return std::make_shared<RestirPtIntegratorPlugin>();
}

} // namespace psycles::luisa_backend::detail
