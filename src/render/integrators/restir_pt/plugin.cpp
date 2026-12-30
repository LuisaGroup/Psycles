#include "buffers.h"
#include "candidates.h"
#include "walk.h"

#include "../../schedule/queues/buffer_clear.h"
#include "../../sensors/raster_layout.h"
#include "../transport/bidir/subsurface.h"
#include "../transport/ris/init.h"
#include "../transport/ris/replay.h"
#include "../transport/ris/reuse.h"

#include "../../schedule/builder.h"
#include "../../schedule/executor.h"
#include "../../schedule/host_profiler_hook.h"
#include "../../schedule/memory/geometry_replay.h"

#include <psycles/core/fast_div.h>
#include <psycles/platform/device_execution.h>
#include "../registry/runner.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <utility>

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

class RestirPtRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                             public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"restir_pt"};

  RestirPtRunner(const PathKernelConfig &config,
                 const PathKernelExecutorConfig &exec_cfg,
                 scene::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera.projection},
        _mode{scheduler::select_subpath_mode(_scene->device, exec_cfg.scheduler)},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _exec_cfg{exec_cfg},
        _int_cfg{std::move(int_cfg)},
        _background_sampling{config.background_sampling},
        _use_light_tree{config.use_light_tree},
        _surf_opts{bidir::make_bidir_surface_context_options(config)},
        _has_non_lambertian{!_scene->has_pure_diffuse_surfaces_only()} {
    const char *prof_env = std::getenv("PSYCLES_RESTIR_PROFILE");
    _profile = (prof_env != nullptr && prof_env[0] == '1');

    const bool is_cpu = platform::execution_policy(_scene->device).is_scalar_cpu();
    _clear_counts.compile(_scene->device, _enable_cache);
    _clear_values.compile(_scene->device, _enable_cache);
    compile_kernels(is_cpu, exec_cfg);
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    if (_mode != scheduler::SubpathMode::staged || !_candidates.program) {
      return {};
    }
    const auto cand_geom = _candidates.program->bound_residency();
    const bool geom =
        cand_geom.geometry &&
        _aux_kernels.trace_primary_k && _aux_kernels.trace_primary_k->bound_residency().geometry &&
        _aux_kernels.init_di_vis_k && _aux_kernels.init_di_vis_k->bound_residency().geometry &&
        _aux_kernels.init_deep_vis_k && _aux_kernels.init_deep_vis_k->bound_residency().geometry &&
        _shift_kernels.spatial_shift_lambert_k && _shift_kernels.spatial_shift_lambert_k->bound_residency().geometry &&
        _shift_kernels.trace_rc_vis_k && _shift_kernels.trace_rc_vis_k->bound_residency().geometry;
    const bool part =
        cand_geom.partitions &&
        _aux_kernels.trace_primary_k && _aux_kernels.trace_primary_k->bound_residency().partitions &&
        _aux_kernels.init_di_vis_k && _aux_kernels.init_di_vis_k->bound_residency().partitions &&
        _aux_kernels.init_deep_vis_k && _aux_kernels.init_deep_vis_k->bound_residency().partitions &&
        _shift_kernels.spatial_shift_lambert_k && _shift_kernels.spatial_shift_lambert_k->bound_residency().partitions &&
        _shift_kernels.trace_rc_vis_k && _shift_kernels.trace_rc_vis_k->bound_residency().partitions;
    const bool tex =
        cand_geom.textures &&
        _candidates.primary && _candidates.primary->bound_residency().textures &&
        (!_scene->has_transparent_shadow_materials ||
         (_aux_kernels.init_di_vis_k && _aux_kernels.init_di_vis_k->bound_residency().textures &&
          _aux_kernels.init_deep_vis_k && _aux_kernels.init_deep_vis_k->bound_residency().textures &&
          _shift_kernels.spatial_shift_lambert_k &&
          _shift_kernels.spatial_shift_lambert_k->bound_residency().textures &&
          _shift_kernels.trace_rc_vis_k && _shift_kernels.trace_rc_vis_k->bound_residency().textures)) &&
        (!_has_non_lambertian ||
         (_shift_kernels.eval_x2_svm_k && _shift_kernels.eval_x2_svm_k->bound_residency().textures &&
          _reuse_kernels.spatial_prep_nonlamb_k && _reuse_kernels.spatial_prep_nonlamb_k->bound_residency().textures)) &&
        (!_reuse_kernels.temporal_prep_k || _reuse_kernels.temporal_prep_k->bound_residency().textures);
    return {.textures = tex, .geometry = geom, .partitions = part};
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    auto plan = _buffers.plan(restir_pt::Shape::for_render(request));
    CoroSchedulerMemoryAccounting acc{plan};
    if (_candidates.program) { acc.add_live(_candidates.program->device_memory_usage()); }
    if (_candidates.primary) { acc.add_live(_candidates.primary->device_memory_usage()); }
    if (_aux_kernels.trace_primary_k) { acc.add_live(_aux_kernels.trace_primary_k->device_memory_usage()); }
    if (_aux_kernels.init_di_vis_k) { acc.add_live(_aux_kernels.init_di_vis_k->device_memory_usage()); }
    if (_aux_kernels.init_deep_vis_k) { acc.add_live(_aux_kernels.init_deep_vis_k->device_memory_usage()); }
    if (_shift_kernels.spatial_shift_lambert_k) {
      acc.add_live(_shift_kernels.spatial_shift_lambert_k->device_memory_usage());
    }
    if (_shift_kernels.trace_rc_vis_k) { acc.add_live(_shift_kernels.trace_rc_vis_k->device_memory_usage()); }
    if (_shift_kernels.eval_x2_svm_k) { acc.add_live(_shift_kernels.eval_x2_svm_k->device_memory_usage()); }
    if (_reuse_kernels.spatial_prep_nonlamb_k) {
      acc.add_live(_reuse_kernels.spatial_prep_nonlamb_k->device_memory_usage());
    }
    if (_reuse_kernels.temporal_prep_k) { acc.add_live(_reuse_kernels.temporal_prep_k->device_memory_usage()); }
    acc.finish();
    return plan;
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
        _int_cfg, pixel_count, dispatch.parameters.max_bounces, _mode,
        bidir::bidir_scene_has_subsurface(*_scene));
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
    auto &sample = b.sample;
    auto &primary = sample.primary;
    auto &current = sample.current;
    const auto growth = b.reserve(_scene->device, shape);
    if (growth.film) { _accum_passes = 0u; }
    if (growth.film || growth.history) { _has_prev_pass = false; }

    if (is_first_batch || _accum_passes == 0u) {
      _clear_values(stream, b.accum_rgb, pixel_count * 3u);
      _clear_values(stream, b.accum_transparency, pixel_count);
      _accum_passes = 0u;
      _has_prev_pass = false;
    }

    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const auto vis_cap = static_cast<std::uint32_t>(shape.visibility());
    const std::uint32_t pixel_gs = is_cpu ? pixel_count : std::min(pixel_count, 65536u);
    const std::uint32_t vis_gs = is_cpu ? vis_cap : std::min(vis_cap, 131072u);
    const std::uint32_t x2_gs = is_cpu ? vis_cap : std::min(vis_cap, 65536u);
    constexpr std::uint32_t kTemporalEpoch = 8u;

    double prof_acc_ms = 0.0;
    double prof_sp_lam_ms = 0.0, prof_sp_nl_ms = 0.0, prof_sp_vis_ms = 0.0;
    double prof_sp_x2_ms = 0.0, prof_sp_res_ms = 0.0;
    const auto layout = sensors::RasterLayout::from(dispatch.parameters);
    const auto spatial_wdiv = core::make_fast_div_u32(width);
    restir_pt::CandidateWalk candidates{
        .shading = _candidates,
        .aux = _aux_kernels,
        .clear_counts = _clear_counts,
        .parameters = dispatch.parameters,
        .filter_table = dispatch.filter_table,
        .has_filter = dispatch.has_pixel_filter(),
        .shape = shape,
        .cam_params = cam_params,
        .layout = layout,
        .tau_r = tau_r,
        .d_min = d_min,
        .is_cpu = is_cpu,
        .has_non_lambertian = _has_non_lambertian,
        .extra_steps =
            (bidir::bidir_scene_may_have_transparent_surface(*_scene) ||
             bidir::bidir_scene_may_have_ray_portal(*_scene))
                ? std::min(dispatch.parameters.transparent_max_bounces, 256u) + 16u
                : 0u};

    for (std::uint32_t s = 0u; s < total_samples; ++s) {
      const std::uint32_t pass_id = dispatch.sample_first + s;
      const bool do_temporal =
          use_temporal && _has_prev_pass && ((_accum_passes % kTemporalEpoch) != 0u);
      // An empty queue for one sample says nothing about later paths.
      // Only the compiled closure set can eliminate a phase for all samples.
      restir_pt::SampleCommands commands{stream, _profile};
      auto &batch = commands.batch;
      candidates.generate(commands, sample, pass_id);

      // Reuse the previous pass before spatial resampling.
      if (do_temporal && _reuse_kernels.temporal_prep_k && _reuse_kernels.temporal_merge_k) {
        [[maybe_unused]] auto _hp_temporal = detail::host_profile_zone("psycles.restir_pt.temporal");
        batch.flush();
        _clear_counts(stream, sample.counters, 3u);
        _reuse_kernels.temporal_prep_k->dispatch(
            batch, pixel_count,
            primary.ng_depth, primary.prefix, primary.ns_scale,
            primary.alb, primary.wi_bu, primary.ip_bv,
            b.previous.ng_depth, primary.fb, b.previous.fb,
            b.history.di_fw, b.history.di_geom, b.history.gi_fw, b.history.gi_geom,
            b.shift_di, b.shift_gi, b.rc_vis_items, sample.counters,
            vis_cap, pixel_count, 0u, dispatch.parameters, tau_r, d_min);
        _shift_kernels.trace_rc_vis_k->dispatch(
            batch, vis_gs,
            b.rc_vis_items, sample.counters, 0u, 1u, vis_cap, b.x2_svm_queue,
            b.history.di_geom, b.history.gi_geom, b.shift_di, b.shift_gi,
            primary.prefix, 2u, dispatch.parameters, vis_gs);
        if (_has_non_lambertian) {
          _shift_kernels.eval_x2_svm_k->dispatch(
              batch, x2_gs,
              b.rc_vis_items, b.x2_svm_queue, sample.counters, 1u, vis_cap,
              b.history.gi_geom, b.history.x2_nee, b.shift_gi, dispatch.parameters, tau_r, x2_gs);
        }
        batch.flush(); // order counter clear after first temporal direction
        _clear_counts(stream, sample.counters, 3u);
        _reuse_kernels.temporal_prep_k->dispatch(
            batch, pixel_count,
            b.previous.ng_depth, b.previous.prefix, b.previous.ns_scale,
            b.previous.alb, b.previous.wi_bu, b.previous.ip_bv,
            primary.ng_depth, b.previous.fb, primary.fb,
            current.di_fw, current.di_geom, current.gi_fw, current.gi_geom,
            b.shift_di, b.shift_gi, b.rc_vis_items, sample.counters,
            vis_cap, pixel_count, 1u, dispatch.parameters, tau_r, d_min);
        _shift_kernels.trace_rc_vis_k->dispatch(
            batch, vis_gs,
            b.rc_vis_items, sample.counters, 0u, 1u, vis_cap, b.x2_svm_queue,
            current.di_geom, current.gi_geom, b.shift_di, b.shift_gi,
            b.previous.prefix, 2u, dispatch.parameters, vis_gs);
        if (_has_non_lambertian) {
          _shift_kernels.eval_x2_svm_k->dispatch(
              batch, x2_gs,
              b.rc_vis_items, b.x2_svm_queue, sample.counters, 1u, vis_cap,
              current.gi_geom, current.x2_nee, b.shift_gi, dispatch.parameters, tau_r, x2_gs);
        }

        const std::uint32_t t_seed = host_hash32(dispatch.parameters.seed ^ (pass_id * 0x85ebca6bu + 17u));
        batch.push((*_reuse_kernels.temporal_merge_k)(
                       primary.ng_depth, b.previous.ng_depth,
                       current.di_fw, current.di_geom, b.history.di_fw, b.history.di_geom,
                       current.gi_fw, current.gi_geom, b.history.gi_fw, b.history.gi_geom,
                       current.x2_nee, b.history.x2_nee, current.m_pair, b.history.m_pair,
                       primary.fb, b.previous.fb,
                       b.shift_di, b.shift_gi,
                       b.next.di_fw, b.next.di_geom, b.next.gi_fw, b.next.gi_geom, b.next.x2_nee, b.next.m_pair,
                       pixel_count, std::min(m_cap, 12.0f), t_seed, layout)
                       .dispatch(pixel_count));
        std::swap(current, b.next);
        batch.flush();
      }

      // Spatial reuse compacts the non-Lambertian work separately.
      const std::uint32_t eff_rounds =
          (do_temporal && spatial_rounds > 1u) ? 1u : spatial_rounds;

      {
      [[maybe_unused]] auto _hp_spatial = detail::host_profile_zone("psycles.restir_pt.spatial");
      for (std::uint32_t r = 0u; r < eff_rounds; ++r) {
        const float rad_r = std::max(2.0f, spatial_radius * std::pow(0.5f, static_cast<float>(r)));
        const std::uint32_t r_seed = host_hash32(
            dispatch.parameters.seed ^ (pass_id * 0x9e3779b9u) ^ (r * 0x7f4a7c15u + 31u));
        const auto off = make_spatial_xor_offsets(r_seed, spatial_k, rad_r);

        const double tl0 = _profile ? commands.stamp() : 0.0;
        batch.flush();
        _clear_counts(stream, sample.counters, 3u);
        _shift_kernels.spatial_shift_lambert_k->dispatch(
            batch, pixel_count,
            primary.ng_depth, primary.prefix, primary.ns_scale,
            primary.alb, primary.ip_bv,
            current.di_fw, current.di_geom, current.gi_fw, current.gi_geom, current.m_pair, primary.fb,
            b.shift_di, b.shift_gi, b.rc_vis_items, b.x2_svm_queue,
            b.nonlamb_queue, sample.counters, vis_cap, dispatch.parameters, width, height, off, d_min,
            spatial_wdiv.mul, spatial_wdiv.shift);
        batch.flush();
        if (_profile) prof_sp_lam_ms += commands.stamp() - tl0;

        if (_has_non_lambertian) {
          const double tn0 = _profile ? commands.stamp() : 0.0;
          _reuse_kernels.spatial_prep_nonlamb_k->dispatch(
              batch, pixel_gs,
              b.nonlamb_queue, primary.ng_depth, primary.prefix,
              primary.wi_bu, primary.ip_bv,
              current.di_fw, current.di_geom, current.gi_fw, current.gi_geom, primary.fb,
              b.rc_vis_items, sample.counters, vis_cap, dispatch.parameters,
              width, height, off, tau_r, d_min,
              spatial_wdiv.mul, spatial_wdiv.shift, pixel_gs);
          const double tn1 = _profile ? commands.stamp() : 0.0;
          if (_profile) prof_sp_nl_ms += tn1 - tn0;

          _shift_kernels.trace_rc_vis_k->dispatch(
              batch, vis_gs,
              b.rc_vis_items, sample.counters, 0u, 1u, vis_cap, b.x2_svm_queue,
              current.di_geom, current.gi_geom, b.shift_di, b.shift_gi,
              primary.prefix, spatial_k, dispatch.parameters, vis_gs);
          batch.flush();
          if (_profile) prof_sp_vis_ms += commands.stamp() - tn1;

          const double tx0 = _profile ? commands.stamp() : 0.0;
          _shift_kernels.eval_x2_svm_k->dispatch(
              batch, x2_gs,
              b.rc_vis_items, b.x2_svm_queue, sample.counters, 1u, vis_cap,
              current.gi_geom, current.x2_nee, b.shift_gi, dispatch.parameters, tau_r, x2_gs);
          batch.flush();
          if (_profile) prof_sp_x2_ms += commands.stamp() - tx0;
        }

        const double tr0 = _profile ? commands.stamp() : 0.0;
        const std::uint32_t copy_geom = ((r + 1u < eff_rounds) || use_temporal) ? 1u : 0u;
        batch.push((*_reuse_kernels.spatial_resample_k)(
                       primary.ng_depth, current.di_fw, current.di_geom,
                       current.gi_fw, current.gi_geom, current.x2_nee, current.m_pair, primary.fb,
                       b.shift_di, b.shift_gi,
                       b.next.di_fw, b.next.di_geom, b.next.gi_fw, b.next.gi_geom, b.next.x2_nee, b.next.m_pair,
                       width, height, off, m_cap, r_seed ^ 0x517cc1b7u, copy_geom, layout)
                       .dispatch(pixel_count));
        std::swap(current, b.next);
        batch.flush();
        if (_profile) prof_sp_res_ms += commands.stamp() - tr0;
      }
      } // psycles.restir_pt.spatial

      // Accumulate once after both reuse stages.
      _accum_passes += 1u;
      const double ta0 = _profile ? commands.stamp() : 0.0;
      batch.push((*_aux_kernels.accum_k)(sample.direct_emit, current.di_fw, current.gi_fw, b.accum_rgb,
                                        sample.pass_transparency, b.accum_transparency,
                                        dispatch.combined, dispatch.sample_count,
                                        pixel_count, _accum_passes)
                     .dispatch(pixel_count));
      batch.flush();
      if (_profile) prof_acc_ms += commands.stamp() - ta0;

      if (use_temporal) {
        std::swap(b.history, current);
        std::swap(b.previous, primary);
        _has_prev_pass = true;
      }
    }

    if (_profile) {
      const auto &timings = candidates.timings;
      const double inv = 1.0 / static_cast<double>(total_samples);
      std::cout << "[ReSTIR Profile v5] passes=" << total_samples
                << " non_lambertian=" << _has_non_lambertian
                << " | init=" << timings.total * inv
                << "ms (cam=" << timings.camera * inv
                << " tr1=" << timings.primary_trace * inv
                << " pr1=" << timings.primary_shade * inv
                << " vis1=" << timings.primary_visibility * inv
                << " walk=" << timings.walk * inv
                << " trd=" << timings.indirect_trace * inv
                << " indd=" << timings.indirect_shade * inv
                << " visd=" << timings.indirect_visibility * inv
                << " fin=" << timings.finalize * inv
                << ") acc=" << prof_acc_ms * inv
                << "ms | sp_lam=" << prof_sp_lam_ms * inv
                << "ms sp_nl=" << prof_sp_nl_ms * inv
                << "ms sp_vis=" << prof_sp_vis_ms * inv
                << "ms sp_x2=" << prof_sp_x2_ms * inv
                << "ms sp_res=" << prof_sp_res_ms * inv << "ms\n";
    }
  }

private:
  void compile_kernels(bool is_cpu, const PathKernelExecutorConfig &execution) {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta =
        bidir::build_bidir_light_meta(scene, _background_sampling, _use_light_tree);
    ShaderOption opt{};
    opt.enable_cache = _enable_cache;

    restir_compile_init_aux_kernels(scene, is_cpu, _mode == scheduler::SubpathMode::queued,
                                    execution, opt, _aux_kernels);
    restir_compile_shift_kernels(scene, proj, light_meta, is_cpu, _has_non_lambertian,
                                 execution, opt, _shift_kernels, _surf_opts.without_lod_telemetry());
    restir_compile_reuse_kernels(scene, proj, light_meta, is_cpu, _int_cfg.restir_temporal_reuse,
                                 _has_non_lambertian, execution, opt, _reuse_kernels,
                                 _surf_opts.without_lod_telemetry());
    _candidates.compile(scene, proj, is_cpu, _has_non_lambertian, execution,
                        _background_sampling, _use_light_tree, _surf_opts);
  }

  std::shared_ptr<SceneData> _scene;
  CameraProjection _camera_projection;
  scheduler::SubpathMode _mode;
  bool _enable_cache{true};
  PathKernelExecutorConfig _exec_cfg{};
  scene::IntegratorConfig _int_cfg;
  std::shared_ptr<const BackgroundSamplingDistribution> _background_sampling;
  bool _use_light_tree{false};
  bidir::BidirSurfaceContextOptions _surf_opts;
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

class RestirPtPlugin final : public RunnerPlugin<RestirPtRunner>,
                             public RenderMemoryProvider,
                             public AuxiliaryWavefrontProvider {
public:
  [[nodiscard]] bool uses_wavefront_frames(const RenderMemoryRequest &request) const noexcept override {
    return restir_pt::Shape::for_render(request).mode == scheduler::SubpathMode::staged;
  }

  [[nodiscard]] std::uint64_t auxiliary_wavefront_frames(
      const AuxiliaryWavefrontRequest &request) const noexcept override {
    if (!uses_wavefront_frames(request.memory)) {
      return 0ull;
    }
    const bool shadow_coro = request.has_transparent_surfaces
                                 ? request.residency.active()
                                 : request.residency.rays();
    const std::uint64_t ray_pools =
        (request.residency.rays() ? 1ull : 0ull) +
        (shadow_coro ? 4ull : 0ull);
    const std::uint64_t tex_pools =
        request.residency.textures
            ? (1ull + (request.has_non_lambertian ? 2ull : 0ull) +
               (request.memory.integrator.restir_temporal_reuse ? 1ull : 0ull))
            : 0ull;
    return (ray_pools + tex_pools) * request.bounded_frames(65536u);
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return restir_pt::Buffers::cold_plan(request);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_restir_pt_integrator_plugin() noexcept {
  return std::make_shared<RestirPtPlugin>();
}

} // namespace psycles::render::detail
