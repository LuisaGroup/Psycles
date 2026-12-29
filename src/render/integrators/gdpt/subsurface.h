#pragma once

#include "../../samplers/pcg.h"
#include "../transport/bidir/light.h"
#include "../transport/bidir/shadow.h"
#include "../transport/bidir/subsurface.h"
#include "../transport/bidir/surface.h"
#include "../transport/bidir/wavefront.h"
#include "../../sensors/raster_layout.h"
#include "types.h"

#include "../transport/surface/partition.h"

namespace psycles::render::detail::gdpt {

[[nodiscard]] inline Var<GdptSssWalkItemGpu> make_sss_item(
    Float3 entry_p, UInt entry_inst, Float3 entry_ng, Float3 entry_ns,
    UInt entry_prim, Float3 wi, Bool backfacing,
    const Var<partitioned_bsdf::Sample> &bs,
    Float3 beta, Float3 beta_sub,
    UInt depth, UInt path_seed, UInt rc_state, UInt2 history,
    Float min_bsdf_pdf = std::numeric_limits<float>::max()) noexcept {
  Var<GdptSssWalkItemGpu> swi{};
  swi.entry_p = entry_p;
  swi.entry_inst = entry_inst;
  swi.entry_ng = entry_ng;
  swi.entry_ns = entry_ns;
  swi.entry_prim = entry_prim;
  swi.wi = wi;
  swi.bssrdf_ior = bs.bssrdf_ior;
  swi.bssrdf_albedo = bs.bssrdf_albedo;
  swi.bssrdf_roughness = bs.bssrdf_roughness;
  swi.bssrdf_radius = bs.bssrdf_radius;
  swi.bssrdf_anisotropy = bs.bssrdf_anisotropy;
  swi.bssrdf_normal = bs.bssrdf_normal;
  swi.bssrdf_method = bs.bssrdf_method;
  swi.bssrdf_table = bs.bssrdf_table;
  swi.beta = beta;
  swi.beta_sub = beta_sub;
  swi.depth = depth;
  swi.path_seed = path_seed;
  swi.rc_state = rc_state;
  swi.history = history;
  swi.min_bsdf_pdf = min_bsdf_pdf;
  swi.backfacing = select(0u, 1u, backfacing);
  return swi;
}

struct GdptSssExitResult {
  luisa::float3 exit_p{};
  luisa::float3 exit_ng{};
  luisa::float3 exit_ns{};
  luisa::float3 exit_normal{};
  luisa::float3 walk_dir{};
  luisa::float3 walk_throughput{};
  luisa::uint exit_inst{kInvalidId};
  luisa::uint exit_prim{kInvalidId};
  luisa::uint diffusion_table{0u};
  bool bump_map_correction{false};
  bool valid{};
};

} // namespace psycles::render::detail::gdpt

LUISA_STRUCT(psycles::render::detail::gdpt::GdptSssExitResult,
             exit_p, exit_ng, exit_ns, exit_normal, walk_dir, walk_throughput,
             exit_inst, exit_prim, diffusion_table, bump_map_correction, valid){};

namespace psycles::render::detail::gdpt {

// Both GDPT schedulers use the same sampled exit direction and visibility
// segment. Only the final reduction differs for primal and shifted samples.
struct ExitLighting {
  const Var<GdptSssExitResult> &exit;
  const Var<bidir::BidirLightLiSample> &light;
  Float3 f_cos{};
  Float mis{};
  UInt vis_mask{kGdptShadowVisibility};

  [[nodiscard]] Float3 unit() const noexcept {
    return bidir::sanitize_radiance(
        f_cos * (light.Le / light.pdf_solid) * mis);
  }

  [[nodiscard]] Float3 shifted(const Float3 &beta) const noexcept {
    // Preserve the shifted estimator's multiplication and clamp order.
    return bidir::sanitize_radiance(
        beta * f_cos * (light.Le / light.pdf_solid) * mis);
  }

  template<typename Item>
  void set_ray(Item &item) const noexcept {
    bidir::set_shadow_ray(item, exit.exit_p, exit.exit_ng, exit.exit_inst, exit.exit_prim,
                          light.wi, light.dist, light.shadow_inst, light.shadow_prim, light.is_infinite);
  }

  [[nodiscard]] Bool visible(const std::shared_ptr<SceneData> &scene,
                             scheduler::ReplayStages residency = {}) const noexcept {
    Var<bidir::WfShadowItemGpu> ray{};
    set_ray(ray);
    return bidir::segment_visible(scene, make_ray(ray.origin, ray.dir, 0.0f, ray.t_max),
                                  ray.skip_inst0, ray.skip_prim0, ray.skip_inst1, ray.skip_prim1,
                                  vis_mask, residency);
  }

  [[nodiscard]] Float3 transmittance(const std::shared_ptr<SceneData> &scene,
                                     const Var<RenderKernelParameters> &params,
                                     UInt2 history_bits,
                                     scheduler::ReplayStages residency = {}) const noexcept {
    if (scene->has_transparent_shadow_materials) {
      Var<bidir::WfShadowItemGpu> ray{};
      set_ray(ray);
      return bidir::connection_transmittance(
          scene, params, make_ray(ray.origin, ray.dir, 0.0f, ray.t_max),
          ray.skip_inst0, ray.skip_prim0, ray.skip_inst1, ray.skip_prim1,
          bidir::SurfaceHistory{history_bits}, residency);
    }
    return select(make_float3(0.0f), make_float3(1.0f), visible(scene, residency));
  }
};

template<typename Visit>
inline void visit_exit_light(const std::shared_ptr<SceneData> &scene,
                             CameraProjection proj,
                             const bidir::BidirLightMeta &lights,
                             const Var<RenderKernelParameters> &params,
                             const Var<GdptSssExitResult> &exit,
                             const UInt &seed, UInt2 entry_history_bits, Visit &&visit,
                             const bidir::BidirSurfaceContextOptions &surf_opts = {}) noexcept {
  if (lights.light_dist_count == 0u) { return; }
  const auto exit_hist = bidir::SurfaceHistory{entry_history_bits}.subsurface_exit();
  const Bool ao_bounce =
      surf_opts.ambient_occlusion_bounce_approximation
          ? bidir::bidir_is_ao_bounce(exit_hist, params)
          : Bool{false};
  $if(!ao_bounce) {
    const UInt vis_mask = exit_hist.traversal_visibility();
    const UInt bounce = exit_hist.bounce();
    const Float choice = gdpt_rand_sss_nee_light(seed);
    const Float2 uv = gdpt_rand_sss_nee_2d(seed);
    const auto rcvr = bidir::make_shading_receiver_context(
        exit.exit_p, exit.exit_normal, Bool{false},
        bidir::bidir_instance_source_object(scene, exit.exit_inst),
        vis_mask, Bool{true}, bounce == 0u, bounce)
        .with_history(exit_hist);
    const auto light = bidir::bidir_light_sample_li(
        scene, lights, params, exit.exit_p, choice, uv, nullptr, &rcvr);
    $if(light.valid & (light.pdf_solid > 0.0f) & (dot(exit.exit_ng, light.wi) > 0.0f)) {
      const bidir::BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
      const auto ev = bidir::bidir_eval_subsurface_exit(
          surf_ctx, exit.exit_p, exit.exit_ng, exit.exit_ns, exit.exit_normal,
          exit.bump_map_correction, exit.diffusion_table, exit.walk_dir, light.wi,
          physical_radiance, light.shader_flags, light.light_obj);
      $if(!bidir::is_black(ev.f_cos) & (ev.pdf_w > 0.0f)) {
        const Float mis = select(light.pdf_solid / max(light.pdf_solid + ev.pdf_w, 1.0e-12f),
                                 1.0f, light.is_delta | !light.use_mis);
        visit(ExitLighting{exit, light, ev.f_cos, mis, vis_mask});
      };
    };
  };
}

[[nodiscard]] inline Var<bidir::BidirBsdfSample> sample_exit_bsdf(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &params,
    CameraProjection proj,
    const Var<GdptSssExitResult> &res,
    const UInt &sss_seed,
    const bidir::BidirSurfaceContextOptions &surf_opts = {}) noexcept {
  const bidir::BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
  bidir::BidirSubsurfaceExit exit_ctx{};
  exit_ctx.valid = res.valid;
  exit_ctx.p = res.exit_p;
  exit_ctx.ng = res.exit_ng;
  exit_ctx.ns = res.exit_ns;
  exit_ctx.normal = res.exit_normal;
  exit_ctx.walk_dir = res.walk_dir;
  exit_ctx.walk_throughput = res.walk_throughput;
  exit_ctx.inst = res.exit_inst;
  exit_ctx.prim = res.exit_prim;
  exit_ctx.diffusion_table = res.diffusion_table;
  exit_ctx.bump_map_correction = res.bump_map_correction;
  return bidir::bidir_sample_subsurface_exit(
      surf_ctx, exit_ctx, gdpt_rand_sss_exit_bsdf(sss_seed), physical_radiance);
}

// Execute Burley, Dwivedi random walk, or beam diffusion with deterministic
// primary sample stream for exact neighbor-shift replay in GDPT.
[[nodiscard]] inline Var<GdptSssExitResult> gdpt_run_sss_random_walk(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &params,
    CameraProjection proj,
    const Var<GdptSssWalkItemGpu> &it,
    UInt sss_seed,
    const bidir::BidirSurfaceContextOptions &surf_opts = {}) noexcept {
  Var<GdptSssExitResult> out{};
  out.valid = false;
  out.exit_inst = kInvalidId;
  out.exit_prim = kInvalidId;
  out.walk_throughput = make_float3(0.0f);

  if (!bidir::bidir_scene_has_subsurface(*scene)) {
    return out;
  }

  const bidir::BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts.without_lod_telemetry()};
  bidir::BidirSubsurfaceRequest req{};
  req.active = true;
  req.entry_p = it.entry_p;
  req.entry_ng = it.entry_ng;
  req.entry_ns = it.entry_ns;
  req.wi = it.wi;
  req.entry_inst = it.entry_inst;
  req.entry_prim = it.entry_prim;
  req.backfacing = it.backfacing != 0u;
  // it.beta already includes partitioned_bsdf::Sample::weight.
  req.entry_weight = make_float3(1.0f);
  req.albedo = it.bssrdf_albedo;
  req.radius = it.bssrdf_radius;
  req.bssrdf_normal = it.bssrdf_normal;
  req.ior = it.bssrdf_ior;
  req.roughness = it.bssrdf_roughness;
  req.anisotropy = it.bssrdf_anisotropy;
  req.method = it.bssrdf_method;
  req.diffusion_table = it.bssrdf_table;
  req.history_bits = it.history;
  req.rng_hash = it.path_seed;
  req.sample_index = UInt{0u};

  const auto exit = bidir::bidir_run_subsurface_transport(
      scene, surf_ctx, params, req,
      gdpt_rand_sss_entry(sss_seed), gdpt_rand_sss_resample(sss_seed), sss_seed,
      [&](UInt step, UInt slot) noexcept {
        return samplers::pcg::sample(gdpt_sss_step_seed(sss_seed, step), slot);
      });
  $if(exit.valid) {
    out.exit_p = exit.p;
    out.exit_ng = exit.ng;
    out.exit_ns = exit.ns;
    out.exit_normal = exit.normal;
    out.walk_dir = exit.walk_dir;
    out.walk_throughput = exit.walk_throughput;
    out.exit_inst = exit.inst;
    out.exit_prim = exit.prim;
    out.diffusion_table = exit.diffusion_table;
    out.bump_map_correction = exit.bump_map_correction;
    out.valid = true;
  };
  return out;
}

inline void gdpt_flush_rc_rec(
    const BufferVar<GdptReconnectRecGpu> &rc_recs,
    const BufferVar<luisa::uint> &base_rc_nee_vis,
    const BufferVar<float> &rc_base_C_deeper,
    const BufferVar<float> &gx_buf,
    const BufferVar<float> &gy_buf,
    UInt base_lane,
    UInt grad_idx,
    UInt axis_and_sign,
    bool allow_signed = false) noexcept {
  const auto rc = rc_recs.read(base_lane);
  Float3 sum = make_float3(0.0f);
  $if(base_rc_nee_vis.read(base_lane) != 0u) {
    sum += rc.rc_nee_base_C;
  };
  $if((rc.flags & kGdptRcNextEmValid) != 0u) {
    sum += rc.rc_next_em_base_C;
  };
  sum += gdpt_read_rgb3(rc_base_C_deeper, base_lane);
  $if(!bidir::is_zero_radiance(sum, allow_signed)) {
    gdpt_accum_grad(gx_buf, gy_buf, grad_idx, axis_and_sign, -sum);
  };
}

inline void gdpt_flush_failed_from(
    const BufferVar<GdptBaseBounceRecGpu> &base_recs,
    const BufferVar<float> &base_nee_replay_rgb,
    const BufferVar<float> &base_sss_nee_rgb,
    const Var<GdptReconnectRecGpu> &rc_meta,
    const BufferVar<luisa::uint> &base_rc_nee_vis,
    const BufferVar<float> &rc_base_C_deeper,
    const BufferVar<float> &gx_buf,
    const BufferVar<float> &gy_buf,
    UInt base_lane,
    UInt rbase,
    UInt base_max_d,
    UInt grad_idx,
    UInt axis_and_sign,
    UInt start_d,
    Bool inc_em_replay_start,
    Bool inc_nee_replay_start,
    Bool inc_sss_nee_start,
    Bool inc_em_rc_start_p1,
    UInt min_rc_d,
    bool has_sss,
    bool allow_signed = false) noexcept {
  Float3 sum = make_float3(0.0f);
  UInt j = start_d;
  $while(j <= base_max_d) {
    const auto br = base_recs.read(rbase + j);
    $if(((j > start_d) | inc_em_replay_start) &
        ((br.flags & kGdptBounceEmReplayValid) != 0u)) {
      sum += br.C_em_replay;
    };
    $if(((j > start_d) | inc_nee_replay_start)) {
      sum += gdpt_read_rgb3(base_nee_replay_rgb, rbase + j);
    };
    if (has_sss) {
      $if(((j > start_d) | inc_sss_nee_start)) {
        sum += gdpt_read_rgb3(base_sss_nee_rgb, rbase + j);
      };
    }
    $if(((j > start_d + 1u) | ((j == start_d + 1u) & inc_em_rc_start_p1)) &
        ((br.flags & kGdptBounceEmRcValid) != 0u)) {
      sum += br.em_rc_base_C;
    };
    j += 1u;
  };
  $if((rc_meta.rc_depth != kGdptNoReconnect) & (rc_meta.rc_depth >= min_rc_d)) {
    $if(base_rc_nee_vis.read(base_lane) != 0u) {
      sum += rc_meta.rc_nee_base_C;
    };
    $if((rc_meta.flags & kGdptRcNextEmValid) != 0u) {
      sum += rc_meta.rc_next_em_base_C;
    };
    sum += gdpt_read_rgb3(rc_base_C_deeper, base_lane);
  };
  $if(!bidir::is_zero_radiance(sum, allow_signed)) {
    gdpt_accum_grad(gx_buf, gy_buf, grad_idx, axis_and_sign, -sum);
  };
}

[[nodiscard]] inline Var<GdptSssWalkItemGpu> make_path_sss_item(
    Float3 entry_p, UInt entry_inst, Float3 entry_ng, Float3 entry_ns,
    UInt entry_prim, Float3 wi, Bool backfacing,
    const Var<partitioned_bsdf::Sample> &bs,
    Float3 beta, Float3 beta_sub,
    UInt lane_idx, UInt base_lane, UInt pixel_idx, UInt depth,
    UInt path_seed, UInt rc_state, UInt grad_idx, UInt grad_axis_and_sign,
    UInt2 history,
    Float min_bsdf_pdf = std::numeric_limits<float>::max()) noexcept {
  auto swi = make_sss_item(entry_p, entry_inst, entry_ng, entry_ns, entry_prim, wi,
                           backfacing, bs, beta, beta_sub, depth, path_seed, rc_state, history, min_bsdf_pdf);
  swi.lane_idx = lane_idx;
  swi.base_lane = base_lane;
  swi.pixel_idx = pixel_idx;
  swi.grad_idx = grad_idx;
  swi.grad_axis_and_sign = grad_axis_and_sign;
  return swi;
}

template<typename Emit, typename Shadow>
inline void scatter_base(
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const bidir::BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
    const Var<GdptSssWalkItemGpu> &it, Emit emit, Shadow shadow,
    const bidir::BidirSurfaceContextOptions &surf_opts = {}) noexcept {
  const UInt sss_seed = gdpt_sss_seed(it.path_seed, it.depth);
  const auto res = gdpt_run_sss_random_walk(scene, params, proj, it, sss_seed, surf_opts);
  const bool allow_signed = bidir::bidir_scene_may_have_ray_portal(*scene);
  $if(res.valid) {
    const Float3 exit_beta = bidir::sanitize_radiance(it.beta * res.walk_throughput, allow_signed);
    const Float3 exit_beta_sub = bidir::sanitize_radiance(it.beta_sub * res.walk_throughput, allow_signed);
    visit_exit_light(scene, proj, light_meta, params, res, sss_seed,
                     it.history, [&](const ExitLighting &light) {
      const Float3 unit_nee = light.unit();
      const Float3 contrib_p = bidir::sanitize_radiance(exit_beta * unit_nee, allow_signed);
      $if(!bidir::is_zero_radiance(contrib_p, allow_signed)) {
        Var<GdptBaseShadowItemGpu> si{};
        light.set_ray(si);
        si.contrib_primal = contrib_p;
        si.contrib_sub = select(
            make_float3(0.0f), bidir::sanitize_radiance(exit_beta_sub * unit_nee, allow_signed),
            it.rc_state >= 2u);
        si.base_lane = it.base_lane;
        si.depth = it.depth;
        si.pixel_idx = it.pixel_idx;
        si.target_mode = select(UInt{2u}, UInt{3u}, it.rc_state == 0u);
        si.history = bidir::SurfaceHistory{it.history}.subsurface_exit().bits;
        shadow(si);
      };
    }, surf_opts);

    const auto bs_exit = sample_exit_bsdf(scene, params, proj, res, sss_seed, surf_opts);
    const Float3 cont_beta = bidir::sanitize_radiance(exit_beta * bs_exit.weight, allow_signed);
    $if(bs_exit.valid & (bs_exit.pdf_w > 0.0f) & !bidir::is_zero_radiance(cont_beta, allow_signed)) {
      const Float3 next_o = bidir::offset_ray_origin_dir(res.exit_p, res.exit_ng, bs_exit.wo);
      Float exit_dP = 0.0f;
      Float exit_dD = 0.0f;
      bidir::advance_bidir_ray_cone(
          bidir::bidir_projected_footprint_dP(proj, params, res.exit_p), 0.0f, 0.0f,
          1.0f, Bool{false}, Bool{false}, exit_dP, exit_dD);
      Var<GdptBaseWalkGpu> nws{};
      nws.ray_o = next_o;
      nws.ray_d = bs_exit.wo;
      nws.beta = cont_beta;
      nws.beta_sub = bidir::sanitize_radiance(exit_beta_sub * bs_exit.weight, allow_signed);
      nws.prev_bsdf_pdf = bs_exit.pdf_w;
      nws.min_bsdf_pdf = min(it.min_bsdf_pdf, bs_exit.pdf_w);
      nws.prev_p = res.exit_p;
      nws.skip_inst = res.exit_inst;
      nws.skip_prim = res.exit_prim;
      nws.path_seed = it.path_seed;
      nws.pixel_idx = it.pixel_idx;
      nws.rc_state = select(it.rc_state, UInt{3u}, it.rc_state == 2u);
      nws.prev_flags = kGdptPrevValidMis;
      nws.packed_mis_ns = bidir::bidir_pack_octahedral_normal(res.exit_normal);
      nws.mis_origin_p = res.exit_p;
      nws.mis_receiver_obj = bidir::bidir_instance_source_object(scene, res.exit_inst);
      nws.ray_dP = exit_dP;
      nws.ray_dD = exit_dD;
      nws.full_pixel_idx = sensors::full_raster_pixel(params, it.pixel_idx);
      nws.history = bidir::SurfaceHistory{it.history}
                        .subsurface_exit()
                        .scatter(bs_exit.label, UInt{0u},
                                 bidir::bidir_state_limits(params, surf_opts.surface_reflection_limit))
                        .bits;
      const Float next_tmax =
          surf_opts.ambient_occlusion_bounce_approximation
              ? bidir::bidir_ao_ray_tmax(
                    scene, params,
                    bidir::bidir_is_ao_bounce(bidir::SurfaceHistory{nws.history}, params),
                    nws.mis_receiver_obj)
              : Float{kInfDist};
      emit(nws, next_tmax);
    };
  };
}

template<typename Emit, typename Shadow>
inline void scatter_shift(
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const bidir::BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
    const BufferVar<GdptBaseBounceRecGpu> &base_recs,
    const BufferFloat &base_nee_replay_rgb, const BufferFloat &base_sss_nee_rgb,
    const BufferVar<GdptReconnectRecGpu> &rc_recs, const BufferUInt &base_rc_nee_vis,
    const BufferFloat &rc_base_C_deeper, const BufferFloat &accum_gx, const BufferFloat &accum_gy,
    const Var<GdptSssWalkItemGpu> &it, UInt s_d, Emit emit, Shadow shadow,
    const bidir::BidirSurfaceContextOptions &surf_opts = {}) noexcept {
  const UInt b = it.base_lane;
  const UInt rbase = b * s_d;
  const auto rc_meta = rc_recs.read(b);
  const UInt base_max_d = rc_meta.base_max_d;
  const UInt sss_seed = gdpt_sss_seed(it.path_seed, it.depth);
  const Float3 C_sss_x = gdpt_read_rgb3(base_sss_nee_rgb, rbase + it.depth);
  const auto res = gdpt_run_sss_random_walk(scene, params, proj, it, sss_seed, surf_opts);
  const bool allow_signed = bidir::bidir_scene_may_have_ray_portal(*scene);

  $if(!res.valid) {
    $if(!bidir::is_zero_radiance(C_sss_x, allow_signed)) {
      gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign, -C_sss_x);
    };
    gdpt_flush_failed_from(
        base_recs, base_nee_replay_rgb, base_sss_nee_rgb,
        rc_meta, base_rc_nee_vis, rc_base_C_deeper,
        accum_gx, accum_gy, b, rbase, base_max_d,
        it.grad_idx, it.grad_axis_and_sign,
        it.depth + 1u, Bool{true}, Bool{true}, Bool{true}, Bool{true}, it.depth + 2u, true,
        allow_signed);
  }
  $else {
    const Float3 exit_beta = bidir::sanitize_radiance(it.beta * res.walk_throughput, allow_signed);
    $if(!bidir::is_zero_radiance(C_sss_x, allow_signed)) {
      Bool enqueued = false;
      visit_exit_light(scene, proj, light_meta, params, res, sss_seed,
                       it.history, [&](const ExitLighting &light) {
        const Float3 C_sss_y = bidir::sanitize_radiance(exit_beta * light.unit(), allow_signed);
        $if(!bidir::is_zero_radiance(C_sss_y, allow_signed)) {
          Var<GdptGradShadowItemGpu> gi{};
          light.set_ray(gi);
          gi.C_base = C_sss_x;
          gi.C_off = C_sss_y;
          gi.grad_idx = it.grad_idx;
          gi.grad_axis_and_sign = it.grad_axis_and_sign;
          gi.shift_w = 0.5f;
          gi.vis_mask = light.vis_mask;
          gi.history = bidir::SurfaceHistory{it.history}.subsurface_exit().bits;
          shadow(gi);
          enqueued = true;
        };
      }, surf_opts);
      $if(!enqueued) {
        gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign, -C_sss_x);
      };
    };

    $if(it.depth + 1u <= base_max_d) {
      const auto bs_exit = sample_exit_bsdf(scene, params, proj, res, sss_seed, surf_opts);
      const Float3 cont_beta = bidir::sanitize_radiance(exit_beta * bs_exit.weight, allow_signed);
      Bool replayed = false;
      $if(bs_exit.valid & (bs_exit.pdf_w > 0.0f) & !bidir::is_zero_radiance(cont_beta, allow_signed)) {
        const Float3 next_o = bidir::offset_ray_origin_dir(res.exit_p, res.exit_ng, bs_exit.wo);
        Float exit_dP = 0.0f;
        Float exit_dD = 0.0f;
        bidir::advance_bidir_ray_cone(
            bidir::bidir_projected_footprint_dP(proj, params, res.exit_p), 0.0f, 0.0f,
            1.0f, Bool{false}, Bool{false}, exit_dP, exit_dD);
        Var<GdptShiftWalkGpu> nsw{};
        nsw.ray_o = next_o;
        nsw.ray_d = bs_exit.wo;
        nsw.beta = cont_beta;
        nsw.prev_bsdf_pdf = bs_exit.pdf_w;
        nsw.min_bsdf_pdf = min(it.min_bsdf_pdf, bs_exit.pdf_w);
        nsw.prev_p = res.exit_p;
        nsw.skip_inst = res.exit_inst;
        nsw.skip_prim = res.exit_prim;
        nsw.base_lane = b;
        nsw.grad_idx = it.grad_idx;
        nsw.grad_axis_and_sign = it.grad_axis_and_sign;
        nsw.prev_flags = kGdptPrevValidMis;
        nsw.packed_mis_ns = bidir::bidir_pack_octahedral_normal(res.exit_normal);
        nsw.mis_origin_p = res.exit_p;
        nsw.mis_receiver_obj = bidir::bidir_instance_source_object(scene, res.exit_inst);
        nsw.ray_dP = exit_dP;
        nsw.ray_dD = exit_dD;
        nsw.path_seed = it.path_seed;
        nsw.history = bidir::SurfaceHistory{it.history}
                          .subsurface_exit()
                          .scatter(bs_exit.label, UInt{0u},
                                   bidir::bidir_state_limits(params, surf_opts.surface_reflection_limit))
                          .bits;
        const Float next_tmax =
            surf_opts.ambient_occlusion_bounce_approximation
                ? bidir::bidir_ao_ray_tmax(
                      scene, params,
                      bidir::bidir_is_ao_bounce(bidir::SurfaceHistory{nsw.history}, params),
                      nsw.mis_receiver_obj)
                : Float{kInfDist};
        emit(nsw, next_tmax);
        replayed = true;
      };
      $if(!replayed) {
        gdpt_flush_failed_from(
            base_recs, base_nee_replay_rgb, base_sss_nee_rgb,
            rc_meta, base_rc_nee_vis, rc_base_C_deeper,
            accum_gx, accum_gy, b, rbase, base_max_d,
            it.grad_idx, it.grad_axis_and_sign,
            it.depth + 1u, Bool{true}, Bool{true}, Bool{true}, Bool{true}, it.depth + 2u, true,
            allow_signed);
      };
    };
  };
}

} // namespace psycles::render::detail::gdpt
