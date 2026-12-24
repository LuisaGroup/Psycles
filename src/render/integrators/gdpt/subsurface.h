#pragma once

#include "../../transport/bidir_light.h"
#include "../../transport/bidir_surface.h"
#include "../../transport/bidir_wavefront.h"
#include "types.h"

#include "../../transport/surface/partitioned_bsdf.h"
#include "../../transport/surface/subsurface_intersection.h"
#include "../../shaders/context/shadow.h"
#include "../../transport/surface/subsurface_random_walk_component.h"

#include <psycles/core/constants.h>
#include <psycles/compiler/svm/closure_usage.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/platform/directions.h>
#include <psycles/render/surfaces/visible_normal.h>
#include <psycles/render/volumes/volume_phase.h>

namespace psycles::luisa_backend::detail::gdpt {

[[nodiscard]] inline Var<GdptSssWalkItemGpu> make_sss_item(
    Float3 entry_p, UInt entry_inst, Float3 entry_ng, UInt entry_prim, Float3 wi,
    const Var<partitioned_bsdf::Sample> &bs,
    Float3 beta, Float3 beta_sub,
    UInt depth, UInt path_seed, UInt rc_state) noexcept {
  Var<GdptSssWalkItemGpu> swi{};
  swi.entry_p = entry_p;
  swi.entry_inst = entry_inst;
  swi.entry_ng = entry_ng;
  swi.entry_prim = entry_prim;
  swi.wi = wi;
  swi.bssrdf_ior = bs.bssrdf_ior;
  swi.bssrdf_albedo = bs.bssrdf_albedo;
  swi.bssrdf_roughness = bs.bssrdf_roughness;
  swi.bssrdf_radius = bs.bssrdf_radius;
  swi.bssrdf_anisotropy = bs.bssrdf_anisotropy;
  swi.bssrdf_normal = bs.bssrdf_normal;
  swi.bssrdf_method = bs.bssrdf_method;
  swi.beta = beta;
  swi.beta_sub = beta_sub;
  swi.depth = depth;
  swi.path_seed = path_seed;
  swi.rc_state = rc_state;
  return swi;
}

struct GdptSssExitResult {
  luisa::float3 exit_p{};
  luisa::float3 exit_ng{};
  luisa::float3 exit_ns{};
  luisa::float3 walk_throughput{};
  luisa::uint exit_inst{kInvalidId};
  luisa::uint exit_prim{kInvalidId};
  bool valid{};
};

} // namespace psycles::luisa_backend::detail::gdpt

LUISA_STRUCT(psycles::luisa_backend::detail::gdpt::GdptSssExitResult,
             exit_p, exit_ng, exit_ns, walk_throughput,
             exit_inst, exit_prim, valid){};

namespace psycles::luisa_backend::detail::gdpt {

namespace detail_sss {

inline constexpr std::uint32_t kMaxSssSteps = 64u;
inline constexpr std::uint32_t kSimilarityLevel = 9u;
inline constexpr float kThroughputEps = 1.0e-6f;

[[nodiscard]] inline Float component3(Float3 v, UInt ch) noexcept {
  const Float yz = select(v.z, v.y, ch == 1u);
  return select(yz, v.x, ch == 0u);
}

[[nodiscard]] inline Float diffusion_length(Float alpha) noexcept {
  const Float safe_a = clamp(alpha, 0.2f, 0.999999f);
  return rsqrt(max(
      1.0f - pow(safe_a, 2.44294f - 0.0215813f * safe_a + 0.578637f / safe_a),
      1.0e-12f));
}

[[nodiscard]] inline Float dwivedi_pdf(Float value, Float phase_log, Float cosine) noexcept {
  return 1.0f / max((value - cosine) * phase_log, 1.0e-12f);
}

[[nodiscard]] inline Float sample_dwivedi(Float value, Float phase_log, Float u) noexcept {
  return value - (value + 1.0f) * exp(-u * phase_log);
}

[[nodiscard]] inline Float3 distance_pdf3(Float3 sigma_t, Float dist, Bool hit,
                                          Float3 *trans = nullptr) noexcept {
  const Float3 t = exp(-min(sigma_t * dist, make_float3(88.0f)));
  if (trans != nullptr) {
    *trans = t;
  }
  return select(sigma_t * t, t, hit);
}

inline void sample_sss_channel(Float3 alpha, Float3 thr, Float u,
                               UInt &out_ch, Float3 &out_pdf) noexcept {
  const Float3 weights = abs(thr * alpha);
  const Float sum = weights.x + weights.y + weights.z;
  const Float3 weighted = weights / max(sum, 1.0e-30f);
  const Bool use_w = (1.0f - sum) < 1.0f;
  out_pdf = select(make_float3(1.0f / 3.0f), weighted, use_w);
  const Bool c0 = u < out_pdf.x;
  const Bool c1 = !c0 & (u < out_pdf.x + out_pdf.y);
  out_ch = select(select(UInt{2u}, UInt{1u}, c1), UInt{0u}, c0);
}

inline void sample_sss_entry(Float3 bssrdf_normal, Float3 entry_ng, Float3 wi,
                             Float bssrdf_ior, Float bssrdf_roughness,
                             UInt bssrdf_method, Float2 random,
                             bool may_have_skin,
                             Float3 &out_dir, Bool &out_valid) noexcept {
  const Float cosine = dot(bssrdf_normal, wi);
  const Float inv_ior = 1.0f / max(bssrdf_ior, 1.0e-4f);
  if (!may_have_skin) {
    const Float3 half = cycles_sample_mapping::sample_ggx_visible_normal(
        bssrdf_normal, wi, bssrdf_roughness, random);
    const Float cos_hi = dot(half, wi);
    const Float arg = 1.0f - inv_ior * inv_ior * (1.0f - cos_hi * cos_hi);
    const Float cos_t = max(sqrt(max(arg, 0.0f)), 1.0e-7f);
    const Float coeff = inv_ior * cos_hi - cos_t;
    out_dir = -inv_ior * wi + coeff * half;
    out_valid = (cosine > 0.0f) & (dot(entry_ng, out_dir) < 0.0f);
    return;
  }
  const Bool is_skin = bssrdf_method ==
                       static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk_skin);
  const Bool diff_entry = is_skin & (random.x < 0.5f);
  const Float2 diff_r = make_float2(random.x * 2.0f, random.y);
  const Float2 refr_r = make_float2(select(random.x, 2.0f * (random.x - 0.5f), is_skin),
                                    random.y);
  const Float3 diff_d = cycles_sample_mapping::sample_cosine_hemisphere(
                            -bssrdf_normal, diff_r)
                            .direction;
  const Float3 half = cycles_sample_mapping::sample_ggx_visible_normal(
      bssrdf_normal, wi, bssrdf_roughness, refr_r);
  const Float cos_hi = dot(half, wi);
  const Float arg = 1.0f - inv_ior * inv_ior * (1.0f - cos_hi * cos_hi);
  const Float cos_t = max(sqrt(max(arg, 0.0f)), 1.0e-7f);
  const Float coeff = inv_ior * cos_hi - cos_t;
  const Float3 refr_d = -inv_ior * wi + coeff * half;
  out_dir = select(refr_d, diff_d, diff_entry);
  out_valid = (diff_entry | (cosine > 0.0f)) & (dot(entry_ng, out_dir) < 0.0f);
}

} // namespace detail_sss

// RT-only Cycles-exact Dwivedi-guided volumetric BSSRDF random walk with deterministic
// primary sample stream for exact neighbor-shift replay in GDPT.
[[nodiscard]] inline Var<GdptSssExitResult> gdpt_run_sss_random_walk(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &params,
    CameraProjection proj,
    const Var<GdptSssWalkItemGpu> &it,
    UInt sss_seed) noexcept {
  Var<GdptSssExitResult> out{};
  out.valid = false;
  out.exit_inst = kInvalidId;
  out.exit_prim = kInvalidId;
  out.walk_throughput = make_float3(0.0f);

  if (!scene->subsurface_accel) {
    return out;
  }
  const auto &subsurface_accel = *scene->subsurface_accel;
  const bool may_have_skin =
      !scene->cycles_svm ||
      (scene->cycles_svm->compilation.surface_closure_usage.surface_closure_mask &
       compiler::cycles_svm::ClosureUsage::bit(
           cycles_closure::type_bssrdf_random_walk_skin)) != 0ull;
  const bool may_have_legacy_or_skin =
      !scene->cycles_svm ||
      (scene->cycles_svm->compilation.surface_closure_usage.surface_closure_mask &
       (compiler::cycles_svm::ClosureUsage::bit(
            cycles_closure::type_bssrdf_random_walk_legacy) |
        compiler::cycles_svm::ClosureUsage::bit(
            cycles_closure::type_bssrdf_random_walk_skin))) != 0ull;

  const Float2 entry_u = gdpt_rand_sss_entry(sss_seed);
  Float3 walk_dir = make_float3(0.0f, 0.0f, 1.0f);
  Bool entry_valid = false;
  detail_sss::sample_sss_entry(
      it.bssrdf_normal, it.entry_ng, it.wi,
      it.bssrdf_ior, it.bssrdf_roughness, it.bssrdf_method,
      entry_u, may_have_skin, walk_dir, entry_valid);

  SubsurfaceRandomWalkComponent rw_comp;
  const auto mapped = rw_comp.coefficients(
      it.bssrdf_method, it.bssrdf_albedo, it.bssrdf_radius,
      it.bssrdf_anisotropy, make_float3(1.0f), may_have_legacy_or_skin);

  Bool walk_active = entry_valid & mapped.valid;
  const bool can_use_local_id =
      scene->primary_to_subsurface_local_buffer.has_value() &&
      scene->traversal_object_instance_buffer.has_value();
  const UInt entry_primary_inst = it.entry_inst;
  const UInt entry_prim = it.entry_prim;
  UInt entry_local_inst = kInvalidId;
  if (can_use_local_id) {
    const auto table_sz = static_cast<std::uint32_t>(
        scene->primary_to_subsurface_local_host.size());
    $if(entry_primary_inst < table_sz) {
      entry_local_inst =
          (*scene->primary_to_subsurface_local_buffer)->read(entry_primary_inst);
    };
    walk_active &= (entry_local_inst != kInvalidId);
  }
  const auto entry_obj_inst = scene->instance_buffer->read(entry_primary_inst);
  const UInt entry_obj = select(
      entry_primary_inst, entry_obj_inst.cycles_object_index,
      entry_obj_inst.cycles_object_index != kInvalidId);

  const Float3 guide_normal = it.bssrdf_normal;
  const Float3 start_pos = it.entry_p;
  Float3 walk_pos = start_pos;
  Float3 walk_thr = mapped.throughput;
  Float3 sigma_t = mapped.sigma_t;
  Float3 sigma_s = mapped.sigma_s;
  Float anisotropy = it.bssrdf_anisotropy;
  Float guided_fraction = 1.0f - max(0.5f, pow(abs(anisotropy), 0.125f));
  const Float guide_len = detail_sss::diffusion_length(
      max(mapped.alpha.x, max(mapped.alpha.y, mapped.alpha.z)));
  const Float phase_log = log(max(
      (guide_len + 1.0f) / max(guide_len - 1.0f, 1.0e-7f),
      1.0f + 1.0e-6f));

  Bool hit_exit = false;
  Bool have_opp = false;
  Float opp_dist = 0.0f;
  Float exit_dist = 0.0f;
  UInt exit_inst = kInvalidId;
  UInt exit_prim = kInvalidId;
  Float2 exit_bary = make_float2(0.0f);

  $if(walk_active) {
    $for(step, detail_sss::kMaxSssSteps) {
      const Bool is_first = (step == 0u);
      $if(step == detail_sss::kSimilarityLevel + 1u) {
        const Float3 red_s = sigma_s * (1.0f - anisotropy);
        sigma_t = sigma_t - sigma_s + red_s;
        sigma_s = red_s;
        anisotropy = 0.0f;
        guided_fraction = 0.75f;
      };

      const UInt step_seed = gdpt_sss_step_seed(sss_seed, step);
      const Float ch_u = bidir::dsl_hash_float(step_seed, 0u);
      const Float dist_u = bidir::dsl_hash_float(step_seed, 1u);
      UInt sel_ch = 0u;
      Float3 ch_pdf = make_float3(1.0f / 3.0f);
      detail_sss::sample_sss_channel(mapped.alpha, walk_thr, ch_u, sel_ch, ch_pdf);
      Float sample_sigma_t = max(detail_sss::component3(sigma_t, sel_ch), 1.0e-6f);

      Float backward_frac = 0.0f;
      Float fwd_pdf_fac = 0.0f;
      Float fwd_stretch = 1.0f;
      Float bwd_pdf_fac = 0.0f;
      Float bwd_stretch = 1.0f;

      $if(!is_first) {
        const Float strat_u = bidir::dsl_hash_float(step_seed, 2u);
        const Bool guided = strat_u < guided_fraction;
        Bool guide_bwd = false;
        $if(have_opp) {
          const Float prog = clamp(dot(walk_pos - start_pos, -guide_normal), 0.0f, opp_dist);
          backward_frac = 1.0f / (1.0f + exp(clamp((opp_dist - 2.0f * prog) / guide_len, -40.0f, 40.0f)));
          const Float dir_u = bidir::dsl_hash_float(step_seed, 3u);
          guide_bwd = dir_u < backward_frac;
        };
        const Float2 sc_u = make_float2(
            bidir::dsl_hash_float(step_seed, 4u),
            bidir::dsl_hash_float(step_seed, 5u));
        const Float hg_cos = cycles_volume_phase::sample_henyey_greenstein_cosine(
            anisotropy, sc_u.x);
        const Float3 hg_dir = cycles_volume_phase::sample_direction(
            walk_dir, hg_cos, sc_u.y);
        Float g_cos = detail_sss::sample_dwivedi(guide_len, phase_log, sc_u.x);
        g_cos = select(g_cos, -g_cos, guide_bwd);
        const Float3 g_dir = cycles_volume_phase::sample_direction(
            guide_normal, g_cos, sc_u.y);
        const Float3 next_dir = select(hg_dir, g_dir, guided);
        const Float cos_gn = select(dot(next_dir, guide_normal), g_cos, guided);
        const Float hg_pdf = max(cycles_volume_phase::henyey_greenstein_pdf(
                                     dot(walk_dir, next_dir), anisotropy),
                                 1.0e-12f);
        walk_dir = next_dir;
        fwd_pdf_fac = core::inverse_two_pi *
                      detail_sss::dwivedi_pdf(guide_len, phase_log, cos_gn) / hg_pdf;
        bwd_pdf_fac = core::inverse_two_pi *
                      detail_sss::dwivedi_pdf(guide_len, phase_log, -cos_gn) / hg_pdf;
        fwd_stretch = 1.0f - cos_gn / guide_len;
        bwd_stretch = 1.0f + cos_gn / guide_len;
        const Float g_sigma_t = sample_sigma_t * select(fwd_stretch, bwd_stretch, guide_bwd);
        sample_sigma_t = max(select(sample_sigma_t, g_sigma_t, guided), 1.0e-6f);
      };

      const Float sampled_dist = -log(max(1.0f - dist_u, 1.0e-7f)) / sample_sigma_t;
      const Float min_sigma_t = max(min(sigma_t.x, min(sigma_t.y, sigma_t.z)), 1.0e-6f);
      const Float trace_max = select(
          sampled_dist, max(sampled_dist, 10.0f / min_sigma_t), is_first);
      const auto qray = make_ray(walk_pos, walk_dir, 0.0f, trace_max);

      Var<CommittedHit> cand_hit{};
      UInt prim_hit_inst = kInvalidId;
      if (can_use_local_id) {
        const UInt inst_mask = 1u << (entry_local_inst & 7u);
        if (scene->subsurface_instance_count <= 8u) {
          $if(is_first) {
            cand_hit = subsurface_accel->traverse(qray, {.visibility_mask = inst_mask})
                           .on_surface_candidate([&](SurfaceCandidate &c) noexcept {
                             $if(c.hit()->prim != entry_prim) { c.commit(); };
                           })
                           .trace();
          }
          $else {
            const auto tri_hit = subsurface_accel->intersect(qray, {.visibility_mask = inst_mask});
            cand_hit.inst = tri_hit.inst;
            cand_hit.prim = tri_hit.prim;
            cand_hit.bary = tri_hit.bary;
            cand_hit.hit_type = select(
                static_cast<std::uint32_t>(HitType::Surface),
                static_cast<std::uint32_t>(HitType::Miss),
                tri_hit->miss());
            cand_hit.committed_ray_t = tri_hit.committed_ray_t;
          };
        } else {
          cand_hit = subsurface_accel->traverse(qray, {.visibility_mask = inst_mask})
                         .on_surface_candidate([&](SurfaceCandidate &c) noexcept {
                           const auto cv = c.hit();
                           $if((cv->inst == entry_local_inst) &
                               ((!is_first) | (cv->prim != entry_prim))) {
                             c.commit();
                           };
                         })
                         .trace();
        }
        prim_hit_inst = entry_primary_inst;
      } else {
        cand_hit = subsurface_accel->traverse(qray, {.visibility_mask = ~0u})
                       .on_surface_candidate([&](SurfaceCandidate &c) noexcept {
                         const auto cv = c.hit();
                         const UInt pinst = subsurface_primary_instance(scene, cv->inst);
                         const auto inst = scene->instance_buffer->read(pinst);
                         const UInt obj = select(pinst, inst.cycles_object_index,
                                                 inst.cycles_object_index != kInvalidId);
                         const Bool self = (pinst == entry_primary_inst) & (cv->prim == entry_prim);
                         $if((obj == entry_obj) & !(is_first & self)) {
                           c.commit();
                         };
                       })
                       .trace();
        $if(!cand_hit->miss()) {
          prim_hit_inst = subsurface_primary_instance(scene, cand_hit->inst);
        };
      }

      const Bool q_hit = !cand_hit->miss();
      const Float q_dist = select(trace_max, cand_hit->committed_ray_t, q_hit);
      $if(is_first & q_hit) {
        have_opp = true;
        opp_dist = dot(walk_pos + q_dist * walk_dir - start_pos, -guide_normal);
      };
      const Bool step_hit = q_hit & select(Bool{true}, q_dist < sampled_dist, is_first);
      const Float dist = select(sampled_dist, q_dist, step_hit);
      walk_pos += dist * walk_dir;

      Float3 trans = make_float3(1.0f);
      Float3 pdf = detail_sss::distance_pdf3(sigma_t, dist, step_hit, &trans);
      $if(!is_first) {
        Float3 g_pdf = detail_sss::distance_pdf3(fwd_stretch * sigma_t, dist, step_hit);
        $if(have_opp) {
          const Float3 b_pdf = detail_sss::distance_pdf3(bwd_stretch * sigma_t, dist, step_hit);
          g_pdf = lerp(g_pdf * fwd_pdf_fac, b_pdf * bwd_pdf_fac, backward_frac);
        }
        $else {
          g_pdf *= fwd_pdf_fac;
        };
        pdf = lerp(pdf, g_pdf, guided_fraction);
      };
      const Float3 num = select(sigma_s * trans, trans, step_hit);
      const Float denom = max(dot(ch_pdf, pdf), 1.0e-30f);
      walk_thr = select(make_float3(0.0f), walk_thr * (num / denom), bidir::is_finite3(num));

      $if(step_hit) {
        hit_exit = true;
        exit_dist = q_dist;
        exit_inst = prim_hit_inst;
        exit_prim = cand_hit->prim;
        exit_bary = cand_hit->bary;
        $break;
      };
      $if(bidir::max_component(walk_thr) < detail_sss::kThroughputEps) {
        $break;
      };
    };
  };

  $if(hit_exit & (exit_inst != kInvalidId) & (exit_prim != kInvalidId) &
      bidir::is_finite3(walk_thr) & !bidir::is_black(walk_thr)) {
    const bidir::BidirSurfaceContext surf_ctx{scene, params, proj};
    const auto exit_ray = make_ray(
        walk_pos + walk_dir * (2.0f * exit_dist), -walk_dir, 0.0f, exit_dist);
    auto setup = setup_cycles_svm_ray_shader_data(
        scene, surf_ctx.kg, exit_ray, exit_inst, exit_prim, exit_bary,
        exit_dist, 0.0f, 0.0f, 0.0f, 1u, params);
    const auto &sd = setup.shader_data;
    out.exit_p = sd.P;
    out.exit_ng = bidir::safe_normalize(sd.Ng);
    out.exit_ns = bidir::safe_normalize(sd.N, out.exit_ng);
    out.exit_inst = exit_inst;
    out.exit_prim = exit_prim;
    out.walk_throughput = max(walk_thr, make_float3(0.0f));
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
    UInt axis_and_sign) noexcept {
  const auto rc = rc_recs.read(base_lane);
  Float3 sum = make_float3(0.0f);
  $if(base_rc_nee_vis.read(base_lane) != 0u) {
    sum += rc.rc_nee_base_C;
  };
  $if((rc.flags & kGdptRcNextEmValid) != 0u) {
    sum += rc.rc_next_em_base_C;
  };
  sum += gdpt_read_rgb3(rc_base_C_deeper, base_lane);
  $if(!bidir::is_black(sum)) {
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
    bool has_sss) noexcept {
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
  $if(!bidir::is_black(sum)) {
    gdpt_accum_grad(gx_buf, gy_buf, grad_idx, axis_and_sign, -sum);
  };
}

using GdptBaseSssShader = Shader1D<
    Buffer<GdptSssWalkItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
    Buffer<GdptBaseWalkGpu>, Buffer<luisa::uint>, Buffer<bidir::WfTraceRayGpu>,
    Buffer<GdptBaseShadowItemGpu>, std::uint32_t, std::uint32_t,
    RenderKernelParameters>;

using GdptShiftSssShader = Shader1D<
    Buffer<GdptSssWalkItemGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
    Buffer<GdptShiftWalkGpu>, Buffer<luisa::uint>, Buffer<bidir::WfTraceRayGpu>,
    Buffer<GdptGradShadowItemGpu>,
    Buffer<GdptBaseBounceRecGpu>, Buffer<float>, Buffer<float>,
    Buffer<GdptReconnectRecGpu>, Buffer<luisa::uint>, Buffer<float>,
    Buffer<float>, Buffer<float>,
    std::uint32_t, std::uint32_t, std::uint32_t,
    RenderKernelParameters>;

[[nodiscard]] inline GdptBaseSssShader gdpt_compile_base_sss_kernel(
    const std::shared_ptr<LuisaSceneData> &scene,
    CameraProjection proj,
    const bidir::BidirLightMeta &light_meta,
    std::uint32_t block_sz,
    const ShaderOption &opt) {
  Kernel1D k = [scene, proj, light_meta, block_sz](
                   BufferVar<GdptSssWalkItemGpu> items,
                   BufferUInt counters,
                   UInt in_cnt_off,
                   UInt sss_cap,
                   BufferVar<GdptBaseWalkGpu> walks,
                   BufferUInt active_out,
                   BufferVar<bidir::WfTraceRayGpu> out_rays,
                   BufferVar<GdptBaseShadowItemGpu> shadow_items,
                   UInt out_cnt_off,
                   UInt shadow_cap,
                   Var<RenderKernelParameters> params) noexcept {
    set_block_size(block_sz);
    const UInt tid = dispatch_x();
    const UInt n = min(counters.read(in_cnt_off), sss_cap);
    $if(tid < n) {
      const auto it = items.read(tid);
      const UInt sss_seed = gdpt_sss_seed(it.path_seed, it.depth);
      const auto res = gdpt_run_sss_random_walk(scene, params, proj, it, sss_seed);
      $if(res.valid) {
        const Float3 exit_beta = bidir::sanitize_radiance(it.beta * res.walk_throughput);
        const Float3 exit_beta_sub = bidir::sanitize_radiance(it.beta_sub * res.walk_throughput);
        if (light_meta.light_dist_count > 0u) {
          const Float u_l = gdpt_rand_sss_nee_light(sss_seed);
          const Float2 u_2d = gdpt_rand_sss_nee_2d(sss_seed);
          const auto li = bidir::bidir_light_sample_li(scene, light_meta, res.exit_p, u_l, u_2d);
          $if(li.valid & (li.pdf_solid > 0.0f) & (dot(res.exit_ng, li.wi) > 0.0f)) {
            const Float cos_l = max(dot(res.exit_ns, li.wi), 0.0f);
            $if(cos_l > 0.0f) {
              const Float pdf_w = cos_l * kInvPi;
              const Float mis_w = select(
                  li.pdf_solid / max(li.pdf_solid + pdf_w, 1.0e-12f),
                  1.0f, li.is_delta);
              const Float3 unit_nee = bidir::sanitize_radiance(
                  make_float3(pdf_w) * (li.Le / li.pdf_solid) * mis_w);
              const Float3 contrib_p = bidir::sanitize_radiance(exit_beta * unit_nee);
              $if(!bidir::is_black(contrib_p)) {
                const Float3 o = bidir::offset_ray_origin_dir(res.exit_p, res.exit_ng, li.wi);
                const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & bidir::kAnalyticLightTag) != 0u);
                const UInt slot = counters.atomic(2u).fetch_add(1u);
                $if(slot < shadow_cap) {
                  Var<GdptBaseShadowItemGpu> si{};
                  si.origin = o;
                  si.t_max = tmax;
                  si.dir = li.wi;
                  si.skip_inst0 = res.exit_inst;
                  si.skip_prim0 = res.exit_prim;
                  si.skip_inst1 = kInvalidId;
                  si.skip_prim1 = prim1;
                  si.contrib_primal = contrib_p;
                  si.contrib_sub = select(
                      make_float3(0.0f), bidir::sanitize_radiance(exit_beta_sub * unit_nee), it.rc_state >= 2u);
                  si.base_lane = it.base_lane;
                  si.depth = it.depth;
                  si.pixel_idx = it.pixel_idx;
                  si.target_mode = select(UInt{2u}, UInt{3u}, it.rc_state == 0u);
                  shadow_items.write(slot, si);
                };
              };
            };
          };
        }

        const Float3 d_local = bidir::sample_cosine_hemisphere(gdpt_rand_sss_exit_bsdf(sss_seed));
        Float3 t1 = make_float3(1.0f, 0.0f, 0.0f);
        Float3 t2 = make_float3(0.0f, 1.0f, 0.0f);
        bidir::build_onb(res.exit_ns, t1, t2);
        const Float3 wo = bidir::safe_normalize(t1 * d_local.x + t2 * d_local.y + res.exit_ns * d_local.z);
        const Float cos_o = dot(res.exit_ns, wo);
        $if((dot(res.exit_ng, wo) > 0.0f) & (cos_o > 0.0f) &
            bidir::is_finite3(exit_beta) & !bidir::is_black(exit_beta)) {
          const Float3 next_o = bidir::offset_ray_origin_dir(res.exit_p, res.exit_ng, wo);
          Var<GdptBaseWalkGpu> nws{};
          nws.ray_o = next_o;
          nws.ray_d = wo;
          nws.beta = exit_beta;
          nws.beta_sub = exit_beta_sub;
          nws.prev_bsdf_pdf = cos_o * kInvPi;
          nws.prev_p = res.exit_p;
          nws.skip_inst = res.exit_inst;
          nws.skip_prim = res.exit_prim;
          nws.path_seed = it.path_seed;
          nws.pixel_idx = it.pixel_idx;
          nws.rc_state = select(it.rc_state, UInt{3u}, it.rc_state == 2u);
          nws.prev_flags = 0u;
          walks.write(it.lane_idx, nws);

          const UInt slot = counters.atomic(out_cnt_off).fetch_add(1u);
          active_out.write(slot, it.lane_idx);
          Var<bidir::WfTraceRayGpu> tr{};
          tr.origin = next_o;
          tr.dir = wo;
          tr.t_max = kInfDist;
          tr.skip_inst = res.exit_inst;
          tr.skip_prim = res.exit_prim;
          out_rays.write(slot, tr);
        };
      };
    };
  };
  k.function()->set_name("gdpt_base_sss");
  return scene->device.compile(k, opt);
}

[[nodiscard]] inline GdptShiftSssShader gdpt_compile_shift_sss_kernel(
    const std::shared_ptr<LuisaSceneData> &scene,
    CameraProjection proj,
    const bidir::BidirLightMeta &light_meta,
    std::uint32_t block_sz,
    const ShaderOption &opt) {
  Kernel1D k = [scene, proj, light_meta, block_sz](
                   BufferVar<GdptSssWalkItemGpu> items,
                   BufferUInt counters,
                   UInt in_cnt_off,
                   UInt sss_cap,
                   BufferVar<GdptShiftWalkGpu> walks,
                   BufferUInt active_out,
                   BufferVar<bidir::WfTraceRayGpu> out_rays,
                   BufferVar<GdptGradShadowItemGpu> grad_shadows,
                   BufferVar<GdptBaseBounceRecGpu> base_recs,
                   BufferFloat base_nee_replay_rgb,
                   BufferFloat base_sss_nee_rgb,
                   BufferVar<GdptReconnectRecGpu> rc_recs,
                   BufferUInt base_rc_nee_vis,
                   BufferFloat rc_base_C_deeper,
                   BufferFloat accum_gx,
                   BufferFloat accum_gy,
                   UInt out_cnt_off,
                   UInt grad_shadow_cap,
                   UInt s_d,
                   Var<RenderKernelParameters> params) noexcept {
    set_block_size(block_sz);
    const UInt tid = dispatch_x();
    const UInt n = min(counters.read(in_cnt_off), sss_cap);
    $if(tid < n) {
      const auto it = items.read(tid);
      const UInt b = it.base_lane;
      const UInt rbase = b * s_d;
      const auto rc_meta = rc_recs.read(b);
      const UInt base_max_d = rc_meta.base_max_d;
      const UInt sss_seed = gdpt_sss_seed(it.path_seed, it.depth);
      const Float3 C_sss_x = gdpt_read_rgb3(base_sss_nee_rgb, rbase + it.depth);
      const auto res = gdpt_run_sss_random_walk(scene, params, proj, it, sss_seed);

      $if(!res.valid) {
        $if(!bidir::is_black(C_sss_x)) {
          gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign, -C_sss_x);
        };
        gdpt_flush_failed_from(
            base_recs, base_nee_replay_rgb, base_sss_nee_rgb,
            rc_meta, base_rc_nee_vis, rc_base_C_deeper,
            accum_gx, accum_gy, b, rbase, base_max_d,
            it.grad_idx, it.grad_axis_and_sign,
            it.depth + 1u, Bool{true}, Bool{true}, Bool{true}, Bool{true}, it.depth + 2u, true);
      }
      $else {
        const Float3 exit_beta = bidir::sanitize_radiance(it.beta * res.walk_throughput);
        $if(!bidir::is_black(C_sss_x)) {
          Bool enqueued = false;
          if (light_meta.light_dist_count > 0u) {
            const Float u_l = gdpt_rand_sss_nee_light(sss_seed);
            const Float2 u_2d = gdpt_rand_sss_nee_2d(sss_seed);
            const auto li = bidir::bidir_light_sample_li(scene, light_meta, res.exit_p, u_l, u_2d);
            $if(li.valid & (li.pdf_solid > 0.0f) & (dot(res.exit_ng, li.wi) > 0.0f)) {
              const Float cos_l = max(dot(res.exit_ns, li.wi), 0.0f);
              $if(cos_l > 0.0f) {
                const Float pdf_w = cos_l * kInvPi;
                const Float mis_w = select(
                    li.pdf_solid / max(li.pdf_solid + pdf_w, 1.0e-12f),
                    1.0f, li.is_delta);
                const Float3 C_sss_y = bidir::sanitize_radiance(
                    exit_beta * make_float3(pdf_w) * (li.Le / li.pdf_solid) * mis_w);
                $if(!bidir::is_black(C_sss_y)) {
                  const Float3 o = bidir::offset_ray_origin_dir(res.exit_p, res.exit_ng, li.wi);
                  const Float tmax = select(max(li.dist - 2.0f * kRayEps, 0.0f), kInfDist, li.is_infinite);
                  const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & bidir::kAnalyticLightTag) != 0u);
                  const UInt slot = counters.atomic(2u).fetch_add(1u);
                  $if(slot < grad_shadow_cap) {
                    Var<GdptGradShadowItemGpu> gi{};
                    gi.origin = o;
                    gi.t_max = tmax;
                    gi.dir = li.wi;
                    gi.skip_inst0 = res.exit_inst;
                    gi.skip_prim0 = res.exit_prim;
                    gi.skip_inst1 = kInvalidId;
                    gi.skip_prim1 = prim1;
                    gi.C_base = C_sss_x;
                    gi.C_off = C_sss_y;
                    gi.grad_idx = it.grad_idx;
                    gi.grad_axis_and_sign = it.grad_axis_and_sign;
                    gi.shift_w = 0.5f;
                    grad_shadows.write(slot, gi);
                  };
                  enqueued = true;
                };
              };
            };
          }
          $if(!enqueued) {
            gdpt_accum_grad(accum_gx, accum_gy, it.grad_idx, it.grad_axis_and_sign, -C_sss_x);
          };
        };

        $if(it.depth + 1u <= base_max_d) {
          const Float3 d_local = bidir::sample_cosine_hemisphere(gdpt_rand_sss_exit_bsdf(sss_seed));
          Float3 t1 = make_float3(1.0f, 0.0f, 0.0f);
          Float3 t2 = make_float3(0.0f, 1.0f, 0.0f);
          bidir::build_onb(res.exit_ns, t1, t2);
          const Float3 wo = bidir::safe_normalize(t1 * d_local.x + t2 * d_local.y + res.exit_ns * d_local.z);
          const Float cos_o = dot(res.exit_ns, wo);
          Bool replayed = false;
          $if((dot(res.exit_ng, wo) > 0.0f) & (cos_o > 0.0f) &
              bidir::is_finite3(exit_beta) & !bidir::is_black(exit_beta)) {
            const Float3 next_o = bidir::offset_ray_origin_dir(res.exit_p, res.exit_ng, wo);
            Var<GdptShiftWalkGpu> nsw{};
            nsw.ray_o = next_o;
            nsw.ray_d = wo;
            nsw.beta = exit_beta;
            nsw.prev_bsdf_pdf = cos_o * kInvPi;
            nsw.prev_p = res.exit_p;
            nsw.skip_inst = res.exit_inst;
            nsw.skip_prim = res.exit_prim;
            nsw.base_lane = b;
            nsw.grad_idx = it.grad_idx;
            nsw.grad_axis_and_sign = it.grad_axis_and_sign;
            nsw.prev_flags = 0u;
            nsw.path_seed = it.path_seed;
            walks.write(it.lane_idx, nsw);

            const UInt slot = counters.atomic(out_cnt_off).fetch_add(1u);
            active_out.write(slot, it.lane_idx);
            Var<bidir::WfTraceRayGpu> tr{};
            tr.origin = next_o;
            tr.dir = wo;
            tr.t_max = kInfDist;
            tr.skip_inst = res.exit_inst;
            tr.skip_prim = res.exit_prim;
            out_rays.write(slot, tr);
            replayed = true;
          };
          $if(!replayed) {
            gdpt_flush_failed_from(
                base_recs, base_nee_replay_rgb, base_sss_nee_rgb,
                rc_meta, base_rc_nee_vis, rc_base_C_deeper,
                accum_gx, accum_gy, b, rbase, base_max_d,
                it.grad_idx, it.grad_axis_and_sign,
                it.depth + 1u, Bool{true}, Bool{true}, Bool{true}, Bool{true}, it.depth + 2u, true);
          };
        };
      };
    };
  };
  k.function()->set_name("gdpt_shift_sss");
  return scene->device.compile(k, opt);
}

} // namespace psycles::luisa_backend::detail::gdpt
