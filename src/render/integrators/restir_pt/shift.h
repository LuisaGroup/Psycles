#pragma once

#include "../../transport/bidir_light.h"
#include "../../transport/bidir_surface.h"
#include "../../transport/surface/partitioned_bsdf.h"
#include "types.h"

#include "../../world/geometry/curve_ribbon_component.h"

namespace psycles::luisa_backend::detail::restir_pt {

namespace svm = cycles_svm;
namespace cc = cycles_closure;

inline void restir_detect_pure_lambert(
    const svm::ClosurePool &pool,
    Float3 ng,
    Float3 ns,
    Bool &is_pure_lambert,
    Float3 &lambert_albedo) noexcept {
  is_pure_lambert = false;
  lambert_albedo = make_float3(0.0f);
  $if((pool.count() == 1u) & (dot(ng, ns) > 0.9995f)) {
    const auto c0 = pool.common(0u);
    $if((c0.type == cc::type_diffuse) & (c0.sample_weight > 0.0f) & (dot(c0.N, ns) > 0.9995f)) {
      is_pure_lambert = true;
      lambert_albedo = max(c0.weight, make_float3(0.0f));
    };
  };
}

// Exact rough-partition diffuse detector for fixed primary wi (handles diffuse + smooth coats!).
inline void restir_detect_rough_diffuse(
    const svm::ClosurePool &pool,
    Float3 ng,
    Float3 ns,
    Float tau_r,
    Bool &is_rough_diffuse,
    Float3 &diff_albedo,
    Float &diff_pdf_scale) noexcept {
  is_rough_diffuse = false;
  diff_albedo = make_float3(0.0f);
  diff_pdf_scale = 0.0f;
  $if((pool.count() > 0u) & (dot(ng, ns) > 0.9995f)) {
    Bool has_diff = false;
    Bool has_other_rough = false;
    Float3 sum_w = make_float3(0.0f);
    Float sum_diff_sw = 0.0f;
    Float sum_all_sw = 0.0f;
    UInt i = 0u;
    $while(i < pool.count()) {
      const auto c = pool.common(i);
      $if(cc::is_bsdf_or_bssrdf(c.type)) {
        sum_all_sw += c.sample_weight;
        $if(cc::is_bsdf(c.type) & (c.sample_weight > 0.0f) &
            partitioned_bsdf::closure_is_rough(pool, i, tau_r)) {
          $if((c.type == cc::type_diffuse) & (dot(c.N, ns) > 0.9995f)) {
            has_diff = true;
            sum_w += max(c.weight, make_float3(0.0f));
            sum_diff_sw += c.sample_weight;
          }
          $else {
            has_other_rough = true;
          };
        };
      };
      i += 1u;
    };
    $if(has_diff & !has_other_rough & (sum_all_sw > 0.0f)) {
      is_rough_diffuse = true;
      diff_albedo = sum_w;
      diff_pdf_scale = sum_diff_sw / sum_all_sw;
    };
  };
}

// Symmetric G-buffer similarity using ONLY coalesced 16B ng_depth + packed flags_bounce!
[[nodiscard]] inline Bool restir_primary_similar_soa(
    Float4 ng_d_a,
    UInt fb_a,
    Float4 ng_d_b,
    UInt fb_b) noexcept {
  const Bool both_valid = ((fb_a & kPrimValid) != 0u) & ((fb_b & kPrimValid) != 0u);
  const Bool same_bounce = restir_prim_bounce(fb_a) == restir_prim_bounce(fb_b);
  const Float ndot = dot(ng_d_a.xyz(), ng_d_b.xyz());
  const Float max_d = max(max(ng_d_a.w, ng_d_b.w), 1.0e-4f);
  const Float rel_d = abs(ng_d_a.w - ng_d_b.w) / max_d;
  return both_valid & same_bounce & (ndot >= 0.5f) & (rel_d <= 0.25f);
}

[[nodiscard]] inline UInt2 restir_get_xor_mask(
    const Var<RestirSpatialOffsetsGpu> &off,
    UInt k) noexcept {
  UInt2 m = make_uint2(off.mx0, off.my0);
  $switch(k) {
    $case(0u) { m = make_uint2(off.mx0, off.my0); };
    $case(1u) { m = make_uint2(off.mx1, off.my1); };
    $case(2u) { m = make_uint2(off.mx2, off.my2); };
    $case(3u) { m = make_uint2(off.mx3, off.my3); };
    $case(4u) { m = make_uint2(off.mx4, off.my4); };
    $case(5u) { m = make_uint2(off.mx5, off.my5); };
    $case(6u) { m = make_uint2(off.mx6, off.my6); };
    $default { m = make_uint2(off.mx7, off.my7); };
  };
  return m;
}

inline void restir_xor_pair_pixel(
    UInt px,
    UInt py,
    UInt w,
    UInt h,
    const Var<RestirSpatialOffsetsGpu> &off,
    UInt k,
    Bool &in_bounds,
    UInt &nbr_pix) noexcept {
  const UInt2 m = restir_get_xor_mask(off, k);
  const Int nx = cast<int>((px + off.ox) ^ m.x) - cast<int>(off.ox);
  const Int ny = cast<int>((py + off.oy) ^ m.y) - cast<int>(off.oy);
  in_bounds = (nx >= 0) & (nx < cast<int>(w)) & (ny >= 0) & (ny < cast<int>(h));
  nbr_pix = cast<luisa::uint>(max(ny, 0)) * w + cast<luisa::uint>(max(nx, 0));
}

[[nodiscard]] inline Bool restir_traverse_any_visible(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1) noexcept {
  const bool is_cpu = scene->device.backend_name() == "fallback";
  if (!scene->curve_geometries.empty() || is_cpu) {
    const auto on_surface = [&](auto &candidate) noexcept {
      const auto h = candidate.hit();
      const Bool s0 = (h->inst == skip_inst0) & (h->prim == skip_prim0);
      const Bool s1 = (skip_prim1 != kInvalidId) & (h->prim == skip_prim1) &
                      ((skip_inst1 == kInvalidId) | (h->inst == skip_inst1));
      $if(!s0 & !s1) {
        candidate.commit();
      };
    };
    if (!scene->curve_geometries.empty()) {
      const auto ribbon = make_curve_ribbon_component();
      return scene->accel->traverse_any(ray, {.visibility_mask = 0xffu})
          .on_surface_candidate(on_surface)
          .on_procedural_candidate([&](auto &candidate) noexcept {
            bidir::bidir_handle_curve_procedural_candidate(
                scene, *ribbon, candidate,
                skip_inst0, skip_prim0, skip_inst1, skip_prim1);
          })
          .trace()
          ->miss();
    }
    return scene->accel->traverse_any(ray, {.visibility_mask = 0xffu})
        .on_surface_candidate(on_surface)
        .trace()
        ->miss();
  }
  return !scene->accel->intersect_any(ray, {.visibility_mask = 0xffu});
}

// Offset-to-offset finite segment ray: starts on the ray side of p0 and aims
// strictly to the near side of p1 along ng1 so grazing rays never self-occlude
// against p1 or coplanar adjacent triangles under hardware intersect_any.
inline void restir_make_segment_ray(
    Float3 p0,
    Float3 ng0,
    Float3 p1,
    Float3 ng1,
    Bool has_tgt_ng,
    Float3 &ray_o,
    Float3 &ray_d,
    Float &ray_tmax) noexcept {
  const Float3 d0 = bidir::safe_normalize(p1 - p0);
  const Float3 ro = bidir::offset_ray_origin_dir(p0, ng0, d0);
  Float3 tp = p1;
  $if(has_tgt_ng) {
    const Float3 n1 = select(-ng1, ng1, dot(ng1, ro - p1) >= 0.0f);
    tp = p1 + n1 * kRayEps;
  };
  const Float3 v = tp - ro;
  const Float len = length(v);
  ray_o = ro;
  ray_d = select(d0, v / max(len, 1.0e-12f), len > 1.0e-8f);
  const Float trim = select(2.0f * kRayEps, 0.5f * kRayEps, has_tgt_ng);
  ray_tmax = select(0.0f, max(len - trim, 0.0f), len > 1.0e-8f);
}

// Compute exact shifted prefix factor A(y_d1 -> light) * prim_beta_dst for ReSTIR DI.
inline void restir_eval_di_prefix_factor(
    Float3 y_p,
    Float3 y_ng,
    Float3 prim_beta_dst,
    Float3 f_rough,
    Float pdf_rough,
    const Var<RestirDiGeomGpu> &src_di,
    Bool &valid,
    Float3 &A_val,
    Float3 &ray_o,
    Float3 &ray_d,
    Float &ray_tmax) noexcept {
  valid = false;
  A_val = make_float3(0.0f);
  ray_o = y_p;
  ray_d = make_float3(0.0f, 0.0f, 1.0f);
  ray_tmax = 0.0f;

  const UInt rc_flags = src_di.flags_pad.x;
  const Float3 rc_p = src_di.rc_p_pdf.xyz();
  const Float rc_pdf_pos = src_di.rc_p_pdf.w;
  const Float3 rc_ng = src_di.rc_ng_inst.xyz();
  const Bool is_nee = (rc_flags & kRcFlagIsNee) != 0u;
  const Bool is_inf = (rc_flags & kRcFlagIsInfinite) != 0u;
  const Bool is_delta_l = (rc_flags & kRcFlagIsDeltaLight) != 0u;
  const Bool two_sided = (rc_flags & kRcFlagTwoSided) != 0u;
  const Float3 pf = prim_beta_dst * f_rough;

  $if(!bidir::is_black(pf) & bidir::is_finite3(pf) & (pdf_rough > 0.0f)) {
    $if(is_inf) {
      const Float3 dir_y = bidir::safe_normalize(rc_p);
      Float mis_w = 1.0f;
      $if(!is_delta_l) {
        $if(is_nee) {
          mis_w = rc_pdf_pos / max(rc_pdf_pos + pdf_rough, 1.0e-20f);
        }
        $elif(rc_pdf_pos > 0.0f) {
          mis_w = pdf_rough / max(pdf_rough + rc_pdf_pos, 1.0e-20f);
        };
      };
      const Float3 av = bidir::sanitize_radiance(pf * mis_w);
      $if(!bidir::is_black(av)) {
        valid = true;
        A_val = av;
        ray_o = bidir::offset_ray_origin_dir(y_p, y_ng, dir_y);
        ray_d = dir_y;
        ray_tmax = kInfDist;
      };
    }
    $else {
      const Float3 d_vec = rc_p - y_p;
      const Float d2 = dot(d_vec, d_vec);
      $if(d2 > 1.0e-8f) {
        const Float dist = sqrt(d2);
        const Float3 dir_y = d_vec / dist;
        $if(is_delta_l) {
          const Float3 av = bidir::sanitize_radiance(pf * (1.0f / d2));
          $if(!bidir::is_black(av)) {
            valid = true;
            A_val = av;
            restir_make_segment_ray(
                y_p, y_ng, rc_p, make_float3(0.0f), Bool{false},
                ray_o, ray_d, ray_tmax);
          };
        }
        $else {
          const Float raw_cos = dot(rc_ng, -dir_y);
          const Float cos_ly = select(max(raw_cos, 0.0f), abs(raw_cos), two_sided);
          $if(cos_ly > kRestirCosMin) {
            const Float lp_w = rc_pdf_pos * d2 / cos_ly;
            Float mis_w = 1.0f;
            $if(is_nee) {
              mis_w = lp_w / max(lp_w + pdf_rough, 1.0e-20f);
            }
            $elif(lp_w > 0.0f) {
              mis_w = pdf_rough / max(pdf_rough + lp_w, 1.0e-20f);
            };
            const Float3 av = bidir::sanitize_radiance(pf * ((cos_ly / d2) * mis_w));
            $if(!bidir::is_black(av)) {
              valid = true;
              A_val = av;
              restir_make_segment_ray(
                  y_p, y_ng, rc_p, rc_ng, Bool{true},
                  ray_o, ray_d, ray_tmax);
            };
          };
        };
      };
    };
  };
}

[[nodiscard]] inline Float3 restir_di_target_dir(
    Float3 y_p,
    const Var<RestirDiGeomGpu> &src_di) noexcept {
  const Bool is_inf = (src_di.flags_pad.x & kRcFlagIsInfinite) != 0u;
  const Float3 rc_p = src_di.rc_p_pdf.xyz();
  return select(bidir::safe_normalize(rc_p - y_p),
                bidir::safe_normalize(rc_p),
                is_inf);
}

// Compute exact shifted prefix factor A(y_d1 -> x_rc) * prim_beta_dst for ReSTIR GI.
inline void restir_eval_rc_prefix_factor(
    Float3 y_p,
    Float3 y_ng,
    Float3 prim_beta_dst,
    Float3 f_rough,
    Float pdf_rough,
    const Var<RestirGiGeomGpu> &src_res,
    Float d_min,
    Bool &valid,
    Float3 &A_val,
    Float3 &ray_o,
    Float3 &ray_d,
    Float &ray_tmax) noexcept {
  valid = false;
  A_val = make_float3(0.0f);
  ray_o = y_p;
  ray_d = make_float3(0.0f, 0.0f, 1.0f);
  ray_tmax = 0.0f;

  const UInt rc_type = restir_meta_type(as<luisa::uint>(src_res.L_tail_meta.w));
  const UInt rc_flags = as<luisa::uint>(src_res.bary_flags_seed.z);
  const Float3 rc_p = src_res.rc_p_pdf.xyz();
  const Float rc_pdf_pos = src_res.rc_p_pdf.w;
  const Float3 rc_ng = src_res.rc_ng_inst.xyz();
  const Bool is_light = (rc_type == kRcDirectLight) | (rc_type == kRcDelayedLight);
  const Bool is_inf = (rc_flags & kRcFlagIsInfinite) != 0u;
  const Bool is_delta_l = (rc_flags & kRcFlagIsDeltaLight) != 0u;
  const Bool is_nee = (rc_flags & kRcFlagIsNee) != 0u;
  const Bool two_sided = (rc_flags & kRcFlagTwoSided) != 0u;
  const Float3 pf = prim_beta_dst * f_rough;

  $if(!bidir::is_black(pf) & bidir::is_finite3(pf) & (pdf_rough > 0.0f)) {
    $if(is_light & is_inf) {
      const Float3 dir_y = bidir::safe_normalize(rc_p);
      Float mis_w = 1.0f;
      $if(!is_delta_l) {
        const Float lp = rc_pdf_pos;
        $if(is_nee) {
          mis_w = lp / max(lp + pdf_rough, 1.0e-20f);
        }
        $elif(lp > 0.0f) {
          mis_w = pdf_rough / max(pdf_rough + lp, 1.0e-20f);
        };
      };
      const Float3 av = bidir::sanitize_radiance(pf * mis_w);
      $if(!bidir::is_black(av)) {
        valid = true;
        A_val = av;
        ray_o = bidir::offset_ray_origin_dir(y_p, y_ng, dir_y);
        ray_d = dir_y;
        ray_tmax = kInfDist;
      };
    }
    $else {
      const Float3 d_vec = rc_p - y_p;
      const Float d2 = dot(d_vec, d_vec);
      $if(d2 >= d_min * d_min) {
        const Float dist = sqrt(max(d2, 1.0e-20f));
        const Float3 dir_y = d_vec / dist;
        $if(is_light) {
          $if(is_delta_l) {
            const Float3 av = bidir::sanitize_radiance(pf * (1.0f / max(d2, 1.0e-20f)));
            $if(!bidir::is_black(av)) {
              valid = true;
              A_val = av;
              restir_make_segment_ray(
                  y_p, y_ng, rc_p, make_float3(0.0f), Bool{false},
                  ray_o, ray_d, ray_tmax);
            };
          }
          $else {
            const Float raw_cos = dot(rc_ng, -dir_y);
            const Float cos_ly = select(max(raw_cos, 0.0f), abs(raw_cos), two_sided);
            $if(cos_ly > kRestirCosMin) {
              const Float lp_w = rc_pdf_pos * d2 / cos_ly;
              Float mis_w = 1.0f;
              $if(is_nee) {
                mis_w = lp_w / max(lp_w + pdf_rough, 1.0e-20f);
              }
              $elif(lp_w > 0.0f) {
                mis_w = pdf_rough / max(pdf_rough + lp_w, 1.0e-20f);
              };
              const Float3 av = bidir::sanitize_radiance(pf * ((cos_ly / d2) * mis_w));
              $if(!bidir::is_black(av)) {
                valid = true;
                A_val = av;
                restir_make_segment_ray(
                    y_p, y_ng, rc_p, rc_ng, Bool{true},
                    ray_o, ray_d, ray_tmax);
              };
            };
          };
        }
        $else {
          const Bool is_lamb = (rc_flags & kRcFlagX2Lambert) != 0u;
          const Float raw_cos = dot(rc_ng, -dir_y);
          const Float cos_ky = select(abs(raw_cos), max(raw_cos, 0.0f), is_lamb);
          $if(cos_ky > kRestirCosMin) {
            const Float3 av = bidir::sanitize_radiance(pf * (cos_ky / d2));
            $if(!bidir::is_black(av)) {
              valid = true;
              A_val = av;
              restir_make_segment_ray(
                  y_p, y_ng, rc_p, rc_ng, Bool{true},
                  ray_o, ray_d, ray_tmax);
            };
          };
        };
      };
    };
  };
}

[[nodiscard]] inline Float3 restir_rc_target_dir(
    Float3 y_p,
    const Var<RestirGiGeomGpu> &src_res) noexcept {
  const UInt rc_type = restir_meta_type(as<luisa::uint>(src_res.L_tail_meta.w));
  const Bool is_light = (rc_type == kRcDirectLight) | (rc_type == kRcDelayedLight);
  const Bool is_inf = (as<luisa::uint>(src_res.bary_flags_seed.z) & kRcFlagIsInfinite) != 0u;
  const Float3 rc_p = src_res.rc_p_pdf.xyz();
  return select(bidir::safe_normalize(rc_p - y_p),
                bidir::safe_normalize(rc_p),
                is_light & is_inf);
}

inline void restir_init_ris_update_soa(
    Float4 &gi_fw,
    Float &w_sum,
    UInt &rng_state,
    Var<RestirGiGeomGpu> &geom,
    Float3 cand_F,
    Float3 cand_L_tail,
    Float3 cand_rc_p,
    Float3 cand_rc_ng,
    Float3 cand_rc_wo,
    Float2 cand_rc_bary,
    Float cand_rc_pdf_pos,
    UInt cand_rc_inst,
    UInt cand_rc_prim,
    UInt cand_rc_flags,
    UInt cand_packed_meta,
    UInt replay_seed,
    Bool &won) noexcept {
  won = false;
  const Float3 clean_F = bidir::sanitize_radiance(cand_F);
  const Float w = restir_target_pdf(clean_F);
  $if(w > 0.0f) {
    w_sum += w;
    const Float u = restir_next_u(rng_state);
    $if(u * w_sum < w) {
      won = true;
      gi_fw = make_float4(clean_F, gi_fw.w);
      geom.L_tail_meta = make_float4(bidir::sanitize_radiance(cand_L_tail), as<float>(cand_packed_meta));
      geom.rc_p_pdf = make_float4(cand_rc_p, cand_rc_pdf_pos);
      geom.rc_ng_inst = make_float4(cand_rc_ng, as<float>(cand_rc_inst));
      geom.rc_wo_prim = make_float4(cand_rc_wo, as<float>(cand_rc_prim));
      geom.bary_flags_seed = make_float4(cand_rc_bary, as<float>(cand_rc_flags), as<float>(replay_seed));
    };
  };
}

} // namespace psycles::luisa_backend::detail::restir_pt
