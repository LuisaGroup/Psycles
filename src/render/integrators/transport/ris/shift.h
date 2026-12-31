#pragma once

#include "../bidir/traversal.h"
#include "../bidir/medium.h"
#include "../shift/visibility.h"
#include "../bidir/light.h"
#include "../bidir/shadow.h"
#include "../bidir/surface.h"
#include "../surface/partition.h"
#include "types.h"

#include <psycles/platform/device_execution.h>
#include <psycles/render/integrators/transport/state.h>
#include <psycles/scene/scene.h>

#include <type_traits>

namespace psycles::render::detail::ris {

inline constexpr std::uint32_t kRestirShadowVisibility =
    scene::visibility_bit(scene::RayVisibility::shadow);
inline constexpr std::uint32_t kRestirDiffuseVisibility =
    scene::visibility_bit(scene::RayVisibility::diffuse);
inline constexpr std::uint32_t kRestirRoughScatterVisibility =
    scene::visibility_bit(scene::RayVisibility::diffuse) |
    scene::visibility_bit(scene::RayVisibility::glossy) |
    scene::visibility_bit(scene::RayVisibility::transmission);

[[nodiscard]] inline UInt restir_reconnection_visibility(UInt rc_flags) noexcept {
  return select(UInt{kRestirRoughScatterVisibility}, UInt{kRestirShadowVisibility},
                (rc_flags & kRcFlagIsNee) != 0u);
}

[[nodiscard]] inline UInt restir_lambert_reconnection_visibility(UInt rc_flags) noexcept {
  return select(UInt{kRestirDiffuseVisibility}, UInt{kRestirShadowVisibility},
                (rc_flags & kRcFlagIsNee) != 0u);
}

// Combined non-NEE reconnection visibility for a surface scatter.
// Limitation: mixed diffuse+rough_glossy surfaces share a single reconnection ray and thus
// conservatively OR their reflection bits (diffuse|glossy), whereas pure-class surfaces use
// exact single-lobe visibility and reflective mixtures never include transmission.
[[nodiscard]] inline UInt restir_lobe_reconnection_visibility(
    UInt rc_flags, UInt scatter_vis) noexcept {
  const UInt non_nee = select(
      scatter_vis, UInt{kRestirRoughScatterVisibility}, scatter_vis == 0u);
  return select(non_nee, UInt{kRestirShadowVisibility},
                (rc_flags & kRcFlagIsNee) != 0u);
}

namespace cc = shaders::closure;

inline void restir_detect_pure_lambert(
    const shaders::ClosurePool &pool,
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
    const shaders::ClosurePool &pool,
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
    const std::shared_ptr<SceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1,
    UInt visibility = UInt{kRestirShadowVisibility},
    scheduler::ReplayStages residency = {}) noexcept {
  if (!scene->curve_geometries.empty() || scene->volume_metadata.has_volumes() ||
      scene->has_shadow_links ||
      platform::execution_policy(scene->device).is_scalar_cpu() ||
      (scene->ooc_accel_cache && scene->ooc_accel_cache->has_ooc_geometries()) ||
      scene->ooc_instance_partition_cache != nullptr) {
    return bidir::segment_visible(
        scene, ray, skip_inst0, skip_prim0, skip_inst1, skip_prim1, visibility, residency);
  }
  // Both endpoints have already been offset for hardware intersection.
  return !scene->accel->intersect_any(ray, {.visibility_mask = visibility});
}

template<typename History>
[[nodiscard]] inline Float3 restir_scatter_transmittance(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &params, const Var<luisa::compute::Ray> &ray,
    UInt inst, UInt prim, UInt target_inst, UInt target_prim, UInt visibility,
    History history, const bidir::BidirSurfaceContextOptions &options,
    bidir::EdgeAddress address) noexcept {
  const Bool clear = restir_traverse_any_visible(
      scene, ray, inst, prim, target_inst, target_prim, visibility, options.residency);
  Float3 result = select(make_float3(0.0f), make_float3(1.0f), clear);
  if (options.media) {
    $if(clear) {
      result *= bidir::segment_attenuation(*options.media, params, ray, inst,
          prim, bidir::SurfaceHistory{history()}, visibility, false, address);
    };
  }
  return result;
}

// A reused NEE sample carries the source-independent light factor. Its
// original visibility was applied to source F, never to the stored tail.
// Evaluate the new segment with the destination history exactly once.
// A scatter reconnection retains the lobe mask and ordinary visibility.
template<typename History>
[[nodiscard]] inline Float3 restir_shift_transmittance(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &params, const Var<luisa::compute::Ray> &ray,
    UInt inst, UInt prim, UInt target_inst, UInt target_prim, UInt visibility,
    Bool nee, History history, const bidir::BidirSurfaceContextOptions &options,
    bidir::EdgeAddress address) noexcept {
  const auto visible = [&] {
    return restir_scatter_transmittance(
        scene, params, ray, inst, prim, target_inst, target_prim, visibility, history, options, address);
  };
  if (!scene->has_transparent_shadow_materials && !options.media) { return visible(); }
  Float3 tr = make_float3(0.0f);
  $if(nee) {
    tr = bidir::connection_transmittance(
        scene, params, ray, inst, prim, target_inst, target_prim,
        bidir::SurfaceHistory{history()}, options, address);
  }
  $else { tr = visible(); };
  return tr;
}

// A DI record always ends on a light. A GI record may instead reconnect to
// a surface, with its own tail and a stricter distance test. Reuse the light
// transport here without making a direct-only shader evaluate a surface.
[[nodiscard]] inline Float prefix_mis(Float light_pdf, Float bsdf_pdf,
                                      Bool nee, Bool delta, Bool no_mis = false) noexcept {
  Float weight = 1.0f;
  $if(!delta & !no_mis) {
    $if(nee) {
      weight = light_pdf / max(light_pdf + bsdf_pdf, 1.0e-20f);
    }
    $elif(light_pdf > 0.0f) {
      weight = bsdf_pdf / max(bsdf_pdf + light_pdf, 1.0e-20f);
    };
  }
  $elif(no_mis & !nee) {
    weight = 0.0f;
  };
  return weight;
}

template<typename Record>
inline void shifted_prefix(
    const std::shared_ptr<SceneData> &scene,
    const bidir::BidirLightMeta &light_meta,
    Float3 y_p, Float3 y_ng, Float3 beta, Float3 f_rough, Float pdf_rough,
    const Var<Record> &source, Float d_min,
    Bool &valid, Float3 &value, Float3 &ray_o, Float3 &ray_d, Float &ray_tmax,
    UInt dst_obj = UInt{kInvalidId}) noexcept {
  constexpr bool direct = std::is_same_v<Record, RestirDiGeomGpu>;
  static_assert(direct || std::is_same_v<Record, RestirGiGeomGpu>);
  valid = false;
  value = make_float3(0.0f);
  ray_o = y_p;
  ray_d = make_float3(0.0f, 0.0f, 1.0f);
  ray_tmax = 0.0f;

  UInt flags = 0u;
  Bool light = true;
  Bool link_ok = true;
  if constexpr (direct) {
    flags = source.flags_pad.x;
    if (scene->has_receiver_links) {
      const UInt light_obj = source.flags_pad.w;
      $if((dst_obj != kInvalidId) & (light_obj != kInvalidId) &
          excludes_light_path(*scene, light_obj, dst_obj, false)) {
        link_ok = false;
      };
    }
  } else {
    flags = as<luisa::uint>(source.bary_flags_seed.z);
    const UInt type = restir_meta_type(as<luisa::uint>(source.L_tail_meta.w));
    light = (type == kRcDirectLight) | (type == kRcDelayedLight);
  }
  const Float3 position = source.rc_p_pdf.xyz();
  const Float endpoint_pdf = source.rc_p_pdf.w;
  const Float3 normal = source.rc_ng_inst.xyz();
  const Bool nee = (flags & kRcFlagIsNee) != 0u;
  const Bool delta = (flags & kRcFlagIsDeltaLight) != 0u;
  const Bool no_mis = (flags & kRcFlagNoMis) != 0u;
  const Bool infinite = (flags & kRcFlagIsInfinite) != 0u;
  const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
  const Float3 prefix = beta * f_rough;
  $if(link_ok & !bidir::is_zero_radiance(prefix, allow_signed) & bidir::is_finite3(prefix) & (pdf_rough > 0.0f)) {
    $if(light & infinite) {
      const Float3 direction = bidir::safe_normalize(position);
      const auto radiance = bidir::sanitize_radiance(
          prefix * prefix_mis(endpoint_pdf, pdf_rough, nee, delta, no_mis), allow_signed);
      $if(!bidir::is_zero_radiance(radiance, allow_signed)) {
        valid = true;
        value = radiance;
        ray_o = bidir::offset_ray_origin_dir(y_p, y_ng, direction);
        ray_d = direction;
        ray_tmax = kInfDist;
      };
    }
    $else {
      const shift::Edge edge{y_p, position};
      const Float d2 = edge.distance_squared;
      const Bool admissible = direct ? (d2 > 1.0e-8f) : (d2 >= d_min * d_min);
      $if(admissible) {
        Float guarded = d2;
        if constexpr (!direct) { guarded = max(d2, 1.0e-20f); }
        const Float3 direction = edge.delta / sqrt(guarded);
        const auto submit = [&](Float factor, Bool has_normal) {
          Float3 radiance = bidir::sanitize_radiance(prefix * factor, allow_signed);
          if constexpr (direct) {
            const UInt analytic_prim = source.flags_pad.y;
            $if(!bidir::is_zero_radiance(radiance, allow_signed) & (analytic_prim != kInvalidId) &
                ((analytic_prim & bidir::kAnalyticLightTag) != 0u)) {
              const Float3 Le_y = bidir::bidir_eval_finite_vertex_emission(
                  scene, light_meta, analytic_prim, kInvalidId,
                  normal, -direction, (flags & kRcFlagTwoSided) != 0u, &y_p);
              radiance = bidir::sanitize_radiance(radiance * Le_y, allow_signed);
            };
          }
          $if(!bidir::is_zero_radiance(radiance, allow_signed)) {
            const auto ray = shift::offset_segment(y_p, y_ng, position, normal, has_normal);
            valid = true;
            value = radiance;
            ray_o = ray.origin;
            ray_d = ray.direction;
            ray_tmax = ray.maximum;
          };
        };
        const auto emitter = [&] {
          $if(delta) {
            submit(1.0f / guarded, Bool{false});
          }
          $else {
            const Float cosine = shift::target_cosine(normal, direction, (flags & kRcFlagTwoSided) != 0u);
            $if(cosine > shift::min_cosine) {
              const Float light_pdf = shift::solid_angle_pdf(endpoint_pdf, cosine, d2);
              const Float mis = prefix_mis(light_pdf, pdf_rough, nee, Bool{false}, no_mis);
              submit((cosine / d2) * mis, Bool{true});
            };
          };
        };
        if constexpr (direct) {
          emitter();
        } else {
          $if(light) { emitter(); }
          $else {
            const Bool two_sided = (flags & kRcFlagX2Lambert) == 0u;
            const Float cosine = shift::target_cosine(normal, direction, two_sided);
            $if(cosine > shift::min_cosine) { submit(cosine / d2, Bool{true}); };
          };
        }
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
    Bool &won,
    bool allow_signed = false) noexcept {
  won = false;
  const Float3 clean_F = bidir::sanitize_radiance(cand_F, allow_signed);
  const Float w = restir_target_pdf(clean_F, allow_signed);
  $if(w > 0.0f) {
    $if(stream_candidate(w_sum, w, rng_state)) {
      won = true;
      gi_fw = make_float4(clean_F, gi_fw.w);
      geom.L_tail_meta = make_float4(
          bidir::sanitize_radiance(cand_L_tail, allow_signed), as<float>(cand_packed_meta));
      geom.rc_p_pdf = make_float4(cand_rc_p, cand_rc_pdf_pos);
      geom.rc_ng_inst = make_float4(cand_rc_ng, as<float>(cand_rc_inst));
      geom.rc_wo_prim = make_float4(cand_rc_wo, as<float>(cand_rc_prim));
      geom.bary_flags_seed = make_float4(cand_rc_bary, as<float>(cand_rc_flags), as<float>(replay_seed));
    };
  };
}

} // namespace psycles::render::detail::ris
