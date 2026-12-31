#include "partition.h"

#include "../../../shaders/lobes/bsdf.h"
#include "ray_portal.h"
#include "../../../shaders/lobes/scattering.h"
#include "../../../shaders/lobes/scattering_ops.h"
#include "../lighting/links.h"
#include <psycles/render/integrators/transport/surface/interaction.h>
#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail::partitioned_bsdf {

using luisa::compute::isinf;
using luisa::compute::isnan;
namespace cc = shaders::closure;

namespace {

[[nodiscard]] Bool closure_excluded_by_light(
    Expr<std::uint32_t> type,
    Expr<std::uint32_t> light_shader_flags) noexcept {
  Bool result = false;
  $if((light_shader_flags & shaders::shader_exclude_any) != 0u) {
    $if(((light_shader_flags & shaders::shader_exclude_diffuse) != 0u) &
        cc::is_bsdf_diffuse(type)) {
      result = true;
    };
    $if(((light_shader_flags & shaders::shader_exclude_glossy) != 0u) &
        cc::is_bsdf_glossy(type)) {
      result = true;
    };
    $if(((light_shader_flags & shaders::shader_exclude_transmit) != 0u) &
        cc::is_bsdf_transmission(type)) {
      result = true;
    };
    constexpr auto exclude_glass =
        shaders::shader_exclude_transmit | shaders::shader_exclude_glossy;
    $if(((light_shader_flags & exclude_glass) == exclude_glass) &
        (cc::is_glass(type) | cc::is_scattering_glass(type))) {
      result = true;
    };
  };
  return result;
}

[[nodiscard]] Float closure_light_contrib_scale(
    const bidir::BidirSurfaceContext &ctx,
    const shaders::ShaderClosureCommon &common,
    const Float3 &wo,
    const UInt &light_object) noexcept {
  if (!ctx.scene || !ctx.scene->light_contributions) {
    return Float{1.0f};
  }
  Float scale = 1.0f;
  $if(light_object != bidir::kInvalidId) {
    const Float2 w = light_contribution_weights(*ctx.scene, light_object);
    $if(cc::is_bsdf_diffuse(common.type)) { scale = w.x; }
    $elif(cc::is_bsdf_glossy(common.type) |
          ((cc::is_glass(common.type) | cc::is_scattering_glass(common.type)) &
           (dot(common.N, wo) > 0.0f))) {
      scale = w.y;
    };
  };
  return scale;
}

[[nodiscard]] Bool closure_lobe_allowed(
    const shaders::ShaderClosureCommon &cj,
    const Float3 &wo_n,
    const bidir::SurfaceHistory *history,
    const bidir::SurfaceHistory::Limits *limits) noexcept {
  if (history == nullptr || limits == nullptr) {
    return Bool{true};
  }
  const Bool bounce_ok =
      !history->terminate_on_next_surface() &
      !history->terminate_after_transparent() &
      ((history->bounce() + 1u) < limits->maximum);
  const Bool allow_diff = (history->diffuse_bounce() + 1u) < limits->maximum_diffuse;
  const Bool allow_glos = (history->glossy_bounce() + 1u) < limits->maximum_glossy;
  const Bool allow_tran = (history->transmission_bounce() + 1u) < limits->maximum_transmission;
  const Bool is_glass_like = cc::is_glass(cj.type) | cc::is_scattering_glass(cj.type);
  const Bool glass_reflect = is_glass_like & (dot(cj.N, wo_n) > 0.0f);
  const Bool is_diff = cc::is_bsdf_diffuse(cj.type);
  const Bool is_glos = cc::is_bsdf_glossy(cj.type) | glass_reflect;
  const Bool is_tran = (cc::is_bsdf_transmission(cj.type) | is_glass_like) & !glass_reflect;
  Bool refl_ok{true};
  if (limits->surface_reflection_limit != 0u) {
    refl_ok = (history->diffuse_bounce() + history->glossy_bounce() + 1u) <
              UInt{limits->surface_reflection_limit};
  }
  return bounce_ok &
         ((is_diff & allow_diff & refl_ok) | (is_glos & allow_glos & refl_ok) |
          (is_tran & allow_tran) | (!is_diff & !is_glos & !is_tran));
}

} // namespace

// Roughness classification matching ReSTIR PT hybrid shift mapping.
// Non-delta diffuse/sheen/velvet/toon are rough; microfacet closures are rough
// when min(alpha_x, alpha_y) >= threshold^2 (and above singular alpha cutoff).
// Transparent, thin glass, ray portal, and hair stay conservatively smooth (replay).
[[nodiscard]] Bool closure_is_rough(
    const shaders::ClosurePool &pool,
    UInt idx,
    Float roughness_threshold) noexcept {
  Bool rough = false;
  const auto c = pool.common(idx);
  $if(cc::is_bsdf(c.type) & (c.sample_weight > 0.0f) &
      (c.type != cc::type_transparent) &
      (c.type != cc::type_thin_glass_transmission) &
      (c.type != cc::type_ray_portal)) {
    const Bool is_diff_like =
        cc::is_bsdf_diffuse(c.type) |
        (c.type == cc::type_sheen) |
        (c.type == cc::type_ashikhmin_velvet) |
        (c.type == cc::type_diffuse_toon) |
        (c.type == cc::type_glossy_toon);
    $if(is_diff_like) {
      rough = true;
    }
    $elif(cc::is_reflection_microfacet(c.type) |
          cc::is_refraction_microfacet(c.type) |
          cc::is_glass_microfacet(c.type) |
          (c.type == cc::type_ashikhmin_shirley)) {
      const auto m = pool.microfacet_param(idx);
      const Float tau2 = roughness_threshold * roughness_threshold;
      const Bool is_refr_or_glass =
          cc::is_refraction_microfacet(c.type) | cc::is_glass_microfacet(c.type);
      const Bool unit_ior = is_refr_or_glass & (abs(m.ior - 1.0f) < 1.0e-3f);
      rough = !unit_ior &
              (m.alpha_x * m.alpha_y > cc::microfacet_singular_alpha_product) &
              (min(m.alpha_x, m.alpha_y) >= tau2);
    };
  };
  return rough;
}

// Classify a surface closure pool into (has_any_bsdf, has_any_bssrdf, is_pure_rough_surface).
void classify(
    const shaders::ClosurePool &pool,
    Float roughness_threshold,
    Bool &has_any_bsdf,
    Bool &has_any_bssrdf,
    Bool &is_pure_rough_surface) noexcept {
  has_any_bsdf = false;
  has_any_bssrdf = false;
  Bool has_rough = false;
  Bool has_smooth = false;
  UInt i = 0u;
  $while(i < pool.count()) {
    const auto c = pool.common(i);
    $if(cc::is_bsdf(c.type) & (c.sample_weight > 0.0f)) {
      has_any_bsdf = true;
      $if(c.type == cc::type_scattering_subsurface) {
        has_any_bssrdf = true;
        has_smooth = true;
      }
      $elif(closure_is_rough(pool, i, roughness_threshold)) {
        has_rough = true;
      }
      $else {
        has_smooth = true;
      };
    }
    $elif(cc::is_bssrdf(c.type) & (c.sample_weight > 0.0f)) {
      has_any_bssrdf = true;
      has_smooth = true; // Never trigger reconnection onto a BSSRDF surface.
    };
    i += 1u;
  };
  is_pure_rough_surface = has_rough & !has_smooth;
}

// Exact roughness-partitioned Cycles BSDF sampling.
// Picks a closure using Cycles' exact pick distribution, then folds one-sample MIS
// ONLY over closures in the same partition (rough vs non-delta smooth), dividing
// by total selection weight across all eligible closures (BSDF + BSSRDF).
[[nodiscard]] Var<Sample> sample(
    const bidir::BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 u3,
    Float roughness_threshold,
    const shaders::TransformState *transforms) noexcept {
  Var<Sample> out{};
  out.valid = false;
  out.is_delta = false;
  out.is_rough = false;
  out.is_bssrdf = false;
  out.preserves_transparent_bg = false;
  out.is_portal = false;
  out.portal_teleported = false;
  out.portal_p = make_float3(0.0f);
  out.label = 0u;
  out.pdf_w = 0.0f;
  out.roughness_sq = 0.0f;
  out.f_cos = make_float3(0.0f);
  out.weight = make_float3(0.0f);
  out.bssrdf_ior = 1.4f;
  out.bssrdf_roughness = 0.0f;
  out.bssrdf_anisotropy = 0.0f;
  out.bssrdf_method = 0u;
  const auto mask = ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask;
  const bool may_portal = ctx.scene && bidir::bidir_scene_may_have_ray_portal(*ctx.scene);

  $if(pool.count() > 0u) {
    const auto pick = shaders::bsdf::pick_closure(
        sd, u3, physical_radiance.domain);
    const auto c_pick = pool.common(pick.index);
    const auto sample_ordinary = [&] {
      const auto s = shaders::bsdf::bsdf_sample(
          ctx.kg, sd, pick.index, pick.random, mask, physical_radiance);
      $if(s.pdf > 0.0f) {
        const Bool beam_exit =
            (c_pick.type == cc::type_scattering_subsurface) &
            ((s.label & cc::label_transmit) != 0u);
        $if(beam_exit) {
          const Float entry_scale = s.value.x / max(s.pdf, 1.0e-30f);
          const Float3 bssrdf_w =
              shaders::bsdf::bssrdf_sample_weight(sd, pick.index) * entry_scale;
          $if(bidir::is_finite3(bssrdf_w) & !bidir::is_black(bssrdf_w)) {
            const auto sc_params = pool.scattering(pick.index);
            out.is_bssrdf = true;
            out.weight = max(bssrdf_w, make_float3(0.0f));
            out.bssrdf_albedo = sc_params.primary;
            out.bssrdf_radius = sc_params.secondary;
            out.bssrdf_normal = bidir::safe_normalize(c_pick.N, sd.N);
            out.bssrdf_ior = max(sc_params.ior, 1.0e-4f);
            out.bssrdf_roughness = 0.0f;
            out.bssrdf_anisotropy = 0.0f;
            out.bssrdf_method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::beam_diffusion);
            out.bssrdf_table = sc_params.optical_table;
            out.label = cc::label_diffuse | cc::label_reflect;
            out.valid = true;
          };
        }
        $else {
        const Bool is_delta =
            (s.label & (cc::label_singular | cc::label_transparent)) != 0u;
        const Bool is_rough =
            !is_delta & closure_is_rough(pool, pick.index, roughness_threshold);
        const Float3 wo_n = bidir::safe_normalize(s.wo);

        Float3 f_cos = s.value * c_pick.weight;
        Float sum_pdf = s.pdf * c_pick.sample_weight;
        Float sum_sw = c_pick.sample_weight;
        Float sum_pdf_r2 = sum_pdf * shaders::bsdf::bsdf_get_specular_roughness_squared(pool, pick.index);

        if (pool.capacity() > 1u) {
          $if(pool.count() > 1u) {
            UInt j = 0u;
            $while(j < pool.count()) {
              $if(j != pick.index) {
                const auto cj = pool.common(j);
                $if(cc::is_bsdf_or_bssrdf(cj.type)) {
                  sum_sw += cj.sample_weight;
                  $if(!is_delta & cc::is_bsdf(cj.type) & (cj.sample_weight > 0.0f) &
                      (closure_is_rough(pool, j, roughness_threshold) == is_rough)) {
                    const auto ev = shaders::bsdf::bsdf_eval(
                        ctx.kg, sd, j, wo_n, mask, physical_radiance);
                    $if(ev.pdf != 0.0f) {
                      f_cos += ev.value * cj.weight;
                      const Float wpdf = ev.pdf * cj.sample_weight;
                      sum_pdf += wpdf;
                      sum_pdf_r2 += wpdf * shaders::bsdf::bsdf_get_specular_roughness_squared(pool, j);
                    };
                  };
                };
              };
              j += 1u;
            };
          };
        }

        const Float pdf_w = select(0.0f, sum_pdf / sum_sw, sum_sw > 0.0f);
        $if(pdf_w > 0.0f) {
          const Float3 w = f_cos / pdf_w;
          $if(bidir::is_finite3(w) & !bidir::is_zero_radiance(w, may_portal)) {
            out.wo = wo_n;
            out.f_cos = may_portal ? f_cos : max(f_cos, make_float3(0.0f));
            out.weight = may_portal ? w : max(w, make_float3(0.0f));
            out.pdf_w = pdf_w;
            out.roughness_sq = select(
                0.0f, max(sum_pdf_r2 / max(sum_pdf, 1.0e-20f), 0.0f),
                !is_delta & (sum_pdf > 0.0f));
            out.is_delta = is_delta;
            out.is_rough = is_rough;
            const Bool is_refl = (s.label & cc::label_reflect) != 0u;
            const Bool is_trans_pass =
                (s.label & (cc::label_transparent | cc::label_ray_portal)) != 0u;
            out.preserves_transparent_bg =
                is_trans_pass |
                (!is_refl & ((s.label & cc::label_transmit_transparent) != 0u));
            out.label = s.label;
            out.valid = true;
          };
        };
        };
      };
    };
    $if(cc::is_bsdf(c_pick.type) & (c_pick.sample_weight > 0.0f)) {
      if (may_portal) {
        $if(c_pick.type == cc::type_ray_portal) {
          integrators::transport::surface::RayPortalState portal{};
          portal.P = sd.P;
          portal.D = -sd.wi;
          portal.tmin = 0.0f;
          portal.tmax = std::numeric_limits<float>::max();
          portal.dP = sd.dP;
          portal.throughput = make_float3(1.0f);
          portal.isect_object = sd.object;
          portal.path = integrators::transport::state::initial_state();
          const Float4x4 w2o =
              transforms != nullptr ? transforms->fetch_world_to_object() : make_float4x4(1.0f);
          const integrators::transport::state::Limits unbounded{
              .maximum = 0xffu, .maximum_diffuse = 0xffu, .maximum_glossy = 0xffu,
              .maximum_transmission = 0xffu, .maximum_transparent = 0xffffu,
              .surface_reflection_limit = 0u};
          const UInt label = integrators::transport::surface::continue_ray_portal(
              ctx.kg, sd, pick.index, w2o, portal, unbounded);
          $if(((label & cc::label_ray_portal) != 0u) &
              bidir::is_finite3(portal.throughput) &
              !bidir::is_zero_radiance(portal.throughput, true)) {
            Float sum_sw = 0.0f;
            UInt si = 0u;
            $while(si < pool.count()) {
              const auto sj = pool.common(si);
              $if(cc::is_bsdf_or_bssrdf(sj.type)) { sum_sw += sj.sample_weight; };
              si += 1u;
            };
            const Float pick_pdf = select(
                1.0f, c_pick.sample_weight / max(sum_sw, 1.0e-30f), sum_sw > 0.0f);
            out.wo = bidir::safe_normalize(portal.D);
            out.portal_p = portal.P;
            out.f_cos = portal.throughput * pick_pdf;
            out.weight = portal.throughput;
            out.pdf_w = pick_pdf;
            out.roughness_sq = 0.0f;
            out.is_delta = true;
            out.is_rough = false;
            out.preserves_transparent_bg = true;
            out.label = label;
            out.is_portal = true;
            out.portal_teleported = (portal.isect_object == ~0u);
            out.valid = true;
          };
        }
        $else {
          sample_ordinary();
        };
      } else {
        sample_ordinary();
      }
    }
    $elif(cc::is_bssrdf(c_pick.type) & (c_pick.sample_weight > 0.0f)) {
      const Float3 bssrdf_w =
          shaders::bsdf::bssrdf_sample_weight(sd, pick.index);
      $if(bidir::is_finite3(bssrdf_w) & !bidir::is_black(bssrdf_w)) {
        const auto bssrdf = pool.bssrdf(pick.index);
        UInt method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk);
        $switch(c_pick.type) {
          $case(cc::type_bssrdf_burley) {
            method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::burley);
          };
          $case(cc::type_bssrdf_random_walk_legacy) {
            method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk_legacy);
          };
          $case(cc::type_bssrdf_random_walk_skin) {
            method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk_skin);
          };
          $default {};
        };
        out.is_bssrdf = true;
        out.weight = max(bssrdf_w, make_float3(0.0f));
        out.bssrdf_albedo = bssrdf.param.albedo;
        out.bssrdf_radius = bssrdf.param.radius;
        out.bssrdf_normal = bidir::safe_normalize(c_pick.N, sd.N);
        out.bssrdf_ior = max(bssrdf.param.ior, 1.0e-4f);
        out.bssrdf_roughness = bssrdf.param.alpha;
        out.bssrdf_anisotropy = bssrdf.param.anisotropy;
        out.bssrdf_method = method;
        out.bssrdf_table = 0u;
        out.label = cc::label_diffuse | cc::label_reflect;
        out.valid = true;
      };
    };
  };
  return out;
}

// Evaluate BSDF value and PDF restricted to a single partition (rough or non-delta smooth),
// dividing PDF by total eligible selection weight across all closures.
[[nodiscard]] Var<bidir::BidirBsdfEval> evaluate_partition(
    const bidir::BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 wo,
    Bool want_rough,
    Float roughness_threshold,
    UInt light_shader_flags,
    UInt light_object,
    const bidir::SurfaceHistory *history,
    const bidir::SurfaceHistory::Limits *limits,
    const Bool &apply_limits) noexcept {
  Var<bidir::BidirBsdfEval> out{};
  out.f_cos = make_float3(0.0f);
  out.pdf_w = 0.0f;
  out.traversal_visibility = 0u;
  const auto mask = ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask;
  const Float3 wo_n = bidir::safe_normalize(wo);

  $if(pool.count() > 0u) {
    Float3 f_cos = make_float3(0.0f);
    Float sum_pdf = 0.0f;
    Float sum_sw = 0.0f;
    UInt vis_mask = 0u;
    UInt j = 0u;
    $while(j < pool.count()) {
      const auto cj = pool.common(j);
      $if(cc::is_bsdf_or_bssrdf(cj.type)) {
        sum_sw += cj.sample_weight;
        $if(cc::is_bsdf(cj.type) & (cj.sample_weight > 0.0f) &
            (closure_is_rough(pool, j, roughness_threshold) == want_rough)) {
          const auto ev = shaders::bsdf::bsdf_eval(
              ctx.kg, sd, j, wo_n, mask, physical_radiance);
          $if(ev.pdf != 0.0f) {
            const Bool excluded = closure_excluded_by_light(cj.type, light_shader_flags) |
                                  (apply_limits & !closure_lobe_allowed(cj, wo_n, history, limits));
            const Float contrib_scale =
                closure_light_contrib_scale(ctx, cj, wo_n, light_object);
            const Float3 weighted_val = select(
                make_float3(0.0f), ev.value * cj.weight * contrib_scale, !excluded);
            f_cos += weighted_val;
            sum_pdf += ev.pdf * cj.sample_weight;
            // Per Cycles to_contract_traversal_visibility (state.h), transmit clears diffuse|glossy.
            // Limitation: evaluate_partition evaluates all rough closures toward wo over one shared
            // reconnection ray, so co-hemispherical Mix(Diffuse,RoughGlossy) conservatively uses
            // diffuse|glossy (occluders blocking either block the combined ray) rather than per-lobe rays,
            // while reflection-only mixtures never pull in transmission.
            $if(!bidir::is_black(weighted_val)) {
              const UInt lbl = shaders::bsdf::bsdf_label(ctx.kg, pool, j, wo_n, mask);
              const Bool is_trans =
                  ((lbl & cc::label_transmit) != 0u) |
                  ((lbl & cc::label_reflect) == 0u);
              const Bool is_diff = (lbl & cc::label_diffuse) != 0u;
              const UInt cls_vis = select(
                  select(UInt{scene::visibility_bit(scene::RayVisibility::glossy)},
                         UInt{scene::visibility_bit(scene::RayVisibility::diffuse)},
                         is_diff),
                  UInt{scene::visibility_bit(scene::RayVisibility::transmission)},
                  is_trans);
              vis_mask |= cls_vis;
            };
          };
        };
      };
      j += 1u;
    };
    $if(sum_sw > 0.0f) {
      const Float pdf = sum_pdf / sum_sw;
      $if(bidir::is_finite3(f_cos) & !isnan(pdf) & !isinf(pdf)) {
        out.f_cos = max(f_cos, make_float3(0.0f));
        out.pdf_w = max(pdf, 0.0f);
        out.traversal_visibility = select(
            UInt{0u}, vis_mask,
            (out.pdf_w > 0.0f) & !bidir::is_black(out.f_cos));
      };
    };
  };
  return out;
}

// Single-pass evaluation of both rough and non-delta smooth partitions for NEE MIS.
[[nodiscard]] Var<Evaluation> evaluate_both(
    const bidir::BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 wo,
    Float roughness_threshold,
    UInt light_shader_flags,
    UInt light_object,
    const bidir::SurfaceHistory *history,
    const bidir::SurfaceHistory::Limits *limits,
    const Bool &apply_limits) noexcept {
  Var<Evaluation> out{};
  out.f_rough = make_float3(0.0f);
  out.pdf_rough = 0.0f;
  out.f_smooth = make_float3(0.0f);
  out.pdf_smooth = 0.0f;
  const auto mask = ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask;
  const Float3 wo_n = bidir::safe_normalize(wo);

  $if(pool.count() > 0u) {
    Float3 f_r = make_float3(0.0f);
    Float sum_pdf_r = 0.0f;
    Float3 f_s = make_float3(0.0f);
    Float sum_pdf_s = 0.0f;
    Float sum_sw = 0.0f;
    UInt j = 0u;
    $while(j < pool.count()) {
      const auto cj = pool.common(j);
      $if(cc::is_bsdf_or_bssrdf(cj.type)) {
        sum_sw += cj.sample_weight;
        $if(cc::is_bsdf(cj.type) & (cj.sample_weight > 0.0f)) {
          const Bool is_r = closure_is_rough(pool, j, roughness_threshold);
          const auto ev = shaders::bsdf::bsdf_eval(
              ctx.kg, sd, j, wo_n, mask, physical_radiance);
          $if(ev.pdf != 0.0f) {
            const Bool excluded = closure_excluded_by_light(cj.type, light_shader_flags) |
                                  (apply_limits & !closure_lobe_allowed(cj, wo_n, history, limits));
            const Float contrib_scale =
                closure_light_contrib_scale(ctx, cj, wo_n, light_object);
            const Float3 contrib = select(
                make_float3(0.0f), ev.value * cj.weight * contrib_scale, !excluded);
            const Float wpdf = ev.pdf * cj.sample_weight;
            $if(is_r) {
              f_r += contrib;
              sum_pdf_r += wpdf;
            }
            $else {
              f_s += contrib;
              sum_pdf_s += wpdf;
            };
          };
        };
      };
      j += 1u;
    };
    $if(sum_sw > 0.0f) {
      const Float inv_sw = 1.0f / sum_sw;
      const Float pr = sum_pdf_r * inv_sw;
      const Float ps = sum_pdf_s * inv_sw;
      $if(bidir::is_finite3(f_r) & !isnan(pr) & !isinf(pr)) {
        out.f_rough = max(f_r, make_float3(0.0f));
        out.pdf_rough = max(pr, 0.0f);
      };
      $if(bidir::is_finite3(f_s) & !isnan(ps) & !isinf(ps)) {
        out.f_smooth = max(f_s, make_float3(0.0f));
        out.pdf_smooth = max(ps, 0.0f);
      };
    };
  };
  return out;
}

} // namespace psycles::render::detail::partitioned_bsdf
