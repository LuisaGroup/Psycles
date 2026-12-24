#pragma once

#include "../transport/bidir_surface.h"
#include "gdpt_types.h"

#include <psycles/render/shaders/closures/closure.h>

namespace psycles::luisa_backend::detail::gdpt {

using luisa::compute::isinf;
using luisa::compute::isnan;

struct GdptBsdfSample {
  luisa::float3 wo{};
  luisa::float3 weight{};
  luisa::float3 f_cos{};
  float pdf_w{};
  bool is_delta{};
  bool is_rough{};
  bool is_bssrdf{};
  bool valid{};
  luisa::float3 bssrdf_albedo{};
  luisa::float3 bssrdf_radius{};
  luisa::float3 bssrdf_normal{};
  float bssrdf_ior{1.4f};
  float bssrdf_roughness{0.0f};
  float bssrdf_anisotropy{0.0f};
  luisa::uint bssrdf_method{0u};
};

struct GdptBsdfEvalBoth {
  luisa::float3 f_rough{};
  float pdf_rough{};
  luisa::float3 f_smooth{};
  float pdf_smooth{};
};

} // namespace psycles::luisa_backend::detail::gdpt

LUISA_STRUCT(psycles::luisa_backend::detail::gdpt::GdptBsdfSample,
             wo, weight, f_cos, pdf_w, is_delta, is_rough, is_bssrdf, valid,
             bssrdf_albedo, bssrdf_radius, bssrdf_normal, bssrdf_ior,
             bssrdf_roughness, bssrdf_anisotropy, bssrdf_method){};

LUISA_STRUCT(psycles::luisa_backend::detail::gdpt::GdptBsdfEvalBoth,
             f_rough, pdf_rough, f_smooth, pdf_smooth){};

namespace psycles::luisa_backend::detail::gdpt {

namespace svm = cycles_svm;
namespace svm_detail = svm::detail;
namespace cc = cycles_closure;

// Roughness classification matching ReSTIR PT hybrid shift mapping.
// Non-delta diffuse/sheen/velvet/toon are rough; microfacet closures are rough
// when min(alpha_x, alpha_y) >= threshold^2 (and above singular alpha cutoff).
// Transparent, thin glass, ray portal, and hair stay conservatively smooth (replay).
[[nodiscard]] inline Bool gdpt_closure_is_rough(
    const svm::ClosurePool &pool,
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
inline void gdpt_pool_classify_surface(
    const svm::ClosurePool &pool,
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
      $if(gdpt_closure_is_rough(pool, i, roughness_threshold)) {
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
[[nodiscard]] inline Var<GdptBsdfSample> gdpt_bsdf_sample(
    const bidir::BidirSurfaceContext &ctx,
    svm::ShaderData &sd,
    const svm::ClosurePool &pool,
    Float3 u3,
    Float roughness_threshold) noexcept {
  Var<GdptBsdfSample> out{};
  out.valid = false;
  out.is_delta = false;
  out.is_rough = false;
  out.is_bssrdf = false;
  out.pdf_w = 0.0f;
  out.f_cos = make_float3(0.0f);
  out.weight = make_float3(0.0f);
  out.bssrdf_ior = 1.4f;
  out.bssrdf_roughness = 0.0f;
  out.bssrdf_anisotropy = 0.0f;
  out.bssrdf_method = 0u;
  const auto mask = ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask;

  $if(pool.count() > 0u) {
    const auto pick = svm_detail::surface_shader_bsdf_bssrdf_pick(
        sd, u3, physical_radiance.domain);
    const auto c_pick = pool.common(pick.index);
    $if(cc::is_bsdf(c_pick.type) & (c_pick.sample_weight > 0.0f)) {
      const auto s = svm_detail::bsdf_sample(
          ctx.kg, sd, pick.index, pick.random, mask, physical_radiance);
      $if(s.pdf > 0.0f) {
        const Bool is_delta =
            (s.label & (cc::label_singular | cc::label_transparent)) != 0u;
        const Bool is_rough =
            !is_delta & gdpt_closure_is_rough(pool, pick.index, roughness_threshold);
        const Float3 wo_n = bidir::safe_normalize(s.wo);

        Float3 f_cos = s.value * c_pick.weight;
        Float sum_pdf = s.pdf * c_pick.sample_weight;
        Float sum_sw = c_pick.sample_weight;

        if (pool.capacity() > 1u) {
          $if(pool.count() > 1u) {
            UInt j = 0u;
            $while(j < pool.count()) {
              $if(j != pick.index) {
                const auto cj = pool.common(j);
                $if(cc::is_bsdf_or_bssrdf(cj.type)) {
                  sum_sw += cj.sample_weight;
                  $if(!is_delta & cc::is_bsdf(cj.type) & (cj.sample_weight > 0.0f) &
                      (gdpt_closure_is_rough(pool, j, roughness_threshold) == is_rough)) {
                    const auto ev = svm_detail::bsdf_eval(
                        ctx.kg, sd, j, wo_n, mask, physical_radiance);
                    $if(ev.pdf != 0.0f) {
                      f_cos += ev.value * cj.weight;
                      sum_pdf += ev.pdf * cj.sample_weight;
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
          $if(bidir::is_finite3(w) & !bidir::is_black(w)) {
            out.wo = wo_n;
            out.f_cos = max(f_cos, make_float3(0.0f));
            out.weight = max(w, make_float3(0.0f));
            out.pdf_w = pdf_w;
            out.is_delta = is_delta;
            out.is_rough = is_rough;
            out.valid = true;
          };
        };
      };
    }
    $elif(cc::is_bssrdf(c_pick.type) & (c_pick.sample_weight > 0.0f)) {
      const Float3 bssrdf_w =
          svm_detail::surface_shader_bssrdf_sample_weight(sd, pick.index);
      $if(bidir::is_finite3(bssrdf_w) & !bidir::is_black(bssrdf_w)) {
        const auto bssrdf = pool.bssrdf(pick.index);
        UInt method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk);
        $switch(c_pick.type) {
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
        out.bssrdf_normal = c_pick.N;
        out.bssrdf_ior = max(bssrdf.param.ior, 1.0e-4f);
        out.bssrdf_roughness = bssrdf.param.alpha;
        out.bssrdf_anisotropy = bssrdf.param.anisotropy;
        out.bssrdf_method = method;
        out.valid = true;
      };
    };
  };
  return out;
}

// Evaluate BSDF value and PDF restricted to a single partition (rough or non-delta smooth),
// dividing PDF by total eligible selection weight across all closures.
[[nodiscard]] inline Var<bidir::BidirBsdfEval> gdpt_bsdf_eval_partition(
    const bidir::BidirSurfaceContext &ctx,
    svm::ShaderData &sd,
    const svm::ClosurePool &pool,
    Float3 wo,
    Bool want_rough,
    Float roughness_threshold) noexcept {
  Var<bidir::BidirBsdfEval> out{};
  out.f_cos = make_float3(0.0f);
  out.pdf_w = 0.0f;
  const auto mask = ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask;
  const Float3 wo_n = bidir::safe_normalize(wo);

  $if(pool.count() > 0u) {
    Float3 f_cos = make_float3(0.0f);
    Float sum_pdf = 0.0f;
    Float sum_sw = 0.0f;
    UInt j = 0u;
    $while(j < pool.count()) {
      const auto cj = pool.common(j);
      $if(cc::is_bsdf_or_bssrdf(cj.type)) {
        sum_sw += cj.sample_weight;
        $if(cc::is_bsdf(cj.type) & (cj.sample_weight > 0.0f) &
            (gdpt_closure_is_rough(pool, j, roughness_threshold) == want_rough)) {
          const auto ev = svm_detail::bsdf_eval(
              ctx.kg, sd, j, wo_n, mask, physical_radiance);
          $if(ev.pdf != 0.0f) {
            f_cos += ev.value * cj.weight;
            sum_pdf += ev.pdf * cj.sample_weight;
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
      };
    };
  };
  return out;
}

// Single-pass evaluation of both rough and non-delta smooth partitions for NEE MIS.
[[nodiscard]] inline Var<GdptBsdfEvalBoth> gdpt_bsdf_eval_both(
    const bidir::BidirSurfaceContext &ctx,
    svm::ShaderData &sd,
    const svm::ClosurePool &pool,
    Float3 wo,
    Float roughness_threshold) noexcept {
  Var<GdptBsdfEvalBoth> out{};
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
          const Bool is_r = gdpt_closure_is_rough(pool, j, roughness_threshold);
          const auto ev = svm_detail::bsdf_eval(
              ctx.kg, sd, j, wo_n, mask, physical_radiance);
          $if(ev.pdf != 0.0f) {
            const Float3 contrib = ev.value * cj.weight;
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

} // namespace psycles::luisa_backend::detail::gdpt
