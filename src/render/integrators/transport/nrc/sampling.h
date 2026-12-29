#pragma once

#include "../bidir/shadow.h"
#include "../bidir/traversal.h"
#include "stream.h"
#include "../../../samplers/pcg.h"
#include "types.h"

#include <psycles/render/sensors/filter_sampling.h>

namespace psycles::render::detail::nrc {

// Cranley-Patterson rotated R2 low-discrepancy 2D sequence (Roberts 2018)
// for stratified subpixel anti-aliasing across progressive passes.
[[nodiscard]] inline Float2 nrc_r2_2d(UInt filter_input, UInt pass_id) noexcept {
  const UInt h0 = samplers::pcg::hash(filter_input);
  const UInt h1 = samplers::pcg::hash(h0 + 0x7f4a7c15u);
  const Float ox = cast<float>(h0 & 0x00ffffffu) * (1.0f / 16777216.0f);
  const Float oy = cast<float>(h1 & 0x00ffffffu) * (1.0f / 16777216.0f);
  const Float n = cast<float>(pass_id + 1u);
  return fract(make_float2(ox + n * 0.7548776662466927f,
                           oy + n * 0.5698402909980532f));
}

// Sample a pixel-filter offset matching Cycles / ReSTIR PT filter table convention.
[[nodiscard]] inline Float2 nrc_sample_filter_uv(
    const BufferVar<float> &filter_table,
    UInt has_filter,
    Float2 u) noexcept {
  Float2 uv = u;
  $if(has_filter != 0u) {
    const Float jx = sensors::film::filter::sample(filter_table, u.x);
    const Float jy = sensors::film::filter::sample(filter_table, u.y);
    uv = make_float2(jx, 1.0f - jy);
  };
  return uv;
}

// Balance heuristic MIS weight (numerically stable across large dynamic ranges).
[[nodiscard]] inline Float nrc_mis_weight(Float pdf_a, Float pdf_b) noexcept {
  return pdf_a / max(pdf_a + pdf_b, 1.0e-12f);
}

// Evaluate Next-Event Estimation (direct lighting with MIS) at a rough surface hit.
[[nodiscard]] inline Float3 nrc_eval_nee(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const BidirSurfaceContext &surf_ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 hit_p,
    Float3 hit_ng,
    UInt hit_inst,
    UInt hit_prim,
    const bidir::SurfaceHistory &history,
    NrcStream &rng,
    const bidir::BidirLightReceiverContext *rcvr = nullptr) noexcept {
  const auto light = rng.light();
  Float3 L_nee = make_float3(0.0f);
  if (light_meta.light_dist_count == 0u) {
    return L_nee;
  }
  const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
  const auto li = bidir_light_sample_li(
      scene, light_meta, params, hit_p, light.choice, light.uv, nullptr, rcvr);
  $if(li.valid & (li.pdf_solid > 0.0f)) {
    const auto ev = bidir_bsdf_eval(
        surf_ctx, sd, pool, li.wi, reduced_radiance, li.shader_flags, li.light_obj);
    $if(!bidir::is_zero_radiance(ev.f_cos, allow_signed)) {
      const Float3 tr = bidir::connection_transmittance(
          scene, params, hit_p, hit_ng, hit_inst, hit_prim,
          li.light_p, li.shadow_inst, li.shadow_prim, li.is_infinite, history,
          surf_ctx.options.residency);
      $if(!bidir::is_black(tr)) {
        const Float mis_w = select(
            nrc_mis_weight(li.pdf_solid, ev.pdf_w), 1.0f, li.is_delta | !li.use_mis);
        L_nee = sanitize_radiance(ev.f_cos * tr * (li.Le / li.pdf_solid) * mis_w, allow_signed);
      };
    };
  };
  return L_nee;
}

} // namespace psycles::render::detail::nrc
