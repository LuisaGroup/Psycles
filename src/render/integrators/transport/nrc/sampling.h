#pragma once

#include "../bidir/traversal.h"
#include "../../../samplers/dimensions.h"
#include "../../../samplers/pcg.h"
#include "types.h"

#include <psycles/render/sensors/filter_sampling.h>

namespace psycles::render::detail::nrc {

// Camera paths and training rays use independent initial keys but advance
// the same sequence. Draw the light choice before its two shape dimensions.
struct NrcStream {
  UInt state;

  [[nodiscard]] Float operator()() noexcept {
    state = samplers::pcg::hash(state + 0x9e3779b9u);
    return cast<float>(state & 0x00ffffffu) * (1.0f / 16777216.0f);
  }

  [[nodiscard]] Float2 pair() noexcept { return samplers::draw_2d(*this); }
  [[nodiscard]] Float3 triple() noexcept { return samplers::draw_3d(*this); }
};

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
    const BidirSurfaceContext &surf_ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 hit_p,
    Float3 hit_ng,
    UInt hit_inst,
    UInt hit_prim,
    NrcStream &rng) noexcept {
  const Float u_light = rng();
  const Float2 u_2d = rng.pair();
  Float3 L_nee = make_float3(0.0f);
  if (light_meta.light_dist_count == 0u) {
    return L_nee;
  }
  const auto li = bidir_light_sample_li(scene, light_meta, hit_p, u_light, u_2d);
  $if(li.valid & (li.pdf_solid > 0.0f)) {
    const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, li.wi, cycles_radiance);
    $if(!is_black(ev.f_cos)) {
      const Bool is_analytic = (li.light_prim & kAnalyticLightTag) != 0u;
      const UInt skip_obj1 = select(li.light_obj, UInt{kInvalidId}, is_analytic);
      const UInt skip_prim1 = select(li.light_prim, UInt{kInvalidId}, is_analytic);
      const Bool vis = bidir_test_visibility(
          scene, hit_p, hit_ng, hit_inst, hit_prim,
          li.light_p, li.light_ng, skip_obj1, skip_prim1, li.is_infinite);
      $if(vis) {
        const Float mis_w = select(nrc_mis_weight(li.pdf_solid, ev.pdf_w), 1.0f, li.is_delta);
        L_nee = sanitize_radiance(ev.f_cos * (li.Le / li.pdf_solid) * mis_w);
      };
    };
  };
  return L_nee;
}

} // namespace psycles::render::detail::nrc
