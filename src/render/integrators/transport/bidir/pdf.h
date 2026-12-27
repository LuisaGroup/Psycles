#pragma once

#include "traversal.h"
#include "../shift/geometry.h"
#include "common.h"
#include "light.h"
#include "mis.h"
#include "surface.h"

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/integrators/transport/surface/conventions.h>

namespace psycles::render::detail::bidir {

// Convert solid-angle PDF at `from` toward `to` into area PDF at `to`.
[[nodiscard]] inline Float bidir_convert_pdf(
    Float pdf_w,
    const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &to) noexcept {
  Float result = 0.0f;
  const Bool to_inf = (unpack_type(to.packed_type_flags) == kVertLight) &
                      has_flag(to, kFlagInfiniteLight);
  $if(to_inf) {
    result = pdf_w;
  }
  $else {
    const shift::Edge edge{from.p, to.p};
    $if(edge.distance_squared > 1.0e-12f) {
      const Bool on_surf = unpack_type(to.packed_type_flags) != kVertCamera;
      const Float cos_to = select(1.0f, abs(dot(to.ng, edge.direction())), on_surf);
      result = shift::area_pdf(pdf_w, cos_to, edge.distance_squared);
    };
  };
  return result;
}

// At the camera endpoint the sensor owns the directional density. Do not
// record an unused SVM branch just to dispatch on a known vertex type.
[[nodiscard]] inline Float camera_pdf_area(
    const Var<BidirCameraParams> &cam, const Var<BidirVertexGpu> &sensor,
    const Var<BidirVertexGpu> &target) noexcept {
  Float area = 0.0f;
  const shift::Edge edge{sensor.p, target.p};
  $if(edge.distance_squared > 1.0e-12f) {
    const Float pdf_w = bidir_camera_pdf_we_dir(cam, edge.direction());
    area = bidir_convert_pdf(pdf_w, sensor, target);
  };
  return area;
}

// Compute reverse area PDF at `target` for light origin/direction densities.
[[nodiscard]] inline Float bidir_eval_light_pdf_dir_area(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirVertexGpu> &v_light,
    const Var<BidirVertexGpu> &target) noexcept {
  Float pdf_area = 0.0f;
  const shift::Edge edge{v_light.p, target.p};
  $if(edge.distance_squared > 1.0e-12f) {
    const Float3 dir = edge.direction();
    const auto lp = bidir_light_pdf_le(scene, light_meta, params, v_light, dir, nullptr);
    $if(has_flag(v_light, kFlagInfiniteLight)) {
      pdf_area = lp.pdf_pos * abs(dot(target.ng, dir));
      if (scene->background_portal_weight > 0.0f && light_meta.has_env_in_dist != 0u) {
        const Bool is_env = (v_light.prim_id == kInvalidId) & !has_flag(v_light, kFlagDelta);
        $if(is_env) {
          const Float p_pos = bidir_env_pdf_dir(
              scene, light_meta, params, target.p, -dir,
              std::max(light_meta.light_selection_pdf, 0.0f));
          pdf_area = select(0.0f, pdf_area * (lp.pdf_dir / max(p_pos, 1.0e-20f)), p_pos > 0.0f);
        };
      }
    }
    $else {
      pdf_area = bidir_convert_pdf(lp.pdf_dir, v_light, target);
      if (light_meta.has_analytic_lights) {
        $if((v_light.prim_id != kInvalidId) & ((v_light.prim_id & kAnalyticLightTag) != 0u)) {
          const Float p_nee = bidir_light_pdf_le(
              scene, light_meta, params, v_light, dir, &target.p).pdf_pos;
          pdf_area = select(0.0f, pdf_area * (lp.pdf_pos / max(p_nee, 1.0e-20f)), p_nee > 0.0f);
        };
      }
    };
  };
  return pdf_area;
}

[[nodiscard]] inline Float bidir_eval_light_origin_pdf(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    const Var<BidirVertexGpu> &v_light,
    const Var<BidirVertexGpu> &prev_on_cam) noexcept {
  Float3 dir = -prev_on_cam.wo;
  const shift::Edge edge{v_light.p, prev_on_cam.p};
  $if(edge.distance_squared > 1.0e-12f) {
    dir = edge.direction();
  };
  const auto lp = bidir_light_pdf_le(
      scene, light_meta, params, v_light, dir, &prev_on_cam.p);
  return select(lp.pdf_pos, lp.pdf_dir, has_flag(v_light, kFlagInfiniteLight));
}

} // namespace psycles::render::detail::bidir
