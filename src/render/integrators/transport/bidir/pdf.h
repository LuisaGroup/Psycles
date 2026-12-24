#pragma once

#include "traversal.h"
#include "common.h"
#include "light.h"
#include "mis.h"
#include "surface.h"

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/surfaces/transport.h>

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
    const Float3 d = to.p - from.p;
    const Float d2 = dot(d, d);
    $if(d2 > 1.0e-12f) {
      const Float inv_d = rsqrt(d2);
      const Float3 dir = d * inv_d;
      const Bool on_surf = unpack_type(to.packed_type_flags) != kVertCamera;
      const Float cos_to = select(1.0f, abs(dot(to.ng, dir)), on_surf);
      result = pdf_w * cos_to / d2;
    };
  };
  return result;
}

// Compute solid-angle PDF at vertex `v` with explicit incoming direction `wi_dir`
// scattering toward `target` (using SVM evaluation).
[[nodiscard]] inline Float bidir_eval_vertex_pdf_area(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &surf_ctx,
    const Var<RenderKernelParameters> &params,
    const Var<BidirCameraParams> &cam,
    const Var<BidirVertexGpu> &v,
    Float3 wi_dir,
    const Var<BidirVertexGpu> &target,
    BsdfTransport transport) noexcept {
  Float pdf_area = 0.0f;
  const UInt vtype = unpack_type(v.packed_type_flags);
  $if(vtype == kVertCamera) {
    const Float3 d = target.p - v.p;
    const Float d2 = dot(d, d);
    $if(d2 > 1.0e-12f) {
      const Float3 dir = d * rsqrt(d2);
      const Float pdf_w = bidir_camera_pdf_we_dir(cam, dir);
      pdf_area = bidir_convert_pdf(pdf_w, v, target);
    };
  }
  $elif(vtype == kVertSurface) {
    $if(!has_flag(v, kFlagDelta)) {
      const Float3 d = target.p - v.p;
      const Float d2 = dot(d, d);
      $if(d2 > 1.0e-12f) {
        const Float3 wo_target = d * rsqrt(d2);
        Float pdf_w = 0.0f;
        bidir_with_surface_svm(
            scene, surf_ctx, params, v.inst_id, v.prim_id, v.bary, wi_dir,
            [&](shaders::ShaderData &sd,
                const shaders::ClosurePool &pool,
                const shaders::TransformState &,
                const shaders::TriangleVertices &,
                const shaders::TriangleNormals &,
                Bool) noexcept {
              const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, wo_target, transport);
              pdf_w = ev.pdf_w;
            });
        pdf_area = bidir_convert_pdf(pdf_w, v, target);
      };
    };
  };
  return pdf_area;
}

// Compute reverse area PDF at `target` for light origin/direction densities.
[[nodiscard]] inline Float bidir_eval_light_pdf_dir_area(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &light_meta,
    const Var<BidirVertexGpu> &v_light,
    const Var<BidirVertexGpu> &target) noexcept {
  Float pdf_area = 0.0f;
  const Float3 d = target.p - v_light.p;
  const Float d2 = dot(d, d);
  $if(d2 > 1.0e-12f) {
    const Float3 dir = d * rsqrt(d2);
    const auto lp = bidir_light_pdf_le(scene, light_meta, v_light, dir);
    $if(has_flag(v_light, kFlagInfiniteLight)) {
      pdf_area = lp.pdf_pos * abs(dot(target.ng, dir));
    }
    $else {
      pdf_area = bidir_convert_pdf(lp.pdf_dir, v_light, target);
    };
  };
  return pdf_area;
}

[[nodiscard]] inline Float bidir_eval_light_origin_pdf(
    const std::shared_ptr<SceneData> &scene,
    const BidirLightMeta &light_meta,
    const Var<BidirVertexGpu> &v_light,
    const Var<BidirVertexGpu> &prev_on_cam) noexcept {
  Float3 dir = -prev_on_cam.wo;
  const Float3 d = prev_on_cam.p - v_light.p;
  const Float d2 = dot(d, d);
  $if(d2 > 1.0e-12f) {
    dir = d * rsqrt(d2);
  };
  const auto lp = bidir_light_pdf_le(scene, light_meta, v_light, dir);
  return select(lp.pdf_pos, lp.pdf_dir, has_flag(v_light, kFlagInfiniteLight));
}

} // namespace psycles::render::detail::bidir
