// SPDX-License-Identifier: Apache-2.0
#include "connection_surface.h"
#include "pdf.h"

namespace psycles::render::detail::bidir {

ConnectionEvaluation ConnectionSurface::evaluate(
    BsdfTransport transport, const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
    const Float3 &to_previous, const Var<BidirVertexGpu> *target) const noexcept {
  const auto reverse = transport.mode == TransportMode::radiance ?
                           adjoint_importance : physical_radiance;
  ConnectionEvaluation result;
  const auto shade = [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
                         const shaders::TransformState &, const shaders::TriangleVertices &,
                         const shaders::TriangleNormals &, Bool) noexcept {
    const auto forward = bidir_bsdf_eval(context, sd, pool, outgoing, transport);
    result.f_cos = forward.f_cos;
    $if(!is_black(result.f_cos)) {
      if (target) {
        result.target_pdf = bidir_convert_pdf(forward.pdf_w, from, *target);
      }
      const auto saved_wi = sd.wi;
      sd.wi = outgoing;
      const auto back = bidir_bsdf_eval(context, sd, pool, to_previous, reverse);
      sd.wi = saved_wi;
      result.previous_pdf = bidir_convert_pdf(back.pdf_w, from, previous);
    };
  };
  const Float3 origin = from.p + from.wo * from.incident_distance;
  const auto ray = make_ray(origin, -from.wo, 0.0f, kInfDist);
  visit_surface_hit(scene, context, params, ray, from.inst_id, from.prim_id, from.bary,
                    from.incident_distance, SurfaceHistory{from.incident_history}, shade);
  return result;
}

} // namespace psycles::render::detail::bidir
