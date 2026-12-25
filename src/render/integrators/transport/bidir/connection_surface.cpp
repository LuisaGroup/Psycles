// SPDX-License-Identifier: Apache-2.0
#include "connection_surface.h"
#include "pdf.h"

namespace psycles::render::detail::bidir {
namespace {

// Keep closure storage local to one orientation. In particular, backface
// tests, normal maps, Fresnel weights and dielectric IOR all depend on wi.
[[nodiscard]] Var<BidirBsdfEval> evaluate_side(
    const ConnectionSurface &surface, const Var<BidirVertexGpu> &v, BsdfTransport transport,
    const Float3 &wi, const Float3 &wo, const Float &distance) noexcept {
  Var<BidirBsdfEval> result{};
  const auto ray = make_ray(v.p + wi * distance, -wi, 0.0f, kInfDist);
  visit_surface_hit(surface.scene, surface.context, surface.params, ray,
                    v.inst_id, v.prim_id, v.bary, distance, SurfaceHistory{v.incident_history},
                    [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
                        const shaders::TransformState &, const shaders::TriangleVertices &,
                        const shaders::TriangleNormals &, Bool) noexcept {
                      result = bidir_bsdf_eval(surface.context, sd, pool, wo, transport);
                    });
  return result;
}

} // namespace

Float ConnectionSurface::reverse_pdf(
    BsdfTransport transport, const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
    const Float3 &to_previous, const Float &distance) const noexcept {
  transport.mode = transport.mode == TransportMode::radiance ?
                       TransportMode::importance : TransportMode::radiance;
  const auto reverse = evaluate_side(*this, from, transport, outgoing, to_previous, distance);
  return bidir_convert_pdf(reverse.pdf_w, from, previous);
}

ConnectionEvaluation ConnectionSurface::evaluate(
    BsdfTransport transport, const Var<BidirVertexGpu> &from,
    const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
    const Float3 &to_previous, const Float &distance,
    const Var<BidirVertexGpu> *target) const noexcept {
  ConnectionEvaluation result;
  const auto forward = evaluate_side(*this, from, transport, from.wo, outgoing, from.incident_distance);
  result.f_cos = forward.f_cos;
  if (compute_pdfs) {
    $if(!is_black(result.f_cos)) {
      if (target) {
        result.target_pdf = bidir_convert_pdf(forward.pdf_w, from, *target);
      }
      // The balance walk stops at the sensor, so it never reads its reverse PDF.
      $if(unpack_type(previous.packed_type_flags) != kVertCamera) {
        result.previous_pdf = reverse_pdf(transport, from, previous, outgoing, to_previous, distance);
      };
    };
  }
  return result;
}

} // namespace psycles::render::detail::bidir
