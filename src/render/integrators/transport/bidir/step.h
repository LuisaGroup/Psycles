// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "pdf.h"

namespace psycles::render::detail::bidir {

// Incoming edge, independent of the walk's storage and sampling strategy.
// The transport mode is fixed at recording time. The parallel first edge
// is either an orthographic camera ray or a ray from an infinite emitter.
struct SubpathEdge {
  BsdfTransport transport;
  Expr<bool> parallel;
  const UInt &index;
  Var<BidirVertexGpu> &previous;
  const Float3 &origin;
  const Float3 &direction;
  const Float3 &beta;
  const Float &pdf;

  [[nodiscard]] bool from_camera() const noexcept {
    return transport.mode == TransportMode::radiance;
  }

  [[nodiscard]] Float forward_density(const Var<BidirVertexGpu> &v) const noexcept {
    const Float3 delta = v.p - previous.p;
    const Float d2 = max(dot(delta, delta), 1.0e-12f);
    const Float cosine = abs(dot(v.ng, -direction));
    const Float area_pdf = pdf * cosine / d2;
    const Float parallel_pdf = from_camera() ? pdf : pdf * cosine;
    return select(select(0.0f, area_pdf, !has_flag(previous, kFlagDelta)),
                  select(area_pdf, parallel_pdf, parallel), index == 1u);
  }

  [[nodiscard]] Var<BidirVertexGpu> analytic_light(
      const Var<BidirAnalyticAreaHit> &hit) const noexcept {
    Var<BidirVertexGpu> v{};
    v.p = hit.hit_p;
    v.ng = hit.ng;
    v.ns = hit.ng;
    v.wo = -direction;
    v.beta = beta;
    v.pdf_fwd = forward_density(v);
    v.pdf_rev = 0.0f;
    v.spec_eta = 1.0f;
    v.inst_id = kInvalidId;
    v.prim_id = kAnalyticLightTag | hit.light_idx;
    v.light_dist_idx = hit.shader_id;
    v.packed_type_flags = pack_type_flags(kVertLight, kFlagEmissive);
    return v;
  }

  [[nodiscard]] Var<BidirVertexGpu> environment(float radius) const noexcept {
    Var<BidirVertexGpu> v{};
    v.p = origin + direction * (radius * 2.0f);
    v.ng = -direction;
    v.ns = -direction;
    v.wo = -direction;
    v.beta = beta;
    v.pdf_fwd = pdf;
    v.pdf_rev = 0.0f;
    v.spec_eta = 1.0f;
    v.inst_id = kInvalidId;
    v.prim_id = kInvalidId;
    v.light_dist_idx = 0u;
    v.packed_type_flags = pack_type_flags(kVertLight, kFlagInfiniteLight | kFlagEmissive);
    return v;
  }
};

} // namespace psycles::render::detail::bidir
