// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "surface.h"
#include <psycles/render/integrators/transport/surface/conventions.h>

namespace psycles::render::detail::bidir {

// Reconstruct the recorded incident ray, shader RNG and footprint once.
// The callback owns no storage after the material is evaluated.
void visit_connection_surface(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &context,
    const Var<RenderKernelParameters> &params, const Var<BidirVertexGpu> &v,
    const Float3 &wi, const Float &distance, const SurfaceCallback &callback) noexcept;

struct ConnectionEvaluation {
  Float3 f_cos = make_float3(0.0f);
  Float3 diffuse_f_cos = make_float3(0.0f);
  Float3 glossy_f_cos = make_float3(0.0f);
  Float target_pdf = 0.0f;
  Float previous_pdf = 0.0f;
  Float camera_branch_prob = 1.0f;
  Float fwd_pdf_w = 0.0f;
  Float cam_pdf_w = 0.0f;
};

struct ReverseEvaluation {
  Float previous_pdf = 0.0f;
  Float cam_pdf_w = 0.0f;
  Float camera_branch_prob = 1.0f;
};

// Connections replay the recorded incident position, length and shader
// history for both local and transposed vertex storage.
struct ConnectionSurface {
  const std::shared_ptr<SceneData> &scene;
  const BidirSurfaceContext &context;
  const Var<RenderKernelParameters> &params;

  bool compute_pdfs = true;

  // Geometric hemisphere pre-check for opaque non-transmissive surfaces.
  [[nodiscard]] Bool can_scatter_to(
      const Var<BidirVertexGpu> &from, const Float3 &outgoing) const noexcept;

  // Re-evaluate the graph from the opposite incident side. Only a
  // continuous density is converted to area. A delta remains discrete.
  [[nodiscard]] Float reverse_pdf(
      BsdfTransport transport, const Var<BidirVertexGpu> &from,
      const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
      const Float3 &to_previous, const Float &distance) const noexcept;

  // Evaluate only the forward side (f_cos and optional target_pdf), deferring
  // the reverse-side SVM re-evaluation until both endpoints are known non-black.
  [[nodiscard]] ConnectionEvaluation forward_result(
      const Var<BidirVertexGpu> &from, const Var<BidirBsdfEval> &forward,
      const Var<BidirVertexGpu> *target) const noexcept;

  [[nodiscard]] ConnectionEvaluation evaluate_forward(
      BsdfTransport transport, const Var<BidirVertexGpu> &from,
      const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
      const Var<BidirVertexGpu> *target = nullptr) const noexcept;

  // Evaluate the reverse-side density and optional BSSRDF camera branch probability.
  [[nodiscard]] ReverseEvaluation evaluate_reverse(
      BsdfTransport transport, const Var<BidirVertexGpu> &from,
      const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
      const Float3 &to_previous, const Float &distance,
      std::optional<Expr<bool>> rev_caustics_reflective = std::nullopt,
      std::optional<Expr<bool>> rev_caustics_refractive = std::nullopt) const noexcept;

  // A camera splat obtains the sensor PDF from the camera model separately.
  [[nodiscard]] ConnectionEvaluation evaluate(
      BsdfTransport transport, const Var<BidirVertexGpu> &from,
      const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
      const Float3 &to_previous, const Float &distance,
      const Var<BidirVertexGpu> *target = nullptr,
      std::optional<Expr<bool>> rev_caustics_reflective = std::nullopt,
      std::optional<Expr<bool>> rev_caustics_refractive = std::nullopt) const noexcept;

  // Evaluate a camera-end connection at `from` (`t == 1`), validating camera-side
  // holdout / mask rules with `camera_history` while keeping light-path indirects intact.
  [[nodiscard]] ConnectionEvaluation evaluate_camera(
      const Var<BidirVertexGpu> &from,
      const Var<BidirVertexGpu> &previous,
      const Float3 &wi_to_cam,
      const Float3 &to_previous,
      const Float &cam_distance,
      const SurfaceHistory &camera_history) const noexcept;
};

} // namespace psycles::render::detail::bidir
