// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "surface.h"
#include <psycles/render/integrators/transport/surface/conventions.h>

namespace psycles::render::detail::bidir {

struct ConnectionEvaluation {
  Float3 f_cos = make_float3(0.0f);
  Float target_pdf = 0.0f;
  Float previous_pdf = 0.0f;
  Float camera_branch_prob = 1.0f;
};

// Connections replay the recorded incident position, length and shader
// history for both local and transposed vertex storage.
struct ConnectionSurface {
  const std::shared_ptr<SceneData> &scene;
  const BidirSurfaceContext &context;
  const Var<RenderKernelParameters> &params;

  bool compute_pdfs = true;

  // Re-evaluate the graph from the opposite incident side. Only a
  // continuous density is converted to area. A delta remains discrete.
  [[nodiscard]] Float reverse_pdf(
      BsdfTransport transport, const Var<BidirVertexGpu> &from,
      const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
      const Float3 &to_previous, const Float &distance) const noexcept;

  // A camera splat obtains the sensor PDF from the camera model separately.
  [[nodiscard]] ConnectionEvaluation evaluate(
      BsdfTransport transport, const Var<BidirVertexGpu> &from,
      const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
      const Float3 &to_previous, const Float &distance,
      const Var<BidirVertexGpu> *target = nullptr) const noexcept;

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
