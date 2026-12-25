// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "surface.h"
#include <psycles/render/surfaces/transport.h>

namespace psycles::render::detail::bidir {

struct ConnectionEvaluation {
  Float3 f_cos = make_float3(0.0f);
  Float target_pdf = 0.0f;
  Float previous_pdf = 0.0f;
};

// Connections replay the recorded incident position, length and shader
// history for both local and transposed vertex storage.
struct ConnectionSurface {
  const std::shared_ptr<SceneData> &scene;
  const BidirSurfaceContext &context;
  const Var<RenderKernelParameters> &params;

  // A camera splat obtains the sensor PDF from the camera model separately.
  [[nodiscard]] ConnectionEvaluation evaluate(
      BsdfTransport transport, const Var<BidirVertexGpu> &from,
      const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
      const Float3 &to_previous, const Var<BidirVertexGpu> *target = nullptr) const noexcept;
};

} // namespace psycles::render::detail::bidir
