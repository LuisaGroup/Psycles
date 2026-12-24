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

// The scalar and buffered walks use the recorded point. The transposed
// wavefront path reconstructs it from the triangle, as in its original SVM
// callback. This choice is resolved while recording the shader.
struct ConnectionSurface {
  const std::shared_ptr<SceneData> &scene;
  const BidirSurfaceContext &context;
  const Var<RenderKernelParameters> &params;
  bool use_recorded_position;

  // A camera splat obtains the sensor PDF from the camera model separately.
  [[nodiscard]] ConnectionEvaluation evaluate(
      BsdfTransport transport, const Var<BidirVertexGpu> &from,
      const Var<BidirVertexGpu> &previous, const Float3 &outgoing,
      const Float3 &to_previous, const Var<BidirVertexGpu> *target = nullptr) const noexcept;
};

} // namespace psycles::render::detail::bidir
