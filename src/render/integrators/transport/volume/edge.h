// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../../schedule/stages.h"
#include <psycles/render/integrators/transport/volume/stack.h>
#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail {

// This state survives coroutine cuts, including through a straight transparent
// boundary. Only the start of a walk or a discontinuity seeds the enclosure.
struct MediumTrack {
  VolumeStack stack;
  Bool initialized{false};
  explicit MediumTrack(std::size_t capacity) noexcept : stack{capacity} {}
};

struct MediumTransfer {
  Float3 transmittance{make_float3(1.0f)};
  Float3 emission{make_float3(0.0f)};
};

// The edge owns neither endpoint. The estimator chooses the distance and
// deposits the emitted term with incident throughput before attenuation.
class EdgeMedium {
public:
  virtual ~EdgeMedium() noexcept = default;
  [[nodiscard]] virtual std::size_t stack_size() const noexcept = 0;
  [[nodiscard]] virtual MediumTransfer evaluate(
      MediumTrack &track,
      const Var<RenderKernelParameters> &parameters,
      Var<luisa::compute::Ray> ray, const shaders::PathState &state, UInt visibility,
      UInt source, UInt primitive, UInt hash, UInt offset, UInt sample_index,
      bool collect_emission, bool shadow = false) const noexcept = 0;
};

[[nodiscard]] std::shared_ptr<const EdgeMedium> make_edge_medium(const PathKernelConfig &config);

} // namespace psycles::render::detail
