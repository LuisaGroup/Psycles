// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "medium.h"
#include <psycles/render/integrators/transport/surface/ray.h>

namespace psycles::render::detail::bidir {

// Host bindings create device state only when the scene has a medium.
// Copies of the incident values are independent of the estimator's next
// RNG address, origin and throughput.
class MediumSegment {
  const Float3 &_origin;
  const Float3 &_direction;
  std::optional<UInt> _sample;
  std::optional<IncidentMedium> _input;
  std::optional<Float> _end;

public:
  MediumSegment(const std::shared_ptr<const EdgeMedium> &medium, MediumTrack *track,
                const Var<RenderKernelParameters> &params, const SurfaceHistory &history,
                const Float3 &origin, const Float3 &direction, const Float &maximum,
                const UInt &source, const UInt &primitive, const UInt &hash,
                Expr<luisa::uint> index) noexcept
      : _origin{origin}, _direction{direction} {
    if (medium) {
      _sample.emplace(index);
      _input.emplace(IncidentMedium{*medium, *track, params, history,
                                    source, primitive, hash, *_sample});
      _end.emplace(maximum);
    }
  }

  [[nodiscard]] const IncidentMedium *input() const noexcept { return _input ? &*_input : nullptr; }

  void limit(const Float &end) noexcept {
    if (_end) { *_end = end; }
  }

  template<typename Apply>
  void integrate(Apply &&apply) const noexcept {
    if (!_input) { return; }
    const auto &i = *_input;
    const auto transfer = i.medium.evaluate(
        i.track, i.params, make_ray(_origin, _direction, 0.f, *_end), i.history.shader_state(),
        i.history.traversal_visibility(), i.source, i.primitive, i.hash,
        i.history.rng_offset(), i.sample, true);
    apply(transfer);
  }

  template<typename OnEmission>
  void advance(Float3 &beta, OnEmission &&emit) const noexcept {
    integrate([&](const auto &transfer) {
      emit(beta * transfer.emission);
      beta *= transfer.transmittance;
    });
  }
};

} // namespace psycles::render::detail::bidir
