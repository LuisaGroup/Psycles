#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/integrators/transport/volume/heterogeneous/collision.h> through the Psycles::luisa target."
#endif

#include <psycles/render/integrators/transport/volume/coefficients.h>
#include <cstddef>
#include <memory>

#include <psycles/render/integrators/transport/volume/evaluator.h>

namespace psycles::render {

// Host-stage source of original closure coefficients at a candidate point.
// Production implementations evaluate the active VolumeStack at `distance`;
// no coefficient grid or material pre-bake is permitted at this boundary.
class HeterogeneousVolumeCollisionProvider {

  public:
    virtual ~HeterogeneousVolumeCollisionProvider()
        noexcept = default;

    [[nodiscard]] virtual bool has_extinction_bounds() const noexcept { return false; }

    [[nodiscard]] virtual VolumeCoefficients
    evaluate(
        Float distance,
        Bool evaluate_emission,
        VolumePhaseSet *phases) const noexcept = 0;
};

// Production collision provider for original stacked Volume graphs. The base
// state carries path semantics while position is reconstructed from the ray
// and candidate distance on every evaluation.
[[nodiscard]]
std::unique_ptr<HeterogeneousVolumeCollisionProvider>
make_stacked_heterogeneous_volume_collision_provider(
    const VolumeShaderEvaluator &shader,
    const VolumeStack &stack,
    Float3 ray_origin,
    Float3 ray_direction, bool has_extinction_bounds = false);

}// namespace psycles::render
