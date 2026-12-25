#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/volumes/heterogeneous_volume_guiding.h> through the Psycles::luisa target."
#endif

#include <psycles/platform/device_types.h>

namespace psycles::render {

using namespace platform::device_types;

struct HeterogeneousVolumeGuidingState {
    Float3 scattered_radiance;
    Float3 transmitted_radiance;
    Float majorant_optical_depth;
    Bool enabled;
};

struct HeterogeneousVolumeGuidingSample {
    Float scatter_probability;
    Float majorant_scale;
    Bool enabled;
};

// Exact scalar VSPG measure used by Cycles' heterogeneous null-collision
// integrator. It changes the free-flight rate and final scatter/transmit
// reservoir probabilities; local real/null collision weights remain owned by
// HeterogeneousVolumeTracking.
class HeterogeneousVolumeScatterProbability final {

  public:
    [[nodiscard]] HeterogeneousVolumeGuidingSample
    evaluate(
        const HeterogeneousVolumeGuidingState
            &state) const noexcept;
};

}// namespace psycles::render

LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::
        HeterogeneousVolumeGuidingState)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::
        HeterogeneousVolumeGuidingSample)
