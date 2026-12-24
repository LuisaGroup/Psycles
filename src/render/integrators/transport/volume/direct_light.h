#pragma once

#include "../../../schedule/builder.h"

#include <psycles/render/volumes/homogeneous_volume_segment.h>

#include <memory>
#include <optional>

namespace psycles::luisa_backend::detail {

struct VolumeDirectLightSample {
    Float3 direction;
    Float3 position;
    Float3 radiance;
    Float pdf;
    Float maximum_distance;
    UInt light_object;
    UInt light_primitive;
    UInt light_instance;
    UInt light_accel_primitive;
    Bool emission_is_constant;
    Bool use_mis;
    Bool valid;
    std::optional<Float4> spectral_radiance{};
    Bool caustics{false};
};

struct VolumeDirectLightProposal {
    UInt emitter_kind;
    UInt emitter_index;
    UInt requested_method;
    Float3 light_position;
    VolumeDirectSampleInterval interval;
    Bool valid;
};

struct VolumeDirectScatter {
    Float3 throughput;
    Float distance;
    VolumePhaseSetEvaluation phase;
    Bool scattered;
    std::optional<Float4> spectral_throughput{};
};

// The light is sampled before volume-distance integration because Cycles
// chooses distance/equiangular transport from the selected emitter. The
// contribution is completed afterwards, once the direct collision point and
// phase closures are known.
class VolumeDirectLightingComponent {

  public:
    virtual ~VolumeDirectLightingComponent() noexcept =
        default;

    [[nodiscard]] virtual VolumeDirectLightProposal
    propose(
        const ClosestPathEvent &event,
        const VolumeStack &path_stack,
        Float3 segment_position,
        Float3 segment_direction,
        Float segment_length) const noexcept = 0;

    [[nodiscard]] virtual std::unique_ptr<
        VolumeDirectLightProvider>
    make_light_provider(
        ClosestPathEvent &event,
        const VolumeDirectLightProposal &proposal,
        Float3 segment_position,
        Float3 segment_direction,
        VolumeDirectLightSample &result)
        const = 0;

    virtual void accumulate(
        ClosestPathEvent &event,
        const VolumeDirectLightSample &light,
        const VolumeDirectScatter &volume,
        const VolumeStack &path_stack,
        Float3 segment_position,
        Bool inside_volume) const noexcept = 0;
};

[[nodiscard]]
std::unique_ptr<VolumeDirectLightingComponent>
make_volume_direct_lighting_component(
    const PathKernelConfig &config);

}// namespace psycles::luisa_backend::detail
