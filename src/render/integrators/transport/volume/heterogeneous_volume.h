#pragma once

#include "../../../shaders/context/volume.h"

#include <psycles/render/volumes/heterogeneous_volume_segment.h>
#include <psycles/render/samplers/sampler.h>

#include <memory>

namespace psycles::luisa_backend::detail {

// All path-state inputs needed to record one heterogeneous volume segment.
// References identify host-stage components/resources; scalar DSL expressions
// remain values so the implementation can assemble a fused device AST without
// depending on the enclosing path-kernel context type.
struct PathHeterogeneousVolumeInput {
    const VolumeStack &stack;
    const PathCyclesSvmVolumeShader &shader;
    const SamplerInstance *sampler{nullptr};
    UInt sample_index;
    UInt rng_hash;
    UInt path_rng_offset;
    Float3 ray_origin;
    Float3 ray_direction;
    Float ray_minimum;
    Float ray_maximum;
    Float3 throughput;
    Float reservoir_random;
    Float2 phase_random;
    HeterogeneousVolumeGuidingState
        guiding;
    HeterogeneousVolumeDirectInput direct;
    const VolumeDirectLightProvider
        *direct_light;
    Bool terminate;
};

struct PathHeterogeneousVolumeInputSpectral {
    const VolumeStack &stack;
    const PathCyclesSvmVolumeShader &shader;
    const SamplerInstance *sampler{nullptr};
    UInt sample_index;
    UInt rng_hash;
    UInt path_rng_offset;
    Float3 ray_origin;
    Float3 ray_direction;
    Float ray_minimum;
    Float ray_maximum;
    Float4 throughput;
    Float reservoir_random;
    Float2 phase_random;
    HeterogeneousVolumeDirectInput direct;
    const VolumeDirectLightProvider
        *direct_light;
    Bool terminate;
    Bool secondary_terminated;
    // Host-side packet width, independent of hero termination at run time.
    unsigned lane_count{4u};
};

// Production host-stage adapter between path state, scene majorant resources,
// Cycles random dimensions, native SVM volume closures, and the generic
// heterogeneous transport component.
class PathHeterogeneousVolumeComponent {

  public:
    virtual ~PathHeterogeneousVolumeComponent()
        noexcept = default;

    [[nodiscard]] virtual Bool stack_is_heterogeneous(
        const VolumeStack &stack) const noexcept = 0;

    [[nodiscard]] virtual HeterogeneousVolumeSegmentResult
    emit(
        const PathHeterogeneousVolumeInput &input)
        const noexcept = 0;

    [[nodiscard]] virtual HeterogeneousVolumeSegmentResultSpectral
    emit_spectral(
        const PathHeterogeneousVolumeInputSpectral &input)
        const noexcept = 0;
};

[[nodiscard]]
std::unique_ptr<PathHeterogeneousVolumeComponent>
make_path_heterogeneous_volume_component(
    std::shared_ptr<LuisaSceneData> scene,
    std::shared_ptr<const VolumeMajorantRuntime> majorants,
    std::size_t phase_capacity = maximum_volume_phase_closures);

}// namespace psycles::luisa_backend::detail
