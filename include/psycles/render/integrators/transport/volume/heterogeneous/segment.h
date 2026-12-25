#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/integrators/transport/volume/heterogeneous/segment.h> through the Psycles::luisa target."
#endif

#include <psycles/render/integrators/transport/volume/coefficients.h>
#include <cstddef>
#include <memory>

#include <psycles/render/integrators/transport/volume/heterogeneous/candidate.h>
#include <psycles/render/integrators/transport/volume/heterogeneous/collision.h>
#include <psycles/render/integrators/transport/volume/heterogeneous/guiding.h>
#include <psycles/render/integrators/transport/volume/direct_sampling.h>
#include <psycles/render/integrators/transport/phase/mixture.h>

namespace psycles::render {

struct HeterogeneousVolumeTransportResult {
    Float3 throughput;
    Float3 emission;
    Float distance;
    Float null_transmittance;
    Float reservoir_random;
    Float optical_depth;
    Float unguided_scatter_probability;
    Float guided_scatter_probability;
    Float majorant_scale;
    UInt next_tracking_rng_offset;
    UInt steps;
    Bool selected_scatter;
    Bool traversal_exhausted;
    Bool step_limit_exceeded;
    Bool majorant_exceeded;
    Bool active;
};

struct HeterogeneousVolumeDirectInput {
    UInt requested_method;
    Float3 light_position;
    VolumeDirectSampleInterval interval;
    Bool enabled;
};

struct HeterogeneousVolumeDirectSample {
    Float3 throughput;
    Float distance;
    Float distance_pdf;
    Float equiangular_pdf;
    Float mis_weight;
    UInt sample_method;
    Bool use_mis;
    Bool scattered;
};

struct HeterogeneousVolumeSegmentInput {
    VolumeMajorantSegmentSequence &segments;
    const HeterogeneousVolumeTrackingRandomSource
        &random;
    const HeterogeneousVolumeCollisionProvider
        &collisions;
    HeterogeneousVolumeGuidingSample guiding;
    HeterogeneousVolumeDirectInput direct;
    const VolumeDirectLightProvider
        *direct_light;
    Float ray_minimum;
    Float ray_maximum;
    Float3 segment_origin;
    Float3 phase_axis;
    Float3 throughput;
    Float direct_random;
    Float reservoir_random;
    Float2 phase_random;
    UInt tracking_rng_offset;
    Bool terminate;
};

struct HeterogeneousVolumeSegmentResult {
    VolumeCoefficients coefficients;
    HeterogeneousVolumeTransportResult transport;
    VolumePhaseSetSample phase;
    HeterogeneousVolumeDirectSample
        direct_transport;
    VolumePhaseSetEvaluation direct_phase;
    Bool scattered;
    Bool phase_failed;
};

struct HeterogeneousVolumeTransportResultSpectral {
    Float4 throughput;
    Float4 emission;
    Float distance;
    Float optical_depth;
    UInt next_tracking_rng_offset;
    UInt steps;
    Bool selected_scatter;
    Bool traversal_exhausted;
    Bool step_limit_exceeded;
    Bool active;
};

struct HeterogeneousVolumeDirectSampleSpectral {
    Float4 throughput;
    Float distance;
    Float distance_pdf;
    Float equiangular_pdf;
    Float mis_weight;
    UInt sample_method;
    Bool use_mis;
    Bool scattered;
};

struct HeterogeneousVolumeSegmentInputSpectral {
    VolumeMajorantSegmentSequence &segments;
    const HeterogeneousVolumeTrackingRandomSource
        &random;
    const HeterogeneousVolumeCollisionProvider
        &collisions;
    Float majorant_scale;
    HeterogeneousVolumeDirectInput direct;
    const VolumeDirectLightProvider
        *direct_light;
    Float ray_minimum;
    Float ray_maximum;
    Float3 segment_origin;
    Float3 phase_axis;
    Float4 throughput;
    Float direct_random;
    Float reservoir_random;
    Float2 phase_random;
    UInt tracking_rng_offset;
    Bool terminate;
    Bool secondary_terminated;
    // Host-side packet width, independent of hero termination at run time.
    unsigned lane_count{4u};
};

struct HeterogeneousVolumeSegmentResultSpectral {
    VolumeCoefficients coefficients;
    HeterogeneousVolumeTransportResultSpectral transport;
    VolumePhaseSetSample phase;
    HeterogeneousVolumeDirectSampleSpectral direct_transport;
    VolumePhaseSetEvaluation direct_phase;
    Bool scattered;
    Bool phase_failed;
};

// Cycles' heterogeneous weighted-delta segment. Traversal, raw closure
// evaluation, VSPG reservoir selection, direct distance/equiangular transport,
// MIS, phase recovery, and low-throughput roulette remain typed host-stage
// components but are recorded into one fused Luisa AST through this boundary.
class HeterogeneousVolumeSegmentComponent {

  public:
    virtual ~HeterogeneousVolumeSegmentComponent()
        noexcept = default;

    [[nodiscard]] virtual HeterogeneousVolumeSegmentResult
    emit(
        const HeterogeneousVolumeSegmentInput
            &input) const noexcept = 0;

    [[nodiscard]] virtual HeterogeneousVolumeSegmentResultSpectral
    emit_spectral(
        const HeterogeneousVolumeSegmentInputSpectral
            &input) const noexcept = 0;

    // Compatibility entry point for focused unguided/no-NEE fixtures. The
    // canonical production boundary above carries every coupled estimator
    // explicitly.
    [[nodiscard]] HeterogeneousVolumeSegmentResult
    emit(
        VolumeMajorantSegmentSequence &segments,
        const HeterogeneousVolumeTrackingRandomSource
            &random,
        const HeterogeneousVolumeCollisionProvider
            &collisions,
        Float majorant_scale,
        Float ray_minimum,
        Float ray_maximum,
        Float3 phase_axis,
        Float3 throughput,
        Float reservoir_random,
        Float2 phase_random,
        UInt tracking_rng_offset,
        Bool terminate) const noexcept;
};

[[nodiscard]]
std::unique_ptr<HeterogeneousVolumeSegmentComponent>
make_heterogeneous_volume_segment_component(
    std::size_t closure_allocation_budget);

}// namespace psycles::render

LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::
        HeterogeneousVolumeTransportResult)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::
        HeterogeneousVolumeDirectInput)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::
        HeterogeneousVolumeDirectSample)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::
        HeterogeneousVolumeSegmentResult)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::
        HeterogeneousVolumeTransportResultSpectral)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::
        HeterogeneousVolumeDirectSampleSpectral)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::
        HeterogeneousVolumeSegmentResultSpectral)
