#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/integrators/transport/volume/homogeneous/segment.h> through the Psycles::luisa target."
#endif

#include <psycles/render/integrators/transport/volume/coefficients.h>
#include <cstddef>
#include <memory>

#include <psycles/render/integrators/transport/volume/homogeneous/transport.h>
#include <psycles/render/integrators/transport/volume/evaluator.h>
#include <psycles/render/integrators/transport/volume/scatter_probability.h>

namespace psycles::render {

struct HomogeneousVolumeDirectInput {
    UInt requested_method;
    Float3 light_position;
    VolumeDirectSampleInterval interval;
    Bool enabled;
};

template<typename Color>
struct HomogeneousVolumeSegmentResult {
    VolumeCoefficients coefficients;
    HomogeneousVolumeSample<Color> transport;
    VolumePhaseSetSample phase;
    HomogeneousVolumeDirectSample<Color> direct_transport;
    VolumePhaseSetEvaluation direct_phase;
    Bool scattered;
    Bool phase_failed;
};

// Host-stage composition of the three independent Cycles volume contracts:
// raw stacked-graph evaluation, analytic homogeneous distance sampling, and
// phase continuation. The component records one fused Luisa AST. It does not
// own path state, closest-event ordering, film routing, or Sobol dimensions;
// those remain responsibilities of the path-kernel stage.
class HomogeneousVolumeSegmentComponent {

  public:
    virtual ~HomogeneousVolumeSegmentComponent() noexcept = default;

    [[nodiscard]] virtual HomogeneousVolumeSegmentResult<Float3>
    emit(const VolumeShaderEvaluator &shader,
         const VolumeStack &stack,
         Float3 position,
         Float3 incoming,
         Float distance,
         Float3 throughput,
         Float scatter_random,
         Float channel_random,
         Float2 phase_random,
         Bool terminate,
         const VolumeScatterProbabilityGuidingState &guiding,
         const HomogeneousVolumeDirectInput &direct,
         const VolumeDirectLightProvider
             *direct_light) const noexcept = 0;

    [[nodiscard]] virtual HomogeneousVolumeSegmentResult<Float4>
    emit_spectral(
         const VolumeShaderEvaluator &shader,
         const VolumeStack &stack,
         Float3 position,
         Float3 incoming,
         Float distance,
         Float4 throughput,
         Float scatter_random,
         Float channel_random,
         Float2 phase_random,
         Bool terminate,
         Bool secondary_terminated,
         const HomogeneousVolumeDirectInput &direct,
         const VolumeDirectLightProvider
             *direct_light) const noexcept = 0;
};

[[nodiscard]] std::unique_ptr<HomogeneousVolumeSegmentComponent>
make_homogeneous_volume_segment_component(
    std::size_t phase_capacity = 8u);

}// namespace psycles::render

LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::HomogeneousVolumeSegmentResult<luisa::compute::Float3>)
LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(
    psycles::render::HomogeneousVolumeSegmentResult<luisa::compute::Float4>)
