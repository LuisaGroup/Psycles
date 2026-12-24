#pragma once

#include "../../../schedule/builder.h"
#include "../surface/triangle_geometry.h"

#include <psycles/render/lights/triangle_light_sampling.h>

#include <memory>
#include <optional>

namespace psycles::luisa_backend::detail {

struct EmissiveTriangleGeometryContext {
    Var<EmissiveTriangleGpu> emitter;
    Float3 p0;
    Float3 p1;
    Float3 p2;
    Float3 geometric_normal;
    Float area;
    Bool sample_front;
    Bool sample_back;
};

struct EmissiveTriangleSegmentSample {
    EmissiveTriangleGeometryContext geometry;
    TriangleLightSample light;
    Bool valid;
};

// A proposal is deliberately radiometry-free. Cycles samples and rejects the
// light geometry before evaluating the emitter shader; keeping radiance out of
// this type makes that phase boundary impossible to bypass accidentally.
struct EmissiveTriangleLightProposal {
    EmissiveTriangleGeometryContext geometry;
    TriangleLightSample light;
    Float pdf;
    Bool valid;
};

struct EmissiveTrianglePdf {
    Float value;
    Bool valid;
};

// Shared host-stage component for mesh-emitter geometry, Cycles triangle
// measures and side selection. Raw emission-closure evaluation is a separate
// operation, matching Cycles' proposal -> geometric rejection -> shader
// evaluation state machine. Surface NEE, volume NEE, and forward-hit MIS call
// the same host-stage component while Luisa records each use directly into the
// fused path kernel.
class EmissiveTriangleComponent {

  public:
    virtual ~EmissiveTriangleComponent() noexcept =
        default;

    [[nodiscard]] virtual EmissiveTriangleSegmentSample
    from_segment(
        const std::shared_ptr<LuisaSceneData> &scene,
        UInt emitter_index,
        Float3 reference,
        Float2 random) const noexcept = 0;

    [[nodiscard]] virtual EmissiveTriangleLightProposal
    from_position(
        const std::shared_ptr<LuisaSceneData> &scene,
        UInt emitter_index,
        Float3 reference,
        Float2 random,
        Float selection_pdf,
        bool require_full_emitter = true,
        std::optional<Float3> receiver_upper_hemisphere_normal = std::nullopt,
        std::optional<Bool> receiver_upper_hemisphere_only = std::nullopt) const noexcept = 0;

    [[nodiscard]] virtual Float3
    evaluate_constant_emission(
        PathSampleContext &sample,
        const EmissiveTriangleLightProposal
            &proposal) const noexcept = 0;

    [[nodiscard]] virtual SampledSpectrum
    evaluate_constant_emission_spectral(
        PathSampleContext &sample,
        const EmissiveTriangleLightProposal
            &proposal) const noexcept = 0;

    // Forward-hit MIS starts from an already committed primitive. Its exact
    // effective material supplies emission_sampling directly. The caller
    // supplies the selection probability from either the legacy distribution
    // or the exact light-tree reverse lookup; geometry owns only the
    // conditional solid-angle density.
    [[nodiscard]] virtual EmissiveTrianglePdf
    from_intersection(
        Float selection_pdf,
        UInt emission_sampling,
        Float3 reference,
        Float3 light_position,
        Float3 p0,
        Float3 p1,
        Float3 p2,
        Float3 oriented_geometric_normal)
        const noexcept = 0;
};

[[nodiscard]]
std::shared_ptr<const EmissiveTriangleComponent>
make_emissive_triangle_component();

}// namespace psycles::luisa_backend::detail
