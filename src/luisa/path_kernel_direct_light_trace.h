#pragma once

#include "../render/schedule/builder.h"

#include <memory>

namespace psycles::luisa_backend::detail {

struct DirectLightSampleRecord {
    UInt type;
    UInt emitter_id;
    UInt primitive;
    UInt object;
    Int light_group;
    UInt shader;
    Float pdf;
    Float selection_pdf;
    Float evaluation_factor;
    Float3 direction;
    Float3 position;
    Float3 geometric_normal;
    Float distance;
};

// Cycles exposes discrete Light Tree/CDF selection even when sampling the
// selected emitter subsequently fails. Keeping this record separate from a
// successful sample makes the boundary explicit: the fields below are
// defined by selection, while position, direction, shader and conditional
// shape PDF are not.
struct DirectLightFailedSampleRecord {
    UInt emitter_id;
    Int primitive;
    Int object;
    UInt visibility_flag;
    Float selection_pdf;
};

struct DirectLightEvaluationRecord {
    Float distance;
    Float bsdf_pdf;
    Float mis_weight;
    Float3 bsdf;
    Float3 diffuse;
    Float3 glossy;
};

struct DirectLightTransportRecord {
    Float3 light_shader;
    Float3 unshadowed;
};

struct DirectLightShadowRecord {
    Float3 origin;
    Float3 direction;
    Float minimum;
    Float maximum;
    Bool cast_shadow;
    UInt source_object;
    UInt source_primitive;
    Bool skip_self;
    UInt light_object;
    UInt light_primitive;
    Bool first_hit;
    UInt first_object;
    UInt first_primitive;
    UInt first_kind;
    Float first_distance;
    Float2 first_barycentric;
    Float3 transmittance;
};

// Host-stage trace policy. The enabled implementation records Luisa DSL AST
// at Cycles' semantic boundaries; the null implementation emits no shader
// statements, branches, or runtime storage accesses.
class DirectLightTraceRecorder {

  public:
    virtual ~DirectLightTraceRecorder() noexcept = default;

    // Records a proposal attempt which reached Cycles'
    // light_sample_from_position boundary but returned false. An NEE stage
    // which is disabled before that boundary must not call this method.
    virtual void record_failed_sample(
        PathBounceContext &bounce,
        const DirectLightFailedSampleRecord &record)
        const noexcept = 0;
    virtual void record_sample(
        PathBounceContext &bounce,
        const DirectLightSampleRecord &record)
        const noexcept = 0;
    virtual void record_evaluation(
        PathBounceContext &bounce,
        const DirectLightEvaluationRecord &record)
        const noexcept = 0;
    virtual void record_weighted_bsdf(
        PathBounceContext &bounce,
        Float3 weighted_bsdf) const noexcept = 0;
    virtual void record_transport(
        PathBounceContext &bounce,
        const DirectLightTransportRecord &record)
        const noexcept = 0;
    virtual void record_shadow(
        PathBounceContext &bounce,
        const DirectLightShadowRecord &record)
        const noexcept = 0;
    virtual void record_contribution(
        PathBounceContext &bounce,
        Float3 contribution) const noexcept = 0;
};

[[nodiscard]] std::shared_ptr<
    const DirectLightTraceRecorder>
make_direct_light_trace_recorder(bool enabled);

}// namespace psycles::luisa_backend::detail
