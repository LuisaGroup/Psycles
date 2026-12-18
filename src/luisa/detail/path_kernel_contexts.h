#pragma once

#include "path_kernel_stage_plan.h"
#include "../ooc_instance_partition_cache.h"

namespace psycles::luisa_backend::detail {

struct PathKernelInvocation {
    const PathKernelConfig &config;
    PathFilmAccumulation film_accumulation;
    const BufferFloat4 &combined;
    const BufferFloat4 &normal;
    const BufferFloat4 &albedo;
    const BufferFloat4 &light_passes;
    const BufferUInt &sample_count;
    const BufferFloat4 &volume_guiding_raw;
    const BufferUInt &volume_guiding_denoised;
    const BufferFloat4 &path_trace;
    const BufferFloat4 &diagnostic_aovs;
    const UInt &sample_first;
    const BufferFloat &filter_table;
    const Var<RenderKernelParameters> &parameters;

    UInt pixel;
    UInt local_x;
    UInt local_y;
    UInt full_x;
    UInt full_y;
    Float4 combined_sum;
    Float4 normal_sum;
    Float4 albedo_sum;
    Float4 diagnostic_geom_normal_sum;
    Float4 diagnostic_object_id_sum;
    UInt light_pass_base;
    Float4 diffuse_direct_sum;
    Float4 diffuse_indirect_sum;
    Float4 glossy_direct_sum;
    Float4 glossy_indirect_sum;
    Float4 transmission_direct_sum;
    Float4 transmission_indirect_sum;
    Float4 volume_direct_sum;
    Float4 volume_indirect_sum;
    Float4 emission_sum;
    Float4 environment_sum;
    Float4 glossy_color_sum;
    Float4 transmission_color_sum;
    UInt completed;
    UInt volume_guiding_raw_base;
    Float4 volume_guiding_scatter_sum;
    Float4 volume_guiding_transmit_sum;
    Float4 volume_guiding_optical_depth_sum;
    Float3 volume_guiding_scattered_radiance;
    Float3 volume_guiding_transmitted_radiance;
    SurfaceQuery surface_query;
    std::shared_ptr<MegakernelStageProfileState> stage_profile{nullptr};

    [[nodiscard]] Float3 clamp_contribution(Float3 contribution,
                                            UInt depth) const noexcept;
    [[nodiscard]] Float3
  clamp_emission_contribution(Float3 contribution,
        UInt path_depth) const noexcept;
    [[nodiscard]] Float sample_light_roulette(Float3 unshadowed_contribution,
                                              Float random) const noexcept;
  [[nodiscard]] Float volume_guiding_majorant_optical_depth() const noexcept;
  [[nodiscard]] Float3 constant_environment() const noexcept;
  [[nodiscard]] SampledSpectrum constant_environment_spectral(
      const SampledWavelengths &swl) const noexcept;

    void write_film() noexcept;
};

[[nodiscard]] PathKernelInvocation begin_path_kernel(
    const PathKernelConfig &config, PathFilmAccumulation film_accumulation,
    UInt pixel, const BufferFloat4 &combined, const BufferFloat4 &normal,
    const BufferFloat4 &albedo, const BufferFloat4 &light_passes,
    const BufferUInt &sample_count, const BufferFloat4 &volume_guiding_raw,
    const BufferUInt &volume_guiding_denoised, const BufferFloat4 &path_trace,
    const BufferFloat4 &diagnostic_aovs,
    const UInt &sample_first,
                  const BufferFloat &filter_table,
                  const Var<RenderKernelParameters> &parameters) noexcept;

// A pending BSSRDF exit can only originate from a committed surface
// candidate. Its hit kind is therefore a type-level invariant rather than
// mutable path state; materialization restores the canonical Surface tag.
struct PendingSubsurfaceHit {
    UInt instance;
    UInt primitive;
    Float2 barycentric;
    Float committed_ray_t;

  void store_surface(UInt selected_instance, UInt selected_primitive,
                       Float2 selected_barycentric,
                       Float selected_ray_t) noexcept;
  void store_surface(const Var<luisa::compute::CommittedHit> &source) noexcept;
    [[nodiscard]] Var<luisa::compute::CommittedHit>
    materialize_surface() const noexcept;
};

struct PathSampleContext {
    PathKernelInvocation &invocation;
    UInt sample_index;
    UInt cycles_y;
    UInt rng_hash;
    Float2 filter_sample;
    Float3 lens_time_sample;
    Bool path_trace_active;
    Var<luisa::compute::Ray> ray;
    Float ray_dP;
    Float ray_dD;
    UInt ray_source_object;
    UInt ray_source_primitive;
  // Transparent boundaries and analytic light hits must not replace the
  // last scattering receiver. Unlinked paths never consume this value.
  UInt light_receiver_object;
    Float3 radiance;
    SampledSpectrum throughput;
    WavefrontSpectrumState spectrum_state{};
    Float3 sample_normal;
    Float3 sample_albedo;
    Float3 sample_geometric_normal;
    Float4 sample_object_id;
    Float3 sample_glossy_color;
    Float3 sample_transmission_color;
    Float3 sample_diffuse_direct;
    Float3 sample_diffuse_indirect;
    Float3 sample_glossy_direct;
    Float3 sample_glossy_indirect;
    Float3 sample_transmission_direct;
    Float3 sample_transmission_indirect;
    Float3 sample_volume_direct;
    Float3 sample_volume_indirect;
    Float3 sample_emission;
    Float3 sample_environment;
    Float3 volume_guiding_scatter;
    Float3 volume_guiding_transmit;
    // Matches Cycles' render-buffer representation: the Combined fourth
    // component accumulates transparency, and alpha is derived only after
    // sample normalization.
    Float sample_transparency;
    Float previous_bsdf_pdf;
    Float3 previous_mis_origin_normal;
    // Cycles ray.previous_dt: full volume segment length associated with
    // mis_origin_n. It is not generally the distance to the sampled collision.
    Float previous_light_tree_dt;
    Float minimum_bsdf_pdf;
    // INTERSECT_CLOSEST owns Cycles' continuation decision. Later surface or
    // volume stages retain only its probability for survivor renormalization.
    Float continuation_probability;
    Float3 path_diffuse_weight;
    Float3 path_glossy_weight;
    UInt ray_events;
    UInt diffuse_depth;
    UInt glossy_depth;
    UInt transparent_depth;
    UInt transmission_depth;
    UInt portal_depth;
    UInt path_depth;
    UInt path_flags;
    UInt cycles_path_visibility;
    UInt cycles_rng_offset;
    PathVolumeState volume;
    UInt volume_bounce;
    UInt volume_bounds_bounce;
    Float optical_depth;
    // A successful BSSRDF traversal carries its exact selected intersection
    // into the next shading iteration. Re-tracing a short ray would change
    // the hit identity at shared edges and would not match Cycles.
    Bool pending_subsurface_exit;
    PendingSubsurfaceHit pending_subsurface_hit;
    UInt *vt_miss_page{nullptr};
    std::function<void(luisa::compute::Expr<luisa::uint>)> vt_wait_resident;
    UInt *ooc_miss_geometry{nullptr};
    std::function<void(luisa::compute::Expr<luisa::uint>)> ooc_wait_resident;
    std::function<void(luisa::compute::Expr<luisa::uint>)> part_wait_resident;

    // Traversal visibility is a pure projection of the canonical Cycles path
    // visibility. Re-materializing it at each use prevents a duplicate frame
    // field from drifting away from the state that defines it.
    [[nodiscard]] UInt traversal_ray_visibility() const noexcept;
    // Shader evaluation observes the canonical path classification. In
    // particular, TRANSMIT does not erase DIFFUSE/GLOSSY as it does for BVH
    // visibility; Cycles Light Path nodes consume this projection.
    [[nodiscard]] UInt shader_ray_visibility() const noexcept;
    // These predicates are projections of the canonical Cycles path flags,
    // not independently mutable path state. Keeping one source of truth also
    // preserves PATH_RAY_MIS_SKIP for transparent ray-portal transitions.
    [[nodiscard]] Bool single_pass_recorded() const noexcept;
    [[nodiscard]] Bool mis_competition_skipped() const noexcept;
    [[nodiscard]] Bool terminate_after_transparent_requested() const noexcept;
    [[nodiscard]] Bool terminate_on_next_surface_requested() const noexcept;
    // Pure Cycles Sobol lookup for PRNG_TERMINATE. Keeping it independent of
    // the light sampler prevents surface-only random state from crossing the
    // intersect-to-shade scheduling boundary.
    [[nodiscard]] Float continuation_terminate_sample() const noexcept;
    [[nodiscard]] Float3 surface_bsdf_sample() const noexcept;
    [[nodiscard]] Float3 trace_uint32(UInt value) const noexcept;
    void trace_write(UInt slot, Float3 value) const noexcept;
    void trace_write_global(path_trace_schema::GlobalSlot slot,
                            Float3 value) const noexcept;
  void trace_write_event(UInt event, path_trace_schema::EventSlot slot,
                           Float3 value) const noexcept;
  void trace_write_shadow_event(UInt event,
        path_trace_schema::ShadowEventSlot slot,
        Float3 value) const noexcept;
  void trace_write_forward_event(UInt event,
        path_trace_schema::ForwardEventSlot slot,
        Float3 value) const noexcept;
  void trace_write_closure(UInt event, std::uint32_t closure,
                           std::uint32_t field, Float3 value) const noexcept;
    void record_surface_closure_count(UInt count) const noexcept;
    // These are host-specialized film operations. Serial construction updates
    // the per-pixel local accumulators; per-sample construction emits direct
    // atomic pass writes at the contribution point. No device-side scheduler
    // or accumulation-mode branch is generated.
  void accumulate_light_pass(LightPassBuffer pass,
        Float3 contribution) noexcept;
  void accumulate_light_pass(UInt pass, Float3 contribution) noexcept;
    void accumulate_normal_pass(Float3 contribution) noexcept;
    void accumulate_albedo_pass(Float3 contribution) noexcept;
    void accumulate_diagnostic_aovs(Float3 geom_normal,
                                    Float4 object_id) noexcept;
  void accumulate_scattered_light_at_state(Float3 contribution, UInt flags,
                                            Float3 diffuse, Float3 glossy,
                                            Bool direct) noexcept;
  void accumulate_emission_or_background(Float3 contribution,
                                          LightPassBuffer pass) noexcept;
  void
  accumulate_radiance(Float3 contribution,
                      Bool primary_volume_scatter_override = false) noexcept;
  // Accumulates an event using an explicitly captured path classification.
  // This is semantically identical to accumulate_radiance() at the capture
  // point, but permits later scheduling stages to run after the canonical
  // path state has advanced.
  void accumulate_radiance_at_state(
      Float3 contribution, UInt event_path_flags,
      UInt event_path_visibility, UInt event_path_depth,
      Bool primary_volume_scatter_override = false) noexcept;
  void accumulate_transparency(Float transparency) noexcept;
    [[nodiscard]] const SpectrumInstance &spectrum() const noexcept;
    [[nodiscard]] bool is_spectral() const noexcept;
    [[nodiscard]] bool is_xyz3() const noexcept;
    [[nodiscard]] bool allows_negative_rgb() const noexcept;
    [[nodiscard]] Bool spectral_secondary_terminated() const noexcept;
    [[nodiscard]] SampledWavelengths effective_wavelengths() const noexcept;
    [[nodiscard]] std::optional<SampledWavelengths>
    sampled_wavelengths() const noexcept;
    [[nodiscard]] Float3 spectrum_to_rgb(
        const SampledSpectrum &value) const noexcept;
    [[nodiscard]] Float3 reflectance_to_rgb(
        const SampledSpectrum &reflectance) const noexcept;
    [[nodiscard]] Float throughput_average() const noexcept;
    [[nodiscard]] SampledSpectrum
    spectrum_from_eval(const SampledSpectrum &eval) const noexcept;
    [[nodiscard]] SampledSpectrum
    spectrum_to_eval(const SampledSpectrum &canonical) const noexcept;
    [[nodiscard]] SampledSpectrum
    spectrum_canon_from_chunk0(Expr<luisa::float4> chunk0) const noexcept;
    [[nodiscard]] Float mis_pdf(
        Expr<float> scalar_pdf,
        const std::optional<SampledSpectrum> &lane_pdf) const noexcept;
    [[nodiscard]] Float update_rough_dispersion_mis(
        const SampledSpectrum &f_eval, Expr<float> scalar_pdf,
        const std::optional<SampledSpectrum> &lane_pdf) noexcept;
    void collapse_to_hero(Expr<float> hero_bsdf_weight = 1.0f) noexcept;
    [[nodiscard]] Float hero_caustic_factor() const noexcept;
    [[nodiscard]] Float3
  analytic_light_constant_shader(Var<LightGpu> light) const noexcept;
    [[nodiscard]] Float3
  analytic_light_shader(Var<LightGpu> light, UInt light_index,
                        Float3 light_position, Float3 light_normal,
                        Float2 light_uv, Float3 incoming,
                          Float light_distance) const noexcept;
    [[nodiscard]] SampledSpectrum
  analytic_light_constant_shader_spectrum(Var<LightGpu> light) const noexcept;
    [[nodiscard]] SampledSpectrum
  analytic_light_shader_spectrum(Var<LightGpu> light, UInt light_index,
                                 Float3 light_position, Float3 light_normal,
                                 Float2 light_uv, Float3 incoming,
                                 Float light_distance) const noexcept;
};

[[nodiscard]] PathSampleContext
begin_path_sample(PathKernelInvocation &invocation,
                  const UInt &sample_offset) noexcept;
void reset_path_sample(PathSampleContext &sample,
                       const UInt &sample_offset) noexcept;
void accumulate_path_sample(PathSampleContext &sample) noexcept;

struct PathBounceRandomState {
    Float3 light_sample;
    Var<LightDistributionGpu> selected_light;
    Float light_terminate_sample;
};

struct PathBounceContext {
    PathSampleContext &sample;
    const UInt &path_step;
    // Host/JIT link scoped to its consuming volume segment or active surface
    // NEE branch. It never crosses a coroutine boundary or becomes a device
    // ABI field. Surface tracing records pure random tuples independently.
    PathBounceRandomState *random_state;
    Var<luisa::compute::CommittedHit> hit;
    Bool subsurface_exit;
    std::optional<PartitionHitPayload> partition_hit{};
    std::optional<Float> effective_tmax{};

    [[nodiscard]] PathBounceRandomState &random() const noexcept {
        LUISA_ASSERT(random_state != nullptr, "Path random state has no active consumer.");
        return *random_state;
    }
};

// Exactly one of analytic_light, surface, and background is true. The
// distance is measured on the current ray and identifies the complete
// free-flight segment which must be resolved before the event itself.
struct ClosestPathEvent {
    PathBounceContext &bounce;
    Bool analytic_light;
    Bool surface;
    Bool background;
    Float distance;
    UInt light_index;
    Float3 light_position;
    Float3 light_normal;
    Float2 light_uv;
    Float light_pdf;
    Float light_evaluation_factor;
    // True only if no surface-emission or in-volume contribution remains
    // after a failed continuation decision.
    Bool terminated;
    // Potential endpoint emission and sampled-light participation are not the
    // same predicate: EmissionSampling::NONE remains visibly emissive but has
    // no competing light-sampling PDF.
    Bool surface_may_emit;
    UInt surface_shader_id{0u};
    Bool has_surface_shader_id{false};
};

struct VolumeSegmentEvent {
    Bool scattered;
    Bool terminated;
};

struct SurfaceGeometryContext {
    PathBounceContext &bounce;
    // Host/JIT metadata; this field never crosses the device ABI.
    ScenePrimitiveStagePlan primitive_plan;
    UInt emission_sampling;
    Float3 wp0;
    Float3 wp1;
    Float3 wp2;
    Float3 geometric_normal;
    Float3 hit_position;
    Float differential_radius;
    Bool is_curve;
    UInt cycles_primitive_type;
    Bool cycles_transform_applied;
    Bool triangle_smooth;
    Float3 shadow_shading_normal;
    UInt surface_tag;
    UInt cycles_surface_shader;
    UInt cycles_object_index;
    UInt cycles_primitive_index;
    std::optional<UInt> cycles_shader_flags;
    std::optional<UInt> cycles_object_flags;
    VolumeStackEntry volume_stack_entry;
    Bool surface_has_volume;
    SurfacePoint point;
    SurfaceQuery path_surface_query;
    Float shadow_terminator_geometry_offset{0.0f};

    // World-space triangle vertices are needed only by forward-hit emission
    // MIS. Populate them at that consumer so non-emissive triangles do not
    // pay three object-to-world transforms during every surface event.
    [[nodiscard]] std::tuple<Float3, Float3, Float3>
    resolve_world_triangle_vertices() noexcept;
    [[nodiscard]] luisa::compute::Float4x4
    fetch_object_to_world() const noexcept;
    [[nodiscard]] luisa::compute::Float4x4
    fetch_world_to_object() const noexcept;
    [[nodiscard]] UInt traversal_source_object() const noexcept {
        if (bounce.partition_hit.has_value()) {
            return luisa::compute::select(
                cycles_object_index,
                ooc_part_source_object_bit |
                    bounce.partition_hit->global_part_id,
                bounce.partition_hit->is_partitioned());
        }
        return cycles_object_index;
    }

    // Retain the one graph evaluation's ShaderData::N-equivalent for the
    // shadow-terminator geometry consumer without replaying the graph.
    void set_evaluated_shadow_shading_normal(Float3 normal) noexcept;
    [[nodiscard]] Float3 make_ray_origin(Float3 direction) const noexcept;
    [[nodiscard]] surface_ray::ShadowOrigin
    make_shadow_origin(Float3 direction) const noexcept;
    [[nodiscard]] surface_ray::ShadowOrigin
    make_shadow_terminator_origin(Float3 direction) const noexcept;
    [[nodiscard]] Float3 apply_shadow_certificate(
        Float3 position, Float3 direction, Bool skip_self) const noexcept;
};

struct SurfaceShadingState {
    UInt cycles_surface_runtime_flags;
    Float3 bsdf_sample;
    // Final graph-level shading normal. The raw SurfacePoint remains intact
    // for the legacy replay route, so it cannot apply Bump twice.
    Float3 shading_normal;
    // Host-only ownership of device-local populated closures. It lives across
    // the C++ AST-construction calls for NEE and scattering, but no pointer or
    // closure record crosses a device coroutine suspension.
    std::shared_ptr<PopulatedSurfaceShader> populated_surface;

    [[nodiscard]] SurfaceEvaluation evaluate_light(
        PathKernelInvocation &invocation,
        UInt surface_tag,
        const SurfacePoint &point,
        Float3 outgoing,
        const SurfaceQuery &query,
        UInt shader_flags) const noexcept;
    [[nodiscard]] SurfaceSample sample(
        PathKernelInvocation &invocation,
        UInt surface_tag,
        const SurfacePoint &point,
        Float u_lobe,
        Float2 u_direction,
        const SurfaceQuery &query) const noexcept;
    [[nodiscard]] SurfaceSampleTrace sample_trace(
        PathKernelInvocation &invocation,
        UInt surface_tag,
        const SurfacePoint &point,
        Float u_lobe,
        Float2 u_direction,
        const SurfaceQuery &query) const noexcept;
};

// A direction sampled locally for a shadow-linked light must use the
// same linked visibility test as the light's own directional proposal.
// This state lives in the shading invocation, never in a path queue.
struct LinkedLightDirection {
    Bool active{false};
    Bool sample_bsdf{false};
    // Probability of keeping our proposal if both directions are valid.
  Float candidate_probability{1.0f};
    Float keep_probability{1.0f};
    Bool valid{false};
    Bool use_delta{false};
    Float3 direction{make_float3(0.0f, 0.0f, 1.0f)};
    SurfaceEvaluation scatter;

    explicit LinkedLightDirection(const SpectrumInstance *spectrum, bool dispersive) noexcept
        : scatter{SurfaceEvaluation::zero(spectrum, dispersive)} {}

    void accept_hit() noexcept {
        keep_probability = candidate_probability;
        use_delta = sample_bsdf &
                    ((scatter.events & static_cast<unsigned>(contract::event_singular)) != 0u);
    }
};

struct DirectLightingContext {
    PathBounceContext &bounce;
    SurfaceGeometryContext &surface;
    SurfaceShadingState &shading;
    Bool opaque_upper_hemisphere_only{false};
    Float3 opaque_upper_hemisphere_normal{make_float3(0.0f)};
    std::optional<LinkedLightDirection> linked{};
};

// Cycles' LightSample-equivalent state after one emitter-specific proposal
// has been accepted. This is a host/JIT aggregate of typed Luisa variables,
// not a device ABI. All proposal predicates refine distinct values of
// LightDistributionEmitterKind, so their writes are pairwise disjoint. That
// invariant permits the three emitter implementations to merge here before
// recording the receiving BSDF evaluator exactly once.
struct DirectLightSampleState {
    Float3 direction;
    Float3 target_position;
    Float3 light_normal;
    Float2 light_uv;
    Float2 barycentric;
    // Radiometric factors known without evaluating the emitter shader (for
    // example analytic-lamp strength and sampling normalization).
    Float3 radiometric_weight;
    // Constant emission is populated before receiving-BSDF evaluation;
    // non-constant emission is populated afterwards by the owning provider.
    Float3 light_shader;
    Float pdf;
    // Preserve the existing per-emitter normalization contract independently
    // from the PDF reported to MIS and tracing.
    Float normalization_pdf;
    Float distance;
    UInt emitter_kind;
    UInt emitter_index;
    UInt light_object;
    UInt light_primitive;
    UInt shader_flags;
    Bool apply_mis;
    Bool constant_light_shader;
    Bool distant;
    Bool valid;
    std::optional<SampledSpectrum> spectral_radiometric_weight{};
    std::optional<SampledSpectrum> spectral_light_shader{};

    [[nodiscard]] static DirectLightSampleState
    empty(const SpectrumInstance *spectrum = nullptr) noexcept;
    void accept(const DirectLightSampleState &proposal) noexcept;
};

// Canonical continuation state produced by one emitter-specific NEE proposal
// stage and consumed by the single common shadow-transport stage. These are
// typed Luisa DSL variables, not a packed device ABI or a weak float-register
// protocol. The light-distribution kind is a disjoint sum, so at most one
// proposal component can accept the state for a path bounce.
struct DirectLightTransportState {
    Float3 weighted_bsdf;
    Float3 light_shader;
    Float3 direction;
    Float3 target_position;
    Float3 bsdf;
    Float3 diffuse_bsdf;
    Float3 glossy_bsdf;
    UInt light_object;
    UInt light_primitive;
    UInt shader_flags;
    Float average_roughness_squared;
    Float light_terminate_sample;
    Bool constant_light_shader;
    Bool distant;
    Bool valid;
    std::optional<SampledSpectrum> spectral_weighted_bsdf{};
    std::optional<SampledSpectrum> spectral_light_shader{};
    std::optional<SampledSpectrum> spectral_bsdf{};
    std::optional<SampledSpectrum> spectral_diffuse_bsdf{};
    std::optional<SampledSpectrum> spectral_glossy_bsdf{};

    [[nodiscard]] static DirectLightTransportState
    empty(const SpectrumInstance *spectrum = nullptr) noexcept;
    void accept(const DirectLightTransportState &other) noexcept;
    void accept(const SurfaceEvaluation &evaluation,
                Float3 proposal_weighted_bsdf, Float3 proposal_light_shader,
                Float3 proposal_direction, Float3 proposal_target_position,
                Bool proposal_distant, UInt proposal_light_object,
                UInt proposal_light_primitive, UInt proposal_shader_flags,
                Bool proposal_constant_light_shader) noexcept;
    void accept(const SurfaceEvaluation &evaluation,
                const SampledSpectrum &proposal_weighted_bsdf,
                const SampledSpectrum &proposal_light_shader,
                Float3 proposal_direction, Float3 proposal_target_position,
                Bool proposal_distant, UInt proposal_light_object,
                UInt proposal_light_primitive, UInt proposal_shader_flags,
                Bool proposal_constant_light_shader,
                const PathSampleContext *spectral_sample = nullptr) noexcept;
};

// Per-emitter host/JIT protocol matching Cycles' light-sample state machine:
// sample geometry and constant emission, evaluate the receiving BSDF once at
// the common merge, then evaluate non-constant emitter emission only when the
// receiving response is non-zero. Implementations retain typed light state;
// no closure is baked or serialized through this interface.
class DirectLightProvider {

  public:
    virtual ~DirectLightProvider() noexcept = default;
    virtual void sample() const noexcept = 0;
};

} // namespace psycles::luisa_backend::detail
