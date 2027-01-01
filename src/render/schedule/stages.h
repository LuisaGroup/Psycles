#pragma once

#include "contexts.h"

#include <functional>

namespace psycles::render::detail {

class PathBounceSetupStage {

  public:
    virtual ~PathBounceSetupStage() noexcept = default;
    [[nodiscard]] virtual PathBounceContext
    emit(PathSampleContext &sample, const UInt &path_step,
         const std::function<void()> &before_closest_trace = {}) const noexcept = 0;
};

class PathBounceRandomStage {

  public:
    virtual ~PathBounceRandomStage() noexcept = default;
    [[nodiscard]] virtual PathBounceRandomState
    emit(PathSampleContext &sample) const noexcept = 0;

    // Host recording helper: the callback and its random state share the
    // lifetime of one consumer. No device call boundary is introduced.
    template<typename F>
    void with_active_state(PathSampleContext &sample, Bool active,
                           F &&consume) const noexcept {
        $if(active) {
            auto state = emit(sample);
            std::forward<F>(consume)(state);
        };
    }
};

class ClosestEventStage {

  public:
    virtual ~ClosestEventStage() noexcept = default;
    [[nodiscard]] virtual ClosestPathEvent
    emit(PathBounceContext &bounce,
         Expr<std::uint32_t> excluded_analytic_light) const noexcept = 0;
};

class ForwardLightStage {

  public:
    virtual ~ForwardLightStage() noexcept = default;
    // Returns whether Cycles' transparent-bounce limit terminates the path.
  [[nodiscard]] virtual Bool emit(ClosestPathEvent &event) const noexcept = 0;
};

class PathVolumeSegmentStage {

  public:
  virtual ~PathVolumeSegmentStage() noexcept = default;
    [[nodiscard]] virtual VolumeSegmentEvent
    emit(ClosestPathEvent &event) const noexcept = 0;
};

class BackgroundEventStage {

  public:
    virtual ~BackgroundEventStage() noexcept = default;
    virtual void emit(ClosestPathEvent &event) const noexcept = 0;
};

class SurfaceGeometryStage {

  public:
    virtual ~SurfaceGeometryStage() noexcept = default;
    [[nodiscard]] virtual SurfaceGeometryContext
    emit(PathBounceContext &bounce) const noexcept = 0;
};

class SurfaceShadingStage {

  public:
    virtual ~SurfaceShadingStage() noexcept = default;
    [[nodiscard]] virtual SurfaceShadingState
    emit(SurfaceGeometryContext &surface,
         Bool *sample_terminated_out = nullptr) const noexcept = 0;
};

class DirectLightingComponent {

  public:
    virtual ~DirectLightingComponent() noexcept = default;
    [[nodiscard]] virtual std::unique_ptr<DirectLightProvider>
    make_light_provider(DirectLightingContext &context,
                        DirectLightSampleState &sample) const = 0;
};

class DirectLightTransportStage {

  public:
    virtual ~DirectLightTransportStage() noexcept = default;

    // Reduces all surface/closure data to the exact shadow-path state. The
    // returned record is deliberately self-contained so the pipeline may
    // finish surface scattering before entering a coroutine shadow stage.
    [[nodiscard]] virtual DirectLightTransportPreparation
    prepare(DirectLightingContext &context,
            const DirectLightTransportState &transport,
            bool defer_volume_transmittance = false) const noexcept = 0;

    // Defer staged visibility until the material sample has been consumed.
    // A serial query can run immediately with no extra live path state.
    [[nodiscard]] virtual bool defer_until_after_surface_scatter(
        PathCoroutineCutPolicy cut_policy) const noexcept = 0;

    virtual void emit(PathBounceContext &bounce,
                      DirectLightTransportPreparation preparation,
                      PathCoroutineCutPolicy cut_policy,
                      bool shared_visibility = false) const noexcept = 0;
};

class SurfaceScatterStage {

  public:
    virtual ~SurfaceScatterStage() noexcept = default;
    struct Result {
        SurfaceSample sample;
        Bool subsurface;
        // Surface sampling cannot terminate its caller internally once NEE
        // shadow work is deferred: a failed BSDF sample still keeps the NEE
        // contribution produced at this vertex. The pipeline consumes this
        // explicit continuation predicate after shadow completion.
        Bool valid;
    };
    [[nodiscard]] virtual Result
    emit(DirectLightingContext &context) const noexcept = 0;
};

// Exact sufficient state at Cycles' SHADE_SURFACE -> INTERSECT_SUBSURFACE
// boundary. The entry ray and intersection live in PathSampleContext's
// canonical ray/pending-hit state; the BSSRDF contributes only the same 40
// logical bytes as Cycles' packed subsurface state. Method and back-facing
// tags use the canonical PathRayFlag bits instead of widening this payload.
struct SubsurfaceTransportState {
    Float3 albedo;
    Float3 radius;
    Float encoded_anisotropy;
    Float3 normal;
};

struct SubsurfaceTransportPreparation {
    SubsurfaceTransportState state;
    Bool valid;
};

class SubsurfaceTransportStage {

  public:
    virtual ~SubsurfaceTransportStage() noexcept = default;
    // Samples random-walk entry and canonicalizes ray/intersection state at
    // the last point where populated surface data is available. Invalid
    // entries terminate before they consume a scheduler queue slot.
    [[nodiscard]] virtual SubsurfaceTransportPreparation
    prepare(DirectLightingContext &context,
            const SurfaceSample &sample) const noexcept = 0;
    // Returns false when the sampled profile finds no valid same-object exit;
    // Cycles terminates that path rather than substituting another closure.
    [[nodiscard]] virtual Bool
    emit(PathSampleContext &path,
         const SubsurfaceTransportState &state) const noexcept = 0;
};

[[nodiscard]] std::unique_ptr<PathBounceSetupStage>
make_path_bounce_setup_stage(SceneTraversalStagePlan plan, bool has_subsurface,
                             bool ambient_occlusion_bounce_approximation);
[[nodiscard]] std::unique_ptr<PathBounceRandomStage>
make_path_bounce_random_stage();
[[nodiscard]] std::unique_ptr<ClosestEventStage>
make_closest_event_stage(bool analytic_light_endpoints,
    ScenePrimitiveStagePlan primitive_plan,
    bool ambient_occlusion_bounce_approximation);
[[nodiscard]] std::unique_ptr<ForwardLightStage> make_forward_light_stage();
[[nodiscard]] std::unique_ptr<PathVolumeSegmentStage>
make_path_volume_segment_stage(const PathKernelConfig &config);
[[nodiscard]] std::unique_ptr<BackgroundEventStage>
make_background_event_stage(bool ambient_occlusion_bounce_approximation);
[[nodiscard]] std::unique_ptr<SurfaceGeometryStage>
make_surface_geometry_stage(ScenePrimitiveStagePlan plan);
class SceneTraversalComponent;

struct SurfaceShadingStageOptions {
    std::shared_ptr<const SurfacePopulationComponent> population;
    std::shared_ptr<const SceneTraversalComponent> traversal;
    bool may_have_emission{true};
    bool may_have_holdout{true};
};

[[nodiscard]] std::unique_ptr<SurfaceShadingStage>
make_surface_shading_stage(SurfaceShadingStageOptions options = {});
struct DirectLightingStages {
    std::vector<std::unique_ptr<DirectLightingComponent>> components;
    std::unique_ptr<DirectLightTransportStage> transport;
};

[[nodiscard]] DirectLightingStages make_direct_lighting_stages(
    DirectLightingStagePlan plan, const PathKernelConfig &config,
    const std::shared_ptr<const DirectLightTraceRecorder> &trace);

[[nodiscard]] std::unique_ptr<DirectLightingComponent>
make_environment_lighting_component(
    std::shared_ptr<const DirectLightTraceRecorder> trace);
[[nodiscard]] std::unique_ptr<DirectLightingComponent>
make_emissive_mesh_lighting_component(
    std::shared_ptr<const DirectLightTraceRecorder> trace);
[[nodiscard]] std::unique_ptr<DirectLightingComponent>
make_analytic_lighting_component(
    std::shared_ptr<const DirectLightTraceRecorder> trace);
[[nodiscard]] std::unique_ptr<DirectLightTransportStage>
make_direct_light_transport_stage(
    std::shared_ptr<const DirectLightTraceRecorder> trace,
    DirectLightTaskEvaluator evaluator,
    bool path_trace_enabled);
[[nodiscard]] std::unique_ptr<SurfaceScatterStage> make_surface_scatter_stage();
[[nodiscard]] std::unique_ptr<SubsurfaceTransportStage>
make_subsurface_transport_stage();

} // namespace psycles::render::detail
