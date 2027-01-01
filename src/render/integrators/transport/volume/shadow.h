#pragma once

#include "../direct/task.h"
#include "../../../schedule/builder.h"

#include <memory>

namespace psycles::render::detail {

// Visibility of a segment starting at an arbitrary light-side vertex.
// In an explicit outgoing-side medium, the forward light path owns the
// medium state. Pass it in/out with a forward ray and query the end medium.
// Closed-stack mode instead queries the origin of the reverse connection.
struct CausticTaskCall;
// At a volume photon, identify a common enclosing region independently
// of the order in which eye and light rays crossed its boundaries.
[[nodiscard]] UInt2 photon_medium_key(const SceneData &scene, const VolumeStack &stack) noexcept;
[[nodiscard]] SampledSpectrum photon_volume_transmittance(
    const PathKernelConfig &config, const Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters, Var<luisa::compute::Ray> ray,
    UInt source_instance, UInt source_primitive, UInt segment,
    UInt2 *medium = nullptr,
    VolumeStack *forward_stack = nullptr) noexcept;

// Integrate the light segment while the path still owns its incoming volume
// stack. The surface shader and the shadow queue must never mutate this stack.
[[nodiscard]] SurfaceVolumeShadowSource make_surface_volume_shadow_source(
    const SurfaceGeometryContext &surface,
    Expr<luisa::float3> shadow_direction) noexcept;

[[nodiscard]] SampledSpectrum surface_volume_transmittance(
    const SurfaceGeometryContext &surface,
    Var<luisa::compute::Ray> shadow_ray) noexcept;

// Evaluate surface shadow volume transmittance inside INTERSECT_SHADOW using
// the unmodified incoming path volume stack and the pre-scatter DirectLightTaskCall
// snapshot so SHADE_SURFACE remains free of ray-tracing requirements.
[[nodiscard]] SampledSpectrum deferred_surface_volume_transmittance(
    const PathSampleContext &sample,
    const Var<DirectLightTaskCall> &task,
    const DirectLightSpectrumExtension *spectral,
    const SurfaceVolumeShadowSource &source,
    UInt pre_scatter_path_flags,
    Var<luisa::compute::Ray> shadow_ray) noexcept;

// Host-stage shadow-volume transport. Surface transparency remains the
// responsibility of TraceShadowCallable; this component independently walks
// the same ordered boundary intervals, updates a shadow-visible stack, and
// selects Cycles' analytic or residual-ratio estimator per interval.
class VolumeShadowComponent {

  public:
    virtual ~VolumeShadowComponent() noexcept =
        default;

    [[nodiscard]] virtual Float3
    emit(const PathSampleContext &sample,
         const VolumeStack &path_stack,
         Var<luisa::compute::Ray> shadow_ray,
         UInt light_instance,
         UInt light_primitive) const noexcept = 0;

    [[nodiscard]] virtual Float4
    emit_spectral(
         const PathSampleContext &sample,
         const VolumeStack &path_stack,
         Var<luisa::compute::Ray> shadow_ray,
         UInt light_instance,
         UInt light_primitive) const noexcept = 0;
};

[[nodiscard]]
std::unique_ptr<VolumeShadowComponent>
make_volume_shadow_component(
    const PathKernelConfig &config);

}// namespace psycles::render::detail
