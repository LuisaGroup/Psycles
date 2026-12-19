#pragma once

#include "path_kernel_builder.h"

#include <memory>

namespace psycles::luisa_backend::detail {

// Visibility of a segment starting at an arbitrary light-side vertex.
// The caller supplies a point just inside the medium used by the segment.
struct CausticTaskCall;
// At a volume photon, identify a common enclosing region independently
// of the order in which eye and light rays crossed its boundaries.
[[nodiscard]] UInt2 photon_medium_key(const LuisaSceneData &scene, const VolumeStack &stack) noexcept;
[[nodiscard]] SampledSpectrum photon_volume_transmittance(
    const PathKernelConfig &config, const Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters, Var<luisa::compute::Ray> ray,
    UInt source_instance, UInt source_primitive, UInt segment,
    UInt2 *origin_medium = nullptr) noexcept;

// Integrate the light segment while the path still owns its incoming volume
// stack. The surface shader and the shadow queue must never mutate this stack.
[[nodiscard]] SampledSpectrum surface_volume_transmittance(
    const SurfaceGeometryContext &surface,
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

}// namespace psycles::luisa_backend::detail
