#pragma once

#include "../../../world/scene_data.h"
#include "../../../schedule/memory/ooc/instance_partition_cache.h"
#include "../../../shaders/lobes/bsdf.h"

#include <psycles/render/shaders/context/shader.h>

#include <memory>

namespace psycles::render::detail {

struct SurfacePopulationContext {
    Expr<std::uint32_t> surface_tag;
    const SurfacePoint &point;
    const SurfacePopulationQuery &query;
    Expr<std::uint32_t> packed_surface_shader;
    Expr<std::uint32_t> source_object_index;
    Expr<std::uint32_t> source_primitive_index;
    Expr<std::uint32_t> primitive_type;
    Expr<luisa::float3> ray_origin;
    Expr<float> ray_position_differential;
    Expr<float> ray_direction_differential;
    Expr<std::uint32_t> path_flags;
    Expr<std::uint32_t> portal_depth = 0u;
    Expr<std::uint32_t> diffusion_table = 0u;
    Expr<std::uint32_t> sample_index;
    Expr<std::uint32_t> rng_hash;
    Expr<std::uint32_t> rng_offset;
    const Var<RenderKernelParameters> &parameters;
    CameraProjection camera_projection;
    std::shared_ptr<const shaders::AmbientOcclusionServices> ambient_occlusion;
    std::optional<Expr<std::uint32_t>> source_shader_flags{};
    std::optional<Expr<std::uint32_t>> source_object_flags{};
    bool may_filter_glossy{true};
    bool record_sms_eligibility{false};
    UInt *vt_miss_page{nullptr};
    const SpectrumInstance *spectrum{nullptr};
    std::optional<SampledWavelengths> wavelengths{};
    const PartitionHitPayload *partition_hit{nullptr};
};

// Host/JIT object whose device-local storage is populated exactly once for a
// path hit. Every method consumes retained native closures without replaying
// the material graph.
struct SurfaceState {
    const shaders::KernelGlobals &kernel_globals;
    shaders::ShaderData &shader_data;
    shaders::closure::ClosureTypeMask closure_types;
};

struct UpperHemisphereGuard {
    luisa::compute::Bool valid{false};
    luisa::compute::Float3 normal{luisa::compute::make_float3(0.0f)};
};

class PopulatedSurfaceShader {

  public:
    virtual ~PopulatedSurfaceShader() noexcept = default;

    [[nodiscard]] virtual std::optional<SurfaceState>
    native_surface_state() const noexcept { return std::nullopt; }

    [[nodiscard]] virtual Expr<std::uint32_t>
    native_shader_data_flags() const noexcept {
      return Expr<std::uint32_t>{0u};
    }

    [[nodiscard]] virtual Bool has_sms_eligible_closure() const noexcept {
      return Bool{false};
    }

    [[nodiscard]] virtual UpperHemisphereGuard
    opaque_upper_hemisphere() const noexcept {
      return {};
    }

    [[nodiscard]] virtual Expr<std::uint32_t>
    closure_count() const noexcept = 0;
    [[nodiscard]] virtual SurfacePreparation preparation() const noexcept = 0;
    [[nodiscard]] virtual SurfaceEvaluation evaluate_light(
        Expr<luisa::float3> outgoing,
        const SurfaceLightQuery &query) const noexcept = 0;
    [[nodiscard]] virtual SurfaceClosureTrace closure_trace(
        Expr<std::uint32_t> requested_index,
        const SurfaceQuery &query) const noexcept = 0;
    [[nodiscard]] virtual SurfaceSample sample(
        Expr<float> u_lobe,
        Expr<luisa::float2> u_direction,
        const SurfaceQuery &query) const noexcept = 0;
    [[nodiscard]] virtual SurfaceSampleTrace sample_trace(
        Expr<float> u_lobe,
        Expr<luisa::float2> u_direction,
        const SurfaceQuery &query) const noexcept = 0;
};

class SurfacePopulationComponent {

  public:
    virtual ~SurfacePopulationComponent() noexcept = default;

    [[nodiscard]] virtual std::shared_ptr<PopulatedSurfaceShader> populate(
        const SurfacePopulationContext &context) const noexcept = 0;
};

struct SurfaceCallables {
    std::shared_ptr<const SurfacePopulationComponent> population;
};

[[nodiscard]] SurfaceCallables make_surface_callables(
    const std::shared_ptr<SceneData> &scene) noexcept;

}// namespace psycles::render::detail
