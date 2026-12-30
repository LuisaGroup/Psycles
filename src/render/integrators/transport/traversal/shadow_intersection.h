#pragma once

#include "../../../shaders/context/shadow.h"
#include "../../../world/scene_data.h"

#include <optional>
#include <functional>

namespace psycles::render::detail {

using LocalShadowIntersectionCallable =
    Callable<ShadowIntersectionBatchCall(
        luisa::compute::Ray, luisa::uint, luisa::uint, luisa::uint,
        luisa::uint, luisa::uint2, luisa::uint)>;

using LocalShadowPrefixCallable = Callable<luisa::uint(
    luisa::compute::Ray, luisa::uint, luisa::uint, luisa::uint, luisa::uint,
    luisa::uint2, luisa::uint, luisa::uint, ShadowIntersectionBatchCall &)>;
using ShadowCacheWait = std::function<void(Expr<luisa::uint>)>;

// Every live intersection travels with the shadow coroutine, including a
// partial batch suspended while a geometry partition becomes resident.
class ShadowIntersectionComponent {

private:
    LocalShadowIntersectionCallable _intersect;
    std::optional<LocalShadowPrefixCallable> _local_prefix;
    bool _occlusion_only;

public:
    explicit ShadowIntersectionComponent(
        LocalShadowIntersectionCallable intersect,
        std::optional<LocalShadowPrefixCallable> prefix = {},
        bool occlusion_only = false) noexcept;
    // A successful query in this specialization can never return hit records.
    [[nodiscard]] bool occlusion_only() const noexcept { return _occlusion_only; }

    [[nodiscard]] Var<ShadowIntersectionBatchCall> collect(
        Var<luisa::compute::Ray> shadow_ray,
        Expr<std::uint32_t> source_object,
        Expr<std::uint32_t> source_primitive,
        Expr<std::uint32_t> light_object,
        Expr<std::uint32_t> light_primitive,
        Expr<luisa::uint2> previous_triangle,
        Expr<std::uint32_t> transparent_maximum) const noexcept;

    [[nodiscard]] const LocalShadowPrefixCallable &
    local_prefix_callable() const noexcept { return _local_prefix.value(); }
    [[nodiscard]] Var<ShadowIntersectionBatchCall> collect_paged(
        const Var<luisa::compute::Ray> &ray, Expr<luisa::uint> source_object,
        Expr<luisa::uint> source_primitive, Expr<luisa::uint> light_object,
        Expr<luisa::uint> light_primitive, Expr<luisa::uint2> previous_triangle, Expr<luisa::uint> remaining,
        const ShadowCacheWait &wait_geometry) const noexcept;
};

[[nodiscard]] UInt2 shadow_continuation_triangle(
    const Var<ShadowIntersectionCall> &hit) noexcept;

using TraceShadowCallable =
    Callable<ShadowTraceResultCall(
        luisa::compute::Ray,
        // Compact positional and angular ray differentials.
        float,
        float,
        // Exact Cycles source (object, primitive) identity.
        luisa::uint,
        luisa::uint,
        // Exact Cycles light (object, primitive) identity.
        luisa::uint,
        luisa::uint,
        luisa::uint,
        // Initial Cycles shadow_path.throughput (not just transparency).
        luisa::float3,
        ShadowShaderContextCall,
        RenderKernelParameters)>;

[[nodiscard]] Var<ShadowShaderContextCall> make_shadow_shader_context(
    const Var<ShaderEvaluationStateCall> &path, Expr<float> time,
    Expr<luisa::uint> sample, Expr<luisa::uint> rng_hash,
    Expr<luisa::uint> rng_offset,
    Expr<luisa::uint> volume_bounds_bounce = 0u) noexcept;

// Cycles integrate_transparent_shadow's per-surface state transition. A zero
// cumulative throughput terminates before committing throughput/RNG/bounce;
// the volume-boundary counter is updated by surface evaluation itself.
[[nodiscard]] Bool advance_shadow_surface_state(
    Var<ShadowShaderContextCall> &context, Float3 &throughput,
    const Var<ShadowSurfaceEvaluationCall> &surface) noexcept;

inline constexpr luisa::uint shadow_volume_bounds_max = 1024u;

using ShadowTraceEmitter = std::function<Var<ShadowTraceResultCall>(
    Var<luisa::compute::Ray>, Float, Float, UInt, UInt, UInt, UInt, UInt,
    Float3, Var<ShadowShaderContextCall>, Var<RenderKernelParameters>)>;
inline constexpr unsigned shadow_skip_caustic = 2u;
[[nodiscard]] UInt shadow_skip_mask(const std::shared_ptr<const SceneData> &photons,
                                     UInt skipped, UInt object, UInt light_object) noexcept;

[[nodiscard]] ShadowTraceEmitter make_fused_shadow_trace_emitter(
    std::shared_ptr<const ShadowIntersectionComponent> intersection,
    EvaluateShadowSurfaceCallable evaluate_shadow_surface, bool enable_vt,
    ShadowCacheWait wait_geometry = {}, ShadowCacheWait wait_texture = {},
    std::shared_ptr<const SceneData> photons = {}) noexcept;

[[nodiscard]] TraceShadowCallable make_fused_shadow_trace_callable(
    std::shared_ptr<const ShadowIntersectionComponent> intersection,
    EvaluateShadowSurfaceCallable evaluate_shadow_surface,
    bool enable_vt = false) noexcept;

struct ShadowTraceCallables {
    std::shared_ptr<const ShadowIntersectionComponent> intersect;
    EvaluateShadowSurfaceCallable shade_surface;
    TraceShadowCallable trace;
};

// Orders the bounded nearest-hit set at its first order-sensitive consumer.
// Traversal deliberately keeps the set unordered so its candidate loop never
// shifts complete intersection records.
void sort_shadow_intersection_batch(
    Var<ShadowIntersectionBatchCall> &batch) noexcept;

// INTERSECT_SHADOW owns traversal resources only. Its construction and tests
// must not instantiate the separate SHADE_SHADOW material program.
[[nodiscard]] std::shared_ptr<const ShadowIntersectionComponent>
make_shadow_intersection_component(
    const std::shared_ptr<SceneData> &scene,
    bool enable_ooc_accel_cache = false,
    std::uint32_t visibility_mask = shadow_visibility) noexcept;

[[nodiscard]] ShadowTraceCallables make_shadow_trace_callables(
    const std::shared_ptr<SceneData> &scene,
    bool enable_vt = false,
    bool enable_ooc_accel_cache = false,
    std::uint32_t visibility_mask = shadow_visibility) noexcept;

}// namespace psycles::render::detail
