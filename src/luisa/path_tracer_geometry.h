#pragma once

#include "../render/lights/lighting.h"

#include <variant>
#include <optional>
#include <functional>

namespace psycles::luisa_backend::detail {

class ShadowIntersectionBatchStorage;

using IntersectShadowCallable = Callable<ShadowIntersectionSummaryCall(
    luisa::compute::Ray,
    // Exact Cycles source (object, primitive) identity.
    luisa::uint, luisa::uint,
    // Exact Cycles light (object, primitive) identity.
    luisa::uint, luisa::uint,
    // Last consumed hardware triangle (instance, primitive) on this ray.
    luisa::uint2,
    // Remaining transparent-bounce budget.
    luisa::uint,
    // Invocation-owned SoA slot computed by the enclosing kernel.
    luisa::uint,
    // Runtime SoA capacity; a value, never a shader specialization constant.
    luisa::uint)>;

using LocalShadowIntersectionCallable =
    Callable<ShadowIntersectionBatchCall(
        luisa::compute::Ray, luisa::uint, luisa::uint, luisa::uint,
        luisa::uint, luisa::uint2, luisa::uint)>;

using ResumeShadowSummaryCallable = Callable<luisa::uint4(
    luisa::compute::Ray, luisa::uint, luisa::uint, luisa::uint, luisa::uint,
    luisa::uint2, luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint, luisa::uint)>;
using LocalShadowPrefixCallable = Callable<luisa::uint(
    luisa::compute::Ray, luisa::uint, luisa::uint, luisa::uint, luisa::uint,
    luisa::uint2, luisa::uint, luisa::uint, ShadowIntersectionBatchCall &)>;
using ShadowCacheWait = std::function<void(Expr<luisa::uint>)>;

// Host-side selection of the bounded traversal storage. Both paths return a
// complete value before the caller may suspend; external invocation identity
// never crosses a coroutine edge. No storage-policy dispatch survives in DSL.
class ShadowIntersectionComponent {

private:
    std::shared_ptr<const ShadowIntersectionBatchStorage> _storage;
    std::variant<LocalShadowIntersectionCallable, IntersectShadowCallable>
        _intersect;
    std::optional<ResumeShadowSummaryCallable> _resume_summary;
    std::optional<LocalShadowPrefixCallable> _local_prefix;

public:
    explicit ShadowIntersectionComponent(
        LocalShadowIntersectionCallable intersect,
        std::optional<LocalShadowPrefixCallable> prefix = {}) noexcept;

    ShadowIntersectionComponent(
        std::shared_ptr<const ShadowIntersectionBatchStorage> storage,
        IntersectShadowCallable intersect,
        std::optional<ResumeShadowSummaryCallable> resume_summary = {}) noexcept;

    [[nodiscard]] Var<ShadowIntersectionBatchCall> collect(
        Var<luisa::compute::Ray> shadow_ray,
        Expr<std::uint32_t> source_object,
        Expr<std::uint32_t> source_primitive,
        Expr<std::uint32_t> light_object,
        Expr<std::uint32_t> light_primitive,
        Expr<luisa::uint2> previous_triangle,
        Expr<std::uint32_t> transparent_maximum,
        Expr<std::uint32_t> storage_capacity,
        Expr<std::uint32_t> storage_block_size) const noexcept;

    [[nodiscard]] bool has_summary_callable() const noexcept {
        return _storage != nullptr;
    }

    [[nodiscard]] const IntersectShadowCallable &
    summary_callable() const noexcept;
    [[nodiscard]] const ResumeShadowSummaryCallable &
    resume_summary_callable() const noexcept { return _resume_summary.value(); }
    [[nodiscard]] const LocalShadowPrefixCallable &
    local_prefix_callable() const noexcept { return _local_prefix.value(); }
    [[nodiscard]] Var<ShadowIntersectionBatchCall> collect_paged(
        const Var<luisa::compute::Ray> &ray, Expr<luisa::uint> source_object,
        Expr<luisa::uint> source_primitive, Expr<luisa::uint> light_object,
        Expr<luisa::uint> light_primitive, Expr<luisa::uint2> previous_triangle, Expr<luisa::uint> remaining,
        const ShadowCacheWait &wait_geometry) const noexcept;
};

using EvaluateShadowSurfaceCallable =
    Callable<ShadowSurfaceEvaluationCall(
        luisa::compute::Ray,
        ShadowIntersectionCall,
        float,
        float,
        ShadowShaderContextCall,
        RenderKernelParameters)>;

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
    Var<luisa::compute::Ray>, Float, Float, UInt, UInt, UInt, UInt, UInt, UInt, UInt,
    Float3, Var<ShadowShaderContextCall>, Var<RenderKernelParameters>)>;
inline constexpr unsigned shadow_skip_caustic = 2u;
[[nodiscard]] UInt shadow_skip_mask(const std::shared_ptr<const LuisaSceneData> &photons,
                                     UInt skipped, UInt object, UInt light_object) noexcept;

[[nodiscard]] ShadowTraceEmitter make_fused_shadow_trace_emitter(
    std::shared_ptr<const ShadowIntersectionComponent> intersection,
    EvaluateShadowSurfaceCallable evaluate_shadow_surface, bool enable_vt,
    ShadowCacheWait wait_geometry = {}, ShadowCacheWait wait_texture = {},
    std::shared_ptr<const LuisaSceneData> photons = {}) noexcept;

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
    const std::shared_ptr<LuisaSceneData> &scene,
    std::shared_ptr<const ShadowIntersectionBatchStorage> storage = {},
    std::uint32_t max_transparent_bounces = ~0u,
    bool enable_ooc_accel_cache = false) noexcept;

[[nodiscard]] ShadowTraceCallables make_shadow_trace_callables(
    const std::shared_ptr<LuisaSceneData> &scene,
    const SafeNormalizeCallable &safe_normalize,
    std::shared_ptr<const ShadowIntersectionBatchStorage> storage = {},
    bool enable_vt = false,
    bool enable_ooc_accel_cache = false) noexcept;

}// namespace psycles::luisa_backend::detail
