#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include <luisa/dsl/rtx/ray.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>

namespace psycles::luisa_backend::detail {

inline constexpr std::uint32_t curve_subdivision_level_mask = 0x0fu;
inline constexpr std::uint32_t curve_basis_bspline_flag = 1u << 4u;

struct CurveNormalKeys {
    luisa::compute::Float4 before;
    luisa::compute::Float4 begin;
    luisa::compute::Float4 end;
    luisa::compute::Float4 after;
};

struct CurveControlPoints {
    luisa::compute::Float4 before;
    luisa::compute::Float4 begin;
    luisa::compute::Float4 end;
    luisa::compute::Float4 after;
    std::optional<CurveNormalKeys> orientation{};
};

struct CurveRibbonIntersection {
    luisa::compute::Bool valid;
    luisa::compute::Float distance;
    luisa::compute::Float u;
    luisa::compute::Float v;
};

// Only constructed by traversal while recording a profiling kernel. Shading
// re-evaluations of committed curves must not count as candidate tests.
struct CurveRibbonProbe {
    enum Domain : std::uint32_t { main, shadow, ao, domain_count };
    enum Field : std::uint32_t {
        excluded, calls, hits, intervals, quads, radius_rejects,
        proxy_probe, outside_interval, field_count
    };
    static constexpr std::uint32_t shards = 256u;
    static constexpr std::uint32_t field_words = shards + 1u;
    static constexpr std::uint32_t domain_words = field_count * field_words;
    static constexpr std::uint32_t word_count = domain_count * domain_words;
    // The audit appends to a separate buffer. Its control words are
    // allocated after the profile counters only when the audit is enabled.
    static constexpr std::uint32_t audit_capacity = 2300000u;
    static constexpr std::uint32_t audit_vectors = 7u;
    static constexpr std::uint32_t audit_stored = word_count;
    static constexpr std::uint32_t audit_overflow = word_count + 1u; // lo, hi
    static constexpr std::uint32_t audit_other = word_count + 3u; // lo, hi
    static constexpr std::uint32_t audit_interior = word_count + 5u; // lo, hi per domain
    static constexpr std::uint32_t audit_word_count = audit_interior + 2u * domain_count;

    const luisa::compute::Buffer<luisa::uint> &words;
    Domain domain;
    luisa::compute::UInt shard;
    luisa::compute::Bool sampled;
    const luisa::compute::Buffer<luisa::uint4> *audit{};
    std::optional<luisa::compute::UInt2> audit_ids{};

    void add(Field field, luisa::compute::Expr<luisa::uint> amount) const noexcept;
};

// Host-stage polymorphism emits a typed Luisa AST. The shader sees neither a
// virtual call nor a weakly typed parameter block: each operation below is
// expanded while the kernel is being constructed.
class CurveRibbonComponent {

public:
    virtual ~CurveRibbonComponent() noexcept = default;

    [[nodiscard]] virtual luisa::compute::Float4 evaluate(
        const CurveControlPoints &curve,
        luisa::compute::Expr<float> u,
        luisa::compute::Expr<bool> is_bspline = false) const noexcept = 0;

    [[nodiscard]] virtual luisa::compute::Float4 derivative(
        const CurveControlPoints &curve,
        luisa::compute::Expr<float> u,
        luisa::compute::Expr<bool> is_bspline = false) const noexcept = 0;

    [[nodiscard]] virtual CurveRibbonIntersection intersect(
        const luisa::compute::Var<luisa::compute::Ray> &object_ray,
        const CurveControlPoints &curve,
        luisa::compute::Expr<std::uint32_t> subdivision_level,
        const CurveRibbonProbe *probe = nullptr)
        const noexcept = 0;
};

[[nodiscard]] std::shared_ptr<const CurveRibbonComponent>
make_curve_ribbon_component();

}// namespace psycles::luisa_backend::detail
