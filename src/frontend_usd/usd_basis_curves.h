#pragma once

#include <psycles/contract/scene.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace psycles::frontend_usd::basis_curves {

using contract::CurveBasis;
using contract::CurveShape;

[[nodiscard]] inline CurveShape shape(CurveBasis basis, bool oriented) noexcept {
    if (oriented) { return CurveShape::ribbon; }
    return basis == CurveBasis::linear ? CurveShape::thick_linear : CurveShape::thick;
}

struct Layout {
    CurveBasis basis{};
    std::size_t varying{};
    bool periodic{};
    bool pinned{};

    [[nodiscard]] std::size_t minimum_points() const noexcept {
        if (pinned) { return 2u; }
        if (periodic) { return 3u; }
        return contract::curve_uses_four_controls(basis) ? 4u : 2u;
    }

    // One varying sample per segment boundary. A periodic seam has a
    // single authored sample, shared by both ends of the expanded strand.
    [[nodiscard]] std::size_t varying_count(std::size_t n) const noexcept {
        if (pinned || basis == CurveBasis::linear) { return n; }
        if (periodic) { return basis == CurveBasis::bezier_spans ? n / 3u : n; }
        if (basis == CurveBasis::bezier_spans) { return n < 4u ? 0u : (n - 1u) / 3u + 1u; }
        // A three-control vstep=1 entry emits no segment, but still
        // consumes a knot. Do not shift the next strand.
        return n > 2u ? n - 2u : 0u;
    }

    [[nodiscard]] std::size_t key_count(std::size_t n) const noexcept {
        if (n < minimum_points()) { return 0u; }
        if (basis == CurveBasis::bezier_spans) { return 4u * ((periodic ? n : n - 1u) / 3u); }
        if (pinned) { return n + 2u; }
        if (!periodic) { return n; }
        return n + (basis == CurveBasis::linear ? 1u : 3u);
    }

    // Emit source vertex and source knot together. Every channel must
    // follow the same expansion. Never advance a source cursor for a
    // closing copy or for a shared handle in the renderer representation.
    template<typename F>
    void visit_keys(std::size_t n, F emit) const {
        if (n < minimum_points()) { return; }
        if (basis == CurveBasis::bezier_spans) {
            // Store the span's two visible endpoints in the middle slots.
            for (std::size_t i = 0; i + 2u < n; i += 3u) {
                const auto first = i / 3u;
                const auto next = i + 3u == n ? 0u : first + 1u;
                emit(i + 1u, first);
                emit(i, first);
                emit(i + 3u == n ? 0u : i + 3u, next);
                emit(i + 2u, next);
            }
        } else if (basis == CurveBasis::linear) {
            for (std::size_t i = 0; i < n; ++i) { emit(i, i); }
            if (periodic) { emit(0u, 0u); }
        } else if (pinned) {
            // A pinned strand has n-1 spans, hence n varying samples. Clamp
            // primvar handles to the endpoint data, including zero widths.
            emit(0u, 0u);
            for (std::size_t i = 0; i < n; ++i) { emit(i, i); }
            emit(n - 1u, n - 1u);
        } else if (periodic) {
            // Span 0 uses vertices [0,1,2,3] and knots [0,1].
            emit(0u, n - 1u);
            for (std::size_t i = 1u; i < n; ++i) { emit(i, i - 1u); }
            emit(0u, n - 1u);
            emit(1u, 0u);
            emit(2u, 1u);
        } else {
            for (std::size_t i = 0u; i < n; ++i) {
                emit(i, i == 0u ? 0u : std::min(i - 1u, n - 3u));
            }
        }
    }

    // UsdGeomBasisCurves defines a phantom position on each end as
    // 2*endpoint-neighbor. Only the XYZ handles are extrapolated. Working
    // in double avoids overflowing the intermediate multiply for large CVs.
    [[nodiscard]] bool finish_strand(contract::CurveGeometryDesc &curve) const noexcept {
        if (!pinned) { return true; }
        const auto extend = [](auto &dst, const auto &end, const auto &neighbor) {
            dst.x = static_cast<float>(2.0 * end.x - neighbor.x);
            dst.y = static_cast<float>(2.0 * end.y - neighbor.y);
            dst.z = static_cast<float>(2.0 * end.z - neighbor.z);
            return std::isfinite(dst.x) && std::isfinite(dst.y) && std::isfinite(dst.z);
        };
        auto &keys = curve.keys;
        const auto first = curve.curve_first_key.back();
        const auto last = keys.size() - 1u;
        return extend(keys[first], keys[first + 1u], keys[first + 2u]) &&
               extend(keys[last], keys[last - 1u], keys[last - 2u]);
    }
};

template<typename Counts>
[[nodiscard]] std::optional<Layout> layout(
    std::string_view type, std::string_view basis, std::string_view wrap,
    const Counts &counts, std::size_t points) noexcept {
    if ((wrap != "nonperiodic" && wrap != "periodic" && wrap != "pinned") ||
        counts.empty() || points == 0u) {
        return {};
    }
    Layout result;
    result.periodic = wrap == "periodic";
    if (type == "linear") {
        result.basis = CurveBasis::linear;
    } else if (type != "cubic") {
        return {};
    } else if (basis == "bezier") {
        result.basis = CurveBasis::bezier_spans;
    } else if (basis == "bspline") {
        result.basis = CurveBasis::bspline;
    } else if (basis == "catmullRom") {
        result.basis = CurveBasis::catmull_rom_nonperiodic;
    } else {
        return {};
    }
    // For linear and Bezier curves pinned has nonperiodic topology.
    result.pinned = wrap == "pinned" && type == "cubic" && basis != "bezier";
    for (const auto count : counts) {
        if (count < 0 || static_cast<std::uint64_t>(count) > points) { return {}; }
        const auto n = static_cast<std::size_t>(count);
        if (result.basis == CurveBasis::bezier_spans && n >= result.minimum_points() &&
            (result.periodic ? n : n - 1u) % 3u != 0u) {
            return {};
        }
        if (result.key_count(n) > std::numeric_limits<std::uint32_t>::max()) { return {}; }
        result.varying += result.varying_count(n);
        points -= n;
    }
    if (points != 0u) { return {}; }
    return result;
}

} // namespace psycles::frontend_usd::basis_curves
