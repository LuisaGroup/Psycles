// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/scene.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string_view>
#include <vector>

namespace psycles::luisa_backend::detail::density_bounds {

namespace nt = compiler::node_type;
using contract::ShaderGraph;
using contract::ShaderNode;

// A proof of a scalar, nonnegative product of constants and at most one
// deterministic, linearly interpolated density field. Reject other graphs.
struct Term {
    float scale;
    bool field;
};

inline bool property(const ShaderNode &n, std::string_view key, std::string_view expected) {
    const auto it = n.properties.find(key);
    if (it == n.properties.end()) { return false; }
    const auto *value = std::get_if<std::string>(&it->second.value);
    return value && *value == expected;
}

inline std::optional<Term> term(const ShaderGraph &g, const ShaderNode &n,
                                std::string_view key, unsigned depth = 0u) {
    if (depth > 16u) { return {}; }
    const auto it = n.inputs.find(key);
    if (it == n.inputs.end()) { return {}; }
    const auto &binding = it->second;
    if (!binding.source) {
        if (!binding.value) { return {}; }
        const auto &value = binding.value->value;
        float x = 0.f;
        if (const auto *scalar = std::get_if<float>(&value)) {
            x = *scalar;
        } else if (const auto *v = std::get_if<Vec3f>(&value)) {
            if (v->x != v->y || v->x != v->z) { return {}; }
            x = v->x;
        } else { return {}; }
        if (!std::isfinite(x) || x < 0.f) { return {}; }
        return Term{x, false};
    }
    const auto *src = g.find(binding.source->node);
    if (!src) { return {}; }
    const auto &socket = binding.source->socket;
    if (src->type == nt::attribute && socket == "Fac" &&
        property(*src, "Attribute", "density")) {
        const auto p = src->properties.find("Stochastic");
        if (p == src->properties.end()) { return {}; }
        const auto *stochastic = std::get_if<bool>(&p->second.value);
        if (!stochastic || *stochastic) { return {}; }
        return Term{1.f, true};
    }
    if (src->type == nt::scalar_to_color && socket == "Color") {
        return term(g, *src, "Value", depth + 1u);
    }
    if (src->type == nt::color_to_vector && socket == "Vector") {
        return term(g, *src, "Color", depth + 1u);
    }
    const bool multiply = src->type == nt::math && socket == "Value" &&
                          property(*src, "Operation", "MULTIPLY");
    if (!multiply) {
        if (src->type != nt::mix_color || socket != "Color" ||
            !property(*src, "BlendMode", "MULTIPLY")) { return {}; }
        const auto f = term(g, *src, "Factor", depth + 1u);
        if (!f || f->field || f->scale != 1.f) { return {}; }
    }
    const auto a = term(g, *src, "A", depth + 1u);
    const auto b = term(g, *src, "B", depth + 1u);
    if (!a || !b || (a->field && b->field)) { return {}; }
    const auto scale = a->scale * b->scale;
    if (!std::isfinite(scale)) { return {}; }
    return Term{scale, a->field || b->field};
}

inline std::optional<Term> extinction(const contract::MaterialDesc &material) {
    if (material.volume_interpolation != contract::VolumeInterpolation::linear) { return {}; }
    const auto &g = material.shader;
    const auto &root = g.root(contract::ShaderDomain::volume);
    if (!root) { return {}; }
    const auto *n = g.find(root->node);
    if (!n || n->type != nt::volume_coefficients || root->socket != "Volume") { return {}; }
    // Emission tied to absorption has no support outside extinction. A
    // separately authored emission field needs its own proposal and bounds.
    if (n->properties.contains("EmissionModel") &&
        !property(*n, "EmissionModel", "COEFFICIENTS") &&
        !property(*n, "EmissionModel", "PEAK_BLACKBODY")) { return {}; }
    if (n->inputs.contains("EmissionCoefficients")) {
        const auto e = term(g, *n, "EmissionCoefficients");
        if (!e || e->scale != 0.f) { return {}; }
    }
    const auto s = term(g, *n, "ScatterCoefficients");
    const auto a = term(g, *n, "AbsorptionCoefficients");
    if (!s || !a || (s->field != a->field && s->scale != 0.f && a->scale != 0.f)) {
        return {};
    }
    const float scale = s->scale + a->scale;
    if (!std::isfinite(scale) || !(scale > 0.f)) { return {}; }
    return Term{scale, s->scale > 0.f ? s->field : a->field};
}

struct Range {
    std::uint32_t start = 0u;
    std::uint32_t end = 0u;
};

// A sample at normalized p reads floor(p*N-.5) and the following voxel.
// Pad both interval ends for arithmetic in the grid and traversal transforms.
// Coordinates outside the field contribute zero. No finite set of point
// probes can prove a bound for a thin feature between the probe locations.
inline std::vector<Range> support(double lower, double upper, double lo, double hi,
                                  std::uint32_t dim, std::uint32_t res) {
    if (!(upper > lower && hi > lo && dim && res)) { return {}; }
    const double cell = (upper - lower) / res;
    const double margin = cell * 0.01 +
        32.0 * std::numeric_limits<float>::epsilon() *
            std::max({std::abs(lower), std::abs(upper), std::abs(lo), std::abs(hi)});
    const auto coord = [&](double v) { return (v - lo) * dim / (hi - lo) - 0.5; };
    std::vector<Range> result(res);
    for (std::uint32_t i = 0; i < res; ++i) {
        const auto a = lower + i * cell - margin;
        const auto b = lower + (i + 1u) * cell + margin;
        if (b < lo || a > hi) { continue; }
        const auto u = std::clamp(std::floor(coord(a)), 0.0, double(dim - 1u));
        const auto v = std::clamp(std::floor(coord(b)) + 2.0, 1.0, double(dim));
        result[i] = {static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v)};
    }
    return result;
}

inline std::vector<float> majorants(const contract::TriangleMeshDesc &geometry,
                                    const contract::MaterialDesc &material,
                                    Vec3f lower, Vec3f upper, std::uint32_t res) {
    const auto k = extinction(material);
    if (!k || !res || res > 512u) { return {}; }
    const auto size = static_cast<std::size_t>(res) * res * res;
    constexpr float round_up = 1.f + 64.f * std::numeric_limits<float>::epsilon();
    if (!k->field) {
        if (res != 1u) { return {}; }
        return {k->scale * round_up};
    }
    const contract::VolumeGridDesc *g = nullptr;
    for (const auto &grid : geometry.volume_grids) {
        if (grid.name != "density") { continue; }
        if (g) { return {}; }
        g = &grid;
    }
    if (!g || g->channels != 1u) { return {}; }
    if (g->format == contract::VolumeGridFormat::procedural_cloud) {
        return std::vector<float>(size, k->scale * round_up);
    }
    if (g->format != contract::VolumeGridFormat::dense_float32 || g->payload.size() < 16u) {
        return {};
    }
    std::array<std::uint32_t, 4> dims{};
    std::memcpy(dims.data(), g->payload.data(), 16u);
    const auto [nx, ny, nz, nc] = dims;
    const auto count = (g->payload.size() - 16u) / sizeof(float);
    if (nc != 1u || !nx || !ny || !nz || count > UINT32_MAX ||
        std::uint64_t(nx) * ny > count || std::uint64_t(nx) * ny * nz != count ||
        16u + count * sizeof(float) != g->payload.size()) { return {}; }
    const auto &lo = g->bounds_min;
    const auto &hi = g->bounds_max;
    const auto xs = support(lower.x, upper.x, lo.x, hi.x, nx, res);
    const auto ys = support(lower.y, upper.y, lo.y, hi.y, ny, res);
    const auto zs = support(lower.z, upper.z, lo.z, hi.z, nz, res);
    if (xs.empty() || ys.empty() || zs.empty()) { return {}; }
    const auto *data = g->payload.data() + 16u;
    std::vector<float> result(size, 0.f);

    // Track exactly which source voxels belong to at least one non-empty
    // output support interval. Voxels outside this union are never inspected
    // by the original nested loops and must not trigger validation failures.
    std::vector<std::uint8_t> active_x(nx, 0u), active_y(ny, 0u), active_z(nz, 0u);
    const auto mark_active = [](const std::vector<Range> &ranges,
                                std::vector<std::uint8_t> &active) {
        for (const auto &r : ranges) {
            for (auto i = r.start; i < r.end; ++i) { active[i] = 1u; }
        }
    };
    mark_active(xs, active_x);
    mark_active(ys, active_y);
    mark_active(zs, active_z);

    for (std::uint32_t iz = 0; iz < nz; ++iz) {
        if (!active_z[iz]) { continue; }
        for (std::uint32_t iy = 0; iy < ny; ++iy) {
            if (!active_y[iy]) { continue; }
            const auto row = (static_cast<std::size_t>(iz) * ny + iy) * nx;
            for (std::uint32_t ix = 0; ix < nx; ++ix) {
                if (!active_x[ix]) { continue; }
                float value;
                std::memcpy(&value, data + (row + ix) * sizeof(float), sizeof(float));
                if (!(value >= 0.f) || !std::isfinite(value)) { return {}; }
            }
        }
    }

    // Separable sliding-window maxima: X -> Y -> Z. Because every visited
    // source voxel is finite and >= 0, a 0.f initial accumulator is exact.
    // Only entries indexed by non-empty ranges are populated/consumed; all
    // other entries remain 0 and are never read by the following passes.
    const auto mx_index = [ny, res](std::uint32_t iz, std::uint32_t iy, std::uint32_t x) {
        return (static_cast<std::size_t>(iz) * ny + iy) * res + x;
    };
    const auto mxy_index = [res](std::uint32_t iz, std::uint32_t y, std::uint32_t x) {
        return (static_cast<std::size_t>(iz) * res + y) * res + x;
    };
    std::vector<float> max_x(static_cast<std::size_t>(nz) * ny * res, 0.f);
    for (std::uint32_t iz = 0; iz < nz; ++iz) {
        if (!active_z[iz]) { continue; }
        for (std::uint32_t iy = 0; iy < ny; ++iy) {
            if (!active_y[iy]) { continue; }
            const auto row = (static_cast<std::size_t>(iz) * ny + iy) * nx;
            for (std::uint32_t x = 0; x < res; ++x) {
                const auto [x0, x1] = xs[x];
                if (x0 == x1) { continue; }
                float high = 0.f;
                for (auto ix = x0; ix < x1; ++ix) {
                    float value;
                    std::memcpy(&value, data + (row + ix) * sizeof(float), sizeof(float));
                    high = std::max(high, value);
                }
                max_x[mx_index(iz, iy, x)] = high;
            }
        }
    }

    std::vector<float> max_xy(static_cast<std::size_t>(nz) * res * res, 0.f);
    for (std::uint32_t iz = 0; iz < nz; ++iz) {
        if (!active_z[iz]) { continue; }
        for (std::uint32_t y = 0; y < res; ++y) {
            const auto [y0, y1] = ys[y];
            if (y0 == y1) { continue; }
            for (std::uint32_t x = 0; x < res; ++x) {
                if (xs[x].start == xs[x].end) { continue; }
                float high = 0.f;
                for (auto iy = y0; iy < y1; ++iy) {
                    high = std::max(high, max_x[mx_index(iz, iy, x)]);
                }
                max_xy[mxy_index(iz, y, x)] = high;
            }
        }
    }

    for (std::uint32_t z = 0; z < res; ++z) {
        const auto [z0, z1] = zs[z];
        if (z0 == z1) { continue; }
        for (std::uint32_t y = 0; y < res; ++y) {
            if (ys[y].start == ys[y].end) { continue; }
            for (std::uint32_t x = 0; x < res; ++x) {
                if (xs[x].start == xs[x].end) { continue; }
                float high = 0.f;
                for (auto iz = z0; iz < z1; ++iz) {
                    high = std::max(high, max_xy[mxy_index(iz, y, x)]);
                }
                const float upper_bound = high * k->scale * round_up;
                if (!std::isfinite(upper_bound)) { return {}; }
                result[(static_cast<std::size_t>(z) * res + y) * res + x] = upper_bound;
            }
        }
    }
    return result;
}
} // namespace psycles::luisa_backend::detail::density_bounds
