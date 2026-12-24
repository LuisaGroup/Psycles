#include "curve_ribbon_component.h"

#include <cstdlib>
#include <limits>
#include <optional>
#include <string_view>

namespace psycles::luisa_backend::detail {

void CurveRibbonProbe::add(Field field, luisa::compute::Expr<luisa::uint> amount) const noexcept {
    const auto base = domain * domain_words + field * field_words;
    const auto old = words->atomic(base + shard).fetch_add(amount);
    // Carry out of a shard into the field's shared upper word. Even the
    // unsampled path only needs 32-bit atomics and no extra dispatches.
    $if(old > (std::numeric_limits<luisa::uint>::max() - amount)) {
        static_cast<void>(words->atomic(base + shards).fetch_add(1u));
    };
}

namespace {

using namespace luisa::compute;

// Record object space inputs, before the ray-space transform and without
// changing the candidate commit or filtering decisions. Only valid local
// hits reach this function, irrespective of the profile sampling mask.
void audit_ribbon_hit(const CurveRibbonProbe &probe, const Var<Ray> &ray,
                      const CurveControlPoints &keys, Expr<float> t,
                      Expr<bool> bspline) noexcept {
    using C = CurveRibbonProbe;
    const auto count64 = [&](luisa::uint lo) {
        const auto old = probe.words->atomic(lo).fetch_add(1u);
        $if(old == ~0u) {
            static_cast<void>(probe.words->atomic(lo + 1u).fetch_add(1u));
        };
    };
    $if(bspline) {
        // For high-resolution audits only, discharge hits strictly inside
        // even the unpadded Bernstein hull on the GPU. Shrink both sides by
        // a cancellation allowance. Export every uncertain case (including
        // nonfinite values) for the original double-precision CPU check.
        const auto *mode = std::getenv("PSYCLES_CURVE_AUDIT");
        Bool interior = false;
        if (mode && std::string_view{mode} == "guard") {
            const auto a = keys.before, b = keys.begin, c = keys.end, d = keys.after;
            const auto v0 = (a + 4.0f * b + c) * (1.0f / 6.0f);
            const auto v1 = (2.0f * b + c) * (1.0f / 3.0f);
            const auto v2 = (b + 2.0f * c) * (1.0f / 3.0f);
            const auto v3 = (b + 4.0f * c + d) * (1.0f / 6.0f);
            const auto lo = min(min(v0.xyz() - abs(v0.w), v1.xyz() - abs(v1.w)),
                                min(v2.xyz() - abs(v2.w), v3.xyz() - abs(v3.w)));
            const auto hi = max(max(v0.xyz() + abs(v0.w), v1.xyz() + abs(v1.w)),
                                max(v2.xyz() + abs(v2.w), v3.xyz() + abs(v3.w)));
            const auto scale = max(max(abs(a), abs(b)), max(abs(c), abs(d)));
            const auto origin = ray->origin();
            const auto offset = ray->direction() * t;
            const auto slack = (scale.xyz() + scale.w + abs(origin) + abs(offset)) *
                               (16.0f * std::numeric_limits<float>::epsilon()) +
                               std::numeric_limits<float>::min();
            const auto p = origin + offset;
            interior = all(p > lo + slack) & all(p < hi - slack) &
                       (t >= ray->t_min()) & (t <= ray->t_max());
        }
        $if(interior) {
            count64(C::audit_interior + 2u * static_cast<luisa::uint>(probe.domain));
        }
        $else {
            const auto slot = probe.words->atomic(C::audit_stored).fetch_add(1u);
            $if(slot < C::audit_capacity) {
                const auto base = slot * C::audit_vectors;
                const auto &records = *probe.audit;
                records->write(base, as<luisa::uint4>(make_float4(ray->origin(), ray->t_min())));
                records->write(base + 1u, as<luisa::uint4>(make_float4(ray->direction(), ray->t_max())));
                records->write(base + 2u, as<luisa::uint4>(keys.before));
                records->write(base + 3u, as<luisa::uint4>(keys.begin));
                records->write(base + 4u, as<luisa::uint4>(keys.end));
                records->write(base + 5u, as<luisa::uint4>(keys.after));
                records->write(base + 6u, make_uint4(as<luisa::uint>(t),
                    static_cast<luisa::uint>(probe.domain), probe.audit_ids->x, probe.audit_ids->y));
            }
            $else {
                // Keep the append cursor bounded even in very long dispatches.
                static_cast<void>(probe.words->atomic(C::audit_stored).fetch_sub(1u));
                count64(C::audit_overflow);
            };
        };
    }
    $else {
        count64(C::audit_other);
    };
}

struct QuadIntersection {
    Bool valid;
    Float distance;
    Float u;
    Float v;
};

class CyclesCurveRibbonComponent final : public CurveRibbonComponent {

private:
    [[nodiscard]] QuadIntersection intersect_quad(
        Expr<float> t_min,
        Expr<float> t_max,
        Expr<luisa::float3> lower_begin,
        Expr<luisa::float3> lower_end,
        Expr<luisa::float3> upper_end,
        Expr<luisa::float3> upper_begin) const noexcept {
        constexpr auto ray_direction =
            luisa::make_float3(0.0f, 0.0f, 1.0f);

        const auto opposite_edge = lower_end - upper_begin;
        const auto winding =
            dot(cross(upper_begin, opposite_edge), ray_direction);
        const auto reversed = winding > 0.0f;
        const auto v0 = select(lower_begin, upper_end, reversed);
        const auto v1 = select(lower_end, upper_begin, reversed);
        const auto v2 = select(upper_begin, lower_end, reversed);
        const auto edge0 = v2 - v0;
        const auto edge1 = v0 - v1;
        const auto edge_u = dot(cross(v0, edge0), ray_direction);
        const auto edge_v = dot(cross(v1, edge1), ray_direction);
        const auto normal = cross(edge1, edge0);
        const auto denominator = dot(normal, ray_direction);
        const auto inverse_denominator = 1.0f / denominator;
        const auto distance = dot(v0, normal) * inverse_denominator;
        auto u = edge_u * inverse_denominator;
        auto v = edge_v * inverse_denominator;
        u = select(u, 1.0f - u, reversed);
        v = select(v, 1.0f - v, reversed);
        const auto valid =
            (luisa::compute::max(edge_u, edge_v) <= 0.0f) &
            (distance >= t_min) &
            (distance <= t_max) &
            (denominator != 0.0f);
        return {
            .valid = valid,
            .distance = distance,
            .u = u,
            .v = v};
    }

    [[nodiscard]] static Float maximum_absolute_component(
        Expr<luisa::float4> value) noexcept {
        return luisa::compute::max(
            luisa::compute::max(abs(value.x), abs(value.y)),
            luisa::compute::max(abs(value.z), abs(value.w)));
    }

public:
    Float4 evaluate(
        const CurveControlPoints &curve,
        Expr<float> u,
        Expr<bool> is_bspline) const noexcept override {
        // Catmull-Rom vs uniform cubic B-spline in Horner form.
        const auto cr_cubic =
            (-curve.before + 3.0f * curve.begin -
             3.0f * curve.end + curve.after) *
            0.5f;
        const auto cr_quadratic =
            (2.0f * curve.before - 5.0f * curve.begin +
             4.0f * curve.end - curve.after) *
            0.5f;
        const auto cr_linear =
            (-curve.before + curve.end) * 0.5f;
        const auto cr_val =
            ((cr_cubic * u + cr_quadratic) * u + cr_linear) * u + curve.begin;

        const auto bs_cubic =
            (-curve.before + 3.0f * curve.begin -
             3.0f * curve.end + curve.after) *
            (1.0f / 6.0f);
        const auto bs_quadratic =
            (curve.before - 2.0f * curve.begin + curve.end) * 0.5f;
        const auto bs_linear = (-curve.before + curve.end) * 0.5f;
        const auto bs_const =
            (curve.before + 4.0f * curve.begin + curve.end) * (1.0f / 6.0f);
        const auto bs_val =
            ((bs_cubic * u + bs_quadratic) * u + bs_linear) * u + bs_const;
        return select(cr_val, bs_val, is_bspline);
    }

    Float4 derivative(
        const CurveControlPoints &curve,
        Expr<float> u,
        Expr<bool> is_bspline) const noexcept override {
        const auto cr_cubic =
            (-curve.before + 3.0f * curve.begin -
             3.0f * curve.end + curve.after) *
            0.5f;
        const auto cr_quadratic =
            (2.0f * curve.before - 5.0f * curve.begin +
             4.0f * curve.end - curve.after) *
            0.5f;
        const auto cr_linear = (-curve.before + curve.end) * 0.5f;
        const auto cr_d = (3.0f * cr_cubic * u + 2.0f * cr_quadratic) * u + cr_linear;

        const auto bs_cubic =
            (-curve.before + 3.0f * curve.begin -
             3.0f * curve.end + curve.after) *
            (1.0f / 6.0f);
        const auto bs_quadratic =
            (curve.before - 2.0f * curve.begin + curve.end) * 0.5f;
        const auto bs_linear = (-curve.before + curve.end) * 0.5f;
        const auto bs_d = (3.0f * bs_cubic * u + 2.0f * bs_quadratic) * u + bs_linear;
        return select(cr_d, bs_d, is_bspline);
    }

    CurveRibbonIntersection intersect(
        const Var<Ray> &object_ray,
        const CurveControlPoints &object_curve,
        Expr<std::uint32_t> subdivision_level,
        const CurveRibbonProbe *probe)
        const noexcept override {
        const auto ray_direction = object_ray->direction();
        const auto inverse_direction_length =
            1.0f / length(ray_direction);
        const auto unit_direction =
            ray_direction * inverse_direction_length;
        const auto basis_candidate_0 = make_float3(
            0.0f, unit_direction.z, -unit_direction.y);
        const auto basis_candidate_1 = make_float3(
            -unit_direction.z, 0.0f, unit_direction.x);
        const auto basis_x = normalize(select(
            basis_candidate_1,
            basis_candidate_0,
            dot(basis_candidate_0, basis_candidate_0) >
                dot(basis_candidate_1, basis_candidate_1)));
        const auto basis_y = normalize(cross(unit_direction, basis_x));
        // This basis vector converts object-space depth back to the original
        // ray parameter even when the direction is not unit length.
        const auto basis_z =
            unit_direction * inverse_direction_length;
        const auto ray_origin = object_ray->origin();
        const auto to_ray_space =
            [&](Expr<luisa::float4> key) noexcept {
                const auto relative = key.xyz() - ray_origin;
                return make_float4(
                    dot(basis_x, relative),
                    dot(basis_y, relative),
                    dot(basis_z, relative),
                    key.w);
            };
        const CurveControlPoints curve{
            .before = to_ray_space(object_curve.before),
            .begin = to_ray_space(object_curve.begin),
            .end = to_ray_space(object_curve.end),
            .after = to_ray_space(object_curve.after)};

        const auto scale = luisa::compute::max(
            luisa::compute::max(
                maximum_absolute_component(curve.before),
                maximum_absolute_component(curve.begin)),
            luisa::compute::max(
                maximum_absolute_component(curve.end),
                maximum_absolute_component(curve.after)));
        const auto derivative_epsilon =
            4.0f * std::numeric_limits<float>::epsilon() * scale;
        const auto is_bspline =
            (subdivision_level & curve_basis_bspline_flag) != 0u;
        const auto clamped_subdiv =
            luisa::compute::min(subdivision_level & curve_subdivision_level_mask, 4u);
        const UInt interval_count = 1u << clamped_subdiv;
        const Float interval_size =
            1.0f / cast<float>(interval_count);

        const auto *mode = std::getenv("PSYCLES_CURVE_LAZY_WIDTH");
        const bool lazy_width = mode && std::string_view{mode} == "1";
        const auto ribbon_width = [&](Expr<luisa::float3> tangent,
                                      Expr<luisa::float3> chord,
                                      Expr<float> radius) noexcept -> Float3 {
            const auto degenerate =
                luisa::compute::max(
                    luisa::compute::max(abs(tangent.x), abs(tangent.y)),
                    abs(tangent.z)) < derivative_epsilon;
            const auto d = select(tangent, chord, degenerate);
            return normalize(make_float3(d.y, -d.x, 0.0f)) * radius;
        };
        Float4 interval_begin = evaluate(curve, 0.0f, is_bspline);
        // Record just one loop-carried vector. Eager mode carries the width;
        // lazy mode carries the preceding chord for degenerate tangents.
        Float3 carried = make_float3(0.0f);
        if (!lazy_width) {
            Float3 begin_derivative = derivative(curve, 0.0f, is_bspline).xyz();
            const auto first_probe = evaluate(curve, interval_size, is_bspline);
            carried = ribbon_width(begin_derivative, (first_probe - interval_begin).xyz(),
                                   interval_begin.w);
        }

        Bool found = false;
        Float hit_distance = object_ray->t_max();
        Float hit_u = 0.0f;
        Float hit_v = 0.0f;
        struct ProbeCounts {
            UInt visited;
            UInt quads;
            UInt self;
        };
        std::optional<ProbeCounts> counts;
        if (probe) {
            counts.emplace(ProbeCounts{interval_count, 0u, 0u});
        }
        // Subdivision is scene data. Keep it as a device loop so a level-four
        // ribbon records one interval body instead of sixteen guarded copies.
        // The loop remains bounded by the Cycles-compatible clamp above.
        $for(interval, interval_count) {

                const auto interval_u =
                    cast<float>(interval) * interval_size;
                const auto interval_end =
                    evaluate(curve, interval_u + interval_size, is_bspline);
                const auto compute_end_width = [&]() noexcept {
                    const auto d = derivative(curve, interval_u + interval_size, is_bspline);
                    return ribbon_width(d.xyz(), (interval_end - interval_begin).xyz(),
                                        interval_end.w);
                };
                std::optional<Float3> eager_end_width;
                if (!lazy_width) {
                    eager_end_width.emplace(compute_end_width());
                }

                const auto projected_delta =
                    interval_end.xy() - interval_begin.xy();
                const auto culling_numerator =
                    projected_delta.x * interval_begin.y -
                    projected_delta.y * interval_begin.x;
                const auto culling_radius =
                    luisa::compute::max(
                        interval_begin.w, interval_end.w);
                const auto overlaps_ray =
                    culling_numerator * culling_numerator <=
                    culling_radius * culling_radius *
                        dot(projected_delta, projected_delta);

                // The cylinder predicate is independent of both widths.
                $if(overlaps_ray) {
                  // All u values are exact dyadic fractions. At an interior
                  // ring, match the previous end's fallback even when that
                  // interval failed the cylinder test. Only u=0 looks ahead.
                  const auto begin_width = lazy_width
                      ? ribbon_width(derivative(curve, interval_u, is_bspline).xyz(),
                                     select(carried, (interval_end - interval_begin).xyz(),
                                            interval == 0u), interval_begin.w)
                      : carried;
                  const auto end_width = lazy_width ? compute_end_width() : *eager_end_width;
                  const auto lower_begin = interval_begin.xyz() + begin_width;
                  const auto lower_end = interval_end.xyz() + end_width;
                  const auto upper_begin = interval_begin.xyz() - begin_width;
                  const auto upper_end = interval_end.xyz() - end_width;
                  const auto quad = intersect_quad(
                      object_ray->t_min(), object_ray->t_max(), lower_begin,
                      lower_end, upper_end, upper_begin);
                  const auto radius =
                      interval_begin.w +
                      (interval_end.w - interval_begin.w) * quad.u;
                  // Cycles' ribbon contract is a strict 2r/|D| exclusion. It
                  // is independent of any floating-point origin epsilon.
                  const auto avoids_self =
                      quad.distance > 2.0f * radius * inverse_direction_length;
                  if (probe) {
                    counts->quads += 1u;
                    counts->self += cast<luisa::uint>(quad.valid & !avoids_self);
                  }
                  $if(quad.valid & avoids_self) {
                    if (probe) {
                      counts->visited = interval + 1u;
                    }
                    found = true;
                    hit_distance = quad.distance;
                    hit_u = interval_u + quad.u * interval_size;
                    hit_v = 2.0f * quad.v - 1.0f;
                    $break;
                  };
                };
                if (lazy_width) {
                    // Only x/y of the fallback enter the ribbon plane. The
                    // degeneracy test still uses all three tangent components.
                    carried = make_float3(projected_delta, 0.0f);
                } else {
                    carried = *eager_end_width;
                }
                interval_begin = interval_end;
        };
        if (probe) {
            $if(probe->sampled) {
                probe->add(CurveRibbonProbe::calls, 1u);
                probe->add(CurveRibbonProbe::hits, cast<luisa::uint>(found));
                probe->add(CurveRibbonProbe::intervals, counts->visited);
                probe->add(CurveRibbonProbe::quads, counts->quads);
                probe->add(CurveRibbonProbe::radius_rejects, counts->self);
            };
            if (probe->audit) {
                $if(found) {
                    audit_ribbon_hit(*probe, object_ray, object_curve, hit_distance, is_bspline);
                };
            }
        }
        return {
            .valid = found,
            .distance = hit_distance,
            .u = hit_u,
            .v = hit_v};
    }
};

}// namespace

std::shared_ptr<const CurveRibbonComponent>
make_curve_ribbon_component() {
    return std::make_shared<CyclesCurveRibbonComponent>();
}

}// namespace psycles::luisa_backend::detail
