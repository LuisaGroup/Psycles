/* SPDX-FileCopyrightText: 2009-2021 Intel Corporation
 * SPDX-FileCopyrightText: 2026 Luisa Group
 * SPDX-License-Identifier: Apache-2.0
 *
 * Adapted from Cycles kernel/geom/curve_intersect.h (Blender 5.3.1), itself
 * derived from Embree. Changes include Luisa DSL emission, a stackless interval
 * walk, recentered polynomial coefficients, and support for B-spline controls. */

#include "curve_intersection.h"

#include <limits>

namespace psycles::luisa_backend::detail {
namespace {

using namespace luisa::compute;
constexpr auto epsilon = std::numeric_limits<float>::epsilon();
constexpr auto far_t = std::numeric_limits<float>::max();

[[nodiscard]] Float3 unit(Expr<luisa::float3> v) noexcept {
    const Float l = length(v);
    return select(make_float3(0.f), v / l, l > 0.f);
}

[[nodiscard]] Float magnitude(Expr<luisa::float4> v) noexcept {
    return luisa::compute::max(luisa::compute::max(abs(v.x), abs(v.y)), luisa::compute::max(abs(v.z), abs(v.w)));
}

[[nodiscard]] CurveRibbonIntersection miss(const Var<Ray> &ray) noexcept {
    return {.valid = false, .distance = ray->t_max(), .u = 0.f, .v = 0.f};
}

// The linear primitive is the envelope of a linearly interpolated sphere.
// Adjacent segments share only the exposed part of the joint sphere. The
// initial sphere belongs to the segment with a clamped predecessor.
void linear_sweep(const Var<Ray> &ray, const CurveControlPoints &p,
                  CurveRibbonIntersection &hit) noexcept {
    const Float3 d = ray->direction();
    const Float dd = dot(d, d);
    const Float3 axis = p.end.xyz() - p.begin.xyz();
    const Float3 from_start = ray->origin() - p.begin.xyz();
    const Float dt = dot(0.5f * axis - from_start, d) / dd;
    const Float3 origin = from_start + dt * d;
    const Float r = p.begin.w;
    const Float dr = p.end.w - r;
    const Float len2 = dot(axis, axis);
    const Float g = len2 - dr * dr;
    const Float da = dot(axis, d);
    const Float oa = dot(axis, origin);
    const Float y = oa + r * dr;
    // |axis x X|^2 = |r * axis + dr * X|^2 at X = origin + t * d.
    // Keep the small transverse residual separate from the axial distance.
    // Expanding before subtracting can lose an entire thin radius to FMA.
    const Float3 transverse = cross(axis, origin);
    const Float3 slope = cross(axis, d);
    const Float3 radial = r * axis + dr * origin;
    const Float a = dot(slope, slope) - dr * dr * dd;
    const Float b = dot(slope, transverse) - dr * dot(d, radial);
    const Float c = dot(transverse, transverse) - dot(radial, radial);
    const Float disc = b * b - a * c;
    Float best = far_t;
    Float u = 0.f;
    $if((disc >= 0.f) & (abs(a) >= 1.e-18f) & (g > 0.f)) {
        const Float t = (-b - sqrt(disc)) / a;
        const Float along = y + t * da;
        $if((along > -epsilon) & (along <= g)) {
            best = t;
            u = clamp(along / g, 0.f, 1.f);
        };
    };
    const auto cap = [&](const Float3 &o, Expr<float> radius, bool end) noexcept {
        const Float proj = dot(o, d);
        const Float h = proj * proj - dd * (dot(o, o) - radius * radius);
        $if(h >= 0.f) {
            const Float t = (-proj - sqrt(h)) / dd;
            const Float along = y + t * da;
            Bool exposed = along < 0.f;
            if (end) {
                const Float3 next = p.after.xyz() - p.end.xyz();
                const Float limit = -p.end.w * (p.after.w - p.end.w);
                exposed = (along > g) & (dot(o + t * d, next) <= limit);
            }
            $if(exposed & (t <= best)) {
                best = t;
                u = end ? 1.f : 0.f;
            };
        };
    };
    cap(origin - axis, p.end.w, true);
    $if(all(p.before == p.begin)) { cap(origin, r, false); };
    const Float distance = dt + best;
    $if((best < far_t) & (distance >= ray->t_min()) & (distance <= ray->t_max())) {
        hit.valid = true;
        hit.u = u;
        hit.distance = distance;
    };
}

struct Cubic {
    Float4 a, b, c, d;
    [[nodiscard]] Float4 point(Expr<float> u) const noexcept {
        return ((a * u + b) * u + c) * u + d;
    }
    [[nodiscard]] Float4 velocity(Expr<float> u) const noexcept {
        return (3.f * a * u + 2.f * b) * u + c;
    }
    [[nodiscard]] Float3 acceleration(Expr<float> u) const noexcept {
        return (6.f * a * u + 2.f * b).xyz();
    }
};

[[nodiscard]] Cubic polynomial(const CurveControlPoints &p, Expr<bool> bspline) noexcept {
    const Float4 l = p.begin - p.before;
    const Float4 m = p.end - p.begin;
    const Float4 n = p.after - p.end;
    return {
        .a = (l - 2.f * m + n) * select(0.5f, 1.f / 6.f, bspline),
        .b = select(1.5f * m - l - 0.5f * n, 0.5f * (m - l), bspline),
        .c = 0.5f * (l + m),
        .d = select(p.begin, p.begin + (m - l) * (1.f / 6.f), bspline)};
}

// Solve the two constraints of a circle swept normal to the tangent. The
// lateral distance is projected into that plane while iterating, just as in
// Cycles. The taper is significant for culling even though shading uses the
// radial normal. Cubic ends are open, unlike the linear sphere envelope.
void refine(const Cubic &c, const Float3 &d, Expr<float> dt, Expr<float> tmin,
            Expr<float> point_error, Expr<float> ray_error, Expr<float> radius_error,
            Float u, Float t, CurveRibbonIntersection &hit) noexcept {
    $for (step, 5u) {
        static_cast<void>(step);
        const Float4 p = c.point(u);
        const Float4 dp = c.velocity(u);
        const Float3 ddp = c.acceleration(u);
        const Float3 q = t * d - p.xyz();
        const Float speed = length(dp.xyz());
        $if(!(speed > 0.f)) { $break; };
        const Float3 tangent = dp.xyz() / speed;
        const Float3 d_tangent = (ddp - tangent * dot(tangent, ddp)) / speed;
        const Float f = dot(q, tangent);
        const Float fu = dot(q, d_tangent) - speed;
        const Float ft = dot(d, tangent);
        const Float radial = sqrt(luisa::compute::max(dot(q, q) - f * f, 0.f));
        const Float g = radial - p.w;
        const Float gu = (-dot(q, dp.xyz()) - f * fu) / radial - dp.w;
        const Float gt = (dot(q, d) - f * ft) / radial;
        const Float det = fu * gt - gu * ft;
        const Float r_error = luisa::compute::max(point_error, ray_error * abs(t));
        const Float q_len = length(q);
        const Float ef = q_len * point_error + r_error + (point_error / speed) * (1.f + q_len);
        const Float eg = r_error + ef + radius_error;
        // At exact tangency the Jacobian can be singular. Only accept an
        // already converged root there. A zero-radius axis has no surface.
        const Bool singular = (det == 0.f) | (radial == 0.f);
        const Float du = select((gt * f - ft * g) / det, 0.f, singular);
        const Float delta_t = select((fu * g - gu * f) / det, 0.f, singular);
        u -= du;
        t -= delta_t;
        $if((abs(f) < ef) & (abs(g) < eg) & (radial > 0.f)) {
            const Float distance = dt + t;
            const Float3 normal = q / q_len;
            const Float3 ng = cross(cross(dp.xyz(), normal), dp.xyz() + dp.w * normal);
            $if((distance >= tmin) & (distance <= hit.distance) &
                (u >= 0.f) & (u <= 1.f) & (dot(d, ng) <= 0.f)) {
                hit.valid = true;
                hit.distance = distance;
                hit.u = u;
            };
            $break;
        };
        $if(singular) { $break; };
    };
}

// Clip the ray to the outside of the endpoint plane. A parallel ray is
// deliberately left for the exact cubic intersection to classify.
void clip_plane(Float &lo, Float &hi, const Float3 &p,
                const Float3 &n, const Float3 &d) noexcept {
    const Float slope = dot(n, d);
    const Float t = dot(n, p) / slope;
    lo = select(lo, luisa::compute::max(lo, t), slope >= 1.e-18f);
    hi = select(hi, luisa::compute::min(hi, t), slope <= -1.e-18f);
}

void cubic_sweep(const Var<Ray> &ray, const CurveControlPoints &p, Expr<bool> bspline,
                 CurveRibbonIntersection &hit, UInt *intervals) noexcept {
    const Float3 d = ray->direction();
    const Float dd = dot(d, d);
    const Float3 center = (0.25f * (p.before + p.begin + p.end + p.after)).xyz();
    const Float dt = dot(center - ray->origin(), d) / dd;
    const Float4 ref = make_float4(ray->origin() + dt * d, 0.f);
    const CurveControlPoints local{p.before - ref, p.begin - ref, p.end - ref, p.after - ref};
    const Cubic c = polynomial(local, bspline);
    const Float point_error = 16.f * epsilon *
        luisa::compute::max(luisa::compute::max(magnitude(local.before), magnitude(local.begin)),
            luisa::compute::max(magnitude(local.end), magnitude(local.after)));
    const Float ray_error = 16.f * epsilon * sqrt(dd);
    const Float radius_error = 16.f * epsilon *
        luisa::compute::max(luisa::compute::max(p.before.w, p.begin.w), luisa::compute::max(p.end.w, p.after.w));

    // Two children at depth 0 through 4. The next bit-aligned interval
    // following a rejected node skips its entire subtree. No ray-local stack.
    constexpr auto slices = 32u;
    UInt start = 0u;
    UInt width = slices / 2u;
    $while(start < slices) {
        if (intervals) { *intervals += 1u; }
        const Float u0 = cast<float>(start) * (1.f / slices);
        const Float span = cast<float>(width) * (1.f / slices);
        const Float u1 = u0 + span;
        const Float4 p0 = c.point(u0);
        const Float4 p3 = c.point(u1);
        const Float4 m0 = c.velocity(u0) * (span / 3.f);
        const Float4 m1 = c.velocity(u1) * (span / 3.f);
        const Float3 chord = p3.xyz() - p0.xyz();
        const Float size = length(chord);
        Bool descend = size == 0.f;
        $if(size > 0.f) {
            const Float3 axis = chord / size;
            const Float3 h0 = cross(m0.xyz(), axis);
            const Float3 h1 = cross(m1.xyz(), axis);
            const Float bulge = sqrt(luisa::compute::max(dot(h0, h0), dot(h1, h1)));
            const Float r1 = p0.w + m0.w;
            const Float r2 = p3.w - m1.w;
            const Float outer = (luisa::compute::max(luisa::compute::max(p0.w, p3.w), luisa::compute::max(r1, r2)) + bulge) * (1.f + 2.f * epsilon);
            const Float inner = luisa::compute::max(0.f, (luisa::compute::min(luisa::compute::min(p0.w, p3.w), luisa::compute::min(r1, r2)) - bulge) * (1.f - 2.f * epsilon));
            // The inner and outer cylinders are coaxial. Compute the common
            // closest approach once, in the plane orthogonal to their axis.
            const Float da = dot(d, axis);
            const Float oa = -dot(p0.xyz(), axis);
            const Float3 v = d - da * axis;
            const Float3 o = -p0.xyz() - oa * axis;
            const Float a = dot(v, v);
            const Bool parallel = a < 16.f * epsilon * dd;
            const Float b = dot(v, o);
            const Float offset2 = dot(o, o);
            const Float sep = a * offset2 - b * b;
            const Float det = a * outer * outer - sep;
            $if(select(det >= 0.f, offset2 <= outer * outer, parallel)) {
                const Float root = sqrt(luisa::compute::max(det, 0.f));
                const Float entry = select((-b - root) / a, -far_t, parallel);
                const Float exit = select((-b + root) / a, far_t, parallel);
                Float lo = luisa::compute::max(ray->t_min() - dt, entry);
                Float hi = luisa::compute::min(hit.distance - dt, exit);
                clip_plane(lo, hi, p0.xyz(), m0.xyz(), d);
                clip_plane(lo, hi, p3.xyz(), -m1.xyz(), d);
                $if(lo <= hi) {
                    const Float det_inner = a * inner * inner - sep;
                    const Float root_inner = sqrt(luisa::compute::max(det_inner, 0.f));
                    const Bool hollow = (det_inner >= 0.f) & !parallel;
                    const Float early = select(far_t, (-b - root_inner) / a, hollow);
                    const Float late = select(-far_t, (-b + root_inner) / a, hollow);
                    const Bool near_ok = (lo - luisa::compute::min(hi, early)) < 1.e-3f;
                    const Float far_start = luisa::compute::max(lo, late);
                    const Bool far_ok = (far_start - hi) < 1.e-3f;
                    descend = near_ok | far_ok;
                    $if(descend & (width == 1u)) {
                        $for (side, 2u) {
                            const Bool front = side == 0u;
                            $if(select(far_ok & (far_start + dt <= hit.distance), near_ok, front)) {
                                const Float t = select(hi, lo, front);
                                const Float fraction = clamp((oa + t * da) / size, 0.f, 1.f);
                                const Float u = u0 + span * fraction;
                                refine(c, d, dt, ray->t_min(), point_error, ray_error, radius_error, u, t, hit);
                            };
                        };
                    };
                };
            };
        };
        $if(descend & (width > 1u)) {
            width = width >> 1u;
        } $else {
            start += width;
            width = luisa::compute::min(slices / 2u, start & (0u - start));
        };
    };
}


// An oriented USD curve sweeps a segment of half width r along N x C'.
// Unlike rounded ribbons, both the geometry and its shadow are independent
// of the viewing direction. Vertex normals follow the position basis.
// Varying normals interpolate linearly between span boundaries.
[[nodiscard]] Cubic oriented_poly(const CurveControlPoints &keys,
                                  Expr<std::uint32_t> tag,
                                  std::uint32_t linear_mask = curve_linear_flag) noexcept {
    const auto q = polynomial(keys, (tag & curve_basis_bspline_flag) != 0u);
    const Bool linear = (tag & linear_mask) != 0u;
    return {select(q.a, make_float4(0.f), linear), select(q.b, make_float4(0.f), linear),
            select(q.c, keys.end - keys.begin, linear), select(q.d, keys.begin, linear)};
}

[[nodiscard]] Cubic normal_poly(const CurveControlPoints &keys,
                                Expr<std::uint32_t> tag) noexcept {
    const auto &n = *keys.orientation;
    return oriented_poly({n.before, n.begin, n.end, n.after}, tag,
                         curve_linear_flag | curve_linear_normals_flag);
}

struct OrientedSample {
    Float4 center;
    Float4 tangent;
    Float3 transverse;
    Float3 transverse_du;
};

[[nodiscard]] OrientedSample oriented_sample(const Cubic &c, const Cubic &n, Expr<float> u) noexcept {
    const Float4 dp = c.velocity(u);
    const Float3 normal = n.point(u).xyz();
    return {c.point(u), dp, cross(normal, dp.xyz()),
            cross(n.velocity(u).xyz(), dp.xyz()) + cross(normal, c.acceleration(u))};
}

// Isolate the roots of dot((C-O) x D, N x C'). This polynomial has degree
// at most 8. The Bernstein sign variation bounds the number of roots inside
// a subinterval. Coefficients below are emitted at kernel construction, so
// ray queries need neither indirect array addressing nor a subdivision stack.
struct RootInterval {
    Float first;
    Float last;
    Bool multiple;
};

[[nodiscard]] RootInterval oriented_roots(const Cubic &c, const Cubic &n, const Float3 &d,
                                         Expr<float> lo, Expr<float> hi) noexcept {
    const Float span = hi - lo;
    const Float3 a = c.point(lo).xyz(), b = c.point(hi).xyz();
    const Float3 t0 = c.velocity(lo).xyz(), t2 = c.velocity(hi).xyz();
    const Float3 an = n.point(lo).xyz(), bn = n.point(hi).xyz();
    const Float3 pt[] = {cross(a, d), cross(a + (span / 3.f) * t0, d),
                         cross(b - (span / 3.f) * t2, d), cross(b, d)};
    const Float3 normal[] = {an, an + (span / 3.f) * n.velocity(lo).xyz(),
                             bn - (span / 3.f) * n.velocity(hi).xyz(), bn};
    const Float3 tangent[] = {t0, t0 + (0.5f * span) * c.acceleration(lo), t2};
    constexpr float b2[] = {1, 2, 1};
    constexpr float b3[] = {1, 3, 3, 1};
    // All terms of a given degree have the same positive denominator. Its
    // value drops out because only the sign is used for interior terms.
    Float3 scaled[6];
    for (int k = 0; k <= 5; ++k) {
        scaled[k] = make_float3(0.f);
        for (int i = 0; i <= 3; ++i) {
            const int j = k - i;
            if (j < 0 || j > 2) { continue; }
            scaled[k] += b3[i] * b2[j] * cross(normal[i], tangent[j]);
        }
    }
    const Float first = dot(pt[0], scaled[0]);
    const Float last = dot(pt[3], scaled[5]);
    Float prev = first;
    Bool multiple = false;
    Bool crossed = false;
    for (int k = 1; k <= 8; ++k) {
        Float f = 0.f;
        for (int i = 0; i <= 3; ++i) {
            if (k >= i && k - i <= 5) { f += b3[i] * dot(pt[i], scaled[k - i]); }
        }
        const Bool change = (f != 0.f) & (prev != 0.f) & ((f > 0.f) != (prev > 0.f));
        multiple = multiple | (crossed & change);
        crossed = crossed | change;
        prev = select(prev, f, f != 0.f);
    }
    const Bool two_ends = (first == 0.f) & (last == 0.f) & (prev != 0.f);
    return {first, last, multiple | two_ends | (crossed & ((first == 0.f) | (last == 0.f)))};
}

void oriented_sweep(const Var<Ray> &ray, const CurveControlPoints &keys,
                    Expr<std::uint32_t> tag, CurveRibbonIntersection &hit,
                    const CurveRibbonProbe *probe) noexcept {
    const Float3 d = ray->direction();
    const Float3 delta = keys.begin.xyz() - ray->origin();
    const Float dt = dot(delta, d) / dot(d, d);
    const Float4 ref = make_float4(ray->origin() + d * dt, 0.f);
    const auto c = oriented_poly({keys.before - ref, keys.begin - ref,
                                  keys.end - ref, keys.after - ref}, tag);
    const auto n = normal_poly(keys, tag);
    const Float error = 16.f * epsilon * luisa::compute::max(
        luisa::compute::max(magnitude(c.a), magnitude(c.b)),
        luisa::compute::max(magnitude(c.c), magnitude(c.d)));
    constexpr auto slices = 65536u;
    UInt start = 0u, width = slices;
    std::optional<UInt> intervals;
    if (probe) { intervals.emplace(0u); }
    $while(start < slices) {
        if (intervals) { *intervals += 1u; }
        Float lo = cast<float>(start) * (1.f / slices);
        Float hi = cast<float>(start + width) * (1.f / slices);
        const auto roots = oriented_roots(c, n, d, lo, hi);
        $if(roots.multiple & (width > 1u)) {
            width = width >> 1u;
            $continue;
        };
        const Bool bracket = (roots.first > 0.f) != (roots.last > 0.f);
        $if(bracket | (roots.first == 0.f) | (roots.last == 0.f) | roots.multiple) {
            // Safeguarded Newton step. Exact endpoints are tested directly.
            Float u = select(0.5f * (lo + hi), lo, roots.first == 0.f);
            u = select(u, hi, roots.last == 0.f);
            $for (i, 20u) {
                const auto sample = oriented_sample(c, n, u);
                const Float3 p = sample.center.xyz();
                const Float3 w = sample.transverse;
                const Float3 dw = sample.transverse_du;
                const Float3 h = cross(d, w);
                const Float f = dot(p, h);
                const Float df = dot(sample.tangent.xyz(), h) + dot(p, cross(d, dw));
                const Float h2 = dot(h, h);
                const Float step = f / df;
                $if(((abs(step) < 4.f * epsilon) | (f == 0.f) | (i == 19u)) &
                    (abs(f) <= error * sqrt(h2))) {
                    const Float t = dt + dot(cross(p, w), h) / h2;
                    const Float v = -dot(cross(d, p), h) * length(w) / (h2 * sample.center.w);
                    $if((h2 > 0.f) & (sample.center.w > 0.f) & (abs(v) <= 1.f) &
                        (t >= ray->t_min()) & (t <= hit.distance)) {
                        hit.valid = true;
                        hit.distance = t;
                        hit.u = u;
                        hit.v = v;
                    };
                    $break;
                };
                const Bool left = (f > 0.f) == (roots.first > 0.f);
                lo = select(lo, u, left);
                hi = select(u, hi, left);
                const Float next = u - step;
                u = select(0.5f * (lo + hi), next, (next > lo) & (next < hi));
            };
        };
        start += width;
        width = start & (0u - start);
    };
    if (probe) {
        $if(probe->sampled) {
            probe->add(CurveRibbonProbe::calls, 1u);
            probe->add(CurveRibbonProbe::hits, cast<luisa::uint>(hit.valid));
            probe->add(CurveRibbonProbe::intervals, *intervals);
        };
    }
}

// For a linearly varying radius, both cubic bases reproduce the line
// exactly when the outer radii are extrapolated at equal knot spacing.
[[nodiscard]] CurveControlPoints varying_widths(const CurveControlPoints &p,
                                               Expr<std::uint32_t> tag) noexcept {
    const Bool linear = (tag & curve_linear_radii_flag) != 0u;
    const Float lo = select(p.before.w, 2.f * p.begin.w - p.end.w, linear);
    const Float hi = select(p.after.w, 2.f * p.end.w - p.begin.w, linear);
    return {make_float4(p.before.xyz(), lo), p.begin, p.end,
            make_float4(p.after.xyz(), hi), p.orientation};
}

} // namespace

Float3 curve_world_normal(std::uint32_t models, Expr<std::uint32_t> tag,
                          Expr<luisa::float3> normal, Expr<luisa::float3> dpdu,
                          Expr<luisa::float3> incoming) noexcept {
    if (!(models & curve_ray_facing_normals)) { return normal; }
    const Float3 facing = incoming - dpdu * (dot(dpdu, incoming) /
                           luisa::compute::max(1.e-20f, dot(dpdu, dpdu)));
    return select(normal, unit(facing), ((tag & curve_ray_facing_flag) != 0u) &
                  (dot(facing, facing) > 1.e-16f * dot(incoming, incoming)));
}

CurveRibbonIntersection intersect_curve(
    const CurveRibbonComponent &basis, std::uint32_t models,
    const Var<Ray> &ray, const CurveControlPoints &keys,
    Expr<std::uint32_t> tag, const CurveRibbonProbe *probe) noexcept {
    if (models & curve_varying_widths) {
        return intersect_curve(basis, models & ~curve_varying_widths, ray,
                               varying_widths(keys, tag), tag, probe);
    }
    models &= ~(curve_ray_facing_normals | curve_profiled_ribbons);
    if (models & curve_oriented_strips) {
        auto hit = miss(ray);
        const auto oriented = [&] { oriented_sweep(ray, keys, tag, hit, probe); };
        if (models == curve_oriented_strips) {
            oriented();
        } else {
            $if((tag & curve_oriented_flag) != 0u) { oriented(); }
            $else {
                const auto other =
                    intersect_curve(basis, models & ~curve_oriented_strips, ray, keys, tag, probe);
                hit.valid = other.valid;
                hit.distance = other.distance;
                hit.u = other.u;
                hit.v = other.v;
            };
        }
        return hit;
    }
    if (!(models & (curve_round_cubics | curve_round_lines))) {
        return basis.intersect(ray, keys, tag, probe);
    }
    auto hit = miss(ray);
    const auto round = [&] {
        std::optional<UInt> intervals;
        if (probe) { intervals.emplace(0u); }
        const auto cubic = [&] {
            cubic_sweep(ray, keys, (tag & curve_basis_bspline_flag) != 0u,
                        hit, probe ? &*intervals : nullptr);
        };
        const auto linear = [&] {
            if (probe) { *intervals = 1u; }
            linear_sweep(ray, keys, hit);
        };
        if (!(models & curve_round_lines)) {
            cubic();
        } else if (!(models & curve_round_cubics)) {
            linear();
        } else {
            $if((tag & curve_linear_flag) != 0u) { linear(); }
            $else { cubic(); };
        }
        if (probe) {
            $if(probe->sampled) {
                probe->add(CurveRibbonProbe::calls, 1u);
                probe->add(CurveRibbonProbe::hits, cast<luisa::uint>(hit.valid));
                probe->add(CurveRibbonProbe::intervals, *intervals);
            };
        }
    };
    if (models & curve_ribbons) {
        $if((tag & curve_round_flag) != 0u) { round(); }
        $else {
            const auto ribbon = basis.intersect(ray, keys, tag, probe);
            hit.valid = ribbon.valid;
            hit.distance = ribbon.distance;
            hit.u = ribbon.u;
            hit.v = ribbon.v;
        };
    } else {
        round();
    }
    return hit;
}

CurveFrame curve_frame(const CurveRibbonComponent &basis, std::uint32_t models,
                       const CurveControlPoints &keys, Expr<std::uint32_t> tag,
                       Expr<float> u, Expr<float> v, Expr<luisa::float3> position,
                       Expr<luisa::float3> direction) noexcept {
    if (models & curve_varying_widths) {
        return curve_frame(basis, models & ~curve_varying_widths, varying_widths(keys, tag),
                           tag, u, v, position, direction);
    }
    const bool profiled = (models & curve_profiled_ribbons) != 0u;
    models &= ~(curve_ray_facing_normals | curve_profiled_ribbons);
    const Bool bspline = (tag & curve_basis_bspline_flag) != 0u;
    const Bool linear = (tag & curve_linear_flag) != 0u;
    const Float3 chord = keys.end.xyz() - keys.begin.xyz();
    Float3 dpdu = chord;
    if (models != curve_round_lines) {
        dpdu = select(basis.derivative(keys, u, bspline).xyz(), chord, linear);
    }
    Float3 n = make_float3(0.f);
    if (models == 0u || (models & curve_ribbons)) {
        const Float3 tangent = unit(dpdu);
        const Float3 bitangent = unit(cross(tangent, -direction));
        const Float cosine = sqrt(luisa::compute::max(0.f, 1.f - v * v));
        const Float3 plane = unit(cross(tangent, bitangent));
        n = unit(v * bitangent - cosine * plane);
        if (profiled) {
            // The normalized transverse coordinate h=v spans [-1,1].
            // Rotate the strip's width vector by -pi*h/2 around dPdu, then
            // use the side facing the incident ray. Keep the original hit t.
            $if((tag & curve_profile_flag) != 0u) {
                n = -plane;
                $if((tag & curve_cylindrical_flag) != 0u) {
                    const Float angle = 1.5707963267948966f * clamp(v, -1.f, 1.f);
                    n = unit(-sin(angle) * bitangent - luisa::compute::max(0.f, cos(angle)) * plane);
                };
            };
        }
    }
    if (models & (curve_round_cubics | curve_round_lines)) {
        // Evaluate relative to the hit to keep sub-pixel radii significant.
        const Float4 center = make_float4(position, 0.f);
        const CurveControlPoints q{keys.before - center, keys.begin - center,
                                   keys.end - center, keys.after - center};
        const Float3 line = q.begin.xyz() + u * chord;
        const Float3 inside = models == curve_round_lines
            ? line : Float3{select(polynomial(q, bspline).point(u).xyz(), line, linear)};
        n = select(n, unit(-inside), (tag & curve_round_flag) != 0u);
    }
    if (models & curve_oriented_strips) {
        $if((tag & curve_oriented_flag) != 0u) {
            const Float4 center = make_float4(position, 0.f);
            const auto c = oriented_poly({keys.before - center, keys.begin - center,
                                          keys.end - center, keys.after - center}, tag);
            const auto s = oriented_sample(c, normal_poly(keys, tag), u);
            const Float3 width_dir = unit(s.transverse);
            const Float3 twist = (s.transverse_du - width_dir * dot(width_dir, s.transverse_du)) /
                                  length(s.transverse);
            dpdu = s.tangent.xyz() + v * (s.tangent.w * width_dir + s.center.w * twist);
            n = unit(cross(dpdu, width_dir));
        };
    }
    return {.dpdu = dpdu, .normal = select(n, unit(-direction), all(n == 0.f))};
}

} // namespace psycles::luisa_backend::detail
