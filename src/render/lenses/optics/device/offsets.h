#pragma once

#include "geometry.h"

namespace psycles::render::detail::optics {

// A finite one-pixel displacement, not a paraxial derivative. The companion
// passes through the same pupil point. Never subtract two absolute exit
// positions, whose float spacing can be comparable to this signal.
struct OffsetHit {
    Float3 point;
    Float3 normal;
    Float dt;
    Bool valid;
};

inline OffsetHit planar_offset(Float3 shift, Float3 adjacent) noexcept {
    const Bool valid = abs(adjacent.z) > 1.e-8f;
    const Float dt = -shift.z / select(1.f, adjacent.z, valid);
    return {shift + dt * adjacent, make_float3(0.f), dt, valid};
}

inline OffsetHit spherical_offset(Float3 normal, Float3 shift, Float3 adjacent, Float radius) noexcept {
    // Subtract the two sphere equations at the primary contact. Solve the
    // small root of a dt^2 + 2 b dt + c = 0 without cancellation.
    const Float inv = 1.f / radius;
    const Float a = inv * dot(adjacent, adjacent);
    const Float b = dot(normal + inv * shift, adjacent);
    const Float c = dot(2.f * normal + inv * shift, shift);
    const Float disc = b * b - a * c;
    const Float root = sqrt(max(0.f, disc));
    const Float dt = -c / select(max(b + root, 1.e-12f), min(b - root, -1.e-12f), b < 0.f);
    const Float3 hit = shift + dt * adjacent;
    const Float3 dn = hit * inv;
    return {hit, dn, dt, (disc > 0.f) & (normal.z + dn.z > 0.f)};
}

struct SagOffset {
    Float height, slope, delta_slope;
    Bool valid;
};

// For the two radii squared a,b evaluate (P(b)-P(a))/(b-a) directly.
// This also works on the axis, or when a==b, without a small denominator.
inline SagOffset sag_offset(const Data &t, UInt index, Float2 p, Float2 diff, Float radius,
                            Float open) noexcept {
    const Float r2 = dot(p, p), dr2 = dot(2.f * p + diff, diff);
    const Float c = select(-1.f / select(radius, 1.f, radius == 0.f), 0.f, radius == 0.f);
    const Float k = (1.f + t.get(index + slot::conic)) * c * c;
    const Float q = 1.f - k * r2, q2 = q - k * dr2;
    const Float h = sqrt(max(1.e-12f, q)), g = sqrt(max(1.e-12f, q2));
    const Float inv = 1.f / (open * open);
    const Float a = r2 * inv, b = (r2 + dr2) * inv;
    Float value = 0.f, grad = 0.f, dv = 0.f, dg = 0.f;
    for (int j = 4; j >= 0; --j) {
        const Float coef = t.get(index + slot::a4 + unsigned(j));
        dv = dv * b + value;
        dg = dg * b + grad;
        value = value * a + coef;
        grad = grad * a + float(j + 2) * coef;
    }
    const Float height = dr2 * (c / (h + g) + inv * ((a + b) * value + b * b * dv));
    const Float slope = c / h + 2.f * inv * a * grad;
    const Float delta_slope = dr2 * (c * k / (g * h * (h + g)) + 2.f * inv * inv * (grad + b * dg));
    return {height, slope, delta_slope, (q > 0.f) & (q2 > 0.f)};
}

inline OffsetHit aspheric_offset(const Data &t, UInt index, Float2 p, Float3 normal, Float3 shift,
                                 Float3 adjacent, Float radius, Float open) noexcept {
    const Float d = dot(normal, adjacent);
    Float dt = -dot(shift, normal) / select(d, 1.f, abs(d) < 1.e-8f);
    Bool good = false;
    Float3 change = make_float3(0.f), delta = make_float3(0.f);
    // The primary hit is safeguarded in asphere_hit. Start its neighbor on
    // the same local branch, and reject a fold or an unresolved contact.
    $for(iteration, 8u) {
        (void)iteration;
        delta = shift + dt * adjacent;
        const auto sag = sag_offset(t, index, p, delta.xy(), radius, open);
        const Float3 base = make_float3(-p * sag.slope, 1.f);
        const Float3 step = make_float3(-delta.xy() * sag.slope - (p + delta.xy()) * sag.delta_slope, 0.f);
        const Float deriv = dot(base + step, adjacent);
        const Float f = delta.z - sag.height;
        $if((!sag.valid) | (abs(deriv) < 1.e-8f) | (d * deriv <= 0.f)) {
            $break;
        };
        $if(abs(f) <= 2.e-9f + 1.e-6f * abs(delta.z)) {
            change = normalized_difference(base, step);
            good = true;
            $break;
        };
        dt -= f / deriv;
    };
    return {delta, change, dt, good};
}

inline OffsetHit surface_offset(const Data &t, UInt at, UInt kind, Float2 p, Float3 n, Float3 shift,
                                Float3 adjacent, Float open, bool has_asphere, bool has_sphere,
                                std::optional<spec::Shape> fixed) noexcept {
    const Float radius = t.get(at + slot::radius);
    if (fixed) {
        if (*fixed == spec::Shape::sphere)
            return spherical_offset(n, shift, adjacent, radius);
        if (*fixed == spec::Shape::asphere)
            return aspheric_offset(t, at, p, n, shift, adjacent, radius, open);
        return planar_offset(shift, adjacent);
    }
    auto h = planar_offset(shift, adjacent);
    if (has_sphere) {
        $if(kind == unsigned(spec::Shape::sphere)) {
            h = spherical_offset(n, shift, adjacent, radius);
        };
    }
    if (has_asphere) {
        $if(kind == unsigned(spec::Shape::asphere)) {
            h = aspheric_offset(t, at, p, n, shift, adjacent, radius, open);
        };
    }
    return h;
}
} // namespace psycles::render::detail::optics
