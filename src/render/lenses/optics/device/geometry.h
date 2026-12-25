#pragma once
#include "program.h"

namespace psycles::render::detail::optics {
struct Contact {
    Float distance;
    Float3 normal;
    Bool valid;
};
struct Sag {
    Float height, twice_slope;
};

inline Sag surface_sag(const Data &t, UInt i, Float2 xy, Float open, Float radius) noexcept {
    const Float r2 = dot(xy, xy);
    const Float c = select(-1.f / select(radius, 1.f, radius == 0.f), 0.f, radius == 0.f);
    const Float h = sqrt(max(1.e-12f, 1.f - (1.f + t.get(i + slot::conic)) * c * c * r2));
    const Float inv = 1.f / (open * open), u = r2 * inv;
    Float v = 0.f, g = 0.f;
    for (int j = 4; j >= 0; --j) {
        const Float a = t.get(i + slot::a4 + unsigned(j));
        v = v * u + a;
        g = g * u + float(j + 2) * a;
    }
    return {c * r2 / (1.f + h) + u * u * v, c / h + 2.f * u * inv * g};
}

inline Contact asphere_hit(const Data &t, UInt i, Float3 o, Float3 d, Float radius, Float open) noexcept {
    const Float dz = select(d.z, 1.e-10f, abs(d.z) < 1.e-10f);
    const Float half_z = (t.get(i + slot::bound) + 1.e-4f) / abs(dz);
    const Float center = -o.z / dz;
    Float lo = max(0.f, center - half_z), hi = center + half_z;
    Bool ok = abs(d.z) > 1.e-7f;
    {
        const Float a = dot(d.xy(), d.xy());
        const Float b = dot(d.xy(), o.xy());
        const Float disc = b * b - a * (dot(o.xy(), o.xy()) - open * open);
        const Float root = sqrt(max(0.f, disc));
        const Float div = max(1.e-12f, a);
        ok &= (disc >= 0.f) | (a < 1.e-12f);
        lo = select(lo, max(lo, (-b - root) / div), a >= 1.e-12f);
        hi = select(hi, min(hi, (-b + root) / div), a >= 1.e-12f);
    }
    ok &= hi >= lo;
    Float distance = max(lo, min(center, hi)), residual = 1.e6f;
    Float3 n = make_float3(0.f, 0.f, 1.f);
    // Bound the iteration even for a grazing contact. Reject nonconverged
    // rays instead of reporting the vertex plane as an intersection.
    $for(k, 20u) {
        const Float3 p = o + distance * d;
        const auto sag = surface_sag(t, i, p.xy(), open, radius);
        const Float f = p.z - sag.height;
        residual = abs(f);
        n = make_float3(-p.xy() * sag.twice_slope, 1.f);
        $if((residual <= 4.e-6f) | (k == 19u)) {
            $break;
        };
        const Bool above = f * d.z > 0.f;
        hi = select(hi, distance, above);
        lo = select(distance, lo, above);
        const Float deriv = dot(n, d);
        const Float next = distance - f / select(deriv, 1.f, abs(deriv) < 1.e-9f);
        distance = select(.5f * (lo + hi), next, (abs(deriv) > 1.e-9f) & (next > lo) & (next < hi));
    };
    return {distance, normalize(n), ok & (residual < 2.e-5f)};
}

inline Contact sphere_hit(Float3 o, Float3 d, Float radius) noexcept {
    const Float b = dot(o, d) + radius * d.z;
    const Float c = dot(o.xy(), o.xy()) + o.z * (o.z + 2.f * radius);
    const Float a = dot(d, d);
    const Float disc = b * b - a * c;
    const Float root = sqrt(max(0.f, disc));
    const Float q = -b - select(root, -root, b < 0.f);
    const Float ts = select(q / a, c / select(q, 1.f, q == 0.f), (d.z * radius > 0.f) == (b >= 0.f));
    const Float3 v = o + ts * d + make_float3(0.f, 0.f, radius);
    return {ts, v * (select(1.f, -1.f, radius < 0.f) * rsqrt(max(dot(v, v), 1.e-16f))),
            (disc > 0.f) & (v.z * radius > 0.f)};
}

inline Contact contact(const Data &t, UInt i, UInt kind, Float3 o, Float3 d, Float open, bool has_asphere,
                       bool has_sphere, std::optional<spec::Shape> fixed) noexcept {
    const Float r = t.get(i + slot::radius);
    Contact h{-o.z / select(d.z, 1.f, d.z == 0.f), make_float3(0.f, 0.f, 1.f), d.z != 0.f};
    if (fixed) {
        if (*fixed == spec::Shape::sphere) {
            h = sphere_hit(o, d, r);
        } else if (*fixed == spec::Shape::asphere) {
            h = asphere_hit(t, i, o, d, r, open);
        }
    } else if (has_sphere) {
        $if(kind == unsigned(spec::Shape::sphere)) {
            h = sphere_hit(o, d, r);
        };
    }
    if (!fixed && has_asphere) {
        $if(kind == unsigned(spec::Shape::asphere)) {
            h = asphere_hit(t, i, o, d, r, open);
        };
    }
    {
        const Float2 xy = o.xy() + h.distance * d.xy();
        const Bool circle = dot(xy, xy) <= open * open;
        if (t.key.polygon) {
            h.valid &= select(circle, iris(t, xy, open), kind == unsigned(spec::Shape::stop));
        } else {
            h.valid &= circle;
        }
    }
    return h;
}
} // namespace psycles::render::detail::optics
