#pragma once
#include "program.h"

// The shared scalar templates need the DSL operators at their definition.
#include <psycles/render/lenses/compound.h>
#include <psycles/render/samplers/address.h>

namespace psycles::render::detail::optics {
struct Route {
    Int4 bounce;
    Float reciprocal;
};

inline Route route(const Data &t, const UInt &hash, const UInt &index) noexcept {
    const UInt table = t.offset(slot::first_path);
    // The high 24 bits form an independent discrete variate. Changing the
    // path order never advances the camera or path sampler.
    const UInt ticket = samplers::hash_hp_seeded_uint(index, hash ^ 0x6de76dc1u) >> 8u;
    UInt first = 0u, last = t.offset(slot::path_count);
    $while(first < last) {
        const UInt mid = (first + last) >> 1u;
        const UInt end = cast<unsigned>(t.get(table + slot::path_stride * mid));
        first = select(first, mid + 1u, ticket >= end);
        last = select(mid, last, ticket >= end);
    };
    const UInt p = table + slot::path_stride * first;
    const auto item = [&](unsigned j) { return cast<int>(t.get(p + j)); };
    return {make_int4(item(2), item(3), item(4), item(5)), t.get(p + 1u)};
}

struct OpticalIndex {
    Float n, sigma;
};
inline OpticalIndex medium(const Data &t, UInt mat, Float nm) noexcept {
    const UInt base = t.offset(slot::first_medium) + mat * (2u * slot::wavelengths);
    if (!t.key.wavelength) {
        return {t.get(base), 0.f};
    }
    const Float x = clamp(nm - float(slot::lambda_min), 0.f, float(slot::wavelengths - 1));
    const UInt j = min(cast<unsigned>(x), slot::wavelengths - 2u);
    const Float f = x - cast<float>(j);
    const UInt addr = base + 2u * j;
    return {lerp(t.get(addr), t.get(addr + 2u), f),
            t.key.absorption ? Float{lerp(t.get(addr + 1u), t.get(addr + 3u), f)} : Float{0.f}};
}
inline Float bare_reflection(Float n0, Float n1, Float ci, Float ct) noexcept {
    const Float rs = (n0 * ci - n1 * ct) / max(n0 * ci + n1 * ct, 1.e-16f);
    const Float rp = (n1 * ci - n0 * ct) / max(n1 * ci + n0 * ct, 1.e-16f);
    return .5f * (rs * rs + rp * rp);
}
inline Float film_power(const Data &t, UInt base, Float nm, Float n0, Float n1, Float ci, Bool reverse,
                        Bool mirror) noexcept {
    const Float low = min(n0, n1), high = max(n0, n1);
    const Float u2 = n0 * n0 * max(0.f, 1.f - ci * ci);
    const Float x =
        select(sqrt(max(0.f, 1.f - u2 / (low * low))),
               -sqrt(max(0.f, (u2 - low * low) / max(1.e-16f, high * high - low * low))), u2 > low * low);
    constexpr unsigned steps = slot::angular_steps;
    constexpr unsigned stride = 3u * (2u * steps + 1u);
    const Float a = clamp((x + 1.f) * float(steps), 0.f, 2.f * float(steps));
    const Float l =
        clamp((nm - float(slot::lambda_min)) / float(slot::lambda_step), 0.f, float(slot::film_bins - 1u));
    // A 4x4 Lagrange stencil retains narrow reflection minima. Keep it
    // on one side of the critical angle. Use an endpoint stencil rather
    // than clamping repeated taps at normal incidence or at a band edge.
    const UInt origin = select(0u, steps, a >= float(steps));
    const UInt ia = clamp(cast<unsigned>(a), origin + 1u, origin + steps - 2u) - 1u;
    // film_bins is the number of samples; the last legal stencil starts at
    // film_bins-4. Unlike the angular index it is not an inclusive bound.
    static_assert(slot::film_bins >= 4 && steps >= 3);
    const UInt il = clamp(cast<unsigned>(l), 1u, slot::film_bins - 3u) - 1u;
    const UInt at = base + stride * il + 3u * ia;
    const auto weights = [](Float f) {
        const Float a = f - 1.f, b = f - 2.f, c = f - 3.f;
        return make_float4(-a * b * c * (1.f / 6.f), f * b * c * .5f, -f * a * c * .5f,
                           f * a * b * (1.f / 6.f));
    };
    const auto wa = weights(a - cast<float>(ia)), wl = weights(l - cast<float>(il));
    const auto response = [&](UInt component) {
        const auto row = [&](unsigned k) {
            const UInt ptr = at + k * stride + component;
            return dot(wa, make_float4(t.get(ptr), t.get(ptr + 3u), t.get(ptr + 6u), t.get(ptr + 9u)));
        };
        return clamp(dot(wl, make_float4(row(0), row(1), row(2), row(3))), 0.f, 1.f);
    };
    // In a lossless stack both directions have the same R. Store the
    // small term directly; subtracting a nearly unit T would lose ghosts.
    if (!t.key.absorbing_film) {
        const Float r = select(1.f, response(0u), x > 0.f);
        return select(1.f - r, r, mirror);
    }
    // In a dissipative stack T is reciprocal but R need not be. Interpolate
    // the same T in both directions and enforce passivity after interpolation.
    const Float tr = select(0.f, response(2u), x > 0.f);
    if (t.key.transport == spec::Transport::direct) {
        return tr;
    }
    Float power = tr;
    $if(mirror) {
        power = min(1.f - tr, response(cast<unsigned>(reverse)));
    };
    return power;
}

[[nodiscard]] lens::Pupil<Dsl> guided_pupil(const Data &, const Gate &, Float2, Float2) noexcept;

// Rear plane proposal. Use an axis-aligned spatial grid, never a rotated
// annulus for a tilted or decentered assembly. Both densities evaluate the
// same physical area in square millimetres.
inline lens::Pupil<Dsl> pupil_point(const Data &t, const Gate &g) noexcept {
    const Float2 c = make_float2(t.field(slot::rear_x), t.field(slot::rear_y));
    const Float2 r = make_float2(t.field(slot::rear_rx), t.field(slot::rear_ry));
    const Float z = t.field(slot::rear), zmin = t.field(slot::safe_min_z);
    const Float2 bound = r * (z / zmin) + abs(g.film - c) * abs(z / zmin - 1.f) + 1.e-4f;
    if (t.key.guided) {
        return guided_pupil(t, g, c, bound);
    }
    constexpr unsigned dim = slot::pupil_grid;
    const Float2 uv = clamp(g.film / t.field(slot::diagonal) + .5f, 0.f, 1.f);
    const UInt x = min(cast<unsigned>(uv.x * float(dim)), dim - 1u);
    const UInt y = min(cast<unsigned>(uv.y * float(dim)), dim - 1u);
    const UInt b = t.offset(slot::boxes) + 4u * (y * dim + x);
    const Float2 lo = make_float2(t.get(b), t.get(b + 2u));
    const Float2 hi = make_float2(t.get(b + 1u), t.get(b + 3u));
    const Float2 w = hi - lo;
    constexpr float p = 1.f / 16.f;
    const Float2 wide = c + bound * (2.f * make_float2(g.pupil.x / p, g.pupil.y) - 1.f);
    const Float2 tight = lo + w * make_float2((g.pupil.x - p) / (1.f - p), g.pupil.y);
    const Float2 q = select(tight, wide, g.pupil.x < p);
    const Float pw = select(0.f, p / (4.f * bound.x * bound.y), all(abs(q - c) <= bound));
    const Float pn = select(0.f, (1.f - p) / (w.x * w.y), all(q >= lo) & all(q <= hi));
    return {q.x, q.y, pw + pn};
}
} // namespace psycles::render::detail::optics
