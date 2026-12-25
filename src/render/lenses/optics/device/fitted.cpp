#include "transport.h"
#include <psycles/render/lenses/fit.h>
#include <type_traits>

namespace psycles::render::detail::optics {

namespace {
namespace cal = spec::fitted;

struct Patch {
    const Data &table;
    UInt at, base;
    unsigned stride;
    Float u, v;
    Float2 x;
    [[nodiscard]] Float coefficient(UInt start) const noexcept {
        const UInt i = at + start;
        const auto row = [&](UInt j) { return lerp(table.get(j), table.get(j + stride), u); };
        return lerp(row(i), row(i + cal::fields * stride), v);
    }
    [[nodiscard]] Float value(unsigned i) const noexcept { return coefficient(UInt{i}); }
    [[nodiscard]] Float2 world(Float2 q) const noexcept {
        return make_float2(x.x * q.x - x.y * q.y, x.y * q.x + x.x * q.y);
    }
    [[nodiscard]] Float2 local(Float2 q) const noexcept {
        return make_float2(x.x * q.x + x.y * q.y, x.x * q.y - x.y * q.x);
    }
};

Patch patch(const Data &table, Float2 film, UInt start, Float fraction) {
    const Float radius = length(film);
    const Float r = clamp(radius * (2.f / table.field(slot::diagonal)), 0.f, 1.f) * float(cal::fields - 1u);
    const UInt i = min(cast<unsigned>(r), cal::fields - 2u);
    const unsigned stride = table.key.guided ? cal::spokes : cal::stride;
    return {table,
            start + i * stride,
            start,
            stride,
            r - cast<float>(i),
            fraction,
            select(make_float2(1.f, 0.f), film / max(radius, 1.e-16f), radius > 1.e-9f)};
}

Patch wavelength_patch(const Data &t, const Gate &g) {
    constexpr float lo = 1.f / (830.f * 830.f), hi = 1.f / (360.f * 360.f);
    const Float nm = clamp(g.nm, 360.f, 830.f);
    const Float w = clamp((1.f / (nm * nm) - lo) / (hi - lo), 0.f, 1.f) * float(cal::waves - 1u);
    const UInt band = min(cast<unsigned>(w), cal::waves - 2u);
    const Float v = w - cast<float>(band);
    const unsigned stride = t.key.guided ? cal::spokes : cal::stride;
    const UInt base = t.offset(slot::first_fit) + band * cal::fields * stride;
    return patch(t, g.film, base, v);
}

constexpr unsigned index(unsigned total, unsigned y) noexcept {
    const auto k = total / 2u;
    const auto even = (k + 1u) * (k + total % 2u);
    const auto offset = y % 2u == 0u ? even : total * (total + 1u) / 2u - even;
    return offset + y / 2u;
}
static_assert(index(6, 6) == 15 && index(8, 7) == 19 && index(8, 8) == 24 && index(10, 10) == 35);

// One wavelength bracket applies to all three rays. At ordinary sensor
// pitches the radial cells are either equal or consecutive. Load their
// union once and interpolate with each ray's own field coordinate.
struct FieldUnion {
    const Patch &primary;
    UInt first, last;
    Bool3 upper;
    Float3 fraction;
    [[nodiscard]] Float3 value(unsigned k) const noexcept {
        const auto row = [&](unsigned j) {
            const Float x = primary.table.get(first + k + j);
            const Float y = primary.table.get(first + k + j + cal::stride);
            // 'last' can be 'first', including at the outermost cell.
            const Float z = primary.table.get(last + k + j + cal::stride);
            return lerp(select(make_float3(x), make_float3(y), upper),
                        select(make_float3(y), make_float3(z), upper), fraction);
        };
        return lerp(row(0u), row(cal::fields * cal::stride), primary.v);
    }
};

template <typename A> [[nodiscard]] A zero() noexcept {
    if constexpr (std::is_same_v<A, Float>) {
        return 0.f;
    } else {
        return make_float3(0.f);
    }
}

// Discrete field selection is separate from evaluation of the even and
// odd Cartesian polynomial families. A is a scalar or a pack of three rays.
template <unsigned N, unsigned Base, unsigned Odd = 0, typename Table, typename A>
A polynomial(const Table &p, A x, A y) noexcept {
    const A y2 = y * y;
    A value = zero<A>();
    for (int j = int((N - Odd) / 2u * 2u + Odd); j >= int(Odd); j -= 2) {
        A row = zero<A>();
        for (int d = int(N); d >= j; --d) {
            row = row * x + p.value(Base + index(unsigned(d), unsigned(j)));
        }
        value = value * y2 + row;
    }
    if constexpr (Odd) {
        return value * y;
    }
    return value;
}

template <typename A> struct Exit {
    A x, y, dx, dy;
};

template <typename Table, typename A> Exit<A> project_fit(const Table &p, A u, A v) noexcept {
    const A x = polynomial<cal::map_degree, cal::x_base>(p, u, v);
    const A y = polynomial<cal::map_degree, cal::y_base, 1>(p, u, v);
    // The OPD residual is stored divided by the physical exit radius.
    // Its gradient is the transverse optical momentum correction in air.
    A value = zero<A>(), dx = zero<A>(), dy = zero<A>();
    const A y2 = y * y;
    for (int j = int(cal::phase_degree); j >= 0; j -= 2) {
        A row = zero<A>(), gx = zero<A>();
        for (int d = int(cal::phase_degree); d >= j; --d) {
            gx = gx * x + row;
            row = row * x + p.value(cal::opd + index(unsigned(d), unsigned(j)));
        }
        dy = dy * y2 + value;
        dx = dx * y2 + gx;
        value = value * y2 + row;
    }
    return {x, y, dx, 2.f * y * dy};
}

} // namespace

// Proposal only. Sampling a uniform angle and radius R(theta)*sqrt(u)
// has density 1/(pi R(theta)^2) in the rear plane. For a sample from the
// conservative rectangle, evaluate the SAME density at its own azimuth.
lens::Pupil<Dsl> guided_pupil(const Data &t, const Gate &g, Float2 center, Float2 bound) noexcept {
    constexpr float p = 1.f / 16.f;
    constexpr float pi = 3.14159265359f;
    const auto patch = wavelength_patch(t, g);
    const Float2 origin = g.film * t.field(slot::pupil_reference);
    const Bool wide = g.pupil.x < p;
    const Float2 broad = center + bound * (2.f * make_float2(g.pupil.x / p, g.pupil.y) - 1.f);
    const Float2 local = patch.local(broad - origin);
    const Float wide_angle = abs(atan2(local.y, select(local.x, 1.f, dot(local, local) == 0.f)));
    const Float theta = (2.f * pi) * g.pupil.y;
    const Float angle = select(min(theta, 2.f * pi - theta), wide_angle, wide);
    const Float spoke = clamp(angle * (float(cal::spokes - 1u) / pi), 0.f, float(cal::spokes - 1u));
    const UInt i = min(cast<unsigned>(spoke), cal::spokes - 2u);
    const Float radius =
        t.field(slot::iris) * lerp(patch.coefficient(i), patch.coefficient(i + 1u), spoke - cast<float>(i));
    const Float r = radius * sqrt(max(0.f, (g.pupil.x - p) / (1.f - p)));
    const Float2 tight = origin + patch.world(make_float2(cos(theta), sin(theta)) * r);
    const Float2 q = select(tight, broad, wide);
    const Bool in_rect = wide | all(abs(q - center) <= bound);
    const Bool in_map = (!wide) | (dot(local, local) <= radius * radius);
    const Float pdf = select(0.f, p / (4.f * bound.x * bound.y), in_rect) +
                      select(0.f, (1.f - p) / (pi * radius * radius), in_map);
    return {q.x, q.y, pdf};
}

Bundle fitted(const Data &t, const Gate &g) noexcept {
    constexpr float tau = 6.28318530718f;
    const auto primary = wavelength_patch(t, g);
    const Float spoke = 2.f * min(g.pupil.y, 1.f - g.pupil.y) * float(cal::spokes - 1u);
    const UInt i = min(cast<unsigned>(spoke), cal::spokes - 2u);
    const Float edge =
        lerp(primary.coefficient(i + 3u), primary.coefficient(i + 4u), spoke - cast<float>(i));
    const Float theta = tau * g.pupil.y;
    const Float2 pupil = make_float2(cos(theta), sin(theta)) * (edge * sqrt(g.pupil.x));
    const Float radius = t.field(slot::iris), center = t.field(slot::pupil_reference);
    const Float2 q = g.film * center + primary.world(pupil * radius);
    const Float rear = t.field(slot::rear), front = t.field(slot::defocus);
    const Float L = t.field(slot::focus) - front;
    const auto fx = g.film - make_float2(g.pitch, 0.f);
    const auto fy = g.film - make_float2(0.f, g.pitch);
    const auto px = patch(t, fx, primary.base, primary.v);
    const auto py = patch(t, fy, primary.base, primary.v);
    const Float2 ux = px.local((q - fx * center) / radius);
    const Float2 uy = py.local((q - fy * center) / radius);
    const auto emit = [&](const Patch &p, const Exit<Float> &e) -> Beam {
        const Float2 r = make_float2(e.x, e.y) * p.value(2);
        const Float2 o = p.world(r + make_float2(p.value(0), 0.f));
        const Float2 chief = make_float2(L * p.value(1), 0.f);
        const Float2 momentum = normalize(make_float3(chief - r, L)).xy() + make_float2(e.dx, e.dy);
        const Float k = 1.f - dot(momentum, momentum);
        const Float3 dir = make_float3(p.world(momentum), sqrt(max(0.f, k)));
        return {make_float3(o, front), select(make_float3(0.f, 0.f, 1.f), dir, k > 0.f), k > 0.f};
    };
    // Uniform azimuth and radius R(theta)*sqrt(u). The proposal is in
    // rear-plane area, so there is no second exit-pupil determinant.
    const Float area = .5f * tau * edge * edge * radius * radius;
    const Float2 delta = q - g.film;
    const Float dist2 = rear * rear + dot(delta, delta);
    const Float trans =
        clamp(polynomial<cal::trans_degree, cal::power>(primary, Float{pupil.x}, Float{pupil.y}), 0.f, 1.f);
    const Float w = trans * area * rear * rear / (dist2 * dist2);
    if (t.key.shared_fit_fields) {
        const UInt first = luisa::compute::min(primary.at, luisa::compute::min(px.at, py.at));
        const UInt last = luisa::compute::max(primary.at, luisa::compute::max(px.at, py.at));
        const FieldUnion fields{primary, first, last, make_uint3(primary.at, px.at, py.at) > first,
                                make_float3(primary.u, px.u, py.u)};
        const Float3 u = make_float3(pupil.x, ux.x, uy.x), v = make_float3(pupil.y, ux.y, uy.y);
        const auto e = project_fit(fields, u, v);
        return {emit(primary, {e.x.x, e.y.x, e.dx.x, e.dy.x}), emit(px, {e.x.y, e.y.y, e.dx.y, e.dy.y}),
                emit(py, {e.x.z, e.y.z, e.dx.z, e.dy.z}), w};
    }
    const auto single = [&](const Patch &p, Float2 point) {
        return emit(p, project_fit(p, Float{point.x}, Float{point.y}));
    };
    return {single(primary, pupil), single(px, ux), single(py, uy), w};
}

} // namespace psycles::render::detail::optics
