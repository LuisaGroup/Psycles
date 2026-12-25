#include "program.h"

#include <psycles/render/lenses/aperture.h>
#include <psycles/render/lenses/zernike.h>

namespace psycles::render::detail::optics {
namespace {
Frame3 wave_axes(const Data &t) {
    if (!t.key.posed) {
        return {make_float3(1.f, 0.f, 0.f), make_float3(0.f, 1.f, 0.f), make_float3(0.f, 0.f, 1.f)};
    }
    const UInt frame = t.offset(slot::pupil_frame);
    return {t.triple(frame), t.triple(frame + 3u), t.triple(frame + 6u)};
}

Float2 phase_gradient(const Data &t, const Gate &g, Float2 pupil, Float reference, size_t i) {
    const Float q = t.field(slot::phase_reference) / g.nm;
    const Float chroma = q * q - 1.f;
    const UInt terms = t.offset(slot::first_mode);
    const auto &mode = t.key.modes[i];
    const auto z = spec::zernike<Float>(mode.n, mode.m, pupil.x, pupil.y);
    const UInt address = terms + slot::mode_stride * unsigned(i);
    Float power = t.get(address);
    if (mode.chromatic) {
        power += chroma * (t.get(address + 1u) + chroma * t.get(address + 2u));
    }
    return make_float2(z.dx, z.dy) * (power * 1.e-6f / reference);
}

} // namespace

void residual(const Data &t, const Gate &g, Beam &ray, Beam &dx, Beam &dy) noexcept {
    const Float r = t.field(slot::pupil_reference), z = t.field(slot::phase_plane);
    const Float distance = (z - ray.p.z) / max(ray.d.z, 1.e-12f);
    const Float2 x = ray.p.xy() + distance * ray.d.xy();
    const auto slope = [&](Float2 q) {
        Float2 delta = make_float2(0.f);
        for (size_t i = 0; i < t.key.modes.size(); ++i) {
            delta += phase_gradient(t, g, q / r, r, i);
        }
        return delta;
    };
    const Float2 grad = slope(x);
    const Float2 m = ray.d.xy() + grad;
    const Float k = 1.f - dot(m, m);
    const Float axial = sqrt(max(0.f, k));
    ray.ok &= (ray.d.z > 0.f) & (dot(x, x) <= r * r) & (distance >= 0.f) & (k > 0.f);
    const auto adjust = [&](Beam &b) {
        const Float3 shift = b.p + distance * b.d;
        const Float3 side = ray.d + b.d;
        const Float dt = -shift.z / max(side.z, 1.e-12f);
        const Float2 dp = shift.xy() + dt * side.xy();
        const Float2 dm = b.d.xy() + (slope(x + dp) - grad);
        const Float change = -dot(2.f * m + dm, dm);
        const Float dz = change / max(1.e-12f, axial + sqrt(max(0.f, k + change)));
        b.ok &= ray.ok & (side.z > 0.f) & (distance + dt >= 0.f) & (k + change > 0.f);
        b.p = make_float3(dp, 0.f);
        b.d = make_float3(dm, dz);
    };
    adjust(dx);
    adjust(dy);
    ray.p = make_float3(x, z);
    ray.d = select(ray.d, make_float3(m, axial), ray.ok);
}

Bundle wavefront(const Data &t, const Gate &g) noexcept {
    const auto frame = wave_axes(t);
    const Float3 vertex = make_float3(t.field(slot::shift_x), t.field(slot::shift_y), t.field(slot::rear));
    const Float f = t.field(slot::focal), r = t.field(slot::iris);
    const Float2 local = lenses::sample_aperture(g.pupil, 0u, 0.f) * r;
    const Float3 hit = frame.world(make_float3(local, 0.f));
    const Float3 origin = vertex + hit;
    const Float reference = t.field(slot::pupil_reference);
    const Float2 pupil = local / reference;
    // Contract the pupil polynomial at fixed aperture, focus and wavelength.
    // All three differential rays see the same physical point.
    std::vector<Float2> slopes;
    slopes.reserve(t.key.modes.size());
    for (size_t i = 0; i < t.key.modes.size(); ++i) {
        slopes.emplace_back(phase_gradient(t, g, pupil, reference, i));
    }
    const auto evaluate = [&](Float2 film) -> Beam {
        const Float2 field = -film * (2.f / t.field(slot::diagonal));
        const Float rr = dot(field, field);
        const Float warp = rr * (t.field(slot::radial_1) + rr * t.field(slot::radial_2));
        const Float3 sensor = make_float3(film, 0.f) - vertex;
        const Float s = -dot(frame.n, sensor);
        const Float3 object = sensor + (sensor + s * frame.n) * warp;
        // Homogeneous conjugate stays finite at s = f and for virtual images.
        const Float3 d = normalize(-f * object - (s - f) * hit);
        Float2 momentum = make_float2(dot(frame.u, d), dot(frame.v, d));
        for (size_t i = 0; i < t.key.modes.size(); ++i) {
            const auto &mode = t.key.modes[i];
            const auto z = spec::zernike<Float>(mode.field_n, mode.field_m, field.x, field.y);
            momentum += slopes[i] * z.value;
        }
        const Float k = 1.f - dot(momentum, momentum);
        const Float3 dir = frame.world(make_float3(momentum, sqrt(max(0.f, k))));
        const Bool ok = (s > 0.f) & (k > 0.f) & (dir.z > 0.f);
        return {origin, select(make_float3(0.f, 0.f, 1.f), dir, ok), ok};
    };
    auto ray = evaluate(g.film);
    auto dx = evaluate(g.film - make_float2(g.pitch, 0.f));
    auto dy = evaluate(g.film - make_float2(0.f, g.pitch));
    const Float3 delta = origin - make_float3(g.film, 0.f);
    const Float dist2 = max(1.e-18f, dot(delta, delta));
    ray.ok &= iris(t, local, r) & (delta.z > 0.f);
    const Float w = 3.14159265359f * r * r * delta.z * dot(frame.n, delta) / (dist2 * dist2);
    return {ray, dx, dy, w};
}
} // namespace psycles::render::detail::optics
