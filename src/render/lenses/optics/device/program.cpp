#include "program.h"

#include <psycles/platform/transform.h>
#include <utility>

namespace psycles::render::detail::optics {

CameraRaySample project_program(const spec::Specialization &key, const LensSample &sample) noexcept {
    const auto &p = sample.parameters;
    std::optional<Packet> packet;
    if (key.packet_attenuation && sample.wavelengths_nm && !sample.geometry_probe) {
        packet.emplace(Packet{*sample.wavelengths_nm, SampledSpectrum::one(sample.wavelengths_nm->dim())});
    }
    const Data t{sample.calibration, key, packet ? &*packet : nullptr};
    const Float2 extent = make_float2(cast<float>(p.full_width), cast<float>(p.full_height));
    const Float pitch = t.field(slot::diagonal) / length(extent);
    const Gate gate{(.5f * extent - sample.raster) * pitch, pitch,
                    sample.wavelengths_nm ? Float{sample.wavelengths_nm->hero()} : Float{587.5618f},
                    sample.lens_time_sample.yz()};
    const auto b = propagate(t, gate, sample.rng_hash,
                             sample.geometry_probe ? nullptr : std::addressof(sample.sample_index));
    const auto tr = p.camera_transform;
    const auto frame = make_float4x4(tr[0u], tr[1u], -tr[2u], tr[3u]);
    const auto world = [&](Float3 v) { return platform::transform::direction(frame, v); };
    const auto o = platform::transform::point(frame, b.position() * .001f);
    const Float3 d = normalize(world(b.primary.d));
    const auto pos = [&](const Beam &v) { return select(0.f, length(world(b.dp(v) * .001f)), v.ok); };
    const auto dir = [&](const Beam &v) {
        const Float3 delta = b.offsets ? normalized_difference(world(b.primary.d), world(v.d))
                                       : Float3{normalize(world(v.d)) - d};
        return select(0.f, length(delta), v.ok);
    };
    const Float norm = 1.f / max(cast<float>(b.dx.ok) + cast<float>(b.dy.ok), 1.f);
    const Float dp = (pos(b.dx) + pos(b.dy)) * norm, dd = (dir(b.dx) + dir(b.dy)) * norm;
    const Bool valid = b.primary.ok & (b.weight > 0.f);
    auto ray = make_ray(o, d, 0.f, select(0.f, p.camera_far, valid));
    Float weight = select(0.f, b.weight, valid);
    if (packet) {
        packet->attenuation *= weight;
        return {std::move(ray), dp, dd, std::move(packet->attenuation)};
    }
    return {std::move(ray), dp, dd, std::move(weight)};
}

} // namespace psycles::render::detail::optics
