#pragma once

#include <psycles/render/lenses/lens.h>
#include <psycles/render/lenses/prescription.h>

#include <optional>

namespace psycles::render::detail::optics {
namespace spec = ::psycles::render::lenses::optics;
namespace slot = spec::abi;
using namespace luisa::compute;

namespace lens = lenses;

struct Dsl {
    using Float=luisa::compute::Float;
    using Bool=luisa::compute::Bool;
    static Float choose(Float f,Float t,Bool b) noexcept { return select(f,t,b); }
    static Float root(Float x) noexcept { return sqrt(x); }
    static Float nonnegative(Float x) noexcept { return max(x,0.f); }
    static Float absolute(Float x) noexcept { return abs(x); }
};

// Present only for a ray whose directions are independent of wavelength.
// A path through dispersive geometry has already selected a single hero.
struct Packet {
    const SampledSpectrum &wavelengths;
    SampledSpectrum attenuation;
};

struct Data {
    LensTable calibration;
    const spec::Specialization &key;
    Packet *packet{};
    [[nodiscard]] Float get(Expr<unsigned> i) const noexcept {
        return calibration.data.read(calibration.offset + i);
    }
    [[nodiscard]] Float field(unsigned i) const noexcept {
        return calibration.data.read(calibration.offset + i);
    }
    [[nodiscard]] UInt offset(unsigned i) const noexcept { return cast<unsigned>(field(i)); }
    [[nodiscard]] Float3 triple(Expr<unsigned> i) const noexcept {
        return make_float3(get(i), get(i + 1u), get(i + 2u));
    }
};
struct Beam {
    Float3 p, d;
    Bool ok;
};
// normalize(a+b)-normalize(a), retaining the finite change even when b
// is much smaller than the sensor-to-pupil distance.
inline Float3 normalized_difference(Float3 a, Float3 b) noexcept {
    const Float n = rsqrt(max(dot(a, a), 1.e-24f));
    const Float q = dot(2.f * a + b, b) * n * n;
    const Float k = sqrt(max(1.e-20f, 1.f + q));
    return (b - a * (q / (1.f + k))) * (n / k);
}

struct Bundle {
    Beam primary, dx, dy;
    Float weight;
    // Keep the optical track length out of the two sub-pixel differences.
    // Physical propagation uses the local axial coordinate of the last face.
    std::optional<Float> origin_z{};
    bool offsets{};
    [[nodiscard]] Float3 dp(const Beam &v) const noexcept {
        return offsets ? Float3{v.p} : Float3{v.p - primary.p};
    }
    [[nodiscard]] Float3 dd(const Beam &v) const noexcept {
        return offsets ? Float3{v.d} : Float3{v.d - primary.d};
    }
    [[nodiscard]] Float3 position() const noexcept {
        if (origin_z) {
            return make_float3(primary.p.xy(), primary.p.z + *origin_z);
        }
        return primary.p;
    }
};
struct Gate {
    Float2 film;
    Float pitch, nm;
    Float2 pupil;
};
struct Frame3 {
    Float3 u, v, n;
    [[nodiscard]] Float3 local(Float3 p) const noexcept {
        return make_float3(dot(p, u), dot(p, v), dot(p, n));
    }
    [[nodiscard]] Float3 world(Float3 p) const noexcept { return p.x * u + p.y * v + p.z * n; }
};
[[nodiscard]] inline Bool iris(const Data &t, Float2 x, Float radius) noexcept {
    if (!t.key.polygon) {
        return dot(x, x) <= radius * radius;
    }
    const Float sector = 6.28318530718f / t.field(slot::blade_count);
    const Float a = atan2(x.y, x.x) - t.field(slot::blade_angle);
    const Float phi = a - sector * floor(a / sector + .5f);
    return length(x) * cos(phi) <= radius * cos(.5f * sector);
}
[[nodiscard]] Bundle physical(const Data &, const Gate &, const UInt &hash,
                              const UInt *sample_index) noexcept;
void residual(const Data &, const Gate &, Beam &, Beam &, Beam &) noexcept;
[[nodiscard]] Bundle wavefront(const Data &, const Gate &) noexcept;
[[nodiscard]] Bundle fitted(const Data &, const Gate &) noexcept;
[[nodiscard]] inline Bundle propagate(const Data &t, const Gate &g, const UInt &seed,
                                      const UInt *index) noexcept {
    if (t.key.model == spec::Model::wavefront) {
        return wavefront(t, g);
    }
    if (t.key.model == spec::Model::fitted) {
        return fitted(t, g);
    }
    return physical(t, g, seed, index);
}
[[nodiscard]] CameraRaySample project_program(const spec::Specialization &, const LensSample &) noexcept;
} // namespace psycles::render::detail::optics
