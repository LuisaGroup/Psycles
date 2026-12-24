#include "projection.h"

#include <luisa/dsl/rtx/ray.h>
#include <luisa/dsl/syntax.h>
#include <optional>
#include <stdexcept>
#include <utility>
#include <psycles/render/math/transform.h>
#include <psycles/render/lenses/compound.h>
#include <psycles/render/lenses/table.h>

namespace psycles::luisa_backend::detail::optics {
using namespace luisa::compute;
namespace lens=lenses;

struct Dsl {
    using Float=luisa::compute::Float;
    using Bool=luisa::compute::Bool;
    static Float choose(Float f,Float t,Bool b) noexcept { return select(f,t,b); }
    static Float root(Float x) noexcept { return sqrt(x); }
    static Float nonnegative(Float x) noexcept { return max(x,0.f); }
    static Float absolute(Float x) noexcept { return abs(x); }
};

struct CameraSample {
    Var<luisa::compute::Ray> ray;
    Float dP,dD,weight;
};

[[nodiscard]] inline CameraSample project(
    LensTable calibration,const LensParameters &parameters,
    Float2 raster,Float2 aperture_sample,const std::optional<Float> &wavelength_nm) noexcept {
    const auto &table=calibration.data;
    const auto header=calibration.offset+lens::lens_header;
    const auto pupils=calibration.offset+lens::pupil_base;
    const auto surfaces=calibration.offset+lens::surface_base;
    const UInt count=cast<unsigned>(table.read(header));
    const Float diagonal=table.read(header+1u);
    const Float scale=table.read(header+2u);
    const Float rear_z=table.read(surfaces);
    const Float opening=table.read(surfaces+2u);
    const Float2 extent=make_float2(cast<float>(parameters.full_width),cast<float>(parameters.full_height));
    // Cycles raster is bottom-up. A real sensor receives an inverted image.
    const Float pitch=diagonal/length(extent);
    const Float2 film=(.5f*extent-raster)*pitch;
    constexpr auto n=contract::CompoundLens::ring_count;
    const UInt ring=min(cast<unsigned>(length(film)*(2.f*n)/diagonal),n-1u);
    const UInt base=pupils+4u*ring;
    const auto pupil=lens::sample_pupil<Dsl>(
        film.x,film.y,opening,scale,aperture_sample.x,aperture_sample.y,
        table.read(base),table.read(base+1u),table.read(base+2u),table.read(base+3u));

    // Differentiate at fixed physical pupil, time and sensor pitch. A
    // neighboring ray clipped by an aperture still has a geometric
    // continuation on the unbounded spherical surface.
    const auto sensor=[&](Float2 p) noexcept {
        return lens::initial_ray<Dsl>(p.x,p.y,pupil.x,pupil.y,rear_z);
    };
    auto center=sensor(film);
    auto dx=sensor(film-make_float2(pitch,0.f));
    auto dy=sensor(film-make_float2(0.f,pitch));
    const Float cos0=center.dz;
    std::optional<Float> coordinate;
    if (wavelength_nm) { coordinate.emplace(lens::dispersion_coordinate(*wavelength_nm)); }
    $for(i,count) {
        const UInt at=surfaces+4u*i;
        const Float z=table.read(at),r=table.read(at+1u),radius=table.read(at+2u);
        Float eta=table.read(at+3u);
        if (coordinate) {
            const UInt ab=surfaces+4u*count+2u*i;
            eta=lens::relative_ior<Float>(eta,table.read(ab),table.read(ab+1u),*coordinate);
        }
        center=lens::step<Dsl>(center,z,r,radius,eta);
        dx=lens::step<Dsl>(dx,z,r,1.e12f,eta);
        dy=lens::step<Dsl>(dy,z,r,1.e12f,eta);
    };
    const auto t=parameters.camera_transform;
    const auto frame=make_float4x4(t[0u],t[1u],-t[2u],t[3u]);
    const auto direction=[&](const lens::Ray<Dsl> &p) noexcept {
        return normalize(cycles_transform::direction(frame,make_float3(p.dx,p.dy,p.dz)));
    };
    const auto offset=[&](const lens::Ray<Dsl> &p) noexcept {
        const Float3 delta=make_float3(p.x-center.x,p.y-center.y,p.z-center.z);
        return length(cycles_transform::direction(frame,delta));
    };
    const Float3 d=direction(center);
    const Float3 o=cycles_transform::point(frame,make_float3(center.x,center.y,center.z));
    const Float norm=1.f/max(cast<float>(dx.valid)+cast<float>(dy.valid),1.f);
    const Float dP=norm*(select(0.f,offset(dx),dx.valid)+select(0.f,offset(dy),dy.valid));
    const Float dD=norm*(select(0.f,length(d-direction(dx)),dx.valid)+select(0.f,length(d-direction(dy)),dy.valid));
    const Float weight=lens::sensor_weight<Dsl>(cos0,rear_z,pupil.pdf,center.valid);
    // Count clipped samples as black without ever intersecting scene geometry.
    return {make_ray(o,d,0.f,select(0.f,parameters.camera_far,center.valid)),dP,dD,weight};
}
} // namespace psycles::luisa_backend::detail::optics

namespace psycles::luisa_backend::detail {
namespace {

class CompoundProjection final : public LensPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "compound_lens"; }

    [[nodiscard]] LensSupport support(const contract::CameraDesc &camera) const override {
        const auto &lens = camera.model.compound_lens;
        if (camera.projection != contract::CameraProjection::perspective ||
            camera.model.kind != contract::CameraModelKind::compound_lens || !lens || !lens->valid()) {
            throw std::invalid_argument{"A compound lens needs a calibrated perspective camera."};
        }
        return {.geometric_dispersion = !lens->dispersion.empty()};
    }

    [[nodiscard]] CameraRaySample project(const LensSample &sample) const noexcept override {
        using namespace luisa::compute;
        const auto raster = make_float2(cast<float>(sample.full_x) + sample.jitter_x,
                                        cast<float>(sample.cycles_y) + sample.jitter_y);
        std::optional<Float> wavelength;
        if (sample.wavelengths_nm) wavelength.emplace(sample.wavelengths_nm->hero());
        auto hit = optics::project(sample.calibration, sample.parameters, raster,
                                   sample.lens_time_sample.yz(), wavelength);
        return {std::move(hit.ray), hit.dP, hit.dD, std::move(hit.weight)};
    }
};

} // namespace

std::shared_ptr<const LensPlugin> make_compound_lens() {
    return std::make_shared<CompoundProjection>();
}

} // namespace psycles::luisa_backend::detail
