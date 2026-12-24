#pragma once

#include "../../luisa/path_tracer_types.h"

#include <luisa/dsl/rtx/ray.h>
#include <luisa/dsl/syntax.h>
#include <optional>
#include <psycles/luisa/cycles_transform.h>
#include <psycles/sampling/compound_lens.h>
#include <psycles/sampling/compound_lens_table.h>

namespace psycles::luisa_backend::detail::optics {
using namespace luisa::compute;
namespace lens=sampling::lens;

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
    const BufferFloat &table,const Var<RenderKernelParameters> &parameters,
    Float2 raster,Float2 aperture_sample,const std::optional<Float> &wavelength_nm) noexcept {
    const UInt count=cast<unsigned>(table.read(lens::lens_header));
    const Float diagonal=table.read(lens::lens_header+1u);
    const Float scale=table.read(lens::lens_header+2u);
    const Float rear_z=table.read(lens::surface_base);
    const Float opening=table.read(lens::surface_base+2u);
    const Float2 extent=make_float2(cast<float>(parameters.full_width),cast<float>(parameters.full_height));
    // Cycles raster is bottom-up. A real sensor receives an inverted image.
    const Float pitch=diagonal/length(extent);
    const Float2 film=(.5f*extent-raster)*pitch;
    constexpr auto n=contract::CompoundLens::ring_count;
    const UInt ring=min(cast<unsigned>(length(film)*(2.f*n)/diagonal),n-1u);
    const UInt base=lens::pupil_base+4u*ring;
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
        const UInt at=lens::surface_base+4u*i;
        const Float z=table.read(at),r=table.read(at+1u),radius=table.read(at+2u);
        Float eta=table.read(at+3u);
        if (coordinate) {
            const UInt ab=lens::surface_base+4u*count+2u*i;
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
