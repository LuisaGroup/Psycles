// SPDX-License-Identifier: Apache-2.0
#include <psycles/render/spectra/illuminant_atlas.h>
#include <algorithm>
#include <stdexcept>

namespace psycles::luisa_backend::cycles_spectrum {
using namespace luisa::compute;
namespace lut = io::illuminants;

void IlluminantAtlas::upload(Device &device, Stream &stream,
                             std::span<const io::LinearLightSpace> profiles,
                             IlluminantFilter mode) {
    if (!spaces.empty() || profiles.empty() || profiles.size()>lut::profiles) {
        throw std::invalid_argument("Invalid illuminant atlas");
    }
    luisa::vector<luisa::float4> data(profiles.size()*lut::entries);
    const float z=lut::entry(0u,lut::blend_index).w;
    for (unsigned slot=0;slot<profiles.size();++slot) {
        const unsigned id=static_cast<unsigned>(profiles[slot]);
        if (id>=lut::profiles || lut::entry(id,lut::blend_index).w!=z ||
            std::find(profiles.begin(),profiles.begin()+slot,profiles[slot])!=profiles.begin()+slot) {
            throw std::invalid_argument("Invalid or repeated source colour space");
        }
        for (unsigned n=0;n<lut::entries;++n) {
            const auto e=lut::entry(id,n);
            data[lut::entries*slot+n]=luisa::make_float4(e.x,e.y,e.z,e.w);
        }
    }
    filter=mode;
    z_fraction=z;
    if (filter==IlluminantFilter::trilinear) {
        const auto depth=lut::faces*lut::planes*static_cast<unsigned>(profiles.size());
        texture=device.create_volume<float>(PixelStorage::FLOAT4,lut::edge,lut::edge,depth,1u);
        sampler=device.create_bindless_array(1u);
        sampler.emplace_on_update(0u,texture,Sampler::linear_point_edge());
        stream << texture.copy_from(data.data()) << sampler.update() << synchronize();
    } else {
        coefficients=device.create_buffer<luisa::float4>(data.size());
        stream << coefficients.copy_from(luisa::span<const luisa::float4>{data}) << synchronize();
    }
    spaces.assign(profiles.begin(),profiles.end());
}

Float4 IlluminantAtlas::fit(Expr<unsigned> offset,Expr<luisa::float3> source) const noexcept {
    const Float3 c=luisa::compute::max(source,make_float3(0.f));
    const Bool red=(c.x>c.y)&(c.x>c.z);
    const Bool green=(c.y>=c.x)&(c.y>c.z);
    const UInt face=select(select(2u,1u,green),0u,red);
    const Float peak=luisa::compute::max(c.x,luisa::compute::max(c.y,c.z));
    const Float scale=select(peak,1.f,peak==0.f);
    const Float x=select(select(c.x,c.z,green),c.y,red)/scale*float(lut::edge-1u);
    const Float y=select(select(c.y,c.x,green),c.z,red)/scale*float(lut::edge-1u);
    const UInt base=offset+face*(lut::planes*lut::plane);
    Float3 k=make_float3(0.f);
    if (filter==IlluminantFilter::trilinear) {
        const float depth=float(lut::faces*lut::planes*spaces.size());
        const Float z=cast<float>(base/lut::plane)+(.5f+z_fraction);
        const Float3 uvw=make_float3((x+.5f)/float(lut::edge),(y+.5f)/float(lut::edge),z/depth);
        k=sampler->tex3d(0u).sample(uvw,0.f).xyz();
    } else {
        const UInt i=luisa::compute::min(cast<unsigned>(x),lut::edge-2u);
        const UInt j=luisa::compute::min(cast<unsigned>(y),lut::edge-2u);
        const Float u=x-cast<float>(i),v=y-cast<float>(j);
        const UInt at=base+j*lut::edge+i;
        const auto pair=[&](unsigned delta) noexcept {
            const Float3 a=coefficients->read(at+delta).xyz();
            const Float3 b=coefficients->read(at+delta+1u).xyz();
            return (1.f-u)*a+u*b;
        };
        const auto layer=[&](unsigned delta) noexcept {
            return (1.f-v)*pair(delta)+v*pair(delta+lut::edge);
        };
        k=(1.f-z_fraction)*layer(0u)+z_fraction*layer(lut::plane);
    }
    // For neutral RGB the normalized spectrum is exactly one half.
    const Bool neutral=(c.x==c.y)&(c.y==c.z);
    return make_float4(select(k,make_float3(0.f),neutral),peak);
}

Float4 IlluminantAtlas::sample(Expr<unsigned> offset,Expr<luisa::float4> fit_value,
                               Expr<luisa::float4> lambda_nm) const noexcept {
    const Float4 c=fit_value, wl=lambda_nm;
    const auto d=[&](Expr<float> nm) noexcept -> Float {
        const UInt i=cast<unsigned>(luisa::compute::clamp(floor(nm+.5f)-360.f,0.f,float(lut::samples-1u)));
        Float value=0.f;
        if (filter==IlluminantFilter::trilinear) {
            value=sampler->tex3d(0u).read(make_uint3(i%lut::edge,i/lut::edge,offset/lut::plane)).w;
        } else {
            value=coefficients->read(offset+i).w;
        }
        return select(0.f,value,(nm>=359.5f)&(nm<830.5f));
    };
    const Float4 day=make_float4(d(wl.x),d(wl.y),d(wl.z),d(wl.w));
    const Float4 t=fma(fma(make_float4(c.x),wl,make_float4(c.y)),wl,make_float4(c.z));
    return (c.w*(1.f+t/sqrt(1.f+t*t)))*day;
}
} // namespace psycles::luisa_backend::cycles_spectrum
