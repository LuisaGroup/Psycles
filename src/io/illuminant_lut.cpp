// SPDX-License-Identifier: Apache-2.0
#include <psycles/io/illuminant_lut.h>
#include <algorithm>
#include <bit>
#include <cmath>

namespace psycles::io::illuminants {
namespace {
constexpr unsigned stride=entries*3u+samples+1u;
const std::uint32_t encoded[]{
#include "../../third_party/pbrt/illuminants.inl"
};
static_assert(sizeof(encoded)==profiles*stride*sizeof(float));

Vec3f blend(float t,Vec3f a,Vec3f b) noexcept {
    const float s=1.f-t;
    return {s*a.x+t*b.x,s*a.y+t*b.y,s*a.z+t*b.z};
}
} // namespace

Vec4f entry(unsigned profile,unsigned index) noexcept {
    if (profile>=profiles || index>=entries) { return {}; }
    const auto *base=encoded+profile*stride;
    const auto *c=base+index*3u;
    return {std::bit_cast<float>(c[0]),std::bit_cast<float>(c[1]),
            std::bit_cast<float>(c[2]),
            index<=blend_index ? std::bit_cast<float>(base[entries*3u+index]) : 0.f};
}

float evaluate(LinearLightSpace space,Vec3f rgb,float lambda_nm) noexcept {
    const auto profile=static_cast<unsigned>(space);
    if (profile>=profiles || !(lambda_nm>=359.5f && lambda_nm<830.5f)) { return 0.f; }
    const float c[]={std::max(0.f,rgb.x),std::max(0.f,rgb.y),std::max(0.f,rgb.z)};
    const auto index=static_cast<unsigned>(std::lround(lambda_nm)-360);
    const float day=entry(profile,index).w;
    if (c[0]==c[1] && c[1]==c[2]) { return c[0]*day; }
    // Highest channel wins ties, including at face boundaries.
    const unsigned f=c[2]>=c[0] && c[2]>=c[1] ? 2u : (c[1]>=c[0] ? 1u : 0u);
    const float u=(c[(f+1u)%3u]/c[f])*float(edge-1u);
    const float v=(c[(f+2u)%3u]/c[f])*float(edge-1u);
    const unsigned i=std::min(unsigned(u),edge-2u), j=std::min(unsigned(v),edge-2u);
    const float du=u-float(i),dv=v-float(j);
    const unsigned start=f*planes*plane+j*edge+i;
    const auto pair=[&](unsigned a) {
        const auto ca=entry(profile,a),cb=entry(profile,a+1u);
        return blend(du,{ca.x,ca.y,ca.z},{cb.x,cb.y,cb.z});
    };
    const auto layer=[&](unsigned a){return blend(dv,pair(a),pair(a+edge));};
    const Vec3f k=blend(entry(profile,blend_index).w,layer(start),layer(start+plane));
    const float t=std::fma(std::fma(k.x,lambda_nm,k.y),lambda_nm,k.z);
    // Multiply back after normalization. Keep negative working RGB out of
    // this computation and preserve source radiance above one.
    return (c[f]*(1.f+t/std::sqrt(1.f+t*t)))*day;
}
} // namespace psycles::io::illuminants
