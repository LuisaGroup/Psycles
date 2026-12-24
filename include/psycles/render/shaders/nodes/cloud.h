#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace psycles::render::shaders::cloud {

// Canonical improved-Perlin permutation. The device stores a copy immediately
// after the field's three parameters, using the existing volume data buffer.
inline constexpr std::array<std::uint8_t,256> permutation{
        151,160,137,91,90,15,131,13,201,95,96,53,194,233,7,225,
        140,36,103,30,69,142,8,99,37,240,21,10,23,190,6,148,
        247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,
        57,177,33,88,237,149,56,87,174,20,125,136,171,168,68,175,
        74,165,71,134,139,48,27,166,77,146,158,231,83,111,229,122,
        60,211,133,230,220,105,92,41,55,46,245,40,244,102,143,54,
        65,25,63,161,1,216,80,73,209,76,132,187,208,89,18,169,
        200,196,135,130,116,188,159,86,164,100,109,198,173,186,3,64,
        52,217,226,250,124,123,5,202,38,147,118,126,255,82,85,212,
        207,206,59,227,47,16,58,17,182,189,28,42,223,183,170,213,
        119,248,152,2,44,154,163,70,221,153,101,155,167,43,172,9,
        129,22,39,253,19,98,108,110,79,113,224,232,178,185,112,104,
        218,246,97,228,251,34,242,193,238,210,144,12,191,179,162,241,
        81,51,145,235,249,14,239,107,49,192,214,31,181,199,106,157,
        184,84,204,176,115,121,50,45,127,4,150,254,138,236,205,93,
        222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180
};
inline constexpr unsigned parameter_count=3u;

// The fixed gradient permutation, two finite-difference warps, octave
// weights and altitude profile are part of this field's definition. The
// same point evaluator is used for host tests and recording a device kernel.
template<class Ops>
[[nodiscard]] auto noise(const Ops &ops,typename Ops::F x,typename Ops::F y,typename Ops::F z) noexcept {
    using F=typename Ops::F;
    using U=typename Ops::U;
    const F ix=ops.floor_value(x),iy=ops.floor_value(y),iz=ops.floor_value(z);
    const F dx=x-ix,dy=y-iy,dz=z-iz;
    const U hx=ops.integer(ix),hy=ops.integer(iy),hz=ops.integer(iz);
    const auto fade=[](F f) noexcept -> F {
        const F f2=f*f,f3=f2*f,f4=f2*f2;
        return 6.f*(f4*f)-15.f*f4+10.f*f3;
    };
    const F u=fade(dx),v=fade(dy),w=fade(dz);
    const auto mix=[](F a,F b,F f) noexcept -> F {return (1.f-f)*a+f*b;};
    const U x0=ops.hash(hx),x1=ops.hash(hx+1u);
    const U xy00=ops.hash(x0+hy),xy01=ops.hash(x0+hy+1u);
    const U xy10=ops.hash(x1+hy),xy11=ops.hash(x1+hy+1u);
    const auto gradient=[&](U h,F fx,F fy,F fz) noexcept -> F {
        const U idx=h&15u;
        const auto special=(idx>>1u)==6u;
        const F a=ops.choose(fy,fx,(idx<8u)|special);
        const F b=ops.choose(fz,fy,(idx<4u)|special);
        return ops.choose(a,-a,(idx&1u)!=0u)+ops.choose(b,-b,(idx&2u)!=0u);
    };
    const auto layer=[&](unsigned j) noexcept -> F {
        const U k=hz+j;
        const F h=dz-float(j);
        const F a=mix(gradient(ops.hash(xy00+k),dx,dy,h),gradient(ops.hash(xy10+k),dx-1.f,dy,h),u);
        const F b=mix(gradient(ops.hash(xy01+k),dx,dy-1.f,h),gradient(ops.hash(xy11+k),dx-1.f,dy-1.f,h),u);
        return mix(a,b,v);
    };
    return mix(layer(0),layer(1),w);
}

template<class Ops>
[[nodiscard]] auto evaluate(const Ops &ops,typename Ops::F x,typename Ops::F y,typename Ops::F z,
                            typename Ops::F density,typename Ops::F frequency,typename Ops::F wisps) noexcept {
    using F=typename Ops::F;
    F px=x*frequency,py=y*frequency,pz=z*frequency;
    ops.when_positive(wisps,[&] {
        F scale=10.f,gain=.05f*wisps;
        ops.repeat(2u,[&] {
            const F ax=px*scale,ay=py*scale,az=pz*scale;
            const F center=noise(ops,ax,ay,az);
            constexpr float delta=.01f;
            constexpr float inv_delta=1.f/delta;
            const F gx=(noise(ops,ax+delta,ay,az)-center)*inv_delta;
            const F gy=(noise(ops,ax,ay+delta,az)-center)*inv_delta;
            const F gz=(noise(ops,ax,ay,az+delta)-center)*inv_delta;
            px+=gain*gx;
            py+=gain*gy;
            pz+=gain*gz;
            gain*=.5f;
            scale*=1.99f;
        });
    });
    F signal=0.f,scale=1.f,gain=.5f;
    ops.repeat(5u,[&] {
        signal+=gain*noise(ops,px*scale,py*scale,pz*scale);
        scale*=1.99f;
        gain*=.5f;
    });
    return ops.saturate((ops.saturate((1.f-y)*4.5f*density*signal)+ops.positive(1.f-2.f*y)));
}

struct Host {
    using F=float;
    using U=std::uint32_t;
    static F floor_value(F v) noexcept { return std::floor(v); }
    static U integer(F v) noexcept { return U(std::int32_t(v)); }
    static U hash(U n) noexcept { return permutation[n&255u]; }
    static F choose(F a,F b,bool use_b) noexcept { return use_b?b:a; }
    static F positive(F v) noexcept {return std::max(v,0.f);}
    static F saturate(F v) noexcept {return std::clamp(v,0.f,1.f);}
    template<class Fn> static void when_positive(F v,Fn fn) noexcept {if(v>0.f){fn();}}
    template<class Fn> static void repeat(unsigned n,Fn fn) noexcept {for(unsigned i=0;i<n;++i){fn();}}
};
} // namespace psycles::render::shaders::cloud
