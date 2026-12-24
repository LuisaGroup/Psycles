// SPDX-License-Identifier: Apache-2.0
// Tabulation based on the beam diffusion model in PBRT-v4 by
// Matt Pharr, Wenzel Jakob and Greg Humphreys (1998-2020).
// See docs/licenses/pbrt-v4.txt and docs/pbrt-materials.md.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <vector>

namespace psycles::contract::beam_diffusion {
inline constexpr std::uint32_t rows=100,columns=64;
inline constexpr float tag=-2.f;
inline constexpr std::uint32_t length=0u,kind=1u,ior=2u,phase=3u,
    from_reflectance=4u,exit_normalization=5u,rho_nodes=6u,
    radius_nodes=rho_nodes+rows,effective=radius_nodes+columns,
    values=effective+rows,cdf=values+rows*columns,words=cdf+rows*columns;

[[nodiscard]] inline bool valid_table(std::span<const float> v) noexcept {
    if (v.size()!=words || v[length]!=float(words) || v[kind]!=tag || !(v[ior]>0) ||
        !(v[phase]>-1.f && v[phase]<1.f) || !(v[exit_normalization]>0) ||
        !(v[from_reflectance]==0 || v[from_reflectance]==1)) { return false; }
    for (auto x:v) { if (!std::isfinite(x)) { return false; } }
    for (unsigned i=1;i<rows;++i) {
        if (!(v[rho_nodes+i]>v[rho_nodes+i-1])) { return false; }
    }
    for (unsigned j=1;j<columns;++j) {
        if (!(v[radius_nodes+j]>v[radius_nodes+j-1])) { return false; }
    }
    return true;
}

namespace detail {
inline constexpr float pi=std::numbers::pi_v<float>;
// The PBRT CPU table uses a cubic approximation of exp2. Keep its knots
// stable so inverse-CDF probes at the same input can compare directly.
inline float profile_exp(float v) {
    const float exponent=v*1.442695041f,base=std::floor(exponent),x=exponent-base;
    if (base < -126.f) { return 0.f; }
    const auto f=std::fma(x,std::fma(x,std::fma(x,.0781455737f,.226173572f),.695556856f),1.f);
    return std::ldexp(f,int(base));
}

inline float first_moment(float n) {
    const float a=n*n,b=a*n,c=b*n,d=c*n;
    if (n<1.f) { return float(.45966f-1.73965f*n+3.37668f*a-3.904945*b+2.49277f*c-.68441f*d); }
    return -4.61686f+11.1136f*n-10.4646f*a+5.11455f*b-1.27198f*c+.12746f*d;
}
inline float second_moment(float n) {
    const float a=n*n,b=a*n,c=b*n,d=c*n;
    if (n<1.f) { return .27614f-.87350f*n+1.12077f*a-.65095f*b+.07883f*c+.04860f*d; }
    const float r=1/n,s=r*r;
    return -547.033f+45.3087f*(r*s)-218.725f*s+458.843f*r+
           404.557f*n-189.519f*a+54.9327f*b-9.00603f*c+.63942f*d;
}
inline float transmit(float c,float eta) {
    const float e=1/eta,s=(1-c*c)/(e*e);
    if (s>=1) { return 0; }
    const float q=std::sqrt(1-s),rs=(c-e*q)/(c+e*q),rp=(e*c-q)/(e*c+q);
    return 1.f-.5f*(rs*rs+rp*rp);
}

// Unit total extinction. Integrate the single scattering term and the two
// dipole sources at the same set of stratified free-flight quantiles.
inline float profile(float rho,float g,float eta,float r) {
    if (rho<=0 || r<=0) { return 0; }
    constexpr float inv4pi=.25f/pi;
    const float sa=1-rho,sp=rho*(1-g),st=sa+sp,rp=sp/st;
    const float D=(2*sa+sp)/(3*st*st),attenuation=std::sqrt(sa/D);
    const float m=first_moment(eta),n=second_moment(eta);
    const float boundary=-2*D*(1+3*n)/(1-2*m);
    const float critical=r*std::sqrt(std::max(eta*eta-1,0.f));
    const float phase_g=std::clamp(g,-.99f,.99f);
    float single=0,multi=0;
    for (int i=0;i<100;++i) {
        const float step=-std::log(1.f-(i+.5f)/100.f);
        const float t=critical+step,d=std::sqrt(t*t+r*r),c=t/d;
        const float phase_den=1+phase_g*phase_g+2*phase_g*c;
        const float hg=inv4pi*(1-phase_g*phase_g)/(phase_den*std::sqrt(phase_den));
        single+=rho*profile_exp(-(d+critical))/(d*d)*hg*transmit(c,eta)*c;
        const float real=step/st,image=2*boundary-real;
        const float u=std::sqrt(real*real+r*r),v=std::sqrt(image*image+r*r);
        const float pu=profile_exp(-attenuation*u),pv=profile_exp(-attenuation*v);
        const float fluence=inv4pi/D*(pu/u-pv/v);
        const float irradiance=inv4pi*(real*(1+attenuation*u)*pu/(u*u*u)-
                                        image*(1+attenuation*v)*pv/(v*v*v));
        const float exitance=.25f*(1-2*m)*fluence+.5f*(1-3*n)*irradiance;
        multi+=(1-profile_exp(-2*st*(u+real)))*rp*rp*exitance;
    }
    return (2*pi*r)*(single/100+multi/100);
}
} // namespace detail

[[nodiscard]] inline std::vector<float> make_table(float eta,float g,bool invert) {
    if (!(eta>0.f && std::isfinite(eta) && g>-1.f && g<1.f)) { return {}; }
    std::vector<float> t(words,0.f);
    t[length]=float(words);
    t[kind]=tag;
    t[ior]=eta;
    t[phase]=g;
    t[from_reflectance]=invert ? 1.f:0.f;
    t[exit_normalization]=1.f-2.f*detail::first_moment(1.f/eta);
    auto *x=t.data()+radius_nodes;
    x[1]=.0025f;
    for (unsigned j=2;j<columns;++j) { x[j]=1.2f*x[j-1]; }
    for (unsigned i=0;i<rows;++i) {
        const float rho=(1-detail::profile_exp(-8.f*i/(rows-1)))/(1-detail::profile_exp(-8.f));
        t[rho_nodes+i]=rho;
        auto *f=t.data()+values+columns*i;
        auto *sum=t.data()+cdf+columns*i;
        for (unsigned j=1;j<columns;++j) { f[j]=detail::profile(rho,g,eta,x[j]); }
        for (unsigned j=0;j+1<columns;++j) {
            const float dx=x[j+1]-x[j];
            const float d0=j ? dx*(f[j+1]-f[j-1])/(x[j+1]-x[j-1]):f[j+1]-f[j];
            const float d1=j+2<columns ? dx*(f[j+2]-f[j])/(x[j+2]-x[j]):f[j+1]-f[j];
            sum[j+1]=sum[j]+dx*(.5f*(f[j]+f[j+1])+(d0-d1)/12.f);
        }
        t[effective+i]=sum[columns-1];
    }
    return t;
}
} // namespace psycles::contract::beam_diffusion
