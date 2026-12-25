// SPDX-License-Identifier: Apache-2.0
// Longitudinal/azimuthal cylinder model used by PBRT-v4. See d'Eon et al.
// (2011), Chiang et al. (2016), and mmp/pbrt-v4 b606ad99 HairBxDF,
// Apache-2.0. The three response channels carry sample values, not Y weights.
#pragma once
#include <psycles/render/integrators/transport/surface/lobes/scattering.h>
#include <array>

namespace psycles::render::bsdf {
template<class Ops>
class FiberScattering {
    using S=SurfaceScattering<Ops>;
    using F=typename S::F;
    using B=typename S::B;
    using V=typename S::V;
    using Sample=typename S::Sample;
    using Random=typename S::Random;
    static constexpr float pi=S::pi;
    struct Lobe {
        V attenuation;
        F mass,variance,sine,cosine,offset;
    };
    std::array<Lobe,4> lobes;
    F azimuth,scale,tail,inv_scale,inv_azimuthal_norm,length,f;

    static F bounded(F v) { return Ops::max(-1.f,Ops::min(1.f,v)); }
    static F power20(F x) {
        const F x4=S::sq(S::sq(x));
        return x4*S::sq(S::sq(x4));
    }
    static F radial_width(F b) {
        return .626657069f*(.265f*b+1.194f*b*b+5.372f*power20(b)*b*b);
    }
    static F longitudinal(F si,F ci,const Lobe &l) {
        const F v=l.variance,inv_v=1.f/v,a=ci*l.cosine/v,b=si*l.sine/v;
        F result=0.f;
        Ops::branch(v<=.1f,[&] {
            F exponent=0.f;
            Ops::branch(a>12.f,[&] {
                const F inv=1.f/S::nz(a);
                // At beta_m=.01 the TT exponent subtracts terms of order
                // 74000. Use cos(i+o)-1 = -|u_i-u_-o|^2/2 to keep the narrow
                // peak stable when a backend contracts multiply-adds.
                const F centered=-.5f*(S::sq(ci-l.cosine)+S::sq(si+l.sine))/v;
                const F correction=.5f*(-1.8378770664f+Ops::log(inv)+.125f*inv);
                exponent=centered+correction;
            },[&] {
                // Ten terms of I0 in the same range as the upstream oracle.
                const F t=.25f*S::sq(Ops::min(a,12.f));
                F bessel=1.f;
                for (int i=9;i>0;--i) { bessel=1.f+bessel*(t/float(i*i)); }
                exponent=Ops::log(bessel)-b-inv_v;
            });
            result=Ops::exp(exponent+.6931f+Ops::log(.5f/v));
        },[&] {
            const F t=.25f*S::sq(Ops::min(a,12.f));
            F bessel=1.f;
            for (int i=9;i>0;--i) { bessel=1.f+bessel*(t/float(i*i)); }
            const F ev=Ops::exp(inv_v);
            result=Ops::exp(-b)*bessel/(v*(ev-1.f/ev));
        });
        return result;
    }
    F azimuthal(F d) const {
        const F angle=d-2.f*pi*Ops::floor((d+pi)/ (2.f*pi));
        const F e=Ops::exp(-Ops::abs(angle)*inv_scale);
        return (e*inv_azimuthal_norm)/S::sq(1.f+e);
    }
    F invert(F u) const {
        const F p=tail+u*(1.f-2.f*tail);
        return Ops::max(-pi,Ops::min(pi,scale*Ops::log(S::nz(p)/S::nz(1.f-p))));
    }
    static F remaining(F ratio) { return ratio/S::nz(1.f-ratio); }
    V sample_direction(const Random &r) const {
        F lo=0.f,residual=0.f,sine=0.f,cosine=1.f,variance=1.f,offset=0.f;
        B uniform=false;
        for (int k=0;k<4;++k) {
            const auto &l=lobes[k];
            const F end=lo+l.mass;
            Ops::when((r.branch>=lo)&((r.branch<end)|((l.mass>0.f)&(k==3))),[&] {
                residual=S::sat((r.branch-lo)/S::nz(l.mass));
                sine=l.sine; cosine=l.cosine; variance=l.variance; offset=l.offset;
                uniform=(k==3);
            });
            lo=end;
        }
        const F loss=-variance*Ops::log(Ops::max(r.x,1.e-5f)+(1.f-r.x)*Ops::exp(-2.f/variance));
        const F st=S::root(loss*(2.f-loss));
        const F si=bounded(-(1.f-loss)*sine+st*Ops::cos(2.f*pi*r.y)*cosine);
        const F ci=S::root(1.f-si*si);
        const F phi=azimuth+Ops::pick(uniform,2.f*pi*residual,offset+invert(residual));
        return Ops::make(si,ci*Ops::cos(phi),ci*Ops::sin(phi));
    }

public:
    // Signed impact parameter on a circular cross section. In the
    // (T,N x T,N) frame dot(N,cross(T,view)) is view.y. Normalize by
    // the length of the view projected into the transverse plane.
    static F circular_offset(V view) {
        return bounded(view.y/S::nz(S::root(S::sq(view.y)+S::sq(view.z))));
    }

    static V absorption(V reflectance,F beta_n) {
        const F b=Ops::max(.01f,S::sat(beta_n));
        const F norm=5.969f+b*(-.215f+b*(2.532f+b*(-10.73f+b*(5.574f+.245f*b))));
        const auto channel=[&](F c){return S::sq(Ops::log(S::nz(S::sat(c)))/norm);};
        return Ops::make(channel(reflectance.x),channel(reflectance.y),channel(reflectance.z));
    }
    FiberScattering(V view,F h,F eta,V sigma,F beta_m,F beta_n,F tilt) {
        const F bm=Ops::max(.01f,S::sat(beta_m)),bn=Ops::max(.01f,S::sat(beta_n));
        h=bounded(h);
        const F sin_o=bounded(view.x),cos_o=S::root(1.f-sin_o*sin_o);
        azimuth=Ops::atan2(view.z,view.y);
        scale=radial_width(bn);
        inv_scale=1.f/scale;
        const F e=Ops::exp(-pi*inv_scale);
        tail=e/(1.f+e);
        inv_azimuthal_norm=1.f/(scale*(1.f-2.f*tail));
        const F v=S::sq(.726f*bm+.812f*bm*bm+3.7f*power20(bm));
        const F gamma=Ops::asin(h);
        const F sin_t=bounded(h*cos_o/S::nz(S::root(eta*eta-sin_o*sin_o)));
        const F gamma_t=Ops::asin(sin_t);
        length=2.f*S::root(1.f-sin_t*sin_t)/S::nz(S::root(1.f-S::sq(sin_o/eta)));
        f=S::dielectric(cos_o*S::root(1.f-h*h),eta);
        const V trans=Ops::make(Ops::exp(-length*S::pos(sigma.x)),Ops::exp(-length*S::pos(sigma.y)),
                                Ops::exp(-length*S::pos(sigma.z)));
        const V ratio=trans*f;
        lobes[0].attenuation=Ops::rgb(f);
        lobes[1].attenuation=trans*S::sq(1.f-f);
        lobes[2].attenuation=lobes[1].attenuation*ratio;
        lobes[3].attenuation=lobes[2].attenuation*Ops::make(remaining(ratio.x),remaining(ratio.y),remaining(ratio.z));
        F total=0.f;
        constexpr float shifts[]{-2.f,1.f,4.f,0.f}, widths[]{1.f,.25f,4.f,4.f};
        for (int k=0;k<4;++k) {
            auto &l=lobes[k];
            const F a=tilt*(shifts[k]*pi/180.f);
            l.sine=sin_o*Ops::cos(a)+cos_o*Ops::sin(a);
            l.cosine=Ops::abs(cos_o*Ops::cos(a)-sin_o*Ops::sin(a));
            l.variance=v*widths[k];
            l.offset=float(k)*(2.f*gamma_t+pi)-2.f*gamma;
            l.mass=(l.attenuation.x+l.attenuation.y+l.attenuation.z)/3.f;
            total=total+l.mass;
        }
        for (auto &l:lobes) { l.mass=l.mass/S::nz(total); }
    }
    // For packet evaluation, physical attenuation is per wavelength,
    // while lobe selection must be common to every active channel. Never
    // include padded lanes in the sum for a partial final group.
    using LobeWeights=std::array<F,4>;
    using Attenuations=std::array<V,4>;
    using Densities=std::array<F,4>;
    void accumulate_lobes(LobeWeights &total,unsigned lanes) const {
        for (int k=0;k<4;++k) {
            const V a=lobes[k].attenuation;
            total[k]=total[k]+a.x;
            if (lanes>1) { total[k]=total[k]+a.y; }
            if (lanes>2) { total[k]=total[k]+a.z; }
        }
    }
    static void accumulate_attenuations(LobeWeights &total,const Attenuations &att,unsigned lanes) {
        for (int k=0;k<4;++k) {
            const V a=att[k];
            total[k]=total[k]+a.x;
            if (lanes>1) { total[k]=total[k]+a.y; }
            if (lanes>2) { total[k]=total[k]+a.z; }
        }
    }
    // Per-wavelength attenuation reusing the shared interface/path geometry.
    Attenuations attenuations_for_sigma(V sigma) const {
        const V trans=Ops::make(Ops::exp(-length*S::pos(sigma.x)),Ops::exp(-length*S::pos(sigma.y)),
                                Ops::exp(-length*S::pos(sigma.z)));
        const V ratio=trans*f;
        Attenuations att;
        att[0]=Ops::rgb(f);
        att[1]=trans*S::sq(1.f-f);
        att[2]=att[1]*ratio;
        att[3]=att[2]*Ops::make(remaining(ratio.x),remaining(ratio.y),remaining(ratio.z));
        return att;
    }
    void set_lobe_weights(const LobeWeights &total) {
        const F sum=S::nz(total[0]+total[1]+total[2]+total[3]);
        for (int k=0;k<4;++k) { lobes[k].mass=total[k]/sum; }
    }

    // Longitudinal and azimuthal lobe densities are wavelength-independent.
    Densities eval_densities(V next) const {
        const F si=next.x,ci=S::root(1.f-si*si);
        const F phi=Ops::atan2(next.z,next.y)-azimuth;
        Densities densities;
        for (int k=0;k<4;++k) {
            const auto &l=lobes[k];
            const F n=k==3 ? F{.5f/pi} : azimuthal(phi-l.offset);
            densities[k]=longitudinal(si,ci,l)*n;
        }
        return densities;
    }
    Sample eval_with_densities(V next,const Densities &densities) const {
        V value=Ops::rgb(0.f);
        F pdf=0.f;
        for (int k=0;k<4;++k) {
            const auto &l=lobes[k];
            value=value+l.attenuation*densities[k];
            pdf=pdf+l.mass*densities[k];
        }
        return {next,value,pdf,1.f,false};
    }
    V value_with_densities(const Attenuations &att,const Densities &densities) const {
        V value=Ops::rgb(0.f);
        for (int k=0;k<4;++k) { value=value+att[k]*densities[k]; }
        return value;
    }
    Sample sample_with_densities(const Random &r,Densities &densities) const {
        const V next=sample_direction(r);
        densities=eval_densities(next);
        return eval_with_densities(next,densities);
    }
    Sample eval(V next) const {
        return eval_with_densities(next,eval_densities(next));
    }
    Sample sample(const Random &r) const {
        return eval(sample_direction(r));
    }
};
} // namespace psycles::render::bsdf
