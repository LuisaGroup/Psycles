// SPDX-License-Identifier: Apache-2.0
// Tensor-product Catmull-Rom interpolation for PBRT-v4 beam profiles.
// See docs/licenses/pbrt-v4.txt and docs/pbrt-materials.md.
#pragma once
#include <psycles/scene/beam_diffusion.h>

namespace psycles::render::subsurface {
namespace beam=scene::beam_diffusion;
template<typename Reader>
struct BeamDiffusion {
    using F=typename Reader::Float;
    using U=typename Reader::UInt;
    using B=typename Reader::Bool;
    Reader r;
    struct Pair { F value,pdf; };
    struct Knots { U lo,a,b,hi; F width,left,right; };
    struct Basis { U lo,a,b,hi; F w0,w1,w2,w3; };

    Knots segment(U offset,U count,U i) const {
        const U j=i+1u;
        // Clamp the neighboring indices and use one-sided derivatives
        // at the two boundaries. All four fetches are then always valid.
        const U lo=i-r.min(i,1u),hi=r.min(j+1u,count-1u);
        const F x0=r.load(offset+i),x1=r.load(offset+j),dx=x1-x0;
        return {lo,i,j,hi,dx,dx/(x1-r.load(offset+lo)),dx/(r.load(offset+hi)-x0)};
    }
    Basis weights(U offset,U count,F x) const {
        const U i=r.interval(count,x,[&](U k){return r.load(offset+k);});
        const auto s=segment(offset,count,i);
        const F t=(x-r.load(offset+i))/s.width,tt=t*t;
        const F a=s.left*t*(1-t)*(1-t);
        const F b=s.right*tt*(t-1.f);
        const F h=tt*(3.f-2.f*t);
        return {s.lo,s.a,s.b,s.hi,-a,1.f-h-b,h+a,b};
    }
    template<typename Fetch>
    static F interpolate(const Basis &s,Fetch f) {
        return s.w0*f(s.lo)+s.w1*f(s.a)+s.w2*f(s.b)+s.w3*f(s.hi);
    }
    static constexpr float two_pi=6.2831853071795864769f;
    struct RhoCache { Basis a; F effective; B valid; };
    RhoCache prepare_rho(F rho) const {
        const auto a=weights(beam::rho_nodes,beam::rows,rho);
        const F effective=interpolate(a,[&](U i){return r.load(beam::effective+i);});
        return {a,effective,B((rho>0.f)&(rho<=1.f))};
    }
    Pair eval_prepared(const RhoCache &rc,F sigma,F distance) const {
        Pair result{0.f,0.f};
        const F x=distance*sigma;
        r.when((x>0.f)&(x<=r.load(beam::radius_nodes+beam::columns-1u))&rc.valid,[&] {
            const auto b=weights(beam::radius_nodes,beam::columns,x);
            const F profile=interpolate(rc.a,[&](U i){
                return interpolate(b,[&](U j){return r.load(beam::values+beam::columns*i+j);});
            });
            result.value=r.max(profile/(two_pi*x)*(sigma*sigma),0.f);
            result.pdf=r.pick(rc.effective>0.f,result.value/r.max(rc.effective,1.e-30f),0.f);
        });
        return result;
    }
    Pair eval(F rho,F sigma,F distance) const {
        return eval_prepared(prepare_rho(rho),sigma,distance);
    }
    // Integral and value inversion share a bracketed Newton solver. The
    // iteration cap bounds work even on a zero-tail CDF or dark channel.
    template<bool Integral,class Fetch>
    F solve(const Knots &k,Fetch f,F target) const {
        const F a=f(k.a),b=f(k.b),d0=k.left*(b-f(k.lo)),d1=k.right*(f(k.hi)-a);
        const F c=3.f*(b-a)-2.f*d0-d1,d=d0+d1+2.f*(a-b);
        const F start=(Integral ? F{0.f}:a)-target;
        const F end=(Integral ? .5f*(a+b)+(d0-d1)/12.f:b)-target;
        constexpr float eps=1.e-6f;
        F lo=0.f,hi=1.f;
        F x=r.pick(r.abs(start)<eps,0.f,r.pick(r.abs(end)<eps,1.f,
                 -start/r.max(end-start,1.e-30f)));
        B active=(r.abs(start)>=eps)&(r.abs(end)>=eps);
        r.walk(32u,active,[&](U) {
            x=r.pick((x>lo)&(x<hi),x,.5f*(lo+hi));
            const F y=((d*x+c)*x+d0)*x+a;
            F value,derivative;
            if constexpr (Integral) {
                value=(((.25f*d*x+c/3.f)*x+.5f*d0)*x+a)*x-target;
                derivative=y;
            } else {
                value=y-target;
                derivative=(3.f*d*x+2.f*c)*x+d0;
            }
            const B left=(value<0.f)==(start<0.f);
            lo=r.pick(left,x,lo);
            hi=r.pick(left,hi,x);
            active=(hi-lo>eps)&(r.abs(value)>eps);
            const F step=x-value/r.pick(r.abs(derivative)>1.e-30f,derivative,1.e-30f);
            x=r.pick(active,step,x);
        });
        return r.pick((x>=0.f)&(x<=1.f),x,.5f*(lo+hi));
    }
    F albedo(F reflectance) const {
        const auto f=[&](U i){return r.load(beam::effective+i);};
        const U i=r.interval(beam::rows,reflectance,f);
        const auto s=segment(beam::rho_nodes,beam::rows,i);
        const auto t=solve<false>(s,f,reflectance);
        const F rho=r.load(beam::rho_nodes+i)+s.width*t;
        return r.pick(reflectance<=f(0u),0.f,r.pick(reflectance>=f(beam::rows-1u),1.f,rho));
    }
    F sample(F rho,F sigma,F u) const {
        F radius=0.f;
        r.when((sigma>0.f)&(rho>0.f)&(rho<=1.f),[&] {
            const auto a=weights(beam::rho_nodes,beam::rows,rho);
            const auto value=[&](U offset,U j) {
                return interpolate(a,[&](U i){return r.load(offset+beam::columns*i+j);});
            };
            const auto cdf=[&](U j){return value(beam::cdf,j);};
            const F target=u*cdf(beam::columns-1u);
            const U i=r.interval(beam::columns,target,cdf);
            const auto s=segment(beam::radius_nodes,beam::columns,i);
            const auto t=solve<true>(s,[&](U j){return value(beam::values,j);},
                                     (target-cdf(i))/s.width);
            radius=(r.load(beam::radius_nodes+i)+s.width*t)/sigma;
        });
        return radius;
    }
    struct SampleBound { F radius, bound; };
    SampleBound sample_with_bound(F rho,F sigma,F u,F bound_u) const {
        SampleBound result{0.f,0.f};
        r.when((sigma>0.f)&(rho>0.f)&(rho<=1.f),[&] {
            const auto a=weights(beam::rho_nodes,beam::rows,rho);
            const auto value=[&](U offset,U j) {
                return interpolate(a,[&](U i){return r.load(offset+beam::columns*i+j);});
            };
            const auto cdf=[&](U j){return value(beam::cdf,j);};
            const F cdf_max=cdf(beam::columns-1u);
            const auto invert=[&](F quantile) {
                const F target=quantile*cdf_max;
                const U i=r.interval(beam::columns,target,cdf);
                const auto s=segment(beam::radius_nodes,beam::columns,i);
                const auto t=solve<true>(s,[&](U j){return value(beam::values,j);},
                                         (target-cdf(i))/s.width);
                return (r.load(beam::radius_nodes+i)+s.width*t)/sigma;
            };
            result.radius=invert(u);
            result.bound=invert(bound_u);
        });
        return result;
    }
};
} // namespace psycles::render::subsurface
