// SPDX-License-Identifier: Apache-2.0
// Finite optical layers over a diffuse or conducting substrate.
// Reference: PBRT-v4 LayeredBxDF (Pharr, Jakob & Humphreys, Apache-2.0),
// mmp/pbrt-v4 b606ad99. The local random stream is independent of the
// renderer's sample dimensions and the upstream library's RNG.
#pragma once
#include <psycles/render/integrators/transport/surface/lobes/scattering.h>

namespace psycles::render::bsdf {

// Keep geometric directions three-dimensional. Color storage is selected at
// kernel construction so a spectral packet can share one walk, one phase
// sample, one survival probability and one exit direction.
template<class Ops>
struct LayerRgb {
    using S=SurfaceScattering<Ops>;
    using Color=typename S::V;
    using Sample=typename S::Sample;
    static Color black(const Color &) { return Ops::rgb(0.f); }
    static Color saturate(Color v) { return S::sat3(v); }
    static auto peak(Color v) { return S::vmax(v); }
    static Sample grey(Sample s,const Color &) { return s; }
    template<class Draw>
    static Sample metal(Color n,Color k,Draw &&draw) { return draw(n,k); }
};

template<class Ops,class Channels=LayerRgb<Ops>>
class LayeredSurface {
    using S=SurfaceScattering<Ops>;
    using F=typename S::F;
    using B=typename S::B;
    using U=typename S::U;
    using V=typename S::V;
    using A=typename S::Alpha;
    using Branch=typename S::Branch;
    using C=typename Channels::Color;
    using Sample=typename Channels::Sample;
    using Random=typename S::Random;

    // No draws from the outer path sampler, including variable walk lengths.
    // Separate domains for an incident connection, its density and sampling.
    struct Stream {
        U state;
        static U scramble(U x) {
            x=(x^(x>>16u))*0x7feb352du;
            x=(x^(x>>15u))*0x846ca68bu;
            return x^(x>>16u);
        }
        Stream(V v,V d,unsigned domain):state(domain) {
            state=scramble(state^Ops::bits(v.x));
            state=scramble(state^Ops::bits(v.y));
            state=scramble(state^Ops::bits(v.z));
            state=scramble(state^Ops::bits(d.x));
            state=scramble(state^Ops::bits(d.y));
            state=scramble(state^Ops::bits(d.z));
        }
        F uniform() {
            state=state+0x9e3779b9u;
            return (Ops::scalar(scramble(state)>>9u)+.5f)*0x1p-23f;
        }
        Random draw() { return {uniform(),uniform(),uniform()}; }
    };

public:
    struct Parameters {
        A top,base;
        F eta;
        B metal;
        C primary,secondary,albedo;
        F thickness,g;
        U max_depth,samples;
    };
private:
    Parameters p;
    bool radiance;
 F inv_samples;


    Sample grey(const typename S::Sample &s) const { return Channels::grey(s,p.primary); }
    Sample empty() const { return grey(typename S::Sample{}); }

    // In the substrate's local medium both components of the complex
    // refractive index are relative to the covering dielectric.
    Sample substrate(V view,V arg,bool sample,Stream &rng) const {
        Sample out=empty();
        Random r{0.f,0.f,0.f};
        if (sample) { r=rng.draw(); }
        Ops::branch(p.metal,[&] {
            out=Channels::metal(p.primary,p.secondary,[&](V n,V k) {
                return sample ? S::metal_sample(view,p.base,n,k,r) : S::metal_eval(view,arg,p.base,n,k);
            });
        },[&] {
            // Sample a pure cosine hemisphere independently of the number of
            // nonzero lanes. The substrate color only scales the response.
            const V one=Ops::rgb(1.f),zero=Ops::rgb(0.f);
            out=grey(sample ? S::diffuse_sample(view,one,zero,r) : S::diffuse_eval(view,arg,one,zero));
            out.value=out.value*p.primary;
        });
        return out;
    }
    static B valid(const Sample &s) {
        return (s.pdf>0.f)&(Channels::peak(s.value)>0.f)&(s.next.z!=0.f);
    }
    static F mis(F a,F b) {
        const F scale=S::nz(Ops::max(a,b));
        const F x=S::sq(a/scale),y=S::sq(b/scale);
        return x/S::nz(x+y);
    }
    static F tr(F distance,V w) {
        return Ops::exp(-Ops::abs(distance)/S::nz(Ops::abs(w.z)));
    }
    static C weight(const Sample &s) { return s.value/S::nz(s.pdf); }
    static void roulette(U step,C &beta,B &active,Stream &rng) {
        const F survival=Channels::peak(beta);
        Ops::when((step>3u)&(survival<.25f),[&] {
            active=rng.uniform()<survival;
            beta=beta/S::nz(survival);
        });
    }
    F hg(F cosine) const {
        const F d=S::nz(1.f+p.g*p.g+2.f*p.g*cosine);
        return (.25f*S::inv_pi)*(1.f-p.g*p.g)/(d*S::root(d));
    }
    V scatter(V backward,Stream &rng) const {
        const F u=rng.uniform(),phi=(2.f*S::pi)*rng.uniform();
        F cosine=1.f-2.f*u;
        Ops::when(Ops::abs(p.g)>=1.e-3f,[&] {
            const F s=(1.f-p.g*p.g)/(1.f+p.g-2.f*p.g*u);
            cosine=Ops::max(-1.f,Ops::min(1.f,(s*s-1.f-p.g*p.g)/(2.f*p.g)));
        });
        const V axis=Ops::pick3(Ops::abs(backward.z)<.95f,S::axis(),Ops::make(1.f,0.f,0.f));
        const V t=S::unit(S::cross(axis,backward)),b=S::cross(backward,t);
        return cosine*backward+S::root(1.f-cosine*cosine)*(Ops::cos(phi)*t+Ops::sin(phi)*b);
    }
    // Optical depth is measured at unit extinction. In a purely absorbing
    // layer integrate attenuation explicitly. Otherwise sample a free path
    // and account for survival in the probability of reaching the boundary.
    B advance(F &z,V w,C &beta,Stream &rng) const {
        B medium=false;
        Ops::branch(Channels::peak(p.albedo)>0.f,[&] {
            const F end=z-w.z*Ops::log(1.f-rng.uniform());
            medium=(end>0.f)&(end<p.thickness);
            z=Ops::max(0.f,Ops::min(p.thickness,end));
        },[&] {
            z=Ops::pick(w.z>0.f,p.thickness,0.f);
            beta=beta*tr(p.thickness,w);
        });
        return medium;
    }
    // The accumulated walk density is over internal vertices. It is not a
    // density on the exit hemisphere. Use PBRT's directional MIS estimate
    // for the latter, keeping the sampled value / density ratio unchanged.
    F directional_pdf(V v,V d) const {
        Stream rng(v,d,0x69fd25bdu);
        F sum=0.f;
        Ops::repeat(p.samples,[&](U) {
            const auto in=grey(S::glass_sample(v,p.top,p.eta,rng.draw(),radiance,Branch::transmission));
            const auto out=grey(S::glass_sample(d,p.top,p.eta,rng.draw(),!radiance,Branch::transmission));
            Ops::when(valid(in)&valid(out),[&] {
                const auto b=substrate(-in.next,-out.next,false,rng);
                Ops::branch(p.top.smooth,[&] {
                    sum=sum+b.pdf;
                },[&] {
                    const auto draw=substrate(-in.next,d,true,rng);
                    Ops::when(valid(draw),[&] {
                        const auto t=S::glass_eval(-draw.next,d,p.top,p.eta,radiance);
                        const B delta=p.metal&p.base.smooth;
                        sum=sum+Ops::pick(delta,t.pdf,
                            mis(out.pdf,b.pdf)*b.pdf+mis(draw.pdf,t.pdf)*t.pdf);
                    });
                });
            });
        });
        // Pure glass_eval has no RNG side effects; evaluate after the walk
        // so it is not kept live across all internal substrate evaluations.
        const F top=S::glass_eval(v,d,p.top,p.eta,radiance,Branch::reflection).pdf;
        return (.025f*S::inv_pi)+.9f*(top+sum*inv_samples);
    }

    // Connect two external directions. The reverse interface is sampled in
    // the adjoint mode. 'out' already contains its internal projected cosine,
    // so remove that factor before multiplying an exit connection.
    C connect(V v,V d,Stream &rng) const {
        const auto in=grey(S::glass_sample(v,p.top,p.eta,rng.draw(),radiance,Branch::transmission));
        const auto out=grey(S::glass_sample(d,p.top,p.eta,rng.draw(),!radiance,Branch::transmission));
        const C exit=weight(out)*(Ops::abs(d.z)/S::nz(Ops::abs(out.next.z)));
        C beta=weight(in),value=Channels::black(p.primary);
        V w=in.next;
        B active=valid(in)&valid(out);
        F z=p.thickness;
        Ops::walk(p.max_depth,active,[&](U depth) {
            roulette(depth,beta,active,rng);
            Ops::when(active,[&] {
                const B medium=advance(z,w,beta,rng);
                const B at_base=(!medium)&(z==0.f);
                const B bottom_delta=p.metal&p.base.smooth;
                F proposal=0.f;
                Ops::branch(medium,[&] {
                    const F phase=hg(S::dot(w,out.next));
                    const F balance=Ops::pick(p.top.smooth,1.f,mis(out.pdf,phase));
                    value=value+beta*p.albedo*exit*(phase*balance*tr(p.thickness-z,out.next));
                    const V previous=-w;
                    w=scatter(previous,rng);
                    proposal=hg(S::dot(previous,w));
                    beta=beta*p.albedo;
                    active=w.z!=0.f;
                },[&] {
                    Sample bounce=empty();
                    Ops::branch(at_base,[&] {
                        Ops::when(!bottom_delta,[&] {
                            const auto b=substrate(-w,-out.next,false,rng);
                            const F balance=Ops::pick(p.top.smooth,1.f,mis(out.pdf,b.pdf));
                            value=value+beta*b.value*exit*(balance*tr(p.thickness,out.next));
                        });
                        bounce=substrate(-w,d,true,rng);
                    },[&] {
                        bounce=grey(S::glass_sample(-w,p.top,p.eta,rng.draw(),radiance,Branch::reflection));
                    });
                    active=valid(bounce);
                    proposal=bounce.pdf;
                    beta=beta*weight(bounce);
                    w=bounce.next;
                });
                Ops::when(active&(w.z>0.f)&(!p.top.smooth),[&] {
                    const auto e=grey(S::glass_eval(-w,d,p.top,p.eta,radiance,Branch::transmission));
                    const F balance=Ops::pick(at_base&bottom_delta,1.f,mis(proposal,e.pdf));
                    value=value+beta*e.value*(balance*tr(p.thickness-z,w));
                });
            });
        });
        return value;
    }

public:
    LayeredSurface(Parameters settings,bool use_radiance)
:p(settings),radiance(use_radiance),
 inv_samples(1.f/Ops::scalar(p.samples)) {
 Ops::branch(p.metal,[&]{ const F inv_eta=1.f/p.eta; p.primary=p.primary*inv_eta; p.secondary=p.secondary*inv_eta; },[&]{ p.primary=Channels::saturate(p.primary); });
 p.g=Ops::max(-.99f,Ops::min(.99f,p.g));
        p.thickness=Ops::max(1.e-30f,p.thickness);
        p.albedo=Channels::saturate(p.albedo);
    }
    Sample eval(V view,V next) const {
        Sample result=empty();
        Ops::when(view.z*next.z>0.f,[&] {
            const V v=S::flip_up(view),d=S::flip_up(next);
            Stream rng(v,d,0xd3aa264du);
            C indirect=Channels::black(p.primary);
            Ops::repeat(p.samples,[&](U){indirect=indirect+connect(v,d,rng);});
            const auto top=grey(S::glass_eval(v,d,p.top,p.eta,radiance));
            result={next,top.value+indirect*inv_samples,directional_pdf(v,d),1.f,false};
        });
        return result;
    }
    Sample sample(V view,const Random &r) const {
        const V v=S::flip_up(view);
        const auto entry=grey(S::glass_sample(v,p.top,p.eta,r,radiance));
        Stream rng(v,Ops::make(r.x,r.y,r.branch),0x8eac91f1u);
        C beta=weight(entry);
        V w=entry.next;
        F z=p.thickness,mass=entry.pdf;
        B delta=entry.delta,escaped=valid(entry)&(w.z>0.f),active=valid(entry)&(w.z<0.f);
        Ops::walk(p.max_depth,active,[&](U depth) {
            const F survival=Channels::peak(beta);
            roulette(depth,beta,active,rng);
            mass=mass*Ops::pick((depth>3u)&(survival<.25f),survival,1.f);
            Ops::when(active,[&] {
                const B medium=advance(z,w,beta,rng);
                Ops::branch(medium,[&] {
                    beta=beta*p.albedo;
                    w=scatter(-w,rng);
                    active=w.z!=0.f;
                    delta=false;
                },[&] {
                    Sample s=empty();
                    const B top=z>0.f;
                    Ops::branch(top,[&] {
                        s=grey(S::glass_sample(-w,p.top,p.eta,rng.draw(),radiance));
                    },[&] {
                        s=substrate(-w,v,true,rng);
                    });
                    w=s.next;
                    beta=beta*weight(s);
                    delta=delta&s.delta;
                    mass=mass*Ops::pick(delta,s.pdf,1.f);
                    escaped=valid(s)&top&(s.next.z>0.f);
                    active=valid(s)&(!escaped);
                });
            });
        });
        Sample result=empty();
        Ops::when(escaped,[&] {
            F density=mass;
            Ops::when(!delta,[&]{density=directional_pdf(v,w);});
            result={Ops::pick3(view.z<0.f,-w,w),beta*density,density,1.f,delta};
        });
        return result;
    }
};
} // namespace psycles::render::bsdf
