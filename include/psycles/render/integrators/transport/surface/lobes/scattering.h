// SPDX-License-Identifier: Apache-2.0
// Implements the PBRT-v4 local scattering conventions. Numerical reference:
// mmp/pbrt-v4 b606ad99, src/pbrt/{bxdfs.*,util/scattering.h}, Apache-2.0.
// The device backend and CPU probes instantiate this same implementation.
#pragma once
#include <psycles/render/integrators/transport/surface/lobes/microfacet.h>

namespace psycles::render::bsdf {

// Both directions point away from the interaction. 'view' points to the
// previous vertex. The returned value includes abs(next.z). A smooth
// interface returns discrete probability mass in sample() and a zero
// continuous density from eval(). No delta proxy is included here.
template<class Ops>
struct SurfaceScattering {
    using Facet=Microfacet<Ops>;
    using F=typename Ops::Float;
    using B=typename Ops::Bool;
    using U=typename Ops::UInt;
    using V=typename Ops::Float3;
    static constexpr float pi=Facet::pi;
    static constexpr float inv_pi=Facet::inverse_pi;

    struct Random { F branch,x,y; };
    struct Sample {
        V next=Ops::rgb(0.f);
        V value=Ops::rgb(0.f);
        F pdf=0.f;
        F eta=1.f;
        B delta=false;
    };
    enum class Branch { both,reflection,transmission };
    struct Alpha { F x,y; B smooth; };

    static F sq(F x) { return x*x; }
    static F pos(F x) { return Ops::max(0.f,x); }
    static F root(F x) { return Ops::sqrt(pos(x)); }
    static F nz(F x) { return Ops::max(x,1.e-30f); }
    static F sat(F x) { return Ops::min(1.f,pos(x)); }
    static V sat3(V v) { return Ops::make(sat(v.x),sat(v.y),sat(v.z)); }
    // For n=1 invert normal-incidence Fresnel per spectral channel.
    static V metal_k_from_reflectance(V value) {
        const auto channel=[&](F f) {
            const F r=Ops::min(.9999f,pos(f));
            return 2.f*root(r)/root(1.f-r);
        };
        return Ops::make(channel(value.x),channel(value.y),channel(value.z));
    }
    static F vmax(V x) { return Ops::max(x.x,Ops::max(x.y,x.z)); }
    static F dot(V x,V y) { return Ops::dot(x,y); }
    static V unit(V v) { return Ops::unit(v); }
    static V cross(V x,V y) { return Ops::cross(x,y); }
    static V axis() { return Ops::make(0.f,0.f,1.f); }
    static V flip_up(V v) { return Ops::pick3(v.z<0.f,-v,v); }
    static F facing_eta(F c,F eta) { return Ops::pick(c<0.f,1.f/eta,eta); }
    static Alpha ggx(F u,F v) {
        const B smooth=Ops::max(u,v)<1.e-3f;
        return {Ops::max(u,1.e-4f),Ops::max(v,1.e-4f),smooth};
    }
    static F alpha(F roughness,bool remap) { return remap ? root(roughness) : pos(roughness); }

    // Exact unpolarized interface Fresnel. eta is transmitted / incident.
    static F dielectric(F c,F eta) {
        c=sat(Ops::abs(c));
        const F sin2=(1.f-c*c)/sq(eta);
        const F ct=root(1.f-sin2);
        const F f=Facet::template dielectric_reflectance<true>(c,eta,-ct);
        return Ops::pick(sin2>=1.f,1.f,f);
    }

    // Exit radiance after the dielectric entry carries the reciprocal
    // transport factor. The cosine and sampling PDF are included by callers.
    static F fresnel_exit(F c,F eta,F normalization,bool radiance) {
        const F density=(1.f-dielectric(c,eta))*inv_pi/nz(normalization);
        return radiance ? density*sq(eta):density;
    }
    // Real-valued Fresnel for a complex index relative to the incident medium.
    static F conductor_channel(F c,F n,F k) {
        return sat(Facet::conductor_reflectance(c,n,k));
    }
    static V conductor(F cosine,V eta,V k) {
        const F c=sat(Ops::abs(cosine));
        return Ops::make(conductor_channel(c,eta.x,k.x), conductor_channel(c,eta.y,k.y),
                         conductor_channel(c,eta.z,k.z));
    }

    // Visible-normal Trowbridge-Reitz. The Cartesian forms of D and Lambda
    // avoid dividing by sin(theta) at normal incidence.
    static F ndf(V m,const Alpha &a) {
        return Ops::pick(Ops::abs(m.z)<1.e-4f,0.f,
                         Facet::template ggx_anisotropic<true>(a.x,a.y,m));
    }
    static F lambda(V w,const Alpha &a) {
        const F t=Facet::slope_squared(a.x,a.y,w)/nz(w.z*w.z);
        return Facet::ggx_lambda(t,root);
    }
    static V visible_normal(V view,const Alpha &a,const Random &r) {
        const F radius=root(r.x),phi=(2.f*pi)*r.y;
        // Sequence the DSL disk coordinates before crossing the function
        // boundary. Argument evaluation order can change rounding in a
        // refracted ray and its next hit at a silhouette.
        const F x=radius*Ops::cos(phi),y=radius*Ops::sin(phi);
        return Facet::template visible_normal<Facet::Domain::two_sided>(
            view,a.x,a.y,x,y);
    }

    // Fluence in the chosen path measure. Both value and density use the
    // refraction half-vector Jacobian, only radiance receives 1 / eta^2.
    static Sample rough(V view,V next,V m,const Alpha &a,V fresnel,F probability,
                        F eta,B reflection,bool radiance) {
        const F v=dot(view,m),w=dot(next,m),cv=Ops::abs(view.z);
        const F d=ndf(m,a),lv=lambda(view,a),ln=lambda(next,a);
        const F inv=Ops::pick(reflection,Facet::reflection_jacobian,
                              Facet::template refraction_jacobian<true>(v,w,v/eta));
        const F jac=d*inv/nz(cv);
        const F throughput=Facet::mask_correlated(jac,lv,ln);
        const F correction=radiance ? 1.f/sq(eta) : F{1.f};
        const B valid=(cv>0.f)&(next.z!=0.f)&(v*view.z>=0.f)&(w*next.z>=0.f)&(probability>0.f);
        return {next,Ops::pick3(valid,fresnel*(throughput*correction),Ops::rgb(0.f)),
                Ops::pick(valid,Facet::mask_visible(jac*probability,lv),0.f),eta,false};
    }

    static Sample glass_eval(V view,V next,const Alpha &a,F eta,bool radiance,
                             Branch allow=Branch::both) {
        Sample result;
        const B same=view.z*next.z>0.f;
        const F e=Ops::pick(same,1.f,facing_eta(view.z,eta));
        const V h=view+next*e;
        Ops::when((!a.smooth)&(eta!=1.f)&(dot(h,h)>0.f),[&] {
            const V m=flip_up(unit(h));
            const F f=dielectric(dot(view,m),facing_eta(view.z,eta));
            const F mass=Ops::pick(same,f,1.f-f);
            const F p=allow==Branch::both ? mass :
                Ops::pick((same==(allow==Branch::reflection))&(mass>0.f),1.f,0.f);
            result=rough(view,next,m,a,Ops::rgb(mass),p,e,same,radiance);
        });
        return result;
    }
    static Sample glass_sample(V view,const Alpha &a,F eta,const Random &r,
                               bool radiance,Branch allow=Branch::both) {
        Sample result;
        const B delta=a.smooth|(eta==1.f);
        V m=axis();
        Ops::when(!delta,[&]{m=visible_normal(view,a,r);});
        const F c=dot(view,m),e=facing_eta(c,eta),f=dielectric(c,e);
        const F pr=allow==Branch::transmission ? F{0.f} : f;
        const F pt=allow==Branch::reflection ? F{0.f} : F{1.f-f};
        const F p=pr/nz(pr+pt);
        const B reflect=r.branch<p;
        const F mass=Ops::pick(reflect,pr,pt),probability=Ops::pick(reflect,p,1.f-p);
        const F ct=root(1.f-pos(1.f-c*c)/sq(e));
        const V transmitted=Facet::refract_scaled(view/e,m,c/e,Ops::pick(c<0.f,ct,-ct));
        const V next=Ops::pick3(reflect,Facet::reflect(view,m,c),transmitted);
        const F etap=Ops::pick(reflect,1.f,e);
        const B valid=(mass>0.f)&(next.z!=0.f)&((view.z*next.z>0.f)==reflect);
        Ops::when(valid,[&] {
            Ops::branch(delta,[&] {
                const F v=radiance ? mass/sq(etap) : mass;
                result={next,Ops::rgb(v),probability,etap,true};
            },[&] {
                result=rough(view,next,m,a,Ops::rgb(mass),probability,etap,reflect,radiance);
            });
        });
        return result;
    }
    static Sample thin_sample(V view,F eta,const Random &r) {
        const F f=dielectric(view.z,eta);
        const F sheet=2.f*f/(1.f+f);
        const B reflect=r.branch<sheet;
        const F mass=Ops::pick(reflect,sheet,1.f-sheet);
        return {Ops::pick3(reflect,Ops::make(-view.x,-view.y,view.z),-view),
                Ops::rgb(mass),mass,1.f,true};
    }
    static Sample metal_eval(V view,V next,const Alpha &a,V n,V k) {
        Sample result;
        Ops::when((!a.smooth)&(view.z*next.z>0.f),[&] {
            const V m=flip_up(unit(view+next));
            result=rough(view,next,m,a,conductor(dot(view,m),n,k),1.f,1.f,true,false);
        });
        return result;
    }
    static Sample metal_sample(V view,const Alpha &a,V n,V k,const Random &r) {
        Sample result;
        Ops::branch(a.smooth,[&] {
            result={Ops::make(-view.x,-view.y,view.z),conductor(view.z,n,k),1.f,1.f,true};
        },[&] {
            const V m=visible_normal(view,a,r);
            const F c=dot(view,m);
            const V next=Facet::reflect(view,m,c);
            Ops::when(view.z*next.z>0.f,[&] {
                result=rough(view,next,m,a,conductor(c,n,k),1.f,1.f,true,false);
            });
        });
        return result;
    }
    static F diffuse_reflection_probability(V r,V t) {
        return vmax(r)/nz(vmax(r)+vmax(t));
    }
    static Sample diffuse_eval(V view,V next,V refl,V trans) {
        const B reflection=view.z*next.z>0.f;
        const F p=diffuse_reflection_probability(refl,trans),density=Ops::abs(next.z)*inv_pi;
        const F mass=Ops::pick(reflection,p,1.f-p);
        return {next,Ops::pick3(reflection,refl,trans)*density,
                Ops::pick(vmax(refl)+vmax(trans)>0.f,mass*density,0.f),1.f,false};
    }
    static Sample diffuse_sample(V view,V refl,V trans,const Random &r) {
        // Concentric disk map, including the center, axes and back faces.
        const F x=2.f*r.x-1.f,y=2.f*r.y-1.f;
        const B major=Ops::abs(x)>Ops::abs(y);
        const F a=Ops::pick(major,x,y),b=Ops::pick(major,y,x);
        const F t=.25f*pi*b/Ops::pick(a!=0.f,a,1.f);
        const F phi=Ops::pick(major,t,.5f*pi-t);
        const B reflection=r.branch<diffuse_reflection_probability(refl,trans);
        const F z=root(1.f-a*a);
        const V next=Ops::make(a*Ops::cos(phi),a*Ops::sin(phi),
                              Ops::pick((view.z>0.f)==reflection,z,-z));
        return diffuse_eval(view,next,refl,trans);
    }
};

} // namespace psycles::render::bsdf
