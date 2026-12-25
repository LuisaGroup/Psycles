// SPDX-License-Identifier: Apache-2.0
// This is a test harness, not a second implementation of the closures.
#include "pbrt_scalar_ops.h"
#include "pbrt_fiber_precision.h"
#include "pbrt_surface_reference.h"
#include <psycles/render/integrators/transport/surface/lobes/layered.h>
#include <psycles/render/integrators/transport/surface/lobes/fiber.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace pbrt_oracle;
using S=psycles::render::bsdf::SurfaceScattering<ScalarOps>;
using Layer=psycles::render::bsdf::LayeredSurface<ScalarOps>;
using Fiber=psycles::render::bsdf::FiberScattering<ScalarOps>;

struct Metric {
    double data=0,ref=0,d2=0;
    int n=0;
    void add(double a,double b) {
        if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("nonfinite");
        data+=a; ref+=b; d2+=(a-b)*(a-b); ++n;
    }
    double mean() const { return data/n; }
    double expected() const { return ref/n; }
    double bias() const { return (data-ref)/n; }
    double rms() const { return std::sqrt(d2/n); }
    double se() const { return std::sqrt(std::max(0.,(d2/n-bias()*bias())/(n-1))); }
    bool report(const char *name,const char *metric,bool radiance,double absolute) const {
        const bool ok=std::abs(bias())<=6*se()+absolute;
        std::cout<<name<<','<<(radiance ? "radiance" : "importance")<<','<<metric<<','<<n<<','
                 <<mean()<<','<<expected()<<','<<bias()<<','<<se()<<','<<rms()<<','<<ok<<'\n';
        return ok;
    }
};
template<class T> V weight(T a) { return a.pdf>0.f ? a.value/a.pdf : V{}; }

bool layer(const char *name,Fixture p,bool radiance) {
    std::mt19937 gen(0x1962ebbu);
    auto u=[&]{return std::generate_canonical<float,24>(gen);};
    Layer model({S::ggx(p.x,p.y),S::ggx(p.base_x,p.base_y),p.eta,p.family==Family::coated_metal,
                 p.family==Family::coated_metal ? p.n : p.reflectance,p.k,p.albedo,p.thickness,p.g,
                 p.depth,p.samples},radiance);
    Metric r,g,b,moment,delta,valid,density,eval,consistency,uniform_estimate,official_estimate;
    for (int i=0;i<65536;++i) {
        const float z=.2f+.8f*u(),t=std::sqrt(1.f-z*z),phi=2.f*S::pi*u();
        const V v{t*std::cos(phi),t*std::sin(phi),i%2 ? z : -z};
        const V d{u(),u(),u()};
        const auto sample=model.sample(v,{d.z,d.x,d.y});
        const auto oracle=surface(p,v,d,radiance);
        const auto a=weight(sample),o=weight(oracle);
        r.add(a.x,o.x); g.add(a.y,o.y); b.add(a.z,o.z);
        moment.add(a.x*std::abs(sample.next.z),o.x*std::abs(oracle.next.z));
        delta.add(sample.delta,oracle.delta);
        valid.add(sample.pdf>0.f,oracle.pdf>0.f);
        if (i<1024 && sample.pdf>0.f && !sample.delta) {
            consistency.add(sample.pdf,model.eval(v,sample.next).pdf);
        }
        const float wz=u(),wt=std::sqrt(1.f-wz*wz),wp=2.f*S::pi*u();
        const V w{wt*std::cos(wp),wt*std::sin(wp),i%2 ? wz : -wz};
        const auto ae=model.eval(v,w);
        const auto oe=surface(p,v,w,radiance,true);
        const auto scale=2.f*S::pi;
        density.add(ae.pdf*scale,oe.pdf*scale);
        eval.add(ae.value.x*scale,oe.value.x*scale);
        uniform_estimate.add(ae.value.x*scale,sample.delta ? 0.f : a.x);
        official_estimate.add(oe.value.x*scale,oracle.delta ? 0.f : o.x);
    }
    bool ok=true;
    ok&=r.report(name,"sample_R",radiance,.0003); ok&=g.report(name,"sample_G",radiance,.0003);
    ok&=b.report(name,"sample_B",radiance,.0003); ok&=moment.report(name,"mean_cos_R",radiance,.0003);
    ok&=valid.report(name,"accepted",radiance,.0003); ok&=delta.report(name,"delta",radiance,.0003);
    ok&=density.report(name,"directional_PDF_integral",radiance,.0003);
    ok&=eval.report(name,"eval_R_integral",radiance,.0003);
    if (consistency.n>1) ok&=consistency.report(name,"eval_vs_sample_MIS_pdf",radiance,1.e-6);
    // Diagnostics include the reference's own directional estimate versus
    // its random-walk integral. The estimator has a finite depth cutoff.
    uniform_estimate.report(name,"eval_vs_walk_R",radiance,.0003);
    official_estimate.report(name,"reference_eval_vs_walk_R",radiance,.0003);
    return ok;
}
bool narrow_fiber(bool radiance) {
    Fixture p{Family::hair,.01f,.4f,1.f};
    p.h=0; p.tilt=0; p.n={};
    Metric candidate,upstream;
    fiber_tt_density([&](V view,V next,double expected){
        const auto f=Fiber(view,p.h,p.eta,p.n,p.x,p.y,p.tilt).eval(next);
        const auto o=surface(p,view,next,radiance,true);
        candidate.add(f.pdf/expected-1.,0.);
        upstream.add(o.pdf/expected-1.,0.);
    });
    upstream.report("fiber_tt_only","PBRT_relative_pdf_vs_double",radiance,.00025);
    return candidate.report("fiber_tt_only","Psycles_relative_pdf_vs_double",radiance,.00025)
           && candidate.rms()<.00025;
}
bool fiber(const char *name,Fixture p,bool radiance,bool four_lanes=false) {
    std::mt19937 gen(0x112434u);
    auto u=[&]{return std::generate_canonical<float,24>(gen);};
    Metric r,g,b,direction,eval,pdf,consistency,valid;
    const bool gray=p.n.x==p.n.y && p.n.y==p.n.z;
    for (int i=0;i<65536;++i) {
        const float z=2.f*u()-1.f,t=std::sqrt(1.f-z*z),phi=2.f*S::pi*u();
        const V v{t*std::cos(phi),t*std::sin(phi),z};
        p.h=1.96f*u()-.98f;
        Fiber model(v,p.h,p.eta,p.n,p.x,p.y,p.tilt);
        if (four_lanes) {
            Fiber::LobeWeights weights{};
            model.accumulate_lobes(weights,3);
            const Fiber fourth(v,p.h,p.eta,{p.n.z,p.n.z,p.n.z},p.x,p.y,p.tilt);
            fourth.accumulate_lobes(weights,1);
            model.set_lobe_weights(weights);
        }
        const V d{u(),u(),u()};
        const auto sample=model.sample({d.z,d.x,d.y});
        const auto oracle=surface(p,v,d,radiance);
        const auto a=weight(sample),o=weight(oracle);
        r.add(a.x,o.x); g.add(a.y,o.y); b.add(a.z,o.z);
        valid.add(sample.pdf>0.f,oracle.pdf>0.f);
        direction.add(length(sample.next-oracle.next),0.f);
        const auto same=model.eval(oracle.next);
        const auto oe=surface(p,v,oracle.next,radiance,true);
        eval.add(length(same.value-oe.value)/std::max(1.e-5f,length(oe.value)),0);
        pdf.add((same.pdf-oe.pdf)/std::max(1.e-5f,oe.pdf),0);
        consistency.add(model.eval(sample.next).pdf,sample.pdf);
    }
    bool ok=true;
    ok&=r.report(name,"sample_R",radiance,.0003); ok&=g.report(name,"sample_G",radiance,.0003);
    ok&=b.report(name,"sample_B",radiance,.0003);
    ok&=valid.report(name,"accepted",radiance,.0003);
    ok&=eval.report(name,"eval_rel",radiance,.0004);
    ok&=consistency.report(name,"eval_vs_sample_pdf",radiance,1.e-6);
    // A colored 3-channel fiber uses mean(R,G,B) in Psycles. The oracle
    // has four lanes (R,G,B,B). Only neutral fibers share lobe masses.
    const bool same_pdf=pdf.report(name,"pdf_rel",radiance,.0004);
    const bool same_dir=direction.report(name,"direction",radiance,.0003);
    if (gray || four_lanes) ok&=same_pdf&&same_dir;
    return ok;
}
} // namespace
int main() try {
    std::cout<<std::setprecision(9)<<"model,mode,metric,n,mean,reference,delta,paired_SE,RMS,within_6SE_plus_tolerance\n";
    bool ok=true;
    for (bool mode : {false,true}) {
        Fixture p{Family::plastic};
        ok&=layer("coated_diffuse_smooth",p,mode);
        p.x=.18f; p.y=.38f;
        ok&=layer("coated_diffuse_rough",p,mode);
        p.family=Family::coated_metal;
        ok&=layer("coated_conductor",p,mode);
        p.thickness=.38f; p.g=.34f; p.albedo={.82f,.56f,.36f}; p.samples=2;
        ok&=layer("coated_conductor_medium",p,mode);
        p.family=Family::plastic;
        ok&=layer("coated_diffuse_medium",p,mode);
        Fixture h{Family::hair,.31f,.32f,1.55f};
        h.n={.42f,.42f,.42f};
        ok&=fiber("fiber_neutral",h,mode);
        ok&=narrow_fiber(mode);
        h.n={.15f,.48f,1.31f};
        ok&=fiber("fiber_colored",h,mode);
        ok&=fiber("fiber_colored_4lanes",h,mode,true);
        // Report the float cancellation regime separately. A stable
        // algebraic identity is checked against both CPU and Luisa paths.
        h.x=.01f; h.y=.01f; h.n={.42f,.42f,.42f};
        static_cast<void>(fiber("fiber_minimum_roughness",h,mode));
    }
    return ok ? 0 : 1;
} catch (const std::exception &e) { std::cerr<<e.what()<<'\n'; return 2; }
