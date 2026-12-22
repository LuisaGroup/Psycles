// SPDX-License-Identifier: Apache-2.0
#include "pbrt_surface_reference.h"
#include "pbrt_scalar_ops.h"
#include <psycles/sampling/surface_scattering.h>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace pbrt_oracle;
using S=psycles::sampling::SurfaceScattering<ScalarOps>;

S::Sample run(Fixture p,V view,V d,bool radiance,bool evaluate=false) {
    const S::Random r{d.z,d.x,d.y};
    const auto a=S::ggx(S::alpha(p.x,p.remap),S::alpha(p.y,p.remap));
    switch (p.family) {
        case Family::diffuse:
        case Family::translucent: {
            const auto t=p.family==Family::diffuse ? V{} : p.transmittance;
            return evaluate ? S::diffuse_eval(view,d,p.reflectance,t) : S::diffuse_sample(view,p.reflectance,t,r);
        }
        case Family::glass:
            return evaluate ? S::glass_eval(view,d,a,p.eta,radiance) : S::glass_sample(view,a,p.eta,r,radiance);
        case Family::thin: return evaluate ? S::Sample{} : S::thin_sample(view,p.eta,r);
        case Family::metal: return evaluate ? S::metal_eval(view,d,a,p.n,p.k) : S::metal_sample(view,a,p.n,p.k,r);
        default: throw std::runtime_error("unrecognized fixture");
    }
}
struct Metric {
    double sum2=0,peak=0,bias=0;
    int n=0;
    void add(double v) {
        if (!std::isfinite(v)) throw std::runtime_error("non-finite sample");
        sum2+=v*v; peak=std::max(peak,std::abs(v)); bias+=v; ++n;
    }
    double rms() const { return std::sqrt(sum2/std::max(1,n)); }
};
float diff(float a,float b) { return (a-b)/std::max({1.e-5f,std::abs(a),std::abs(b)}); }
float rgb_diff(V a,V b) { return length(a-b)/std::max({1.e-5f,length(a),length(b)}); }
V view_dir(float angle,float azimuth) {
    const float t=angle*S::pi/180.f,p=azimuth*S::pi/180.f;
    return {std::sin(t)*std::cos(p),std::sin(t)*std::sin(p),std::cos(t)};
}
bool compare(const char *name,const Fixture &p,bool radiance) {
    Metric direction,sample,pdf,throughput,eval,eval_pdf,eta,ours,official;
    int drawn=0,rejected=0,disagree=0;
    std::mt19937 gen(168817u);
    auto u=[&]{return std::generate_canonical<float,24>(gen);};
    for (float side : {-1.f,1.f}) for (float theta : {0.f,33.f,48.f,71.f,86.f}) {
        auto view=view_dir(theta,29.f); view.z*=side;
        for (int i=0;i<4096;++i) {
            const V d{u(),u(),u()};
            const auto b=surface(p,view,d,radiance);
            const auto a=run(p,view,d,radiance);
            ++drawn;
            if ((a.pdf>0.f)!=(b.pdf>0.f) || a.delta!=b.delta) { ++disagree; continue; }
            if (!b.pdf) {++rejected; ours.add(0); official.add(0); continue;}
            direction.add(length(a.next-b.next));
            sample.add(rgb_diff(a.value,b.value)); pdf.add(diff(a.pdf,b.pdf)); eta.add(a.eta-b.eta);
            throughput.add(rgb_diff(a.value/a.pdf,b.value/b.pdf));
            ours.add(a.value.x/a.pdf); official.add(b.value.x/b.pdf);
            const auto ae=run(p,view,b.next,radiance,true);
            const auto be=surface(p,view,b.next,radiance,true);
            eval.add(rgb_diff(ae.value,be.value)); eval_pdf.add(diff(ae.pdf,be.pdf));
        }
    }
    std::cout<<name<<','<<(radiance ? "radiance" : "importance")<<','<<drawn<<','<<disagree<<','<<rejected
             <<','<<direction.rms()<<','<<sample.rms()<<','<<pdf.rms()<<','<<throughput.rms()<<','<<eval.rms()
             <<','<<eval_pdf.rms()<<','<<eta.peak<<','<<ours.bias/ours.n<<','<<official.bias/official.n<<'\n';
    return disagree<=2 && direction.rms()<2.e-5 && throughput.rms()<5.e-4 && eta.peak<1.e-6 &&
           std::abs(ours.bias-official.bias)<.0002*ours.n && eval.rms()<.002 && eval_pdf.rms()<.002;
}
}

int main() try {
    std::cout<<std::setprecision(8)
             <<"model,mode,draws,validity_or_delta,rejected,direction_rms,sample_rel_rms,pdf_rel_rms,"
               "weight_rel_rms,eval_rel_rms,eval_pdf_rel_rms,eta_peak,avg_R,reference_R\n";
    bool ok=true;
    for (bool radiance : {false,true}) {
        ok&=compare("diffuse",{Family::diffuse},radiance);
        ok&=compare("diffuse_transmission",{Family::translucent},radiance);
        ok&=compare("dielectric_delta",{Family::glass},radiance);
        ok&=compare("dielectric_ior_one",{Family::glass,.15f,.38f,1.f},radiance);
        ok&=compare("dielectric_rough",{Family::glass,.31f,.31f},radiance);
        Fixture glass{Family::glass,.035f,.23f}; glass.remap=true;
        ok&=compare("dielectric_aniso_remap",glass,radiance);
        ok&=compare("thin_sheet",{Family::thin},radiance);
        ok&=compare("conductor_delta",{Family::metal},radiance);
        ok&=compare("conductor_aniso",{Family::metal,.073f,.35f},radiance);
        ok&=compare("conductor_smooth_limit",{Family::metal,.0009f,0.f},radiance);
    }
    return ok ? 0 : 1;
} catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 2; }
