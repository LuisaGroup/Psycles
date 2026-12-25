// SPDX-License-Identifier: Apache-2.0
#include "pbrt_beam_reference.h"
#include "pbrt_scalar_ops.h"
#include <psycles/scene/optical_table.h>
#include <psycles/render/integrators/transport/subsurface/beam_diffusion.h>
#include <psycles/render/integrators/transport/surface/lobes/scattering.h>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
namespace bd=psycles::scene::beam_diffusion;
using namespace pbrt_oracle;
struct Reader:psycles::scene::optical_table::HostTable {
    using Bool=bool;
    static float abs(float x) { return std::abs(x); }
    template<class F> static void when(bool c,F body) { if (c) { body(); } }
    template<class F> static void walk(UInt count,const bool &active,F fn) {
        for (UInt i=0;active && i<count;++i) { fn(i); }
    }
};
using Model=psycles::render::subsurface::BeamDiffusion<Reader>;
using Surface=psycles::render::bsdf::SurfaceScattering<ScalarOps>;
struct Metric {
    double delta=0,reference=0,peak=0;
    int count=0;
    void add(double a,double b) {
        if (!std::isfinite(a+b)) { throw std::runtime_error("invalid beam observation"); }
        ++count;
        delta+=(a-b)*(a-b); reference+=b*b;
        peak=std::max(peak,std::abs(a-b));
    }
    double rms() const { return std::sqrt(delta/std::max(1.e-20,reference)); }
};

bool test(float eta,float g) {
    set_beam(eta,g);
    const auto t=bd::make_table(eta,g,true);
    if (!bd::valid_table(t)) { throw std::runtime_error("invalid diffusion table"); }
    const Model model{Reader{{t}}};
    Metric stored,xs,effective,cdf,response,pdf,radius,rho,fresnel,fresnel_adj;
    for (unsigned i=0;i<bd::rows;++i) for (unsigned j=0;j<bd::columns;++j) {
        const auto r=entry(i,j);
        const unsigned k=i*bd::columns+j;
        stored.add(t[bd::values+k],r.value);
        cdf.add(t[bd::cdf+k],r.cdf);
        xs.add(t[bd::rho_nodes+i],r.rho);
        xs.add(t[bd::radius_nodes+j],r.radius);
        if (!j) effective.add(t[bd::effective+i],r.effective);
    }
    std::mt19937 rng(765542);
    auto uniform=[&]() { return std::generate_canonical<float,24>(rng); };
    for (int i=0;i<16384;++i) {
        const float albedo=.01f+.99f*uniform(),sigma=std::exp2(16.f*uniform()-8.f);
        const float r=std::exp2(17.f*uniform()-11.f)/sigma;
        const float u=i%16 ? uniform():.999f,reflectance=uniform();
        const auto ref=beam(albedo,sigma,r,u,reflectance);
        const auto out=model.eval(albedo,sigma,r);
        response.add(out.value,ref.value);
        pdf.add(out.pdf,ref.pdf);
        radius.add(model.sample(albedo,sigma,u)*sigma,ref.radius*sigma);
        rho.add(model.albedo(reflectance),ref.rho);
        const float c=.001f+.999f*uniform();
        const float f=Surface::fresnel_exit(c,eta,t[bd::exit_normalization],false);
        const float fr=Surface::fresnel_exit(c,eta,t[bd::exit_normalization],true);
        fresnel.add(fr,normalized_fresnel(c,eta,true));
        fresnel_adj.add(f,normalized_fresnel(c,eta,false));
    }
    bool ok=true;
    const auto report=[&](const char *name,const Metric &m,double tolerance) {
        std::cout<<eta<<','<<g<<','<<name<<','<<m.count<<','<<m.rms()<<','<<m.peak<<','
                 <<(m.rms()<tolerance)<<'\n';
        ok=ok && m.rms()<tolerance;
    };
    report("nodes",xs,2.e-6);
    report("profile",stored,1.e-4);
    report("integrated",effective,1.e-4);
    report("cdf",cdf,1.e-4);
    report("Sr",response,2.e-4);
    report("PDF_Sr",pdf,2.e-4);
    report("sample_Sr",radius,1.e-3);
    report("rho_from_reflectance",rho,1.e-4);
    report("Sw_radiance",fresnel,2.e-6);
    report("Sw_importance",fresnel_adj,2.e-6);
    return ok;
}
} // namespace
int main() try {
    std::cout<<std::setprecision(9)<<"eta,g,metric,N,relative_RMS,max_abs,passed\n";
    bool passed=true;
    for (auto p:std::array<std::pair<float,float>,4>{{{1.33f,0.f},{1.5f,.6f},{1.4f,-.3f},{1.1f,.9f}}}) {
        passed=test(p.first,p.second) && passed;
    }
    pbrt_oracle::finish_beam();
    return passed ? 0:2;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
