// SPDX-License-Identifier: Apache-2.0
#include "pbrt_surface_reference.h"
#include "pbrt_scalar_ops.h"
#include <psycles/render/integrators/transport/surface/lobes/scattering.h>
#include <array>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace pbrt_oracle;
using S=psycles::render::bsdf::SurfaceScattering<ScalarOps>;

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
// A separate finite-difference check catches a common Jacobian error in
// sample and eval, even if they happen to agree with one another. Use
// double-precision complex amplitudes, not the real u/v factorization.
double power_reflection(double c,double n,double k=0.) {
    const std::complex<double> eta(n,k);
    const auto q=eta*eta;
    const auto t=std::sqrt(q-(1.-c*c));
    return .5*(std::norm((c-t)/(c+t))+std::norm((q*c-t)/(q*c+t)));
}

double half_jacobian(V view,V next,double eta) {
    // h = normalize(view + eta next), differentiated in the two spherical
    // coordinates of next. Solid angle contributes sin(theta).
    using A=std::array<double,3>;
    const double theta=std::atan2(std::hypot(double(next.x),double(next.y)),double(next.z));
    const double phi=std::atan2(double(next.y),double(next.x));
    auto h=[&](double t,double p) {
        A m{view.x+eta*std::sin(t)*std::cos(p),view.y+eta*std::sin(t)*std::sin(p),view.z+eta*std::cos(t)};
        const double l=std::hypot(m[0],m[1],m[2]);
        for (auto &x:m) { x/=l; }
        return m;
    };
    constexpr double dx=1.e-5;
    const auto a=h(theta+dx,phi),b=h(theta-dx,phi),c=h(theta,phi+dx),d=h(theta,phi-dx);
    A dt{},dp{};
    for (int j=0;j<3;++j) {
        dt[j]=(a[j]-b[j])/(2*dx);
        dp[j]=(c[j]-d[j])/(2*dx);
    }
    return std::hypot(dt[1]*dp[2]-dt[2]*dp[1],dt[2]*dp[0]-dt[0]*dp[2],
                      dt[0]*dp[1]-dt[1]*dp[0])/std::sin(theta);
}

bool analytic_checks(const float (&nm)[3]) {
    constexpr double pi=3.14159265358979323846;
    Metric glass,metal,density,weight;
    const auto a=S::ggx(.073f,.35f);
    auto sq=[](double x){return x*x;};
    auto mask=[&](V w){return std::sqrt(1.+(sq(a.x*w.x)+sq(a.y*w.y))/sq(w.z));};
    for (float wavelength:nm) {
        for (const std::string name:{"metal-Ag","metal-Au","metal-Cu","metal-Al"}) {
            const auto n=named_spectrum((name+"-eta").c_str(),wavelength);
            const auto k=named_spectrum((name+"-k").c_str(),wavelength);
            for (float c:{0.f,1.e-6f,.1f,.4f,.7f,1.f}) {
                metal.add(S::conductor_channel(c,n,k)-power_reflection(c,n,k));
            }
        }
        for (auto name:{"glass-BK7","glass-F11"}) for (float side:{1.f,-1.f}) {
            const float eta=named_spectrum(name,wavelength);
            const float e=side<0.f ? 1.f/eta:eta;
            for (float c:{0.f,.3f,.6f,.7f,.83f,.9f,1.f}) {
                glass.add(S::dielectric(c,e)-power_reflection(c,e));
            }
            for (float theta:{13.f,27.f,31.f,48.f,71.f}) for (bool transmission:{false,true}) {
                auto v=view_dir(theta,29.f);
                v.z*=side;
                const double eta_dir=transmission ? e:1.;
                const double st=std::sin(theta*pi/180.)/eta_dir;
                if (st>=1.) { continue; } // The nominal transmitted ray is beyond critical.
                auto w=view_dir(float(std::asin(st)*180./pi),198.f);
                w.z*=transmission ? -side:side;
                const V m=S::unit(v+float(eta_dir)*w);
                const double c=std::abs(dot(v,m));
                const double f=power_reflection(c,e);
                const double probability=transmission ? 1.-f:f;
                const double ndf=1./(pi*a.x*a.y*sq(sq(m.x/a.x)+sq(m.y/a.y)+sq(m.z)));
                const double j=half_jacobian(v,w,eta_dir);
                const double common=probability*ndf*c*j/std::abs(v.z);
                const double pdf=common*2./(1.+mask(v));
                const double importance=common*2./(mask(v)+mask(w));
                if (!(pdf>0. && importance>0.)) {
                    throw std::runtime_error("degenerate analytic test direction");
                }
                for (bool radiance:{false,true}) {
                    const auto observed=S::glass_eval(v,w,a,eta,radiance);
                    density.add(observed.pdf/pdf-1.);
                    weight.add(observed.value.x*(radiance ? eta_dir*eta_dir:1.)/importance-1.);
                }
            }
        }
    }
    std::cerr<<std::setprecision(9)<<"XYZ3 analytic glass="<<glass.n<<" abs_peak="<<glass.peak
             <<" metal="<<metal.n<<" abs_peak="<<metal.peak
             <<" jacobian="<<density.n<<" pdf_rel_peak="<<density.peak
             <<" value_rel_peak="<<weight.peak<<'\n';
    return glass.n==84 && metal.n==72 && density.n==216 && glass.peak<2.e-5 &&
           metal.peak<2.e-5 && density.peak<1.e-4 && weight.peak<1.e-4;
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

int main(int argc,char **argv) try {
    std::cout<<std::setprecision(8)
             <<"model,mode,draws,validity_or_delta,rejected,direction_rms,sample_rel_rms,pdf_rel_rms,"
               "weight_rel_rms,eval_rel_rms,eval_pdf_rel_rms,eta_peak,"
             << (argc>1 ? "avg_lane0,reference_lane0\n":"avg_R,reference_R\n");
    bool ok=true;
    if (argc>1) {
        // Wavelengths exported by the XYZ3 LUT test. Compare each glass
        // lane separately because its direction and Jacobian depend on eta.
        if (argc!=5 || std::string(argv[1])!="--xyz3") {
            throw std::runtime_error("usage: pbrt_surface_probe [--xyz3 lambdaX lambdaY lambdaZ]");
        }
        const float nm[]{std::stof(argv[2]),std::stof(argv[3]),std::stof(argv[4])};
        for (float w:nm) {
            if (!(w>=360.f && w<=830.f)) { throw std::runtime_error("outside XYZ3 wavelength range"); }
        }
        ok&=analytic_checks(nm);
        auto triplet=[&](const std::string &s) {
            return V{named_spectrum(s.c_str(),nm[0]),named_spectrum(s.c_str(),nm[1]),
                     named_spectrum(s.c_str(),nm[2])};
        };
        for (bool radiance:{false,true}) {
            for (const std::string name:{"glass-BK7","glass-F11"}) {
                for (unsigned j=0;j<3;++j) {
                    const auto label=name+"_"+std::to_string(j);
                    Fixture glass{Family::glass,.035f,.23f,named_spectrum(name.c_str(),nm[j])};
                    glass.remap=true;
                    ok&=compare((label+"_aniso_remap").c_str(),glass,radiance);
                    glass.x=glass.y=0.f;
                    ok&=compare((label+"_delta").c_str(),glass,radiance);
                    glass.family=Family::thin;
                    ok&=compare((label+"_sheet").c_str(),glass,radiance);
                }
            }
            for (const std::string name:{"metal-Ag","metal-Au","metal-Cu","metal-Al"}) {
                Fixture metal{Family::metal,.073f,.35f};
                metal.n=triplet(name+"-eta");
                metal.k=triplet(name+"-k");
                ok&=compare((name+"_aniso").c_str(),metal,radiance);
                metal.remap=true;
                ok&=compare((name+"_aniso_remap").c_str(),metal,radiance);
                metal.remap=false;
                metal.x=.0009f; metal.y=0.f;
                ok&=compare((name+"_delta").c_str(),metal,radiance);
            }
        }
        return ok ? 0:1;
    }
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
