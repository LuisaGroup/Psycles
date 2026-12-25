// SPDX-License-Identifier: Apache-2.0
// No runtime PBRT dependency. These use the very templates instantiated by SVM.
#include "reference/pbrt_scalar_ops.h"
#include "reference/pbrt_fiber_precision.h"
#include <psycles/scene/optical_table.h>
#include <psycles/render/integrators/transport/subsurface/beam_diffusion.h>
#include <psycles/render/integrators/transport/surface/lobes/fiber.h>
#include <psycles/render/integrators/transport/surface/lobes/layered.h>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using namespace pbrt_oracle;
using Surface=psycles::render::bsdf::SurfaceScattering<ScalarOps>;
using Layer=psycles::render::bsdf::LayeredSurface<ScalarOps>;
using Fiber=psycles::render::bsdf::FiberScattering<ScalarOps>;
namespace beam=psycles::scene::beam_diffusion;
struct Reader : psycles::scene::optical_table::HostTable {
    using Bool=bool;
    static float abs(float x) { return std::abs(x); }
    template<class F> static void when(bool c,F body) { if (c) { body(); } }
    template<class F> static void walk(UInt count,const bool &active,F body) {
        for (UInt i=0;active && i<count;++i) { body(i); }
    }
};

void check(bool valid,const char *message) {
    if (!valid) { throw std::runtime_error(message); }
}
bool close(float a,float b,float tolerance=2.e-6f) {
    return std::abs(a-b)<=tolerance*std::max(1.f,std::abs(b));
}

void interfaces() {
    const V view{0,0,1};
    const auto smooth=Surface::ggx(0,0);
    const auto rough=Surface::ggx(Surface::alpha(.04f,true),Surface::alpha(.16f,true));
    check(close(rough.x,.2f) && close(rough.y,.4f) && !rough.smooth,"wrong anisotropic remap");
    check(close(Surface::alpha(.16f,false),.16f),"unrequested roughness remap");
    check(Surface::ggx(.0009f,0).smooth && !Surface::ggx(0,.001f).smooth &&
          close(Surface::ggx(0,.01f).x,1.e-4f),"GGX smooth or degenerate threshold");
    const Surface::Random reflection{.01f,.21f,.37f},transmission{.7f,.21f,.37f};
    const auto r=Surface::glass_sample(view,smooth,1.5f,reflection,true);
    check(r.delta && r.next.z==1 && close(r.pdf,.04f) && close(r.value.x,.04f),"F0 and delta mass");
    const auto t=Surface::glass_sample(view,smooth,1.5f,transmission,true);
    const auto i=Surface::glass_sample(view,smooth,1.5f,transmission,false);
    check(t.delta && close(t.next.z,-1) && close(t.pdf,.96f) && close(t.eta,1.5f) &&
          close(t.value.x/t.pdf,1.f/2.25f) && close(i.value.x/i.pdf,1.f),"transport eta squared");
    check(Surface::glass_eval(view,t.next,smooth,1.5f,true).pdf==0.f,"delta leaked into solid-angle PDF");
    const auto tir=Surface::glass_sample({.8f,0,-.6f},smooth,1.5f,transmission,true);
    check(tir.delta && tir.next.z<0 && tir.pdf==1.f,"missing total internal reflection");
    const auto unity=Surface::glass_sample(view,rough,1.f,transmission,true);
    check(unity.delta && unity.pdf==1.f && unity.next.z==-1.f,"identity interface");
    const auto thin_r=Surface::thin_sample(view,1.5f,reflection);
    const auto thin_t=Surface::thin_sample(view,1.5f,transmission);
    check(close(thin_r.pdf,2.f*.04f/1.04f) && close(thin_t.pdf+thin_r.pdf,1.f) &&
          thin_t.next.z==-1 && thin_t.eta==1,"two-interface Fresnel");
    const V n{1,1,1};
    const V k=Surface::metal_k_from_reflectance({-.1f,.55f,1.1f});
    const auto metal=Surface::metal_sample(view,smooth,n,k,reflection);
    check(metal.delta && close(metal.value.x,0) && close(metal.value.y,.55f) &&
          close(metal.value.z,.9999f,2.e-5f),"conductor reflectance inversion");
    check(close(Surface::diffuse_reflection_probability({.2f,.1f,0},{0,.4f,.8f}),.2f),
          "diffuse lobe selection must use maximum channel");
    check(Surface::diffuse_sample(view,{},{},reflection).pdf==0,"black diffuse case");
}

void narrow_fiber() {
    double error=0.,energy=0.;
    fiber_tt_density([&](V view,V next,double expected) {
        const auto sample=Fiber(view,0,1,{},.01f,.4f,0).eval(next);
        const double e=sample.pdf-expected;
        error+=e*e;
        energy+=expected*expected;
        check(close(sample.value.x,sample.pdf),"lossless TT f*cos/pdf");
    });
    const double relative=std::sqrt(error/energy);
    std::cout<<"TT-only relative PDF error against double density "<<relative<<'\n';
    check(relative<.00025,"unstable narrow-fiber density");
}

void sample_eval() {
    const V view{.6f,0,.8f};
    const auto a=Surface::ggx(.09f,.33f);
    check(close(Fiber::circular_offset({.6f,.48f,.64f}),.6f) &&
          close(Fiber::circular_offset({.6f,-.48f,.64f}),-.6f) &&
          close(Fiber::circular_offset({1,0,0}),0.f),"signed transverse offset");
    const Fiber hair(view,.2f,1.55f,{.2f,.4f,.8f},.25f,.3f,2.f);
    const Layer film({a,Surface::ggx(.13f,.4f),1.5f,false,{.5f,.5f,.5f},{},{.1f,.1f,.1f},
                      .1f,.3f,16,2},true);
    std::mt19937 rng(611703);
    auto u=[&]{return std::generate_canonical<float,24>(rng);};
    double fiber_mean=0,layer_mean=0;
    std::size_t valid=0;
    for (unsigned i=0;i<8192;++i) {
        const Surface::Random input{u(),u(),u()};
        const auto s=Surface::glass_sample(view,a,1.5f,input,true);
        if (s.pdf>0.f) {
            const auto e=Surface::glass_eval(view,s.next,a,1.5f,true);
            check(close(s.pdf,e.pdf,.0004f) && close(s.value.x,e.value.x,.0004f),
                  "rough dielectric Jacobian");
            ++valid;
        }
        const auto h=hair.sample(input);
        const auto e=hair.eval(h.next);
        check(h.pdf>0 && close(h.pdf,e.pdf) && close(h.value.z,e.value.z),
              "fiber response/density mismatch");
        fiber_mean+=h.value.x/h.pdf;
        const auto l=film.sample(view,input);
        if (l.pdf>0) {
            check(l.next.z>0 && !l.delta && close(l.pdf,film.eval(view,l.next).pdf),
                  "layer must leave on the incident side using its directional MIS density");
            layer_mean+=l.value.x/l.pdf;
        }
    }
    check(valid>7300 && fiber_mean>0 && fiber_mean<8356 && layer_mean>0 && layer_mean<8356,
          "invalid energy integral");
}

void diffusion() {
    auto data=beam::make_table(1.33f,0,true);
    check(beam::valid_table(data),"invalid generated beam profile");
    const psycles::render::subsurface::BeamDiffusion<Reader> model{Reader{{data}}};
    const float rho=model.albedo(.4f);
    check(rho>0 && rho<=1,"diffuse albedo inversion");
    const float radius=model.sample(rho,3.f,.55f);
    const auto a=model.eval(rho,3.f,radius);
    const auto b=model.eval(rho,6.f,radius*.5f);
    check(radius>0 && a.pdf>0 && a.value>0 && close(b.pdf,4.f*a.pdf) && close(b.value,4.f*a.value),
          "BSSRDF values and density must transform as inverse area");
    check(close(model.sample(rho,6.f,.55f),.5f*radius),"BSSRDF radius scaling");
    data[beam::values+10]=std::numeric_limits<float>::quiet_NaN();
    check(!beam::valid_table(data),"nonfinite BSSRDF record accepted");
}
} // namespace

int main() try {
    interfaces();
    narrow_fiber();
    sample_eval();
    diffusion();
    std::cout<<"Scattering transport, energy, PDF and spatial scaling passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
