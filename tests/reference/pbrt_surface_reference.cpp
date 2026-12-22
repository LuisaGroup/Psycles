// SPDX-License-Identifier: Apache-2.0
// Test-only translation unit compiled with the original PBRT-v4 include
// paths, defines and language standard. Never linked by Psycles.
#include "pbrt_surface_reference.h"
#include <pbrt/pbrt.h>
#include <pbrt/bxdfs.h>
#include <pbrt/options.h>
#include <stdexcept>

namespace pbrt_oracle {
namespace {
pbrt::SampledSpectrum channels(V v) {
    pbrt::SampledSpectrum s;
    s[0]=v.x; s[1]=v.y; s[2]=v.z; s[3]=v.z;
    return s;
}
}

float named_spectrum(const char *name,float wavelength) {
    static const auto ready=[] {
        static pbrt::PBRTOptions opts;
        pbrt::Options=&opts;
        pbrt::Spectra::Init(pbrt::Allocator{});
        return true;
    }();
    (void)ready;
    auto spectrum=pbrt::GetNamedSpectrum(name);
    if (!spectrum) throw std::runtime_error(name);
    return spectrum(wavelength);
}

Observation surface(const Fixture &p,V v,V random,bool radiance,bool evaluate) {
    using namespace pbrt;
    static PBRTOptions opts;
    Options=&opts;
    const auto mode=radiance ? TransportMode::Radiance : TransportMode::Importance;
    const auto flags=BxDFReflTransFlags::All;
    const Vector3f wo(v.x,v.y,v.z);
    const auto run=[&](const auto &bxdf)->Observation {
        if (evaluate) {
            const Vector3f wi(random.x,random.y,random.z);
            const auto f=bxdf.f(wo,wi,mode)*AbsCosTheta(wi);
            return {random,{f[0],f[1],f[2]},bxdf.PDF(wo,wi,mode,flags)};
        }
        const auto s=bxdf.Sample_f(wo,random.z,Point2f(random.x,random.y),mode,flags);
        if (!s) { return {}; }
        const auto f=s->f*AbsCosTheta(s->wi);
        return {{s->wi.x,s->wi.y,s->wi.z},{f[0],f[1],f[2]},s->pdf,s->eta,s->IsSpecular()};
    };
    using GGX=TrowbridgeReitzDistribution;
    auto alpha=[&](float r){return p.remap ? GGX::RoughnessToAlpha(r) : r;};
    const GGX ggx(alpha(p.x),alpha(p.y)),base(alpha(p.base_x),alpha(p.base_y));
    const DielectricBxDF glass(p.eta,ggx);
    const DiffuseBxDF matte(channels(p.reflectance));
    switch (p.family) {
        case Family::diffuse: return run(matte);
        case Family::translucent: return run(DiffuseTransmissionBxDF(channels(p.reflectance),channels(p.transmittance)));
        case Family::glass: return run(glass);
        case Family::thin: return run(ThinDielectricBxDF(p.eta));
        case Family::metal: return run(ConductorBxDF(ggx,channels(p.n),channels(p.k)));
        case Family::plastic: return run(CoatedDiffuseBxDF(glass,matte,p.thickness,channels(p.albedo),p.g,p.depth,p.samples));
        case Family::coated_metal: {
            const ConductorBxDF metal(base,channels(p.n)/p.eta,channels(p.k)/p.eta);
            return run(CoatedConductorBxDF(glass,metal,p.thickness,channels(p.albedo),p.g,p.depth,p.samples));
        }
        case Family::hair: return run(HairBxDF(p.h,p.eta,channels(p.n),p.x,p.y,p.tilt));
    }
    throw std::runtime_error("unrecognized surface");
}
} // namespace pbrt_oracle
