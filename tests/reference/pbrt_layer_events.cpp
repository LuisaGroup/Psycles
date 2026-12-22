// SPDX-License-Identifier: Apache-2.0
// Test adapter for mmp/pbrt-v4 b606ad99. The unmodified LayeredBxDF
// template drives every walk, including its own RNG and roulette. Its top
// and bottom components merely report the arguments and return values.
#include "pbrt_layer_events.h"
#include <pbrt/pbrt.h>
#include <pbrt/bxdfs.h>
#include <pbrt/options.h>
#include <pbrt/util/color.h>
#include <pbrt/util/colorspace.h>
#include <pbrt/util/spectrum.h>
#include <stdexcept>

namespace pbrt_oracle {
float reference_attenuation(float tau) { return pbrt::FastExp(-tau); }
namespace {
using namespace pbrt;
void setup(unsigned seed) {
    static PBRTOptions options;
    Options=&options;
    Options->seed=seed;
    static const bool ready=[] {
        ColorEncoding::Init(Allocator{});
        Spectra::Init(Allocator{});
        RGBToSpectrumTable::Init(Allocator{});
        RGBColorSpace::Init(Allocator{});
        return true;
    }();
    (void)ready;
}
V vector(Vector3f v) { return {v.x,v.y,v.z}; }
V value(SampledSpectrum s) { return {s[0],s[1],s[2]}; }
SampledSpectrum channels(V v) {
    SampledSpectrum s;
    s[0]=v.x; s[1]=v.y; s[2]=s[3]=v.z;
    return s;
}
Lobes support(BxDFReflTransFlags f) {
    if (f==BxDFReflTransFlags::Reflection) return Lobes::reflect;
    if (f==BxDFReflTransFlags::Transmission) return Lobes::transmit;
    return Lobes::both;
}
Observation observed(const pstd::optional<BSDFSample> &bs) {
    if (!bs) return {};
    return {vector(bs->wi),value(bs->f*AbsCosTheta(bs->wi)),bs->pdf,bs->eta,bs->IsSpecular()};
}
template<class Interface,Component component>
struct Recording {
    Interface impl;
    Trace *out;
    void add(LayerEvent op,TransportMode mode,BxDFReflTransFlags f,
             Vector3f wo,V arg,Observation result) const {
        if (out->count>=96) throw std::runtime_error("layer trace exceeded bound");
        out->events[out->count++]={op,component,mode==TransportMode::Radiance,
                                   support(f),vector(wo),arg,result};
    }
    BxDFFlags Flags() const { return impl.Flags(); }
    SampledSpectrum f(Vector3f wo,Vector3f wi,TransportMode mode) const {
        const auto s=impl.f(wo,wi,mode);
        add(LayerEvent::response,mode,BxDFReflTransFlags::All,wo,vector(wi),
            {vector(wi),value(s*AbsCosTheta(wi))});
        return s;
    }
    Float PDF(Vector3f wo,Vector3f wi,TransportMode mode,
              BxDFReflTransFlags f=BxDFReflTransFlags::All) const {
        const auto density=impl.PDF(wo,wi,mode,f);
        add(LayerEvent::density,mode,f,wo,vector(wi),{vector(wi),{},density});
        return density;
    }
    auto Sample_f(Vector3f wo,Float uc,Point2f u,TransportMode mode,
                  BxDFReflTransFlags f=BxDFReflTransFlags::All) const {
        auto bs=impl.Sample_f(wo,uc,u,mode,f);
        add(LayerEvent::draw,mode,f,wo,{u.x,u.y,uc},observed(bs));
        return bs;
    }
};
} // namespace

V layer_spd(const char *file,const float (&w)[3]) {
    setup(0);
    const auto curve=pbrt::PiecewiseLinearSpectrum::Read(file,pbrt::Allocator{});
    if (!curve) throw std::runtime_error(file);
    return {(*curve)(w[0]),(*curve)(w[1]),(*curve)(w[2])};
}
V layer_srgb(V rgb,const float (&w)[3]) {
    setup(0);
    const pbrt::RGBAlbedoSpectrum curve(*pbrt::RGBColorSpace::sRGB,pbrt::RGB(rgb.x,rgb.y,rgb.z));
    return {curve(w[0]),curve(w[1]),curve(w[2])};
}
Observation layer_trace(const Fixture &p,V v,V arg,bool radiance,bool evaluate,
                        unsigned seed,Trace &out) {
    using namespace pbrt;
    setup(seed);
    out.count=0u; out.proportional=false;
    using GGX=TrowbridgeReitzDistribution;
    using Top=Recording<DielectricBxDF,Component::top>;
    auto alpha=[&](float r){return p.remap ? GGX::RoughnessToAlpha(r):r;};
    const Top top{DielectricBxDF(p.eta,GGX(alpha(p.x),alpha(p.y))),&out};
    const auto mode=radiance ? TransportMode::Radiance:TransportMode::Importance;
    const auto flags=BxDFReflTransFlags::All;
    const Vector3f wo(v.x,v.y,v.z);
    const auto trace=[&](auto base)->Observation {
        using Bottom=Recording<decltype(base),Component::substrate>;
        const LayeredBxDF<Top,Bottom,true> bxdf(top,Bottom{base,&out},p.thickness,
                                               channels(p.albedo),p.g,p.depth,p.samples);
        if (evaluate) {
            const Vector3f wi(arg.x,arg.y,arg.z);
            const auto response=bxdf.f(wo,wi,mode);
            const auto density=bxdf.PDF(wo,wi,mode,flags);
            return {arg,value(response*AbsCosTheta(wi)),density};
        }
        const auto sample=bxdf.Sample_f(wo,arg.z,Point2f(arg.x,arg.y),mode,flags);
        if (sample) out.proportional=sample->pdfIsProportional;
        return observed(sample);
    };
    if (p.family==Family::coated_metal) {
        return trace(ConductorBxDF(GGX(alpha(p.base_x),alpha(p.base_y)),
                                   channels(p.n)/p.eta,channels(p.k)/p.eta));
    }
    return trace(DiffuseBxDF(channels(p.reflectance)));
}
} // namespace pbrt_oracle
