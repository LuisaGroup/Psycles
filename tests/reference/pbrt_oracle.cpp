#include "pbrt_oracle.h"

#include <pbrt/pbrt.h>
#include <pbrt/media.h>
#include <pbrt/bxdfs.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/transform.h>
#include <pbrt/util/vecmath.h>

#include <stdexcept>

namespace pbrt_oracle {
namespace {
pbrt::Allocator alloc;
pbrt::MeasuredBxDF bsdf;
constexpr auto mode=pbrt::TransportMode::Radiance;
constexpr auto flags=pbrt::BxDFReflTransFlags::All;
pbrt::Vector3f dir(V v) { return {v.x,v.y,v.z}; }
} // namespace

float density(float x,float y,float z) {
    static pbrt::ConstantSpectrum one(1.f);
    static const auto lambda=pbrt::SampledWavelengths::SampleUniform(.5f);
    static pbrt::CloudMedium medium(pbrt::Bounds3f(pbrt::Point3f(0,0,0),pbrt::Point3f(1,1,1)),
                                     pbrt::Transform(),&one,&one,0.f,2.f,1.f,5.f,alloc);
    return medium.SamplePoint(pbrt::Point3f(x,y,z),lambda).sigma_s[0];
}

void load(const char *path) {
    const auto *data=pbrt::MeasuredBxDF::BRDFDataFromFile(path,alloc);
    if (!data) { throw std::runtime_error("PBRT cannot load measured BRDF"); }
    auto lambda=pbrt::SampledWavelengths::SampleUniform(.5f);
    lambda[0]=610; lambda[1]=550; lambda[2]=460;
    bsdf=pbrt::MeasuredBxDF(data,lambda);
}

Result evaluate(V wo,V wi) {
    const auto f=bsdf.f(dir(wo),dir(wi),mode);
    return {wi,{f[0],f[1],f[2]},bsdf.PDF(dir(wo),dir(wi),mode,flags)};
}

std::optional<Result> sample(V wo,float x,float y) {
    const auto s=bsdf.Sample_f(dir(wo),0.f,pbrt::Point2f(x,y),mode,flags);
    if (!s) { return {}; }
    return Result{{s->wi.x,s->wi.y,s->wi.z},{s->f[0],s->f[1],s->f[2]},s->pdf};
}

} // namespace pbrt_oracle
