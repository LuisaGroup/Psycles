// SPDX-License-Identifier: Apache-2.0
// Test-only adapter. Build as C++17 with the official PBRT headers.
#include "pbrt_measured_reference.h"
#include <pbrt/pbrt.h>
#include <pbrt/bxdfs.h>
#include <pbrt/util/spectrum.h>
#include <pbrt/util/vecmath.h>
#include <stdexcept>

namespace pbrt_oracle {
namespace {
pbrt::Allocator alloc;
const pbrt::MeasuredBxDFData *data=nullptr;
pbrt::MeasuredBxDF model;
pbrt::TransportMode mode=pbrt::TransportMode::Radiance;
pbrt::Vector3f dir(V v) { return {v.x,v.y,v.z}; }
} // namespace

void load_measured(const char *path) {
    data=pbrt::MeasuredBxDF::BRDFDataFromFile(path,alloc);
    if (!data) { throw std::runtime_error("upstream rejected measured data"); }
}

void select_wavelengths(const std::array<float,3> &waves,bool importance) {
    auto wavelengths=pbrt::SampledWavelengths::SampleUniform(.5f);
    for (unsigned i=0;i<3;++i) { wavelengths[i]=waves[i]; }
    model=pbrt::MeasuredBxDF(data,wavelengths);
    mode=importance ? pbrt::TransportMode::Importance:pbrt::TransportMode::Radiance;
}

MeasuredCoordinates measured_coordinates(V view,V next,bool relative) {
    const auto wo=dir(view);
    const auto wm=pbrt::Normalize(wo+dir(next));
    const float phi=std::atan2(wm.y,wm.x)-(relative ? std::atan2(wo.y,wo.x):0.f);
    const float v=phi*(1.f/(2*pbrt::Pi))+.5f;
    return {std::sqrt(pbrt::SphericalTheta(wm)*(2/pbrt::Pi)),v-std::floor(v),
            std::sqrt(wm.x*wm.x+wm.y*wm.y),pbrt::Dot(wo,wm)};
}

Result measured_eval(V view,V next) {
    const auto f=model.f(dir(view),dir(next),mode);
    const auto pdf=model.PDF(dir(view),dir(next),mode,pbrt::BxDFReflTransFlags::All);
    return {next,{f[0],f[1],f[2]},pdf};
}

std::optional<Result> measured_sample(V view,float x,float y) {
    const auto s=model.Sample_f(dir(view),0.f,pbrt::Point2f(x,y),mode,pbrt::BxDFReflTransFlags::All);
    if (!s) { return {}; }
    return Result{{s->wi.x,s->wi.y,s->wi.z},{s->f[0],s->f[1],s->f[2]},s->pdf};
}
} // namespace pbrt_oracle
