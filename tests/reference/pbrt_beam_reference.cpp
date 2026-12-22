// SPDX-License-Identifier: Apache-2.0
// Test only. Compile as C++17 against unmodified pbrt_lib.
#include "pbrt_beam_reference.h"
#include <pbrt/pbrt.h>
#include <pbrt/bssrdf.h>
#include <pbrt/bxdfs.h>
#include <pbrt/options.h>
#include <pbrt/util/parallel.h>
#include <memory>

namespace pbrt_oracle {
namespace {
std::unique_ptr<pbrt::BSSRDFTable> data;
float index;
}
void set_beam(float eta,float g) {
    static pbrt::PBRTOptions config;
    pbrt::Options=&config;
    if (!data) { pbrt::ParallelInit(1); }
    data=std::make_unique<pbrt::BSSRDFTable>(100,64,pbrt::Allocator{});
    pbrt::ComputeBeamDiffusionBSSRDF(g,eta,data.get());
    index=eta;
}
void finish_beam() {
    data.reset();
    pbrt::ParallelCleanup();
}
BeamEntry entry(int i,int j) {
    return {data->rhoSamples[i],data->radiusSamples[j],data->EvalProfile(i,j),
            data->profileCDF[64*i+j],data->rhoEff[i]};
}
BeamProfile beam(float rho,float sigma,float r,float u,float reflectance) {
    using namespace pbrt;
    const TabulatedBSSRDF f(Point3f{},Normal3f(0,0,1),Vector3f(0,0,1),index,
                            SampledSpectrum((1-rho)*sigma),SampledSpectrum(rho*sigma),data.get());
    SampledSpectrum a,s;
    SubsurfaceFromDiffuse(*data,SampledSpectrum(reflectance),SampledSpectrum(1.f),&a,&s);
    const auto draw=f.SampleSr(u);
    return {f.Sr(r)[0],f.PDF_Sr(r)[0],draw ? *draw:0.f,s[0]};
}
float normalized_fresnel(float c,float eta,bool radiance) {
    using namespace pbrt;
    const auto mode=radiance ? TransportMode::Radiance:TransportMode::Importance;
    const Vector3f wi(SafeSqrt(1.f-c*c),0,c);
    return NormalizedFresnelBxDF(eta).f(Vector3f(0,0,1),wi,mode)[0];
}
} // namespace pbrt_oracle
