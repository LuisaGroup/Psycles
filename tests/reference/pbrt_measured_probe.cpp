// SPDX-License-Identifier: Apache-2.0
// Independent active-wavelength oracle for all pinned corpus tensors.
#include "pbrt_measured_reference.h"
#include "pbrt_measured_cpu.h"
#include "../../src/frontend_pbrt/pbrt_measured.h"
#include <iomanip>
#include <iostream>
#include <random>

namespace {
namespace meas=psycles::contract::measured_brdf;
using Table=psycles::tests::ScalarMeasured;
constexpr float pi=3.14159265358979323846f;
struct Errors {
    double square=0,energy=0,mean=0,max=0;
    unsigned n=0;
    void add(float observed,float reference) {
        const double e=observed-double(reference);
        if (!std::isfinite(e)) { throw std::runtime_error("non-finite observation"); }
        square+=e*e; energy+=double(reference)*reference;
        max=std::max(max,std::abs(e)); mean+=e; ++n;
    }
    double relative() const { return std::sqrt(square/std::max(energy,1.e-30)); }
};
pbrt_oracle::V dir(float angle,float phi) {
    return {std::sin(angle)*std::cos(phi),std::sin(angle)*std::sin(phi),std::cos(angle)};
}

void check_layout(std::vector<float> table) {
    if (!meas::valid_table(table)) { throw std::runtime_error("invalid imported record"); }
    const Table m({table},0);
    if (!m.has_spectrum()) { throw std::runtime_error("missing spectral tail"); }
    auto offset=m.spectrum_offset();
    auto wave=table[offset+2];
    table[offset+2]=table[offset+1];
    if (meas::valid_table(table)) { throw std::runtime_error("accepted unordered wavelengths"); }
    table[offset+2]=wave;
    --table[offset];
    if (meas::valid_table(table)) { throw std::runtime_error("accepted wrong channel count"); }
    table.resize(offset);
    table[0]=float(offset);
    const Table legacy({table},0);
    if (!meas::valid_table(table) || legacy.has_spectrum()) {
        throw std::runtime_error("invalid legacy RGB record");
    }
}
} // namespace

int main(int argc,char **argv) try {
    if (argc!=2) { throw std::runtime_error("usage: pbrt_measured_probe material.bsdf"); }
    pbrt_oracle::load_measured(argv[1]);
    const auto table=psycles::frontend_pbrt::detail::read_measured(argv[1]);
    check_layout(table);
    std::mt19937 rng(0x22b4aad1u);
    auto unit=[&](){return std::generate_canonical<float,24>(rng);};
    Errors evaluation,draw,throughput,rgb,eval_pdf,sample_pdf;
    Errors coord_eval,coord_pdf,resolved_eval,resolved_pdf;
    unsigned rejected=0,disagree=0,pole=0;
    const bool multiple=meas::requires_frame(table);
    for (const bool importance:{false,true}) {
        for (float deg:{0.f,10.f,25.f,40.f,55.f,70.f,80.f}) {
            const auto view=dir(deg*(pi/180),multiple && deg!=0.f ? deg*.065f-2.75f:0.f);
            const auto theta=std::acos(view.z),phi_o=std::atan2(view.y,view.x);
            const Table model({table},theta,phi_o);
            const Table::Point uo{std::sqrt(theta*(2.f/pi)),phi_o*(.5f/pi)+.5f};
            const float shift=model.isotropic() ? phi_o:0.f;
            for (unsigned i=0;i<2048;++i) {
                std::array<float,3> waves{360+470*unit(),360+470*unit(),360+470*unit()};
                if (i==0) { waves={360,550,830}; }
                pbrt_oracle::select_wavelengths(waves,importance);
                const float phi=2*pi*unit()-pi;
                const auto next=dir(1.49f*unit(),phi);
                const auto half=pbrt_oracle::unit(view+next);
                const float sine=std::hypot(half.x,half.y);
                const float azimuth=(std::atan2(half.y,half.x)-shift)*(.5f/pi)+.5f;
                const Table::Point n{std::sqrt(std::atan2(sine,half.z)*(2/pi)),azimuth-std::floor(azimuth)};
                const auto a=model.eval(n,uo,sine,pbrt_oracle::dot(view,half));
                const auto ref=pbrt_oracle::measured_eval(view,next);
                eval_pdf.add(a.pdf,ref.pdf);
                // Isolate the angular projection from interpolation. At very
                // small theta, acos(z) and atan2(sin(theta),z) are distinct
                // in float arithmetic. Preserve both all-angle comparisons.
                const auto c0=pbrt_oracle::measured_coordinates(view,next,model.isotropic());
                const auto fixed=model.eval({c0.u,c0.v},uo,c0.sine,c0.cosine);
                coord_pdf.add(fixed.pdf,ref.pdf);
                if (sine<.001f) { ++pole; }
                else { resolved_pdf.add(a.pdf,ref.pdf); }
                for (unsigned j=0;j<3;++j) {
                    const float ref_cos=ref.f[j]*next.z;
                    const float eval=model.spectral(a,waves[j]);
                    evaluation.add(eval,ref_cos);
                    coord_eval.add(model.spectral(fixed,waves[j]),ref_cos);
                    if (sine>=.001f) { resolved_eval.add(eval,ref_cos); }
                }
                rgb.add(model.spectral(a,610),a.r);
                rgb.add(model.spectral(a,550),a.g);
                rgb.add(model.spectral(a,460),a.b);
                const float x=unit(),y=unit();
                const auto d=model.draw({x,y});
                const float angle=d.normal.x*d.normal.x*(.5f*pi);
                const auto m=dir(angle,(2*d.normal.y-1)*pi+shift);
                const float c=pbrt_oracle::dot(view,m);
                const auto wi=2.f*c*m-view;
                const auto reference=pbrt_oracle::measured_sample(view,x,y);
                if (bool(reference)!=(wi.z>0)) { ++disagree; continue; }
                if (!reference) { ++rejected; continue; }
                const auto b=model.sampled(d,uo,std::sin(angle),c);
                sample_pdf.add(b.pdf,reference->pdf);
                for (unsigned j=0;j<3;++j) {
                    const auto f=model.spectral(b,waves[j]);
                    const auto target=reference->f[j]*reference->wi.z;
                    draw.add(f,target);
                    throughput.add(f/b.pdf,target/reference->pdf);
                }
            }
        }
    }
    std::cout<<std::setprecision(9)<<table.size()<<','<<evaluation.n<<','<<draw.n<<','
             <<rejected<<','<<disagree<<','<<evaluation.relative()<<','<<draw.relative()<<','
             <<throughput.relative()<<','<<rgb.relative()<<','<<eval_pdf.relative()<<','
             <<sample_pdf.relative()<<','<<coord_eval.relative()<<','<<coord_pdf.relative()<<','
             <<pole<<','<<resolved_eval.relative()<<','<<resolved_pdf.relative()<<'\n';
    if (!evaluation.n || !draw.n || disagree>2 || rgb.relative()>2.e-6 ||
        throughput.relative()>.01 || coord_eval.relative()>5.e-6 || coord_pdf.relative()>5.e-6) {
        throw std::runtime_error("measured response check failed");
    }
    return 0;
} catch (const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
