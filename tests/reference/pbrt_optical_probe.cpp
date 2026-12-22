// SPDX-License-Identifier: Apache-2.0
#include "pbrt_surface_reference.h"
#include "pbrt_scalar_ops.h"
#include <psycles/contract/optical_table.h>
#include <psycles/sampling/surface_scattering.h>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <string_view>

namespace {
using namespace pbrt_oracle;
using S=psycles::sampling::SurfaceScattering<ScalarOps>;
namespace ot=psycles::contract::optical_table;
struct OpticalData { std::string_view name; std::span<const float> knots; };
struct ScatteringPreset { std::string_view name; V s,a; };
#include "../../src/frontend_pbrt/pbrt_optical_data.inl"

float sample(const std::vector<float> &t,ot::Header h,float lambda) {
    return ot::sample(ot::HostTable{t},std::uint32_t(t[h]),lambda);
}

bool run(const OpticalData &data) {
    const auto name=std::string(data.name);
    const bool glass=name.starts_with("glass-");
    const bool eta=name.ends_with("-eta");
    const auto kind=glass ? ot::eta:(eta ? ot::conductor_eta:ot::conductor_k);
    ot::Curves curves;
    auto &v=glass ? curves.interface_eta:(eta ? curves.metal_eta:curves.metal_k);
    v.assign(data.knots.begin(),data.knots.end());
    auto t=curves.pack();
    if (!ot::valid_table(t)) { throw std::runtime_error("table rejected"); }
    int n=0,validity=0,draws=0;
    double squared=0;
    float peak=0,dir=0,throughput=0;
    for (float w=360;w<=830;w+=.125f) {
        const float x=sample(t,kind,w),y=named_spectrum(name.c_str(),w);
        const float diff=std::abs(x-y);
        if (!std::isfinite(diff)) { throw std::runtime_error("nonfinite value"); }
        peak=std::max(peak,diff);
        squared+=diff*diff;
        ++n;
        if (n%31 || !glass) { continue; }
        for (bool radiance : {true,false}) for (float z:{.15f,.6f,1.f,-.9f}) {
            const V wo{std::sqrt(1-z*z),0,z};
            Fixture fixture{Family::glass};
            fixture.eta=y;
            for (float u:{.001f,.11f,.42f,.99f}) {
                ++draws;
                const auto a=S::glass_sample(wo,S::ggx(0,0),x,{u,.33f,.71f},radiance);
                const auto b=surface(fixture,wo,{.33f,.71f,u},radiance);
                if ((a.pdf>0)!=(b.pdf>0) || a.delta!=b.delta) { ++validity; continue; }
                if (!b.pdf) continue;
                dir=std::max(dir,length(a.next-b.next));
                throughput=std::max(throughput,std::abs(a.value.x/a.pdf-b.value.x/b.pdf));
            }
        }
    }
    std::cout<<name<<','<<n<<','<<std::sqrt(squared/n)<<','<<peak<<','<<draws<<','<<validity
             <<','<<dir<<','<<throughput<<'\n';
    auto bad=t;
    bad.at(kind)+=1;
    if (ot::valid_table(bad)) { throw std::runtime_error("accepted invalid curve offset"); }
    bad=t;
    bad.at(std::size_t(t[kind])+1)=bad.at(std::size_t(t[kind])+3);
    if (ot::valid_table(bad)) { throw std::runtime_error("accepted duplicate wavelength"); }
    return peak<2.e-6f && validity==0 && dir<1.e-5f && throughput<2.e-5f;
}
} // namespace

int main() try {
    std::cout<<std::setprecision(10)
             <<"name,wavelengths,abs_rms,abs_max,draws,validity_or_delta,dir_max,weight_max\n";
    bool passed=true;
    for (const auto &data:optical_data) { passed=run(data) && passed; }
    auto sparse=ot::Curves{{400,1.6f,710,1.5f},{355,.01f},{600,2,700,3}}.pack();
    if (!ot::valid_table(sparse) || sample(sparse,ot::eta,399.9f)!=0 ||
        sample(sparse,ot::eta,710.1f)!=0 || sample(sparse,ot::conductor_eta,355)!=.01f ||
        sample(sparse,ot::conductor_eta,350)!=0 || sample(sparse,ot::conductor_k,650)!=2.5f) {
        throw std::runtime_error("inline optical curve domain");
    }
    return passed ? 0:2;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
