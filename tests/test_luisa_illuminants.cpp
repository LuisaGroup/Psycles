// SPDX-License-Identifier: Apache-2.0
#include <psycles/render/spectra/illuminant_atlas.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <utility>
#include <vector>

namespace sl = psycles::luisa_backend::cycles_spectrum;
namespace lut = psycles::io::illuminants;
using Space=psycles::io::LinearLightSpace;
using namespace luisa::compute;
constexpr unsigned n=262144u;
using V=luisa::float4;

int main(int argc,char **argv) {
    Context context{argv[0]};
    auto device=context.create_device(argc>1?argv[1]:"fallback");
    auto stream=device.create_stream();
    const std::array spaces{Space::display_p3,Space::rec2020,Space::rec709,Space::aces2065_1};
    std::vector<V> in(n),wl(n),truth(n),out(n);
    std::mt19937 gen{97157};
    auto u=[&]{return float(gen()>>8u)*(1.f/16777216.f);};
    unsigned sky=0;
    if(argc>2) {
        std::ifstream f(argv[2],std::ios::binary);
        if(!f.read(reinterpret_cast<char*>(in.data()),(n/2u)*sizeof(V))) { return 6; }
        sky=n/2u;
    }
    for(unsigned i=0;i<n;++i) {
        if(i>=sky) {
            const float a=std::exp2(30.f*u()-14.f);
            auto c=luisa::make_float4(a*u(),a*u(),a*u(),float(i%4u));
            if(i%23u==0u) {c.x=c.y=c.z=a;}
            if(i%19u==0u) {c[(i/4u)%3u]=0.f;}
            if(i%17u==0u) {c.x=c.y=c.z=0.f;c[(i/4u)%3u]=a;}
            if(i%37u==0u) {c.x=c.z=0.f;c.y=-a;}
            in[i]=c;
        }
        const auto p=static_cast<unsigned>(in[i].w);
        if(p>=spaces.size()) {return 7;}
        for(unsigned lane=0;lane<4u;++lane) {
            const auto w=lane==3u ? 360.f+470.f*u() :
                         i%4u==0u ? (lane==0u?360.f:(lane==1u?445.5f:830.f)) :
                         360.f+470.f*u();
            wl[i][lane]=w;
            truth[i][lane]=lut::evaluate(spaces[p],{in[i].x,in[i].y,in[i].z},w);
        }
    }
    auto colors=device.create_buffer<V>(n), waves=device.create_buffer<V>(n);
    auto result=device.create_buffer<V>(n);
    stream << colors.copy_from(in.data()) << waves.copy_from(wl.data()) << synchronize();
    bool pass=true;
    for(const auto mode:{sl::IlluminantFilter::exact,sl::IlluminantFilter::trilinear}) {
        sl::IlluminantAtlas atlas;
        atlas.upload(device,stream,spaces,mode);
        Kernel1D lookup=[&]() noexcept {
            const UInt i=dispatch_x();
            const Float4 c=colors->read(i);
            const UInt offset=cast<unsigned>(c.w)*lut::entries;
            const Float4 fit=atlas.fit(offset,c.xyz());
            result->write(i,atlas.sample(offset,fit,waves->read(i)));
        };
        auto shader=device.compile(lookup);
        stream << shader().dispatch(n) << result.copy_to(out.data()) << synchronize();
        const auto kind=mode==sl::IlluminantFilter::exact?"exact":"3D";
        for (unsigned section=0;section<2u;++section) {
            const unsigned first=section==0u?0u:sky,last=section==0u?sky:n;
            if(first==last) {continue;}
            double norm{},l1{},rel2{},peak{},bias{};
            unsigned count{},bad{},wi{};
            std::vector<float> errors;
            for(unsigned j=first;j<last;++j) {
                const double weight=std::max({1.e-9f,in[j].x,in[j].y,in[j].z});
                for (unsigned k=0;k<4;++k) {
                    const float v=out[j][k],y=truth[j][k];
                    if (!std::isfinite(v)||v<0) {++bad;continue;}
                    const double e=std::abs(v-y),r=e/weight;
                    if(r>peak) {peak=r;wi=j;}
                    l1+=e;norm+=y;bias+=v-y;rel2+=r*r;++count;
                    errors.push_back(float(r));
                }
            }
            if (count==0u && !sky && !section) {continue;}
            if (count==0u) {return 9;}
            std::sort(errors.begin(),errors.end());
            std::printf("%s %s lanes=%u nonfinite_or_negative=%u absL1=%.9g bias=%.9g peakNormRMS=%.9g p99=%.9g max=%.9g at %u (%g,%g,%g) profile=%g\n",
                kind,section==0u?"sky":"stress",count,bad,l1/norm,bias/norm,
                std::sqrt(rel2/count),errors[std::size_t(.99*count)],peak,wi,in[wi].x,in[wi].y,in[wi].z,in[wi].w);
            pass=pass && bad==0u && (mode!=sl::IlluminantFilter::exact ||
                                      (l1/norm<1.e-5 && peak<.002));
        }
        std::fflush(stdout);
        constexpr unsigned batch=128;
        std::array<double,7> ms{};
        for(auto &dt:ms) {
            const auto start=std::chrono::steady_clock::now();
            for(unsigned rep=0;rep<batch;++rep) {stream << shader().dispatch(n);}
            stream << synchronize();
            dt=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        }
        std::sort(ms.begin(),ms.end());
        std::printf("%s records_per_batch=%u milliseconds=[%.5f %.5f %.5f %.5f %.5f %.5f %.5f]\n",
            kind,n*batch,ms[0],ms[1],ms[2],ms[3],ms[4],ms[5],ms[6]);
        std::fflush(stdout);
    }
    return pass?0:1;
}
