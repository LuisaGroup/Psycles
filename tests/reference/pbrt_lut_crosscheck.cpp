// SPDX-License-Identifier: Apache-2.0
// Optional independent library comparison. Input samples are fixed, and the
// compact table is linked only from the production C++ code under test.
// Compile this file twice. PBRT's C++17 headers are not C++20 compatible.
#ifdef PSYCLES_PBRT_ORACLE
#include <pbrt/pbrt.h>
#include <pbrt/util/color.h>
#include <pbrt/util/colorspace.h>
#include <pbrt/util/spectrum.h>
extern "C" float psycles_illuminant_probe(unsigned p,float r,float g,float b,float wl);
#include <cstdio>
#include <random>
#include <cmath>
#include <algorithm>
int main() {
    using namespace pbrt;
    Allocator alloc;
    Spectra::Init(alloc);
    RGBToSpectrumTable::Init(alloc);
    RGBColorSpace::Init(alloc);
    const RGBColorSpace *profiles[]{RGBColorSpace::sRGB,RGBColorSpace::ACES2065_1,
        RGBColorSpace::DCI_P3,RGBColorSpace::Rec2020};
    bool ok=true;
    for (unsigned p=0;p<4;++p) {
        std::mt19937 gen{623};
        auto u=[&]{ return float(gen() >> 8)*(1.f/16777216.f); };
        double l1=0.,norm=0.,sq=0.,max_abs=0.,max_norm=0.;
        int count=0;
        for (int i=0;i<65536;++i) {
            const float scale=std::exp2(30.f*u()-13.f);
            RGB c(u()*scale,u()*scale,u()*scale);
            if (i%17==0) { c[i%3]=0.f; }
            if (i%19==0) { c[(i+1)%3]=c[i%3]; }
            if (i%23==0) { c=RGB(scale,scale,scale); }
            if (i%67==0) { c=RGB(0,0,0);c[i%3]=scale; }
            if (i%251==0) { c=RGB(0,0,0); }
            RGBIlluminantSpectrum spec(*profiles[p],c);
            for (float wl:{360.f,445.5f,555.f,621.9f,830.f,360.f+470.f*u()}) {
                float a=spec(wl);
                float b=psycles_illuminant_probe(p,c.r,c.g,c.b,wl);
                if (!(std::isfinite(b)&&b>=0.f)) {return 5;}
                double e=std::abs(a-b),relative=e/std::max({1.e-9f,c.r,c.g,c.b});
                max_norm=std::max(max_norm,relative);
                max_abs=std::max(max_abs,e);
                sq+=relative*relative;
                l1+=e;norm+=std::abs(a);++count;
            }
        }
        std::printf("profile=%d samples=%d |e|/sum=%.9g peak=%.9g normalized_rms=%.9g normalized_max=%.9g\n",p,count,l1/norm,max_abs,std::sqrt(sq/count),max_norm);
        ok=ok && l1/norm<1.e-6 && max_norm<1.e-4;
    }
    return ok ? 0:1;
}
#else
#include <psycles/io/illuminant_lut.h>
extern "C" float psycles_illuminant_probe(unsigned p,float r,float g,float b,float wl) {
    return psycles::io::illuminants::evaluate(psycles::io::LinearLightSpace(p),{r,g,b},wl);
}
#endif
