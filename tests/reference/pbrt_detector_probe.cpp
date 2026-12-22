// Optional offline data and numerical oracle, linked only with the pinned
// single-precision pbrt-v4 library. Does not embed the private training charts.
// Camera response measurements in pbrt/util/spectrum.cpp are from PhysLight,
// copyright 2020 Weta Digital Ltd., licensed under Apache-2.0.
#include <pbrt/pbrt.h>
#include <pbrt/film.h>
#include <pbrt/util/color.h>
#include <pbrt/util/colorspace.h>
#include <pbrt/util/spectrum.h>
#include <cmath>
#include <cstdio>
#include <string>

int main(int argc, char **argv) {
    using namespace pbrt;
    Allocator alloc;
    Spectra::Init(alloc);
    RGBToSpectrumTable::Init(alloc);
    RGBColorSpace::Init(alloc);
    const auto *cs=RGBColorSpace::sRGB;
    if (argc<2) { std::fprintf(stderr,"Usage: probe cie1931 [camera ...]\n"); return 2; }
    for (int a=1;a<argc;++a) {
        const std::string name=argv[a];
        const bool cie=name=="cie1931";
        const Spectrum r=cie ? Spectrum(&Spectra::X()) : GetNamedSpectrum(name+"_r");
        const Spectrum g=cie ? Spectrum(&Spectra::Y()) : GetNamedSpectrum(name+"_g");
        const Spectrum b=cie ? Spectrum(&Spectra::Z()) : GetNamedSpectrum(name+"_b");
        if (!r || !g || !b) { std::fprintf(stderr,"Unknown detector %s\n",argv[a]); return 2; }
        double ir=0,ig=0,ib=0;
        for (int i=360;i<=830;++i) {
            std::printf("response %s %d %.10g %.10g %.10g\n",argv[a],i,r(i),g(i),b(i));
            ir+=r(i); ig+=g(i); ib+=b(i);
        }
        std::printf("mass %s %.12g %.12g %.12g\n",argv[a],ir,ig,ib);
        // At about 3997.78 K the upstream illuminant switches from a
        // Planckian to CIE D. Keep both branches distinct in interpolation.
        const auto emit=[&](float t) {
            const auto D=Spectra::D(t==0.f ? 6500.f : t,alloc);
            const Spectrum illum=t==0.f ? nullptr : &D;
            const PixelSensor sensor=cie ? PixelSensor(cs,illum,1.f,alloc) :
                                          PixelSensor(r,g,b,cs,illum,1.f,alloc);
            const auto m=cs->RGBFromXYZ*sensor.XYZFromSensorRGB;
            std::printf("matrix %s %.9g",argv[a],t);
            for (int y=0;y<3;++y) for (int x=0;x<3;++x) {
                if (!std::isfinite(m[y][x])) { std::abort(); }
                std::printf(" %.10g",m[y][x]);
            }
            std::printf("\n");
        };
        if (cie) { emit(0.f); }
        for (int t=2000;t<=25000;t+=125) { emit(float(t)); }
        emit(3997.75f);
        emit(3997.8f);
    }
}
