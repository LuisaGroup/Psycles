// Compile and link this optional oracle with the pinned upstream PBRT library.
// It does not use or link Psycles. No renderer, image writer or GPU is started.
#include <pbrt/pbrt.h>
#include <pbrt/film.h>
#include <pbrt/filters.h>
#include <pbrt/util/color.h>
#include <pbrt/util/colorspace.h>

#include <cstdio>

int main() {
    using namespace pbrt;
    Allocator alloc;
    Spectra::Init(alloc);
    RGBToSpectrumTable::Init(alloc);
    RGBColorSpace::Init(alloc);
    auto cs=RGBColorSpace::sRGB;
    for (int i=0;i<3;++i) {
        const auto row=cs->XYZFromRGB[i];
        std::printf("matrix %d %.10g %.10g %.10g\n",i,row[0],row[1],row[2]);
    }
    BoxFilter filter(Vector2f(.5f,.5f));
    for (float exposure:{.4f,1.f,5.f}) {
        PixelSensor unit(cs,nullptr,1.f,alloc),sensor(cs,nullptr,exposure,alloc);
        for (float cap:{.25f,20.f,50.f}) {
            FilmBaseParameters base(Point2i(1,1), Bounds2i(Point2i(0,0),Point2i(1,1)),
                                    &filter,35.f,&sensor,"unused.exr");
            RGBFilm film(base,cs,cap,false,alloc);
            for (int i=0;i<16;++i) {
                const auto lambda=SampledWavelengths::SampleVisible((float(i)+.5f)/16.f);
                SampledSpectrum L;
                for (int c=0;c<NSpectrumSamples;++c) {
                    L[c]=float((i+c)%5+1)*((i%3)==0 ? .001f:(i%3)==1 ? .07f:4.f);
                }
                RGB xyz=unit.ToSensorRGB(L,lambda);
                RGB source=cs->RGBFromXYZ*xyz;
                float w=1.f+float(i%4);
                film.AddSample(Point2i(0,0),L,lambda,nullptr,w);
                RGB dest=film.GetPixelRGB(Point2i(0,0));
                std::printf("sample %.10g %.10g %d %.10g %.10g %.10g %.10g %.10g %.10g %.10g\n",
                            exposure,cap,i,w,source.r,source.g,source.b,dest.r,dest.g,dest.b);
            }
        }
    }
}
