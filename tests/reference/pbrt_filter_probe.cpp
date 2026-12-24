// Offline numerical cross-check. Link this translation unit with
// pbrt_filter_oracle.cpp and src/render/sensors/pixel_filter.cpp with the pinned, unmodified upstream libpbrt.
// Neither PBRT headers nor libraries are production build requirements.
#include <psycles/render/sensors/pixel_filter.h>

extern "C" float sample_reference_gaussian(float u, float *weight);

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace {
using psycles::render::sensors::PixelFilterTable;

double coordinate(const PixelFilterTable &table, float u) {
    const float x = u * float(table.size()-1);
    const auto j = std::min(std::size_t(x),table.size()-2);
    return std::lerp(table[j],table[j+1],x-float(j))-.5;
}

struct Statistics {
    double square{},outside{},error{},worst{};
    void tally(double x,double expected) {
        square+=x*x;
        outside+=std::abs(x)>1.;
        const double diff=x-expected;
        error+=diff*diff;
        worst=std::max(worst,std::abs(diff));
    }
    void print(unsigned n) const {
        std::cout<<"{\"second_moment\":"<<square/n
                 <<",\"outside_unit_pixel\":"<<outside/n
                 <<",\"coordinate_rms\":"<<std::sqrt(error/n)
                 <<",\"max_coordinate_error\":"<<worst<<"}";
    }
};
} // namespace

int main() {
    constexpr unsigned n=1u<<20;
    using psycles::scene::PixelFilter;
    using psycles::render::sensors::make_pixel_filter_table;
    const auto previous=make_pixel_filter_table(PixelFilter::truncated_gaussian,1.5f);
    const auto candidate=make_pixel_filter_table(PixelFilter::edge_subtracted_gaussian,1.5f,.5f);
    Statistics upstream,legacy,updated;
    float low=1.e30f,high=0.f;
    for (unsigned i=0;i<n;++i) {
        const float u=(i+.5f)/float(n);
        float weight{};
        const double oracle=sample_reference_gaussian(u,&weight);
        low=std::min(low,weight);
        high=std::max(high,weight);
        upstream.tally(oracle,oracle);
        legacy.tally(coordinate(previous,u),oracle);
        updated.tally(psycles::render::sensors::sample_piecewise_filter(candidate,u)-.5,oracle);
    }
    std::cout<<std::setprecision(10)<<"{\"draws\":"<<n
             <<",\"weight_min\":"<<low<<",\"weight_max\":"<<high<<",\"upstream\":";
    upstream.print(n);
    std::cout<<",\"legacy\":";
    legacy.print(n);
    std::cout<<",\"candidate\":";
    updated.print(n);
    std::cout<<"}\n";
    return low>0.f && (high-low)/low<1.e-4f &&
          std::abs(updated.square-upstream.square)/n<1.e-5 &&
          std::sqrt(updated.error/n)<1.e-5 && updated.worst<.0005 ? 0:1;
}
