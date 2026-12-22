// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pbrt_oracle.h"
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace pbrt_oracle {
// Independent TT-only diagnostic. A centered, untilted, lossless fiber
// with eta=1 transmits all energy in p=1. Evaluate the original normalized
// Bessel density in double precision before the float approximations.
template<class Observe>
void fiber_tt_density(Observe observe) {
    constexpr double pi=std::numbers::pi;
    constexpr double bm=.01,bn=.4;
    const double v=.25*std::pow(.726*bm+.812*bm*bm+3.7*std::pow(bm,20),2);
    const double s=std::sqrt(pi/8)*(.265*bn+1.194*bn*bn+5.372*std::pow(bn,22));
    const double trimmed=1-2/(1+std::exp(pi/s));
    auto transverse=[](double u){return std::sqrt(1-u*u);};
    for (int i=-96;i<=96;++i) {
        const double angle=i*(1.25/96);
        const V wo{float(std::sin(angle)),0,float(std::cos(angle))};
        for (int j=-32;j<=32;++j) {
            const double ai=-angle+(j/12.)*std::sqrt(v);
            const double d=.5*std::sin(double(i*13+j*7));
            const V wi{float(std::sin(ai)),float(std::cos(ai)*std::sin(d)),
                       float(-std::cos(ai)*std::cos(d))};
            const double a=transverse(wo.x)*transverse(wi.x)/v,b=double(wo.x)*wi.x/v;
            // I0(a) ~ exp(a) / sqrt(2*pi*a) times its asymptotic series.
            // Here a>6800. The first omitted term is below 1e-15.
            if (a<6800) { throw std::runtime_error("TT asymptotic domain"); }
            const double series=1+1/(8*a)+9/(128*a*a)+225/(3072*a*a*a);
            const double longitudinal=std::exp(a-b-1/v)*series/
                (v*std::sqrt(2*pi*a)*(1-std::exp(-2/v)));
            const double dd=std::atan2(double(wi.y),-double(wi.z));
            const double e=std::exp(-std::abs(dd)/s);
            observe(wo,wi,longitudinal*e/(s*(1+e)*(1+e)*trimmed));
        }
    }
}
} // namespace pbrt_oracle
