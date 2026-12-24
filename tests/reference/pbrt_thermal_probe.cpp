// SPDX-License-Identifier: Apache-2.0
// Test-only comparison using the unmodified upstream PBRT CPU implementation.
#include <pbrt/pbrt.h>
#include <pbrt/util/spectrum.h>
#include <psycles/render/spectra/thermal.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace {
struct Scalar {
    using Float = float;
    static float max(float a,float b) { return std::max(a,b); }
    static float exp(float a) { return std::exp(a); }
    static float pick(bool b,float a,float c) { return b ? a:c; }
};
}

int main() {
    unsigned n=0;
    double diff=0, energy=0, worst=0;
    std::cout<<"kelvin,samples,max_abs,rel_rms,at_610,pbrt_610,peak\n"<<std::setprecision(9);
    for (float t : std::array<float,18>{101,150,250,500,600,750,1000,1200,1500,1800,
                                        2000,2500,3000,4500,6500,12000,20000,25000}) {
        const pbrt::BlackbodySpectrum ref(t);
        const auto at=[&](float nm){return psycles::render::spectra::peak_normalized_planck<Scalar>(nm,t);};
        double err=0,den=0,local=0;
        const float peak=at(2.8977721e6f/t);
        if (!std::isfinite(peak) || std::abs(peak-1)>2.e-6f) return 2;
        for (unsigned nm=360;nm<=830;++nm) {
            const double a=at(float(nm)), b=ref(float(nm));
            if (!std::isfinite(a+b) || a<0 || a>1.000002) return 3;
            err+=(a-b)*(a-b); den+=b*b; local=std::max(local,std::abs(a-b)); ++n;
        }
        std::cout<<t<<",471,"<<local<<','<<std::sqrt(err/std::max(1.e-60,den))<<','
                 <<at(610)<<','<<ref(610)<<','<<peak<<'\n';
        diff+=err;
        energy+=den;
        worst=std::max(worst,local);
    }
    std::cout<<"overall,"<<n<<','<<worst<<','<<std::sqrt(diff/energy)<<'\n';
    // PBRT's single-precision FastExp uses a polynomial on this CPU path.
    return worst<.0005 && std::sqrt(diff/energy)<.00025 ? 0:1;
}
