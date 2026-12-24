// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <psycles/render/surfaces/microfacet_math.h>

namespace psycles::luisa_backend::cycles_svm::detail {

struct DeviceScatteringOps : MicrofacetMath {
    using UInt=luisa::compute::UInt;
    static Float sin(Float a) { return luisa::compute::sin(a); }
    static Float cos(Float a) { return luisa::compute::cos(a); }
    static Float asin(Float a) { return luisa::compute::asin(a); }
    static Float atan2(Float y,Float x) { return luisa::compute::atan2(y,x); }
    static Float exp(Float a) { return luisa::compute::exp(a); }
    static Float log(Float a) { return luisa::compute::log(a); }
    static Float floor(Float a) { return luisa::compute::floor(a); }
    static Float scalar(UInt u) { return luisa::compute::cast<float>(u); }
    static UInt bits(Float f) { return f.as<unsigned>(); }
    template<class Then>
    static void when(Bool cond,Then then) { $if(cond) { then(); }; }
    template<class Body>
    static void repeat(UInt count,Body body) {
        UInt i=0u;
        $while(i<count) { body(i); i+=1u; };
    }
    template<class Body>
    static void walk(UInt count,const Bool &active,Body body) {
        UInt i=0u;
        $while((i<count)&active) { body(i); i+=1u; };
    }
};
} // namespace psycles::luisa_backend::cycles_svm::detail
