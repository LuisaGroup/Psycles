// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <psycles/render/math/native_vector_math.h>
#include <psycles/render/surfaces/microfacet.h>

namespace psycles::luisa_backend {

struct MicrofacetMath {
    using Float=luisa::compute::Float;
    using Bool=luisa::compute::Bool;
    using Float3=luisa::compute::Float3;

    static Float max(Float a,Float b) { return luisa::compute::max(a,b); }
    static Float min(Float a,Float b) { return luisa::compute::min(a,b); }
    static Float sqrt(Float a) { return luisa::compute::sqrt(a); }
    static Float abs(Float a) { return luisa::compute::abs(a); }
    static Float3 rgb(Float x) { return luisa::compute::make_float3(x); }
    static Float3 make(Float x,Float y,Float z) { return luisa::compute::make_float3(x,y,z); }
    static Float dot(Float3 a,Float3 b) { return luisa::compute::dot(a,b); }
    static Float3 cross(Float3 a,Float3 b) { return luisa::compute::cross(a,b); }
    static Float3 unit(Float3 a) { return native_vector_math::safe_normalize_nonzero_or(a,rgb(0.f)); }
    static Float pick(Bool c,Float yes,Float no) { return luisa::compute::select(no,yes,c); }
    static Float3 pick3(Bool c,Float3 yes,Float3 no) { return luisa::compute::select(no,yes,c); }
    template<class Then,class Else>
    static void branch(Bool cond,Then then,Else otherwise) {
        $if(cond) { then(); } $else { otherwise(); };
    }
    static Float3 normalize(Float3 x) { return luisa::compute::normalize(x); }
    static Float lerp(Float a,Float b,Float t) { return luisa::compute::lerp(a,b,t); }
};

using Microfacet=psycles::surfaces::Microfacet<MicrofacetMath>;

} // namespace psycles::luisa_backend
