// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <psycles/luisa/native_vector_math.h>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_svm::detail {

struct DeviceScatteringOps {
    using Float=luisa::compute::Float;
    using Bool=luisa::compute::Bool;
    using UInt=luisa::compute::UInt;
    using Float3=luisa::compute::Float3;

    static Float max(Float a,Float b) { return luisa::compute::max(a,b); }
    static Float min(Float a,Float b) { return luisa::compute::min(a,b); }
    static Float sqrt(Float a) { return luisa::compute::sqrt(a); }
    static Float abs(Float a) { return luisa::compute::abs(a); }
    static Float sin(Float a) { return luisa::compute::sin(a); }
    static Float cos(Float a) { return luisa::compute::cos(a); }
    static Float asin(Float a) { return luisa::compute::asin(a); }
    static Float atan2(Float y,Float x) { return luisa::compute::atan2(y,x); }
    static Float exp(Float a) { return luisa::compute::exp(a); }
    static Float log(Float a) { return luisa::compute::log(a); }
    static Float floor(Float a) { return luisa::compute::floor(a); }
    static Float3 rgb(Float x) { return luisa::compute::make_float3(x); }
    static Float3 make(Float x,Float y,Float z) { return luisa::compute::make_float3(x,y,z); }
    static Float dot(Float3 a,Float3 b) { return luisa::compute::dot(a,b); }
    static Float3 cross(Float3 a,Float3 b) { return luisa::compute::cross(a,b); }
    static Float3 unit(Float3 a) { return native_vector_math::safe_normalize_nonzero_or(a,rgb(0.f)); }
    static Float pick(Bool c,Float yes,Float no) { return luisa::compute::select(no,yes,c); }
    static Float3 pick3(Bool c,Float3 yes,Float3 no) { return luisa::compute::select(no,yes,c); }
    static Float scalar(UInt u) { return luisa::compute::cast<float>(u); }
    static UInt bits(Float f) { return f.as<unsigned>(); }
    template<class Then>
    static void when(Bool cond,Then then) { $if(cond) { then(); }; }
    template<class Then,class Else>
    static void branch(Bool cond,Then then,Else otherwise) {
        $if(cond) { then(); } $else { otherwise(); };
    }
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
