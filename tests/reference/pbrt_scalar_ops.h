// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pbrt_oracle.h"
#include <algorithm>
#include <bit>
#include <cstdint>

namespace pbrt_oracle {
inline V operator-(V a) { return {-a.x,-a.y,-a.z}; }
inline V operator*(V a,float b) { return b*a; }
inline V operator*(V a,V b) { return {a.x*b.x,a.y*b.y,a.z*b.z}; }
inline V operator/(V a,float b) { return {a.x/b,a.y/b,a.z/b}; }
inline V operator/(V a,V b) { return {a.x/b.x,a.y/b.y,a.z/b.z}; }

struct ScalarOps {
    using Float=float;
    using Bool=bool;
    using Float3=V;
    using UInt=std::uint32_t;
    static float max(float a,float b) { return std::max(a,b); }
    static float min(float a,float b) { return std::min(a,b); }
    static float sqrt(float a) { return std::sqrt(a); }
    static float abs(float a) { return std::abs(a); }
    static float sin(float a) { return std::sin(a); }
    static float cos(float a) { return std::cos(a); }
    static float asin(float a) { return std::asin(a); }
    static float atan2(float y,float x) { return std::atan2(y,x); }
    static float exp(float a) { return std::exp(a); }
    static float log(float a) { return std::log(a); }
    static float floor(float a) { return std::floor(a); }
    static V rgb(float x) { return {x,x,x}; }
    static V make(float x,float y,float z) { return {x,y,z}; }
    static float dot(V x,V y) { return pbrt_oracle::dot(x,y); }
    static V cross(V a,V b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
    static V unit(V v) { return v/sqrt(max(1.e-30f,dot(v,v))); }
    static float pick(bool c,float yes,float no) { return c ? yes : no; }
    static V pick3(bool c,V yes,V no) { return c ? yes : no; }
    static float scalar(UInt u) { return static_cast<float>(u); }
    static UInt bits(float v) { return std::bit_cast<UInt>(v); }
    template<class Then>
    static void when(bool cond,Then then) { if (cond) { then(); } }
    template<class Then,class Else>
    static void branch(bool cond,Then then,Else otherwise) {
        if (cond) { then(); } else { otherwise(); }
    }
    template<class Body>
    static void repeat(UInt count,Body body) { for (UInt i=0;i<count;++i) { body(i); } }
    template<class Body>
    static void walk(UInt count,const bool &active,Body body) {
        for (UInt i=0;i<count && active;++i) { body(i); }
    }
};
} // namespace pbrt_oracle
