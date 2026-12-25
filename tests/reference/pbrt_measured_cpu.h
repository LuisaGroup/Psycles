#pragma once

#include <psycles/render/integrators/transport/surface/lobes/measured.h>

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>

namespace psycles::test_support {

struct ScalarTable {
    using Float=float;
    using UInt=std::uint32_t;
    std::span<const float> values;
    float load(UInt i) const {
        if (i>=values.size()) { throw std::out_of_range("measured table index"); }
        return values[i];
    }
    UInt index(float x) const { return static_cast<UInt>(x); }
    float scalar(UInt x) const { return static_cast<float>(x); }
    UInt min(UInt a,UInt b) const { return std::min(a,b); }
    float max(float a,float b) const { return std::max(a,b); }
    float root(float x) const { return std::sqrt(x); }
    float clamp01(float x) const { return std::clamp(x,0.f,1.f); }
    float open(float x) const { return std::clamp(x,0x1p-24f,1.f-0x1p-24f); }
    template<class Body> void when(bool c,Body body) const { if (c) { body(); } }
    template<typename Fetch> UInt interval(UInt n,float target,Fetch f) const {
        UInt a=0,b=n-1u;
        while (b-a>1u) {
            const auto mid=(a+b)/2u;
            if (f(mid)<target) { a=mid; }
            else { b=mid; }
        }
        return a;
    }
};

using ScalarMeasured=psycles::render::bsdf::MeasuredBrdf<ScalarTable>;

} // namespace psycles::test_support
