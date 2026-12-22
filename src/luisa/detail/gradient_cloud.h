#pragma once

#include <psycles/sampling/gradient_cloud.h>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::detail {

template<class Buffer>
struct CloudOps {
    using F=luisa::compute::Float;
    using U=luisa::compute::UInt;
    const Buffer &buffer;
    U offset;
    static F floor_value(F x) noexcept {return floor(x);}
    static U integer(F x) noexcept {return x.cast<int>().cast<unsigned>();}
    U hash(U n) const noexcept {
        return buffer.read(offset+(n&255u)).template cast<unsigned>();
    }
    static F choose(F a,F b,luisa::compute::Bool use_b) noexcept {return select(a,b,use_b);}
    static F positive(F x) noexcept {return max(x,0.f);}
    static F saturate(F x) noexcept {return clamp(x,0.f,1.f);}
    template<class Fn> static void when_positive(F v,Fn fn) noexcept {
        $if(v>0.f){fn();};
    }
    template<class Fn> static void repeat(unsigned n,Fn fn) noexcept {
        $for(i,n){(void)i;fn();};
    }
};

template<class Buffer>
[[nodiscard]] luisa::compute::Float sample_cloud(
    const Buffer &buffer,luisa::compute::UInt offset,luisa::compute::Float3 point) noexcept {
    const CloudOps<Buffer> ops{buffer,offset+sampling::cloud::parameter_count};
    return sampling::cloud::evaluate(ops,point.x,point.y,point.z,
                                    buffer.read(offset),buffer.read(offset+1u),buffer.read(offset+2u));
}
} // namespace psycles::luisa_backend::detail
