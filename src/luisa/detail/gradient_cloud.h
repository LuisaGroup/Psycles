#pragma once

#include <psycles/sampling/gradient_cloud.h>
#include <luisa/dsl/constant.h>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::detail {

inline constexpr std::array<std::uint32_t, 64> packed_cloud_permutation = [] {
    std::array<std::uint32_t, 64> packed{};
    for (std::size_t i = 0; i < sampling::cloud::permutation.size(); ++i) {
        packed[i >> 2u] |= static_cast<std::uint32_t>(sampling::cloud::permutation[i])
                           << ((i & 3u) * 8u);
    }
    return packed;
}();

template<class Buffer>
struct CloudOps {
    using F=luisa::compute::Float;
    using U=luisa::compute::UInt;
    const Buffer &buffer;
    U offset;
    const luisa::compute::Constant<luisa::uint> &perm_lut;
    static F floor_value(F x) noexcept {return floor(x);}
    static U integer(F x) noexcept {return x.cast<int>().cast<unsigned>();}
    U hash(U n) const noexcept {
        return (perm_lut[(n & 255u) >> 2u] >> ((n & 3u) << 3u)) & 255u;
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
    const luisa::compute::Constant<luisa::uint> perm_lut{packed_cloud_permutation};
    const CloudOps<Buffer> ops{buffer,offset+sampling::cloud::parameter_count,perm_lut};
    return sampling::cloud::evaluate(ops,point.x,point.y,point.z,
                                    buffer.read(offset),buffer.read(offset+1u),buffer.read(offset+2u));
}
} // namespace psycles::luisa_backend::detail
