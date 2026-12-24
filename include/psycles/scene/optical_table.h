// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace psycles::contract::optical_table {

// One immutable record per optical interface. These use the same read-only
// storage as measured BRDFs; a negative tag cannot be a BRDF angle count.
// A zero shader handle denotes a purely scalar/color material. Other handles
// are one plus the word offset in SceneSnapshot::measured_brdf_tables.
enum Header : std::uint32_t {
    length, kind, reciprocal, eta, conductor_eta, conductor_k, header_size
};
inline constexpr float tag=-1.f;
inline constexpr std::uint32_t max_words=1u<<24u;

[[nodiscard]] inline bool valid_table(std::span<const float> v) noexcept {
    if (v.size()<=header_size || v.size()>max_words || v[length]!=float(v.size()) ||
        v[kind]!=tag || !(v[reciprocal]==0.f || v[reciprocal]==1.f)) { return false; }
    std::size_t next=header_size;
    for (Header channel:{eta,conductor_eta,conductor_k}) {
        if (v[channel]==0.f) { continue; }
        if (v[channel]!=float(next) || next>=v.size()) { return false; }
        const float count=v[next++];
        if (!(count>=1.f && count<=float((v.size()-next)/2)) || std::floor(count)!=count) {
            return false;
        }
        const auto n=static_cast<std::uint32_t>(count);
        for (std::uint32_t i=0;i<n;++i,next+=2) {
            if (!std::isfinite(v[next]) || !std::isfinite(v[next+1]) || v[next+1]<0.f ||
                (i && !(v[next]>v[next-2]))) { return false; }
        }
    }
    return next==v.size();
}

struct Curves {
    std::vector<float> interface_eta, metal_eta, metal_k;
    bool invert{};
    [[nodiscard]] bool empty() const noexcept {
        return interface_eta.empty() && metal_eta.empty() && metal_k.empty();
    }
    [[nodiscard]] std::vector<float> pack() const {
        std::vector<float> result(header_size,0.f);
        result[kind]=tag;
        result[reciprocal]=invert ? 1.f:0.f;
        const auto add=[&](Header h,const std::vector<float> &data) {
            if (data.empty()) { return; }
            result[h]=float(result.size());
            result.push_back(float(data.size()/2));
            result.insert(result.end(),data.begin(),data.end());
        };
        add(eta,interface_eta);
        add(conductor_eta,metal_eta);
        add(conductor_k,metal_k);
        result[length]=float(result.size());
        return result;
    }
};

// The same unresampled piecewise-linear interpolation runs on the host and
// device. Slopes outside the supplied range are never extrapolated.
template<class Reader>
[[nodiscard]] typename Reader::Float sample(const Reader &r,typename Reader::UInt offset,
                                            typename Reader::Float wavelength) noexcept {
    using U=typename Reader::UInt;
    using F=typename Reader::Float;
    const U n=r.index(r.load(offset));
    auto knot=[&](U i){return r.load(offset+1u+2u*i);};
    auto value=[&](U i){return r.load(offset+2u+2u*i);};
    const U i=r.interval(n,wavelength,knot), j=r.min(i+1u,n-1u);
    const F a=knot(i),b=knot(j);
    const F t=(wavelength-a)/r.max(b-a,1.e-30f);
    return r.pick((wavelength>=a)&(wavelength<=b),(1.f-t)*value(i)+t*value(j),0.f);
}

struct HostTable {
    using UInt=std::uint32_t;
    using Float=float;
    std::span<const float> v;
    [[nodiscard]] float load(UInt i) const noexcept { return v[i]; }
    static UInt index(float f) noexcept { return static_cast<UInt>(f); }
    static UInt min(UInt a,UInt b) noexcept { return std::min(a,b); }
    static float max(float a,float b) noexcept { return std::max(a,b); }
    static float pick(bool condition,float a,float b) noexcept { return condition ? a:b; }
    template<typename Fetch>
    static UInt interval(UInt n,float target,Fetch f) noexcept {
        UInt a=0,b=n-1;
        while (b-a>1) {
            const UInt mid=(a+b)/2;
            if (target<f(mid)) { b=mid; } else { a=mid; }
        }
        return a;
    }
};

} // namespace psycles::contract::optical_table
