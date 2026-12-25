// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace psycles::render::shaders::closure {

// The same interface equations apply to closure construction, direct
// lighting and the host reference. Ops selects scalar or recorded math.
template<class Ops>
struct FresnelMath {
    using F = typename Ops::Float;

    template<class T>
    static auto square(const T &x) { return x*x; }

    // In eager scalar/packet evaluation, inactive lanes may contain a
    // grazing or singular event. A guarded division keeps them finite.
    template<bool guard,class T>
    static auto denominator(const T &value) {
        if constexpr (guard) { return Ops::max(value,1.e-30f); }
        else { return value; }
    }

    // Snell's law in transmitted units. Keep the TIR predicate and the sign
    // of the transmitted direction at the caller, including vector lanes.
    template<class C,class Eta>
    static auto eta_cosine_squared(const C &ci,const Eta &eta) {
        return square(eta)-(1.f-square(ci));
    }

    // Unpolarized interface, ci >= 0 and ct <= 0. A vector-valued eta and ct
    // evaluate the wavelength packet without scalarizing the interface.
    template<bool guard=false,class Ci,class Eta,class Ct>
    static auto dielectric_reflectance(const Ci &ci,const Eta &eta,const Ct &ct) {
        const auto s=(ci+eta*ct)/denominator<guard>(ci-eta*ct);
        const auto p=(ct+eta*ci)/denominator<guard>(eta*ci-ct);
        return .5f*(square(s)+square(p));
    }

    // Exact power reflection for a complex relative index n + i k. Use the
    // real and imaginary parts of the transmitted wave vector. This also
    // works at grazing incidence without subtracting 1/cos(theta) terms.
    static F conductor_reflectance(F c,F n,F k) {
        const F real=square(n)-square(k),imaginary=2.f*n*k;
        const F a=real-(1.f-square(c));
        const F magnitude=Ops::sqrt(square(a)+square(imaginary));
        const F u=Ops::sqrt(Ops::max(.5f*(magnitude+a),0.f));
        const F v2=Ops::max(.5f*(magnitude-a),0.f),v=Ops::sqrt(v2);
        const auto ratio=[](F numerator,F denominator) {
            return Ops::pick(denominator!=0.f,numerator/denominator,0.f);
        };
        const F s=ratio(square(c-u)+v2,square(c+u)+v2);
        const F x=real*c,y=imaginary*c;
        const F p=ratio(square(x-u)+square(y-v),square(x+u)+square(y+v));
        return .5f*(s+p);
    }
};

} // namespace psycles::render::shaders::closure
