// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
// SPDX-License-Identifier: Apache-2.0
// Shared microfacet math. Direction convention and sampling references:
// Cycles BSDF and Heitz (2018), and pbrt-v4 b606ad99 util/scattering.h
// (Matt Pharr, Wenzel Jakob and Greg Humphreys, Apache-2.0).
#pragma once

namespace psycles::render::surfaces {

// Both directions face away from the interface. eta is transmitted IOR /
// incident IOR. Callers choose their own delta threshold, lobe probabilities,
// transport factor and energy compensation. All roughness inputs are alpha.
template<class Ops>
struct Microfacet {
    using F=typename Ops::Float;
    using V=typename Ops::Float3;
    static constexpr float pi=3.14159265358979323846f;
    static constexpr float inverse_pi=1.f/pi;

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

    // Cartesian Trowbridge-Reitz distribution. The separate isotropic form
    // can use a precisely measured transverse component near normal incidence.
    static F ggx_isotropic(F alpha2,F cos2,F sin2) {
        return alpha2/(pi*square(sin2+alpha2*cos2));
    }
    template<bool guard=false>
    static F ggx_anisotropic(F ax,F ay,V h) {
        const V stretched=Ops::make(h.x/ax,h.y/ay,h.z);
        // Retain each caller's arithmetic order. A protected reciprocal
        // guards the complete denominator including pi in the scalar model.
        if constexpr (guard) {
            const F r=square(stretched.x)+square(stretched.y)+square(stretched.z);
            return 1.f/denominator<true>(pi*ax*ay*square(r));
        } else {
            return inverse_pi/(ax*ay*square(Ops::dot(stretched,stretched)));
        }
    }
    static F slope_squared(F ax,F ay,V w) {
        return square(ax*w.x)+square(ay*w.y);
    }
    // The supplied root preserves the caller's overflow guard at grazing.
    template<class Root>
    static F ggx_lambda(F alpha_tan2,Root root) {
        return .5f*(root(1.f+alpha_tan2)-1.f);
    }
    template<class Value>
    static auto mask_visible(const Value &value,const F &lambda) {
        return value/(1.f+lambda);
    }
    template<class Value>
    static auto mask_correlated(const Value &value,const F &a,const F &b) {
        return value/(1.f+a+b);
    }

    // The caller owns the square-to-disk map. The front-facing convention
    // uses a fixed second basis axis at the pole. The two-sided convention
    // flips the stretched view and keeps the cross-product axis there.
    enum class Domain { front, two_sided };
    template<Domain domain>
    static V visible_normal(V view,F ax,F ay,F disk_x,F disk_y) {
        constexpr bool two_sided=domain==Domain::two_sided;
        const auto normalize=[](V v) {
            if constexpr (two_sided) { return Ops::unit(v); }
            else { return Ops::normalize(v); }
        };
        V w=normalize(Ops::make(ax*view.x,ay*view.y,view.z));
        const V x_axis=Ops::make(1.f,0.f,0.f);
        V t,b;
        if constexpr (two_sided) {
            w=Ops::pick3(w.z<0.f,-w,w);
            t=Ops::pick3(w.z<.99999f,Ops::unit(Ops::cross(Ops::make(0.f,0.f,1.f),w)),x_axis);
            b=Ops::cross(w,t);
        } else {
            const F len2=square(w.x)+square(w.y);
            Ops::branch(len2>1.e-7f,[&] {
                t=Ops::make(-w.y,w.x,0.f)/Ops::sqrt(len2);
                b=Ops::cross(w,t);
            },[&] {
                t=x_axis;
                b=Ops::make(0.f,1.f,0.f);
            });
        }

        // Heitz 2018, sections 4.2 and 4.3. Retain both pole clamps and the
        // existing per-map arithmetic to preserve deterministic sample pairs.
        const F blend=.5f*(1.f+w.z);
        const F cap=Ops::sqrt(Ops::max(1.f-square(disk_x),0.f));
        F y,z2;
        if constexpr (two_sided) {
            y=(1.f-blend)*cap+blend*disk_y;
            z2=1.f-(square(disk_x)+square(y));
        } else {
            y=Ops::lerp(cap,disk_y,blend);
            z2=1.f-square(disk_x)-square(y);
        }
        const F z=Ops::sqrt(Ops::max(z2,0.f));
        const V h=t*disk_x+b*y+w*z;
        return normalize(Ops::make(ax*h.x,ay*h.y,Ops::max(h.z,two_sided ? 1.e-6f:0.f)));
    }

    static V reflect(V view,V h,F ci) { return 2.f*ci*h-view; }

    // ci = view . h, ct = next . h. Keep the input scaling explicit so a
    // caller can reuse its inverse eta or use direct division consistently.
    static V refract_scaled(V view_over_eta,V h,F ci_over_eta,F ct) {
        return (ci_over_eta+ct)*h-view_over_eta;
    }

    // Product of the visible-normal numerator |view . h| and the absolute
    // solid-angle Jacobian |dh/dnext|. Radiance's transport factor stays out.
    static constexpr float reflection_jacobian=.25f;
    template<bool guard=false>
    static F refraction_jacobian(F ci,F ct,F ci_over_eta) {
        return Ops::abs(ci*ct)/denominator<guard>(square(ct+ci_over_eta));
    }
    // During evaluation |view + eta*next| is available before normalizing h.
    // In the dispersive evaluator D/cos is applied before the cosine
    // product. Keep this order for the lane weight and PDF.
    static F refraction_jacobian_from_length(F ci,F ct,F eta_over_length,F scale=1.f) {
        return scale*square(eta_over_length)*Ops::abs(ci*ct);
    }
};

} // namespace psycles::render::surfaces
