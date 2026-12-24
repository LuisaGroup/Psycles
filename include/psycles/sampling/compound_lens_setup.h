#pragma once

#include <psycles/contract/compound_lens.h>
#include <psycles/sampling/compound_lens.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <span>
#include <stdexcept>
#include <vector>

namespace psycles::sampling::lens {

// Lens design in object-to-sensor order. Spacing is the distance from the
// surface vertex to the next vertex toward the sensor. All lengths in metres.
struct Prescription {
    float radius, spacing, index, diameter;
};

template<class T>
struct ScalarOps {
    using Float=T;
    using Bool=bool;
    static T choose(T f,T t,bool b) noexcept { return b?t:f; }
    static T root(T x) noexcept { return std::sqrt(x); }
    static T nonnegative(T x) noexcept { return std::max(x,T(0)); }
    static T absolute(T x) noexcept { return std::abs(x); }
};

template<class Ops>
[[nodiscard]] Ray<Ops> transmit(const contract::CompoundLens &lens, Ray<Ops> ray, bool reverse=false) noexcept {
    const auto n=lens.surfaces.size();
    for (size_t i=0;i<n && ray.valid;++i) {
        const auto &s=lens.surfaces[reverse?n-1-i:i];
        ray=step<Ops>(ray,s.vertex_z,s.radius,s.opening,reverse?1.f/s.incident_over_exit:s.incident_over_exit);
    }
    return ray;
}

namespace detail {
[[nodiscard]] inline float focus_offset(const contract::CompoundLens &lens,float distance,float &focal_length) {
    using Ops=ScalarOps<double>;
    // Intersections with the axis and the incoming paraxial ray yield the
    // two principal planes. Keep the focus solve in double, using the
    // rationalized finite-focus root to handle distant subjects.
    const double h=0.001*lens.film_diagonal;
    const auto pivot=[&](double z,double dz) {
        const auto r=transmit<Ops>(lens,{h,0,z,0,0,dz,true},dz<0);
        if (!r.valid||std::abs(r.dx)<1.e-14) { throw std::runtime_error("cannot locate lens principal planes"); }
        const double slope=r.dz/r.dx;
        return std::pair{(r.x-h)*slope-r.z,h*slope};
    };
    const auto image=pivot(lens.surfaces.back().vertex_z+1.,-1.);
    const auto object=pivot(lens.surfaces.front().vertex_z-1.,1.);
    const double f=image.second,d=distance+object.first-image.first;
    if (!(f>0. && d>4.*f && std::isfinite(f))) { throw std::runtime_error("unreachable lens focus distance"); }
    focal_length=float(f);
    return float(image.first+2.*f/(1.+std::sqrt(1.-4.*f/d)));
}

inline void propose_pupil(contract::CompoundLens &lens) {
    using Ops=ScalarOps<float>;
    const auto &rear=lens.surfaces.front();
    // Every transmitted ray intersects the rear cap somewhere between
    // the axial and edge coordinates. Project that whole cap to its
    // vertex plane to conservatively bound the safety distribution.
    float edge_z=rear.vertex_z;
    if (rear.radius!=0.f) {
        const float r=std::abs(rear.radius),h=rear.opening;
        const float sag=h*h/(r+std::sqrt(std::max(0.f,(r-h)*(r+h))));
        edge_z-=std::copysign(sag,rear.radius);
    }
    if (!(edge_z>0.f && rear.vertex_z>0.f)) { throw std::runtime_error("lens intersects the sensor plane"); }
    lens.pupil_scale=rear.vertex_z/edge_z;
    constexpr unsigned grid=128u;
    for (unsigned ring=0;ring<lens.ring_count;++ring) {
        const float fx=(float(ring)+.5f)*.5f*lens.film_diagonal/float(lens.ring_count);
        const float half=std::max(rear.opening,lens.pupil_scale*rear.opening+std::abs(1.f-lens.pupil_scale)*fx);
        const float spacing=2.f*half/grid;
        float xmin=half,xmax=-half,ymax=-half;
        // Rotational symmetry about the optical axis. A missed sliver
        // only increases variance because the broad component has support.
        for (unsigned j=grid/2u;j<grid;++j) {
            const float y=(float(j)+.5f)*spacing-half;
            for (unsigned i=0;i<grid;++i) {
                const float x=(float(i)+.5f)*spacing-half;
                if (transmit<Ops>(lens,initial_ray<Ops>(fx,0.f,x,y,rear.vertex_z)).valid) {
                    xmin=std::min(xmin,x);
                    xmax=std::max(xmax,x);
                    ymax=std::max(ymax,y);
                }
            }
        }
        if (xmin>xmax) {
            lens.pupil[ring]={-half,half,-half,half};
        } else {
            const float pad=2.f*spacing;
            lens.pupil[ring]={xmin-pad,xmax+pad,-ymax-pad,ymax+pad};
        }
    }
}
} // namespace detail

[[nodiscard]] inline contract::CompoundLens calibrate(
    const std::vector<Prescription> &elements,float diagonal,float focus,float stop_diameter,
    std::span<const float> abbe_numbers={}) {
    if (!abbe_numbers.empty() && abbe_numbers.size()!=elements.size()) {
        throw std::runtime_error("expected one Abbe number per prescription row, including air and stops");
    }
    if (elements.empty()||!(diagonal>0.f && focus>0.f && stop_diameter>0.f)||
        !std::isfinite(diagonal)||!std::isfinite(focus)||!std::isfinite(stop_diameter)) {
        throw std::runtime_error("invalid lens, film diagonal, aperture or focus");
    }
    contract::CompoundLens lens;
    lens.film_diagonal=diagonal;
    lens.surfaces.reserve(elements.size());
    // V_d is defined for the medium on the film side of each surface.
    // Solve focus and pupil bounds once at d. The full rear-cap safety
    // proposal keeps support even when another wavelength moves the pupil.
    std::vector<float> slopes;
    if (!abbe_numbers.empty()) {
        slopes.reserve(elements.size());
        for (size_t j=0;j<elements.size();++j) {
            const float v=abbe_numbers[j],nd=elements[j].index;
            if (!std::isfinite(v)||v<0.f||(v!=0.f&&!(nd>1.f))) {
                throw std::runtime_error("invalid Abbe number (use zero for air and aperture stops)");
            }
            const float k=v==0.f?0.f:(nd-1.f)/(v*nd);
            if (!(k>=0.f && k<1.f)) { throw std::runtime_error("invalid optical dispersion"); }
            slopes.push_back(k);
        }
        if (std::none_of(slopes.begin(),slopes.end(),[](float k){return k>0.f;})) { slopes.clear(); }
    }
    float z=0.f;
    for (size_t i=elements.size();i-->0;) {
        const auto &e=elements[i];
        const bool stop=e.radius==0.f;
        const float open=.5f*(stop?std::min(e.diameter,stop_diameter):e.diameter);
        if (!(std::isfinite(e.radius)&&std::isfinite(e.spacing)&&std::isfinite(e.index)&&
              std::isfinite(e.diameter)&&e.spacing>=0.f&&open>0.f&&
              (stop?e.index==0.f:(e.index>0.f&&open<=std::abs(e.radius))))) {
            throw std::runtime_error("invalid lens surface");
        }
        const float out=(i!=0&&elements[i-1].index>0.f)?elements[i-1].index:1.f;
        z+=e.spacing;
        lens.surfaces.push_back({z,e.radius,open,stop?1.f:e.index/out});
        if (!slopes.empty()) {
            lens.dispersion.push_back({slopes[i],stop||i==0?0.f:slopes[i-1]});
        }
    }
    const float dz=detail::focus_offset(lens,focus,lens.effective_focal_length);
    for (auto &s:lens.surfaces) { s.vertex_z+=dz; }
    detail::propose_pupil(lens);
    return lens;
}
} // namespace psycles::sampling::lens
