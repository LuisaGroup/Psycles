#pragma once

// Scalar optical equations shared by the CPU calibration and the Luisa DSL.
// Rays travel in the camera's optical frame. Directions are normalized.
namespace psycles::render::lenses {

// Two-term Cauchy interpolation, anchored at Fraunhofer d. Unit change
// between F and C so n(F) - n(C) = (n(d)-1) / V_d. Distances here are nm.
template<class F>
[[nodiscard]] inline F dispersion_coordinate(F wavelength_nm) noexcept {
    constexpr float d_inv=1.f/(587.5618f*587.5618f);
    constexpr float fc_inv=1.f/(486.1327f*486.1327f)-1.f/(656.2725f*656.2725f);
    return (1.f/(wavelength_nm*wavelength_nm)-d_inv)/fc_inv;
}

template<class F>
[[nodiscard]] inline F relative_ior(F eta_d,F incident,F transmitted,F coordinate) noexcept {
    return eta_d*(1.f+incident*coordinate)/(1.f+transmitted*coordinate);
}

template<class Ops>
struct Ray {
    using F=typename Ops::Float;
    F x,y,z, dx,dy,dz;
    typename Ops::Bool valid;
};

// Intersect the physical spherical cap, test its circular aperture and
// transmit across it. total internal reflection and clipped samples contribute
// zero. No retry or selection of the opposite sphere cap is permitted.
template<class Ops>
[[nodiscard]] Ray<Ops> step(const Ray<Ops> &r, typename Ops::Float vertex,
                            typename Ops::Float radius,typename Ops::Float opening,
                            typename Ops::Float ratio) noexcept {
    using F=typename Ops::Float;
    using B=typename Ops::Bool;
    const B stop=radius==0.f;
    const F oz=r.z-vertex+radius;
    const F b=r.dx*r.x+r.dy*r.y+r.dz*oz;
    const F c=r.x*r.x+r.y*r.y+(r.z-vertex)*(r.z-vertex+2.f*radius);
    const F a=r.dx*r.dx+r.dy*r.dy+r.dz*r.dz;
    const F disc=b*b-a*c;
    const F root=Ops::root(Ops::nonnegative(disc));
    // Use c/q for the root nearest zero, avoiding cancellation near a vertex.
    const F q=-b-Ops::choose(root,-root,b<0.f);
    const F ts=Ops::choose(q/Ops::choose(a,1.f,a==0.f),
                            c/Ops::choose(q,1.f,q==0.f),(r.dz*radius>0.f)==(b>=0.f));
    const F tp=(vertex-r.z)/Ops::choose(r.dz,1.f,r.dz==0.f);
    const F t=Ops::choose(ts,tp,stop);
    const F x=r.x+t*r.dx,y=r.y+t*r.dy,z=r.z+t*r.dz;
    const F normal_z=z-vertex+radius;
    const F h=r.dx*x+r.dy*y+r.dz*normal_z;
    const F facing=Ops::choose(1.f,-1.f,h>0.f);
    const F n2=x*x+y*y+normal_z*normal_z;
    const F scale=facing/Ops::choose(Ops::root(n2),1.f,stop|(n2==0.f));
    const F cosine=-h*scale;
    const F k=1.f-ratio*ratio*Ops::nonnegative(1.f-cosine*cosine);
    const F offset=(ratio*cosine-Ops::root(Ops::nonnegative(k)))*scale;
    const F dx=Ops::choose(ratio*r.dx+offset*x,r.dx,stop);
    const F dy=Ops::choose(ratio*r.dy+offset*y,r.dy,stop);
    const F dz=Ops::choose(ratio*r.dz+offset*normal_z,r.dz,stop);
    const B ok=r.valid & (t>=0.f) & (r.dz!=0.f) & (x*x+y*y<=opening*opening) &
               (stop | ((disc>=0.f)&(k>0.f)&(n2>0.f)));
    const F norm=Ops::root(dx*dx+dy*dy+dz*dz);
    const F inv=1.f/Ops::choose(norm,1.f,norm==0.f);
    return {Ops::choose(r.x,x,ok),Ops::choose(r.y,y,ok),Ops::choose(r.z,z,ok),
            Ops::choose(r.dx,dx*inv,ok),Ops::choose(r.dy,dy*inv,ok),Ops::choose(r.dz,dz*inv,ok),ok};
}

// The safety component covers every point admitted by the physical rear
// cap. The narrower, radial proposal is only an efficiency optimization.
// Split and remap the same independent 2-D camera sample. Density is with
// respect to physical area on the rear vertex plane, not film solid angle.
template<class Ops>
struct Pupil {
    typename Ops::Float x,y,pdf;
};
template<class Ops>
[[nodiscard]] Pupil<Ops> sample_pupil(
    typename Ops::Float film_x,typename Ops::Float film_y,
    typename Ops::Float back_radius,typename Ops::Float scale,
    typename Ops::Float u,typename Ops::Float v,
    typename Ops::Float left,typename Ops::Float right,
    typename Ops::Float bottom,typename Ops::Float top) noexcept {
    using F=typename Ops::Float;
    constexpr float background=1.f/16.f;
    const F rho=Ops::root(film_x*film_x+film_y*film_y);
    const F half=scale*back_radius+Ops::absolute(1.f-scale)*rho;
    const F bound=Ops::choose(half,back_radius,half<back_radius);
    const F width=right-left,height=top-bottom;
    const auto fallback=u<background;
    const F x=Ops::choose(left+width*((u-background)/(1.f-background)),
                          bound*(2.f*u/background-1.f),fallback);
    const F y=Ops::choose(bottom+height*v,bound*(2.f*v-1.f),fallback);
    const F wide_pdf=Ops::choose(0.f,background/(4.f*bound*bound),
                                 (Ops::absolute(x)<=bound)&(Ops::absolute(y)<=bound));
    const F narrow_pdf=Ops::choose(0.f,(1.f-background)/(width*height),
                                   (x>=left)&(x<=right)&(y>=bottom)&(y<=top));
    const F inv=1.f/Ops::choose(rho,1.f,rho==0.f);
    const F cs=Ops::choose(film_x*inv,1.f,rho==0.f),sn=film_y*inv;
    return {cs*x-sn*y,sn*x+cs*y,narrow_pdf+wide_pdf};
}
// A zero-valued sample (including vignetting) still participates in the
// sample count. Neither q nor the sensor factor belongs to a scattering PDF.
template<class Ops>
[[nodiscard]] Ray<Ops> initial_ray(
    typename Ops::Float fx, typename Ops::Float fy, typename Ops::Float px,
    typename Ops::Float py, typename Ops::Float rear_z) noexcept {
    using F=typename Ops::Float;
    const F dx=px-fx,dy=py-fy;
    const F inv=1.f/Ops::root(dx*dx+dy*dy+rear_z*rear_z);
    return {fx,fy,0.f,dx*inv,dy*inv,rear_z*inv,true};
}

template<class Ops>
[[nodiscard]] typename Ops::Float sensor_weight(
    typename Ops::Float cosine,typename Ops::Float rear_z,typename Ops::Float area_pdf,
    typename Ops::Bool accepted) noexcept {
    const auto cos2=cosine*cosine;
    return Ops::choose(0.f,cos2*cos2/(Ops::choose(area_pdf,1.f,area_pdf<=0.f)*rear_z*rear_z),
                       accepted&(area_pdf>0.f));
}

} // namespace psycles::render::lenses
