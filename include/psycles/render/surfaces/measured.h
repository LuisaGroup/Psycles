#pragma once

#include <psycles/scene/measured_brdf.h>

// Evaluation and sampling of measured microfacet tables. The
// arithmetic is shared by CPU numerical tests and the Luisa DSL. Ops supplies
// typed conversions, table reads and binary searches, so there is one set of
// interpolation, normalization and Jacobian rules.
namespace psycles::render::surfaces {

namespace measured_layout = scene::measured_brdf;

template<typename Ops>
class MeasuredBrdf {
    using U=typename Ops::UInt;
    using F=typename Ops::Float;
    Ops io;
    U lo,phi_stride=0u,slices,phi_count;
    F t,phi_mix=0.f;

public:
    struct Point { F x,y; };
    struct Sample { Point p; F density; };
    struct Response {
        F r,g,b,pdf; // f * cosine in the common BSDF measure
        Point parameter;
        F scale;
    };
    struct Draw { Point normal; Point parameter; F density; };

private:
    [[nodiscard]] U index(unsigned key) const { return io.index(io.load(U{key})); }
    [[nodiscard]] F mix(F a,F b,F weight) const { return (1.f-weight)*a+weight*b; }
    [[nodiscard]] F interpolate(U i,U stride) const {
        F value=mix(io.load(i),io.load(i+stride),t);
        io.when(phi_stride!=0u,[&]{
            const U j=i+stride*phi_stride;
            value=mix(value,mix(io.load(j),io.load(j+stride),t),phi_mix);
        });
        return value;
    }
    struct Cell { U i; F u,v; };

    [[nodiscard]] Cell cell(Point p,U w,U h) const {
        const F x=io.clamp01(p.x)*io.scalar(w-1u), y=io.clamp01(p.y)*io.scalar(h-1u);
        const U ix=io.min(io.index(x),w-2u), iy=io.min(io.index(y),h-2u);
        return {ix+w*iy,x-io.scalar(ix),y-io.scalar(iy)};
    }

    template<typename Read>
    [[nodiscard]] F bilinear(const Cell &c,U width,Read read) const {
        const F a=mix(read(c.i),read(c.i+1u),c.u);
        const F b=mix(read(c.i+width),read(c.i+width+1u),c.u);
        return mix(a,b,c.v);
    }

    [[nodiscard]] F function(unsigned base,unsigned dims,Point p) const {
        const U w=index(dims), h=index(dims+1u), first=index(base);
        return bilinear(cell(p,w,h),w,[&](U i){return io.load(first+i);});
    }

    struct Grid { U w,h,n,stride,base; F scale; };
    [[nodiscard]] Grid grid(unsigned key,unsigned dims) const {
        const U w=index(dims), h=index(dims+1u), n=w*h;
        const U stride=2u*n+h;
        return {w,h,n,stride,index(key)+lo*stride,io.scalar((w-1u)*(h-1u))};
    }

    // Prefix masses use cell units. Integrate a linear density exactly within
    // one cell and use the rationalized quadratic inverse for nearly flat cells.
    [[nodiscard]] F area(F a,F b,F u) const { return u*(a+.5f*u*(b-a)); }
    [[nodiscard]] F solve(F a,F b,F target) const {
        const F sum=a+io.root(io.max(0.f,a*a+2.f*target*(b-a)));
        return io.clamp01((2.f*target)/io.max(sum,1.e-30f));
    }

    [[nodiscard]] Sample sample(const Grid &g,Point r) const {
        const F ux=io.open(r.x), uy=io.open(r.y);
        auto value=[&](U i){return interpolate(g.base+i,g.stride);};
        auto marginal=[&](U j){return value(2u*g.n+j);};
        const U y=io.interval(g.h,uy,marginal);
        const U row=y*g.w;
        const F a=value(g.n+row+g.w-1u), b=value(g.n+row+2u*g.w-1u);
        const F v=solve(a,b,uy-marginal(y));
        const F xmass=ux*mix(a,b,v);
        auto along=[&](U i){return mix(value(row+i),value(row+i+g.w),v);};
        auto conditional=[&](U i){return along(g.n+i);};
        const U x=io.interval(g.w,xmass,conditional);
        const F left=along(x),right=along(x+1u);
        const F u=solve(left,right,xmass-conditional(x));
        return {{(io.scalar(x)+u)/io.scalar(g.w-1u),(io.scalar(y)+v)/io.scalar(g.h-1u)},
                mix(left,right,u)*g.scale};
    }

    [[nodiscard]] Sample invert(const Grid &g,Point p) const {
        const Cell c=cell(p,g.w,g.h);
        auto value=[&](U i){return interpolate(g.base+i,g.stride);};
        auto along=[&](U i){return mix(value(i),value(i+g.w),c.v);};
        const U y=c.i/g.w;
        const F a=value(g.n+(y+1u)*g.w-1u), b=value(g.n+(y+2u)*g.w-1u);
        const F left=along(c.i),right=along(c.i+1u);
        const F u=(along(g.n+c.i)+area(left,right,c.u))/io.max(mix(a,b,c.v),1.e-30f);
        const F v=value(2u*g.n+y)+area(a,b,c.v);
        return {{io.clamp01(u),io.clamp01(v)},mix(left,right,c.u)*g.scale};
    }

    [[nodiscard]] Response response(const Grid &lum,const Draw &d,Point outgoing,
                                    F sin_m,F view_dot_m) const {
        const F ndf=function(measured_layout::ndf,measured_layout::ndf_width,d.normal);
        const F sigma=function(measured_layout::sigma,measured_layout::sigma_width,outgoing);
        const F factor=ndf/io.max(4.f*sigma,1.e-30f);
        const F jacobian=4.f*io.max(view_dot_m,1.e-30f)*
                          io.max(19.739208802178716f*d.normal.x*sin_m,1.e-6f);
        const U colors=index(measured_layout::colors)+lo*3u*lum.n;
        const auto c=cell(d.parameter,lum.w,lum.h);
        auto channel=[&](unsigned k) {
            const U start=colors+k*lum.n;
            const F f=bilinear(c,lum.w,[&](U i){return interpolate(start+i,3u*lum.n);});
            return factor*io.max(0.f,f);
        };
        return {channel(0u),channel(1u),channel(2u),d.density/jacobian,d.parameter,factor};
    }

public:
    MeasuredBrdf(Ops ops,F theta,F phi=0.f) : io(ops) {
        const U first=index(measured_layout::angles);
        auto angle=[&](U i){return io.load(first+i);};
        const U count=index(measured_layout::angle_count);
        lo=io.interval(count,theta,angle);
        const F a=angle(lo),b=angle(lo+1u);
        t=io.clamp01((theta-a)/(b-a));
        const U azimuths=first+count;
        phi_count=index(measured_layout::ndf)-azimuths;
        slices=count;
        io.when(phi_count!=0u,[&]{
            const auto knot=[&](U i){return io.load(azimuths+i);};
            const U k=io.interval(phi_count,phi,knot);
            phi_mix=io.clamp01((phi-knot(k))/(knot(k+1u)-knot(k)));
            phi_stride=count;
            lo=lo+k*count;
            slices=count*phi_count;
        });
    }

    // PBRT uses relative half-normal azimuth for one or two phi samples.
    [[nodiscard]] auto isotropic() const { return phi_count<=2u; }

    [[nodiscard]] U spectrum_offset() const {
        return index(measured_layout::colors)+3u*slices*
               index(measured_layout::luminance_width)*index(measured_layout::luminance_height);
    }

    [[nodiscard]] auto has_spectrum() const { return spectrum_offset()<index(measured_layout::length); }

    // Only call for a validated record with a spectral tail. RGB and spectral
    // sampling share one importance warp, Jacobian and directional density.
    [[nodiscard]] F spectral(const Response &r,F wavelength) const {
        const U first=spectrum_offset(), count=io.index(io.load(first)), waves=first+1u;
        const U width=index(measured_layout::luminance_width);
        const U height=index(measured_layout::luminance_height);
        const U size=width*height;
        const auto wave=[&](U i){return io.load(waves+i);};
        const U i=io.interval(count,wavelength,wave);
        const F weight=io.clamp01((wavelength-wave(i))/(wave(i+1u)-wave(i)));
        const U base=waves+count+(lo*count+i)*size;
        const auto c=cell(r.parameter,width,height);
        const F value=bilinear(c,width,[&](U pixel){
            const U k=base+pixel;
            return mix(interpolate(k,count*size),interpolate(k+size,count*size),weight);
        });
        return r.scale*io.max(0.f,value);
    }

    // The proposal is luminance in the visible-normal parameterization.
    // The two densities multiply. There is no resampling on rejection.
    [[nodiscard]] Draw draw(Point random) const {
        const auto a=sample(grid(measured_layout::luminance,measured_layout::luminance_width),random);
        const auto b=sample(grid(measured_layout::visible,measured_layout::visible_width),a.p);
        return {b.p,a.p,a.density*b.density};
    }

    [[nodiscard]] Response sampled(const Draw &d,Point outgoing,F sin_m,F view_dot_m) const {
        return response(grid(measured_layout::luminance,measured_layout::luminance_width),d,
                        outgoing,sin_m,view_dot_m);
    }

    [[nodiscard]] Response eval(Point normal,Point outgoing,F sin_m,F view_dot_m) const {
        const auto a=invert(grid(measured_layout::visible,measured_layout::visible_width),normal);
        const auto lum=grid(measured_layout::luminance,measured_layout::luminance_width);
        const auto c=cell(a.p,lum.w,lum.h);
        const F pdf=bilinear(c,lum.w,[&](U i){return interpolate(lum.base+i,lum.stride);})*lum.scale;
        return response(lum,{normal,a.p,a.density*pdf},outgoing,sin_m,view_dot_m);
    }
};

} // namespace psycles::render::surfaces
