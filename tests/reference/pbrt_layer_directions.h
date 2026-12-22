// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pbrt_scalar_ops.h"
#include <array>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Explicitly conditional on one unoccluded unit-spectrum emitter. Both tests
// use identical area samples and light PDFs, independent of either integrator's
// light-selection distribution. Quantities are per wavelength, not photometric.
namespace pbrt_oracle::direct {
constexpr float pi=3.141592653589793f;
struct Ray {
    V v,d;
    float q;
    bool back;
};
struct Set {
    std::string tag;
    V view,center;
    float radius;
    bool back=false,panel=false;
};
inline std::vector<Set> sets(bool glass) {
    std::vector<Set> s;
    // The gold disk is 150 units across the radius, 800 above the origin.
    // Center the same angular aperture at the reflection or refraction peak
    // and rotate it off-axis. The half-degree disk resolves narrow responses.
    const float key=150.f/800.f,pencil=std::tan(pi/360.f);
    for (int degrees : {0,40,65}) {
        const float a=float(degrees)*pi/180.f;
        const V v{std::sin(a),0.f,std::cos(a)};
        const auto angle=std::to_string(degrees);
        for (bool back : {false,true}) {
            if (back && !glass) continue;
            const auto tag=angle+(back ? "_exit_" : "_enter_");
            auto disk=[&](std::string name,float theta,float sign,float radius) {
                s.push_back({tag+name,v,{-std::sin(theta),0.f,sign*std::cos(theta)},radius,back});
            };
            disk("peak",a,1.f,pencil);
            disk("disk",a,1.f,key);
            disk("off20",a-20.f*pi/180.f,1.f,key);
            disk("off45",a-45.f*pi/180.f,1.f,key);
            if (glass) {
                const float sine=v.x*(back ? 1.5f : 1.f/1.5f);
                if (sine<1.f) {
                    const float t=std::asin(sine);
                    disk("through_peak",t,-1.f,pencil);
                    disk("through_disk",t,-1.f,key);
                    disk("through_off20",t-20.f*pi/180.f,-1.f,key);
                } else {
                    // Smooth transmission would be forbidden. Rough facets
                    // can still transmit in this direction.
                    disk("through_tir",pi/3.f,-1.f,key);
                }
            }
        }
    }
    // Original orb panel and eye in the floor's local (+X,-Z,+Y) frame.
    // Select one floor probe in front of the orb, omitting scene visibility.
    if (!glass) s.push_back({"orb_panel",unit({-.3f,.3f,.5f}),{},0.f,false,true});
    return s;
}
inline Ray proposal(const Set &s,float u,float v) {
    V offset{},normal{};
    float area=0.f;
    if (s.panel) {
        const float t=2.f*v-1.f;
        // P = (0,0,-.2), world light spans [-1,1] in X, tilted along Z.
        offset={2.f*u-1.f,-.2f-.999721f*t,3.2282115f+.0236145f*t};
        normal={0.f,.0236145f,.999721f};
        area=4.f*length(normal);
        normal=unit(normal);
    } else {
        const float r=s.radius*std::sqrt(u),phi=2.f*pi*v;
        normal=s.center;
        const V x{normal.z,0.f,-normal.x},y{0.f,1.f,0.f};
        offset=normal+(r*std::cos(phi))*x+(r*std::sin(phi))*y;
        area=pi*s.radius*s.radius;
    }
    const auto d=unit(offset);
    const auto q=dot(offset,offset)/(area*std::abs(dot(d,normal)));
    return {s.view,d,q,s.back};
}
struct Draw {
    std::mt19937 state{990512u};
    float uniform(){return (float(state()>>9)+.5f)*0x1p-23f;}
    Ray next(const Set &s) {
        const auto u=uniform(),v=uniform();
        return proposal(s,u,v);
    }
};
struct Sum {
    double x=0.,xx=0.;
    void add(double a) {
        if (!std::isfinite(a)) throw std::runtime_error("nonfinite angular term");
        x+=a; xx+=a*a;
    }
    double mean(unsigned n) const { return x/n; }
    double sem(unsigned n) const { return std::sqrt(std::max(0.,xx-x*x/n)/(n*(double(n)-1.))); }
};
struct Stats {
    unsigned n=0;
    Sum f,projected,density,light,mis,raw,nee,hit;
    std::array<Sum,3> channels;
    void add(Ray ray,V weighted,float pdf) {
        if (pdf<0.f || !(ray.q>0.f)) throw std::runtime_error("invalid density");
        const double y=(double(weighted.x)+weighted.y+weighted.z)/3.;
        const double q=ray.q,p=pdf;
        const double a=q*q/(q*q+p*p);
        f.add(y/std::abs(ray.d.z));
        projected.add(y);
        density.add(p);
        light.add(q);
        mis.add(a);
        raw.add(y/q);
        nee.add(y*a/q);
        hit.add(y*(1.-a)/q);
        channels[0].add(weighted.x/q);
        channels[1].add(weighted.y/q);
        channels[2].add(weighted.z/q);
        ++n;
    }
    static void header(std::ostream &rows) {
        rows<<"set,source,n,f,f_se,projected,projected_se,pdf,pdf_se,q,q_se,mis,mis_se,"
              "raw,raw_se,nee,nee_se,hit,hit_se,lam0,lam0_se,lam1,lam1_se,lam2,lam2_se\n";
    }
    void write(std::ostream &rows,const std::string &tag,const char *source) const {
        if (n<2u) throw std::runtime_error("insufficient samples");
        rows<<std::setprecision(10)<<tag<<','<<source<<','<<n;
        for (const auto *x:{&f,&projected,&density,&light,&mis,&raw,&nee,&hit,
                             &channels[0],&channels[1],&channels[2]})
            rows<<','<<x->mean(n)<<','<<x->sem(n);
        rows<<'\n';
    }
};

// Evaluate the BSDF-sampled complement independently. PBRT's CPU path tracer
// and Psycles use power weights, PBRT volpath reduces to balance weights in
// vacuum. Compute both under the same light proposal. A proportional sample
// carries an internal path PDF for throughput and a directional PDF for MIS.
inline double light_pdf(const Set &s,V d) {
    if (s.panel) {
        const V normal{0.f,.0236145f,.999721f};
        const float c=dot(normal,d);
        if (c<=0.f) return 0.;
        const float dist=dot(normal,V{0.f,-.2f,3.2282115f})/c;
        if (std::abs(dist*d.x)>1.f || std::abs(dist*d.y+.2f)>.999721f) return 0.;
        return dist*dist/(4.f*c);
    }
    const double c=dot(d,s.center);
    if (c<1./std::sqrt(1.+s.radius*s.radius)) return 0.;
    return 1./(pi*s.radius*s.radius*c*c*c);
}
struct Complement {
    unsigned n=0,landed=0,different=0;
    Sum nee_balance,raw,power,balance,repower,rebalance,change_pdf,delta,delta_balance;
    double error2=0.,ref2=0.;
    void add(const Set &s,Ray light,V projected,float evaluated,V d,V weighted,float density,
             float directional,float recomputed) {
        const double p=directional,p2=recomputed,q=light_pdf(s,d);
        const double y=(double(projected.x)+projected.y+projected.z)/3.;
        nee_balance.add(y/(light.q+evaluated));
        double x=0.,w=0.,b=0.,w2=0.,b2=0.;
        if (density>0.f) {
            const double r=p2-p;
            ref2+=p*p;
            error2+=r*r;
            change_pdf.add(r);
            different+=std::abs(r)>1.e-4*std::max(p,p2);
            if (q>0.) {
                ++landed;
                x=(double(weighted.x)+weighted.y+weighted.z)/(3.*density);
                w=p*p/(p*p+q*q);
                b=p/(p+q);
                w2=p2*p2/(p2*p2+q*q);
                b2=p2/(p2+q);
            }
        }
        raw.add(x);
        power.add(x*w);
        balance.add(x*b);
        repower.add(x*w2);
        rebalance.add(x*b2);
        delta.add(x*(w2-w));
        delta_balance.add(x*(b2-b));
        ++n;
    }
    static void header(std::ostream &rows) {
        rows<<"set,source,n,landed,pdf_disagree,pdf_relative_rms,nee,nee_se,bsdf_raw,bsdf_raw_se,"
            "bsdf,bsdf_se,total,total_se,reestimate,delta,delta_se,nee_balance,bsdf_balance,"
            "total_balance,total_balance_se,reestimate_balance,delta_balance,delta_balance_se\n";
    }
    void write(std::ostream &rows,const std::string &tag,const char *source,const Stats &a) const {
        if(n!=a.n) throw std::runtime_error("inconsistent angular counts");
        rows<<std::setprecision(10)<<tag<<','<<source<<','<<n<<','<<landed<<','<<different<<','
            <<std::sqrt(error2/std::max(ref2,1.e-30))<<','<<a.nee.mean(n)<<','<<a.nee.sem(n)<<','
            <<raw.mean(n)<<','<<raw.sem(n)<<','<<power.mean(n)<<','<<power.sem(n)<<','
            <<a.nee.mean(n)+power.mean(n)<<','<<std::hypot(a.nee.sem(n),power.sem(n))<<','
            <<a.nee.mean(n)+repower.mean(n)<<','<<delta.mean(n)<<','<<delta.sem(n)<<','
            <<nee_balance.mean(n)<<','<<balance.mean(n)<<','<<nee_balance.mean(n)+balance.mean(n)<<','
            <<std::hypot(nee_balance.sem(n),balance.sem(n))<<','
            <<nee_balance.mean(n)+rebalance.mean(n)<<','<<delta_balance.mean(n)<<','<<delta_balance.sem(n)<<'\n';
    }
};
} // namespace pbrt_oracle::direct
