// SPDX-License-Identifier: Apache-2.0
// Isolated PBRT-v4 reference comparison. The substrate always has the same
// *absolute* IOR and optical constants. The enclosed substrate sees n/eta,
// k/eta, whereas the same bare substrate sees n,k in air.
#include "pbrt_layer_events.h"
#include "pbrt_layer_directions.h"
#include <psycles/render/integrators/transport/surface/lobes/layered.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace pbrt_oracle;
using S=psycles::render::bsdf::SurfaceScattering<ScalarOps>;
using Layer=psycles::render::bsdf::LayeredSurface<ScalarOps>;

S::Alpha axes(const Fixture &p,float x,float y) {
    return S::ggx(S::alpha(x,p.remap),S::alpha(y,p.remap));
}
bool is_metal(const Fixture &p) { return p.family==Family::coated_metal; }
Fixture bare(Fixture p) {
    p.family=is_metal(p) ? Family::metal:Family::diffuse;
    p.x=p.base_x;
    p.y=p.base_y;
    return p;
}

double mean(V a) { return (double(a.x)+a.y+a.z)/3.; }
double mean_weight(V f,float pdf) { return pdf>0.f ? mean(f)/pdf:0.; }
struct Pair {
    direct::Sum reference,local,difference;
    void add(double ref,double value) {
        reference.add(ref);
        local.add(value);
        difference.add(value-ref);
    }
    void write(unsigned n) const {
        for(const auto *s:{&reference,&local,&difference})
            std::cout<<','<<s->mean(n)<<','<<s->sem(n);
    }
};

// Representative unfiltered texels at zero-based (1024,1024) in the
// original 2048x2048 PNG basecolor images. Expand indexed palettes first.
// This intentionally excludes normal maps, filtering, XYZ-to-film conversion,
// white balance and the surrounding scene. The paired full charts cover those.
V decode(int r,int g,int b) {
    const auto linear=[](int code) {
        const float x=code/255.f;
        return x<=.04045f ? x/12.92f:std::pow((x+.055f)/1.055f,2.4f);
    };
    return {linear(r),linear(g),linear(b)};
}
Fixture setup(const std::string &name,const std::filesystem::path &scenes,
              const float (&nm)[3]) {
    Fixture p{Family::plastic};
    p.remap=true;
    p.x=p.y=.05f;
    p.reflectance=layer_srgb(decode(231,121,82),nm);
    if(name=="boulangerie") return p;
    if(name=="cyan") {
        p.x=p.y=.03f;
        p.reflectance=layer_srgb(decode(165,195,206),nm);
        return p;
    }
    if(name=="green") {
        p.x=p.y=.5f;
        p.reflectance=layer_srgb(decode(140,139,140),nm);
        return p;
    }
    if(name=="simple_kick") {
        p.x=p.y=.0005869f;
        p.reflectance=layer_srgb({.848088f,.848088f,.848088f},nm);
        return p;
    }
    if(name=="orb_inner") {
        p.x=p.y=.025f;
        p.reflectance=layer_srgb({.2f,.3f,.7f},nm);
        return p;
    }
    if(name=="orb_floor") {
        p.eta=1.01f;
        p.x=p.y=.005f;
        p.reflectance={.8f,.8f,.8f};
        return p;
    }
    const bool metal=name.starts_with("gold");
    if(metal) {
        p.family=Family::coated_metal;
        const auto spd=scenes/"killeroos"/"spds";
        p.n=layer_spd((spd/"Au.eta.spd").string().c_str(),nm);
        p.k=layer_spd((spd/"Au.k.spd").string().c_str(),nm);
        p.x=p.y=.02f;
        p.base_x=p.base_y=.002f;
        if(name=="gold") return p;
    }
    // All further names are synthetic controls. A smooth eta=1 sheet has
    // an analytic pure-absorption attenuation at each pair of directions.
    const auto key=metal ? name.substr(5):name;
    if(key=="identity" || key=="slab") {
        p.eta=1.f;
        p.x=p.y=0.f;
        p.thickness=key=="identity" ? 0.f:.35f;
    } else if(key=="aniso_x" || key=="aniso_y") {
        p.x=.012f;
        p.y=.36f;
        p.base_x=.004f;
        p.base_y=.12f;
        if(key=="aniso_y") {
            std::swap(p.x,p.y);
            std::swap(p.base_x,p.base_y);
        }
    } else if(key=="absorbing") {
        p.thickness=.35f;
    } else if(key=="scatter" || key=="scatter_deep" || key=="scatter_two") {
        p.thickness=.35f;
        p.albedo={.82f,.56f,.36f};
        p.g=.34f;
        if(key=="scatter_deep") p.depth=32;
        if(key=="scatter_two") p.depth=2;
    } else throw std::runtime_error("unknown coating case");
    return p;
}


// One scattering event from a uniform unit-radiance environment. Also
// integrate a disk around the mirror direction, or 20 degrees off that axis.
// Report projected f*cos / PDF and angular f*cos separately. LayeredBxDF
// returns a proportional *walk* PDF from Sample_f. It is never a light MIS PDF.
struct Energy {
    double value,bare,top,chi[3],projected,proxy,disk,bare_disk,hit,mis;
    template<class Draw,class Eval>
    Energy(const direct::Set &set,const direct::Ray &ray,const Draw &s,const Draw &u,
           const Eval &e,const Eval &v,const Eval &bare_e,double directional,bool direct_top) {
        value=mean_weight(s.value,s.pdf);
        bare=mean_weight(u.value,u.pdf);
        top=direct_top ? value:0.;
        if(s.pdf>0.f) {
            chi[0]=s.value.x/s.pdf;
            chi[1]=s.value.y/s.pdf;
            chi[2]=s.value.z/s.pdf;
        } else {
            chi[0]=chi[1]=chi[2]=0.;
        }
        projected=2.*direct::pi*mean(e.value);
        proxy=2.*direct::pi*e.pdf;
        disk=mean(v.value)/ray.q;
        bare_disk=mean(bare_e.value)/ray.q;
        const double q=s.pdf>0.f ? direct::light_pdf(set,s.next):0.;
        hit=q>0. ? value:0.;
        const double light_weight=1./(1.+std::pow(double(v.pdf)/ray.q,2));
        const double hit_weight=!(q>0.) || s.delta ? 1.:
            directional*directional/(directional*directional+q*q);
        mis=light_weight*disk+hit_weight*hit;
    }
};

constexpr std::array labels{
    "bare","coated","gain","top","inside","lambda0","lambda1","lambda2",
    "hemi","proxy","disk_bare","disk","hit","power"};
std::array<double,labels.size()> output(const Energy &a) {
    return {a.bare,a.value,a.value-a.bare,a.top,a.value-a.top,a.chi[0],a.chi[1],a.chi[2],
            a.projected,a.proxy,a.bare_disk,a.disk,a.hit,a.mis};
}

void measure(const std::string &name,const Fixture &p,unsigned count,int angle,int offset,
             bool radiance,unsigned seed) {
    const auto a=axes(p,p.x,p.y),b=axes(p,p.base_x,p.base_y);
    const bool metal=is_metal(p);
    const Layer layer({a,b,p.eta,metal,metal?p.n:p.reflectance,p.k,p.albedo,
                       p.thickness,p.g,p.depth,p.samples},radiance);
    const Fixture base=bare(p);
    Fixture top=p;
    top.family=Family::glass;
    const float theta=angle*direct::pi/180.f,phi=(angle-offset)*direct::pi/180.f;
    const V wo{std::sin(theta),0.f,std::cos(theta)};
    const direct::Set set{name,wo,{-std::sin(phi),0.f,std::cos(phi)},150.f/800.f};
    std::array<Pair,labels.size()> stats{};
    direct::Draw rand;
    rand.state.seed(seed+angle*91+offset*127);
    for(unsigned i=0;i<count;++i) {
        const V r{rand.uniform(),rand.uniform(),rand.uniform()};
        const S::Random draw{r.z,r.x,r.y};
        const auto ray=rand.next(set);
        const float z=rand.uniform(),azimuth=2.f*direct::pi*rand.uniform();
        const float radius=std::sqrt(1.f-z*z);
        const V wi{radius*std::cos(azimuth),radius*std::sin(azimuth),z};
        const auto official=surface(p,wo,r,radiance);
        const bool front=surface(top,wo,r,radiance).next.z>0.f;
        const bool needs_pdf=official.pdf>0.f && !official.delta && direct::light_pdf(set,official.next)>0.;
        const float ref_pdf=needs_pdf ? surface(p,wo,official.next,radiance,true).pdf:0.f;
        const auto ref=output(Energy(set,ray,official,surface(base,wo,r,radiance),
            surface(p,wo,wi,radiance,true),surface(p,wo,ray.d,radiance,true),
            surface(base,wo,ray.d,radiance,true),ref_pdf,front));
        const auto actual=layer.sample(wo,draw);
        const auto substrate=metal ? S::metal_sample(wo,b,p.n,p.k,draw):
                                     S::diffuse_sample(wo,p.reflectance,{},draw);
        const auto bare_light=metal ? S::metal_eval(wo,ray.d,b,p.n,p.k):
                                      S::diffuse_eval(wo,ray.d,p.reflectance,{});
        const bool top_only=S::glass_sample(wo,a,p.eta,draw,radiance).next.z>0.f;
        const auto local=output(Energy(set,ray,actual,substrate,layer.eval(wo,wi),
                                   layer.eval(wo,ray.d),bare_light,actual.pdf,top_only));
        for(std::size_t j=0;j<stats.size();++j) stats[j].add(ref[j],local[j]);
    }
    for(std::size_t j=0;j<stats.size();++j) {
        std::cout<<name<<','<<(radiance ? "radiance":"importance")<<','<<count<<','<<seed<<','
                 <<angle<<','<<offset<<','<<p.eta<<','<<a.x<<','<<a.y<<','<<b.x<<','<<b.y<<','
                 <<p.thickness<<','<<p.g<<','<<p.depth<<','<<labels[j];
        stats[j].write(count);
        std::cout<<'\n';
    }
}

// Audit both conditional proposal densities at the same Snell pair.
// Exterior d and internal w point toward the upper hemisphere. At the
// substrate the proposal density is w.r.t. d(omega_w). The competing top
// draw starts at d and samples -w. The original LayeredBxDF evaluates its
// second power weight using the forward exit density w.r.t. d(omega_d).
// Both terms retain the same BSDF factors and cosine conventions here.
double sq(double x) { return x*x; }
double power(double a,double b) { return sq(a)/(sq(a)+sq(b)); }
void balance_audit(const std::string &name,const Fixture &p,int angle,bool radiance) {
    const auto a=axes(p,p.x,p.y);
    if(p.eta==1.f || a.smooth) return;
    const double theta=angle*double(direct::pi)/180.,eta=p.eta;
    const double s=std::sin(theta),c=std::cos(theta);
    const double t=s/eta,k=std::sqrt(1.-t*t);
    const V d{float(s),0.f,float(c)},w{float(t),0.f,float(k)},v{-w.x,0.f,w.z};
    const double f=.5*(sq((c-eta*k)/(c+eta*k))+sq((eta*c-k)/(eta*c+k)));
    // pbrt_surface_reference::surface uses All. Divide out the conditional
    // branch probability after checking the Fresnel value at this Snell pair.
    Fixture glass=p;
    glass.family=Family::glass;
    const double q=surface(glass,d,-w,!radiance,true).pdf/(1.-f);
    const double r=surface(glass,-w,d,radiance,true).pdf/(1.-f);
    const double local_q=S::glass_eval(d,-w,a,p.eta,!radiance,S::Branch::transmission).pdf;
    const double local_r=S::glass_eval(-w,d,a,p.eta,radiance,S::Branch::transmission).pdf;
    const auto smith=[](double slope) { return 2./(1.+std::sqrt(1.+sq(slope))); };
    // Ratio of the two refractive half-vector Jacobians times VNDF ratios.
    const double jac=sq(eta)*k/c*smith(a.x*s/c)/smith(a.x*t/k);
    const double substrate=surface(bare(p),v,w,radiance,true).pdf;
    const double original=power(q,substrate)+power(substrate,r);
    const double reverse=power(q,substrate)+power(substrate,q);
    const double rel=std::max({std::abs(q/r/jac-1.),std::abs(local_q/q-1.),std::abs(local_r/r-1.)});
    if(!(q>0. && r>0. && jac>0. && std::isfinite(rel) && rel<.001 &&
         std::abs(reverse-1.)<1.e-12)) throw std::runtime_error("Jacobian or paired MIS check failed");
    std::cout<<name<<','<<(radiance ? "radiance":"importance")<<','<<angle<<','<<eta<<','
             <<c<<','<<k<<','<<f<<','<<substrate<<','<<q<<','<<r<<','<<local_q<<','<<local_r
             <<','<<jac<<','<<q/r<<','<<original<<','<<reverse<<','<<rel<<'\n';
}

} // namespace

int main(int argc,char **argv) try {
    if(argc>=8 && std::string(argv[1])=="--balance" && std::string(argv[2])=="--xyz3") {
        const float nm[]{std::stof(argv[3]),std::stof(argv[4]),std::stof(argv[5])};
        const auto root=std::filesystem::path(argv[6]);
        std::cout<<std::setprecision(12)<<"case,mode,angle,eta,cos_d,cos_w,fresnel,substrate,"
                    "pbrt_reverse,pbrt_forward,reverse,forward,jacobian,ratio,original,reciprocal,relative\n";
        for(int i=7;i<argc;++i) {
            const auto p=setup(argv[i],root,nm);
            for(bool mode:{true,false})
                for(int angle:{0,40,65}) balance_audit(argv[i],p,angle,mode);
        }
        return 0;
    }
    if(argc<9 || std::string(argv[1])!="--xyz3")
        throw std::runtime_error("expected --xyz3 nm0 nm1 nm2 scene_root count seed case [case ...]");
    const float nm[]{std::stof(argv[2]),std::stof(argv[3]),std::stof(argv[4])};
    const auto root=std::filesystem::path(argv[5]);
    const auto count=unsigned(std::stoul(argv[6])),seed=unsigned(std::stoul(argv[7]));
    if(count<2) throw std::runtime_error("at least two paired draws required");
    std::cout<<std::setprecision(10)<<"case,mode,n,seed,angle,offset,eta,ax,ay,bx,by,"
        "thickness,g,depth,quantity,reference,reference_se,local,local_se,delta,paired_se\n";
    std::cerr<<std::setprecision(9)<<"case,nm0,nm1,nm2,primary0,primary1,primary2,k0,k1,k2,"
        "albedo0,albedo1,albedo2\n";
    for(int i=8;i<argc;++i) {
        const std::string name=argv[i];
        const auto p=setup(name,root,nm);
        const auto primary=is_metal(p)?p.n:p.reflectance,k=is_metal(p)?p.k:V{};
        std::cerr<<name<<','<<nm[0]<<','<<nm[1]<<','<<nm[2]<<','
                 <<primary.x<<','<<primary.y<<','<<primary.z<<','<<k.x<<','<<k.y<<','<<k.z<<','
                 <<p.albedo.x<<','<<p.albedo.y<<','<<p.albedo.z<<'\n';
        for(bool mode:{true,false})
            for(int angle:{0,40,65})
                for(int offset:{0,20}) measure(name,p,count,angle,offset,mode,seed);
    }
    return 0;
} catch(const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
