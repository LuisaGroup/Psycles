// SPDX-License-Identifier: Apache-2.0
#include "pbrt_layer_events.h"
#include "pbrt_scalar_ops.h"
#include "pbrt_layer_directions.h"
#include <psycles/render/integrators/transport/surface/lobes/layered.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace pbrt_oracle;
using S=psycles::render::bsdf::SurfaceScattering<ScalarOps>;
using Layer=psycles::render::bsdf::LayeredSurface<ScalarOps>;

S::Alpha axes(const Fixture &p,bool base) {
    return S::ggx(S::alpha(base?p.base_x:p.x,p.remap),S::alpha(base?p.base_y:p.y,p.remap));
}
S::Sample replay(const Fixture &p,const TraceEvent &event) {
    const auto v=event.view,d=event.argument;
    const S::Random r{d.z,d.x,d.y};
    const bool draw=event.operation==LayerEvent::draw;
    if (event.component==Component::top) {
        const auto allow=event.support==Lobes::both ? S::Branch::both:
                         event.support==Lobes::reflect ? S::Branch::reflection:S::Branch::transmission;
        const auto a=axes(p,false);
        return draw ? S::glass_sample(v,a,p.eta,r,event.radiance,allow):
                      S::glass_eval(v,d,a,p.eta,event.radiance,allow);
    }
    if (p.family==Family::coated_metal) {
        const auto a=axes(p,true);
        return draw ? S::metal_sample(v,a,p.n/p.eta,p.k/p.eta,r):
                      S::metal_eval(v,d,a,p.n/p.eta,p.k/p.eta);
    }
    // PBRT samples the cosine lobe independently of substrate albedo, even
    // when the texture evaluates to zero. Keep the conditional PDF there.
    const V unit{1.f,1.f,1.f};
    auto s=draw ? S::diffuse_sample(v,unit,{},r):S::diffuse_eval(v,d,unit,{});
    s.value=s.value*p.reflectance;
    return s;
}

struct Error {
    double residual=0.,reference=0.;
    void add(double x,double y) {
        if (!std::isfinite(x) || !std::isfinite(y)) throw std::runtime_error("nonfinite term");
        residual+=(x-y)*(x-y);
        reference+=y*y;
    }
    void add(V x,V y) { add(x.x,y.x);add(x.y,y.y);add(x.z,y.z); }
    double rel() const { return std::sqrt(residual/std::max(reference,1.e-30)); }
};
struct ComponentStats {
    unsigned calls{},samples{},rejected{},disagree{};
    Error value,pdf,direction,weight;
    void add(const TraceEvent &ev,const S::Sample &actual) {
        const auto &target=ev.result;
        ++calls;
        if (ev.operation==LayerEvent::draw) {
            ++samples;
            if (!(actual.pdf>0.f && target.pdf>0.f)) {
                ++rejected;
                disagree+=(actual.pdf>0.f)!=(target.pdf>0.f);
                return;
            }
            disagree+=(actual.delta!=target.delta)||(std::abs(actual.eta-target.eta)>1.e-6f);
            weight.add(actual.value/actual.pdf,target.value/target.pdf);
            direction.add(actual.next,target.next);
        }
        if (ev.operation!=LayerEvent::density) value.add(actual.value,target.value);
        if (ev.operation!=LayerEvent::response) pdf.add(actual.pdf,target.pdf);
    }
};
struct Mean {
    double sum=0.,squares=0.;
    unsigned count=0;
    void add(double x) { ++count;sum+=x;squares+=x*x; }
    double average() const { return sum/count; }
    double error() const { return std::sqrt(std::max(0.,squares/count-average()*average())/count); }
};
struct Totals {
    Mean validity,single,base,energy,eval,density,within5,within20;
    std::array<double,180> weights{};
    template<class Sample,class Estimate>
    void add(const Sample &s,const Estimate &f,V view,bool top) {
        const double beta=s.pdf>0.f ? (double(s.value.x)+s.value.y+s.value.z)/(3.*s.pdf):0.;
        if (!std::isfinite(beta)) throw std::runtime_error("nonfinite layer");
        const auto error=std::acos(std::clamp(double(dot(s.next,V{-view.x,-view.y,view.z})),-1.,1.))*180./S::pi;
        const auto bin=unsigned(std::clamp(std::floor(error),0.,179.));
        weights[bin]+=beta;
        validity.add(s.pdf>0.f);
        energy.add(beta);
        single.add(top?beta:0.);
        base.add(top?0.:beta);
        within5.add(error<5 ? beta:0.);
        within20.add(error<20 ? beta:0.);
        eval.add(2.*S::pi*(double(f.value.x)+f.value.y+f.value.z)/3.);
        density.add(2.*S::pi*f.pdf);
    }
    unsigned quantile(double q) const {
        double accum=0.;
        for (unsigned i=0;i<weights.size();++i) {
            accum+=weights[i];
            if (accum>=energy.sum*q) return i+1u;
        }
        return 180;
    }
};
std::ostream &operator<<(std::ostream &o,V v) { return o<<v.x<<','<<v.y<<','<<v.z; }
void audit(const Fixture &p,const Trace &trace,ComponentStats (&components)[3],std::ofstream &events,
           const std::string &tag,unsigned i,const char *kind) {
    for (unsigned k=0;k<trace.count;++k) {
        const auto &e=trace.events[k];
        const unsigned part=e.component==Component::substrate ? 2u:(e.view.z<0.f ? 1u:0u);
        const auto actual=replay(p,e);
        components[part].add(e,actual);
        if (i<8) {
            const auto &ref=e.result;
            events<<tag<<','<<kind<<','<<i<<','<<k<<','<<part<<','<<int(e.operation)<<','
                  <<int(e.support)<<','<<e.radiance<<','<<e.view<<','<<e.argument<<','
                  <<ref.next<<','<<actual.next<<','<<ref.value<<','<<actual.value<<','
                  <<ref.pdf<<','<<actual.pdf<<','<<ref.eta<<','<<actual.eta<<'\n';
        }
    }
}

void compare(const Fixture &p,unsigned count,float theta,bool radiance,std::ofstream &events,
             std::ofstream &rows,std::ofstream &lobe) {
    const bool metal=p.family==Family::coated_metal;
    const auto t=theta*S::pi/180.f;
    const V v{std::sin(t),0.f,std::cos(t)};
    const auto entrance=axes(p,false),base=axes(p,true);
    const Layer model({entrance,base,p.eta,metal,metal?p.n:p.reflectance,p.k,p.albedo,
                       p.thickness,p.g,p.depth,p.samples},radiance);
    const auto tag=std::to_string(int(theta))+","+(radiance?"radiance":"importance");
    std::mt19937 gen(711025);
    auto u=[&]{return (float(gen()>>9)+.5f)*0x1p-23f;};
    Totals observed,official;
    Trace record;
    ComponentStats components[3]{};
    Error wrapper,vpdf;
    unsigned discrepancy=0,proportional=0;
    for (unsigned i=0;i<count;++i) {
        const V r{u(),u(),u()};
        const S::Random random{r.z,r.x,r.y};
        const auto entry=S::glass_sample(v,entrance,p.eta,random,radiance);
        const auto a=model.sample(v,random);
        const auto b=layer_trace(p,v,r,radiance,false,0u,record);
        const bool reflected=record.count==1 && b.pdf>0.f;
        discrepancy+=reflected!=(entry.pdf>0.f && entry.next.z>0.f);
        proportional+=record.proportional;
        audit(p,record,components,events,tag,i,"sample");
        const float z=u(),s=std::sqrt(1.f-z*z),phi=2.f*S::pi*u();
        const V direction{s*std::cos(phi),s*std::sin(phi),z};
        const auto ae=model.eval(v,direction);
        const auto be=layer_trace(p,v,direction,radiance,true,0u,record);
        audit(p,record,components,events,tag,i,"eval");
        observed.add(a,ae,v,entry.next.z>0.f);
        official.add(b,be,v,reflected);
        if (i<256u) {
            const auto bs=surface(p,v,r,radiance,false);
            const auto bsdf=surface(p,v,direction,radiance,true);
            wrapper.add(bs.next,b.next);
            wrapper.add(bs.value,b.value);
            wrapper.add(bs.pdf,b.pdf);
            wrapper.add(bsdf.value,be.value);
            wrapper.add(bsdf.pdf,be.pdf);
            if (a.pdf>0.f && !a.delta) vpdf.add(a.pdf,model.eval(v,a.next).pdf);
        }
    }
    if (wrapper.rel()>1.e-6 || vpdf.rel()>1.e-6) throw std::runtime_error("inconsistent layer replay");
    std::cout<<"events,"<<tag<<",first_branch_mismatch,"<<discrepancy<<",proportional,"<<proportional
             <<",reference_wrapper_rel,"<<wrapper.rel()<<",directional_pdf_rel,"<<vpdf.rel()<<'\n';
    for (unsigned j=0;j<3;++j) {
        const auto &e=components[j];
        std::cout<<"component,"<<tag<<','<<j<<','<<e.calls<<','<<e.samples<<','<<e.rejected<<','
                 <<e.disagree<<','<<e.direction.rel()<<','<<e.weight.rel()<<','<<e.value.rel()<<','<<e.pdf.rel()<<'\n';
    }
    auto report=[&](const char *key,const Mean &a,const Mean &b) {
        rows<<tag<<','<<key<<','<<a.average()<<','<<b.average()<<','<<a.error()<<','<<b.error()<<'\n';
    };
    report("accepted",observed.validity,official.validity);
    report("top",observed.single,official.single);
    report("substrate",observed.base,official.base);
    report("total",observed.energy,official.energy);
    report("within5",observed.within5,official.within5);
    report("within20",observed.within20,official.within20);
    report("eval",observed.eval,official.eval);
    report("directional_pdf",observed.density,official.density);
    std::cout<<"shape,"<<tag<<','<<observed.quantile(.5)<<','<<official.quantile(.5)
             <<','<<observed.quantile(.9)<<','<<official.quantile(.9)<<'\n';
    for (unsigned k=0;k<180;++k) {
        lobe<<tag<<','<<k<<','<<observed.weights[k]/count<<','<<official.weights[k]/count<<'\n';
    }
}

void angular(const Fixture &p,unsigned count) {
    const bool glass=p.family==Family::glass,metal=p.family==Family::coated_metal;
    const auto entrance=axes(p,false);
    const Layer layer({entrance,axes(p,true),p.eta,metal,metal?p.n:p.reflectance,p.k,p.albedo,
                       p.thickness,p.g,p.depth,p.samples},true);
    std::ofstream rows("direct.csv"),pairs("directions.csv");
    if (!rows || !pairs) throw std::runtime_error("cannot write direct evidence");
    direct::Stats::header(rows);
    std::ofstream result("combined.csv");
    if (!result) throw std::runtime_error("cannot write combined estimator");
    direct::Complement::header(result);
    pairs<<std::setprecision(9)<<"set,i,vx,vy,vz,dx,dy,dz,q,our0,our1,our2,pdf,ref0,ref1,ref2,ref_pdf\n";
    for (const auto &s:direct::sets(glass)) {
        direct::Stats ours,reference;
        direct::Draw sampler,independent;
        independent.state.seed(701731u);
        direct::Complement local_hit,official_hit;
        Error value,pdf;
        for (unsigned i=0;i<count;++i) {
            const auto ray=sampler.next(s);
            const float eta=ray.back?1.f/p.eta:p.eta;
            const float sign=ray.back?-1.f:1.f;
            const auto official=surface(p,sign*ray.v,sign*ray.d,true,true);
            const auto local=glass ? S::glass_eval(ray.v,ray.d,entrance,eta,true):
                                     layer.eval(ray.v,ray.d);
            reference.add(ray,official.value,official.pdf);
            ours.add(ray,local.value,local.pdf);
            const V r{independent.uniform(),independent.uniform(),independent.uniform()};
            const S::Random random{r.z,r.x,r.y};
            const auto bs=glass ? S::glass_sample(ray.v,entrance,eta,random,true):layer.sample(ray.v,random);
            const auto pb=surface(p,sign*ray.v,r,true);
            const float proxy=pb.pdf>0.f && !glass ? surface(p,sign*ray.v,pb.next,true,true).pdf : pb.pdf;
            const float local_proxy=bs.pdf>0.f && !glass ? layer.eval(ray.v,bs.next).pdf:bs.pdf;
            local_hit.add(s,ray,local.value,local.pdf,bs.next,bs.value,bs.pdf,bs.pdf,local_proxy);
            official_hit.add(s,ray,official.value,official.pdf,sign*pb.next,pb.value,pb.pdf,proxy,proxy);
            value.add(local.value,official.value);
            pdf.add(local.pdf,official.pdf);
            if (i<32u)
                pairs<<s.tag<<','<<i<<','<<ray.v<<','<<ray.d<<','<<ray.q<<','
                     <<local.value<<','<<local.pdf<<','<<official.value<<','<<official.pdf<<'\n';
        }
        ours.write(rows,s.tag,"ours");
        reference.write(rows,s.tag,"pbrt");
        local_hit.write(result,s.tag,"ours",ours);
        official_hit.write(result,s.tag,"pbrt",reference);
        // Bare glass has an analytic PDF. The layered model uses separate
        // stochastic walk sequences, for which compare the integrals and SE.
        if (glass) std::cout<<"paired,"<<s.tag<<','<<value.rel()<<','<<pdf.rel()<<'\n';
    }
}

// Delta mass is discrete. The continuous PDF returned by LayeredBxDF::PDF
// includes a uniform component even for a specular stack. Keep both data
// series, and never integrate the delta as a narrow angular density.
struct BoundaryStats {
    Mean accepted,delta,delta_weight,delta_mass,sampled,projected,density,offaxis,offpdf;
    template<typename Sample,typename Eval>
    void add(const Sample &s,const Eval &f,const Eval &g) {
        const auto avg=[](V value){return (double(value.x)+value.y+value.z)/3.;};
        const double weight=s.pdf>0.f?avg(s.value)/s.pdf:0.;
        if (!std::isfinite(weight+avg(f.value)+avg(g.value)+f.pdf+g.pdf))
            throw std::runtime_error("nonfinite delta control");
        accepted.add(s.pdf>0.f);
        const bool discrete=s.pdf>0.f && s.delta;
        delta.add(discrete);
        delta_weight.add(discrete?weight:0.);
        delta_mass.add(discrete?s.pdf:0.);
        sampled.add(weight);
        projected.add(avg(f.value));
        density.add(f.pdf);
        offaxis.add(avg(g.value));
        offpdf.add(g.pdf);
    }
    void write(std::ofstream &out,const char *source) const {
        out<<source;
        for (const auto *v:{&accepted,&delta,&delta_weight,&delta_mass,&sampled,&projected,&density,&offaxis,&offpdf})
            out<<','<<v->average()<<','<<v->error();
        out<<'\n';
    }
};
void limits(const Fixture &gold,unsigned count,float eta) {
    if (eta!=1.f && eta!=1.05f && eta!=1.5f) throw std::runtime_error("expected eta=1,1.05 or 1.5");
    const float lo=std::nextafter(.001f,0.f),hi=std::nextafter(.001f,1.f);
    const std::array<float,6> top{0.f,.00001f,lo,.001f,hi,std::sqrt(.02f)};
    const std::array<float,6> base{-1.f,0.f,.00001f,lo,hi,std::sqrt(.002f)};
    std::ofstream out("boundary.csv");
    if (!out) throw std::runtime_error("failed to create boundary evidence");
    out<<std::setprecision(11)<<"eta,mode,angle,top,base,count,source,accept,accept_se,delta,delta_se,"
        "delta_energy,delta_energy_se,mass,mass_se,sample,sample_se,projected,projected_se,pdf,pdf_se,"
        "offaxis,offaxis_se,offpdf,offpdf_se\n";
    unsigned cells=0,failed=0;
    for (const bool radiance:{true,false}) for (float degrees:{0.f,45.f})
    for (float x:top) for (float b:base) {
        const bool metal=b>=0.f;
        Fixture p=gold;
        p.family=metal?Family::coated_metal:Family::plastic;
        p.reflectance={.6f,.6f,.6f};
        p.eta=eta;
        p.remap=false;
        p.x=p.y=x;
        p.base_x=p.base_y=std::max(0.f,b);
        const auto entry=axes(p,false),substrate=axes(p,true);
        const Layer model({entry,substrate,p.eta,metal,metal?p.n:p.reflectance,p.k,p.albedo,
                           p.thickness,p.g,p.depth,p.samples},radiance);
        const float a=degrees*S::pi/180.f;
        const V v{std::sin(a),0.f,std::cos(a)};
        const float radius=2.f*std::max(.001f,std::max(x,b));
        const direct::Set center{"peak",v,{-v.x,0.f,v.z},radius};
        const float off=a-.4f;
        const direct::Set side{"off",v,{-std::sin(off),0.f,std::cos(off)},.15f};
        direct::Draw rng;
        BoundaryStats observed,expected;
        const bool discrete=metal && substrate.smooth && (entry.smooth||eta==1.f);
        for (unsigned i=0;i<count;++i) {
            const V random{rng.uniform(),rng.uniform(),rng.uniform()};
            const auto d=rng.next(center).d,g=rng.next(side).d;
            const auto ours=model.sample(v,{random.z,random.x,random.y});
            const auto theirs=surface(p,v,random,radiance,false);
            observed.add(ours,model.eval(v,d),model.eval(v,g));
            expected.add(theirs,surface(p,v,d,radiance,true),surface(p,v,g,radiance,true));
            if (discrete && ((ours.pdf>0.f && !ours.delta) || (theirs.pdf>0.f && !theirs.delta)))
                ++failed;
        }
        auto fields=[&] {
            out<<eta<<','<<(radiance?"radiance":"importance")<<','<<degrees<<','<<x<<','<<b<<','<<count<<',';
        };
        fields(); observed.write(out,"ours");
        fields(); expected.write(out,"pbrt");
        ++cells;
    }
    std::cout<<"boundary,eta,"<<eta<<",cells,"<<cells<<",draws,"<<count*cells<<",bad_delta,"<<failed<<'\n';
    if (failed) throw std::runtime_error("discrete layer lost specular flag");
}

// Analytic on-axis conductor density. A normal view cancels the visible
// normal dot term with the reflection Jacobian, leaving D(h)/4. Use double
// precision input geometry to distinguish a pole error from a remap error.
void axis_probe(Fixture p) {
    p.family=Family::metal;
    p.remap=false;
    const V v{0.f,0.f,1.f};
    const double pi=std::acos(-1.);
    std::ofstream rows("axis.csv");
    if (!rows) throw std::runtime_error("failed to open axial evidence");
    rows<<std::setprecision(12)<<"alpha,angle_radian,analytic,ours,pbrt,host_wm_z,source_wm_z\n";
    for (const float a:{.001f,std::nextafter(.001f,1.f),std::sqrt(.002f),std::sqrt(.02f)}) {
        p.x=p.y=a;
        const auto axes=S::ggx(a,a);
        double exact=0.,observed=0.,upstream=0.,worst=0.,ref_worst=0.;
        for (unsigned i=0;i<=4096u;++i) {
            // Uniform area on the same disk as the threshold probe.
            const double r=2.*a*std::sqrt(double(i)/4096.);
            const double theta=std::atan(r),s=std::sin(theta/2.),c=std::cos(theta/2.);
            const double d=s*s/(double(a)*a)+c*c;
            const double truth=1./(4.*pi*a*a*d*d);
            const V wi{float(std::sin(theta)),0.f,float(std::cos(theta))};
            const auto host=S::metal_eval(v,wi,axes,p.n,p.k);
            const auto ref=surface(p,v,wi,true,true);
            exact+=truth;
            observed+=host.pdf;
            upstream+=ref.pdf;
            worst=std::max(worst,std::abs(host.pdf/truth-1.));
            ref_worst=std::max(ref_worst,std::abs(ref.pdf/truth-1.));
            const auto wm=unit(v+wi);
            rows<<a<<','<<theta<<','<<truth<<','<<host.pdf<<','<<ref.pdf<<','<<wm.z<<','<<c<<'\n';
        }
        std::cout<<"axis,"<<a<<','<<observed/exact<<','<<upstream/exact<<','<<worst<<','<<ref_worst<<'\n';
        if (worst>1.e-5) throw std::runtime_error("axial VNDF exceeded analytic tolerance");
    }
    const double attenuation=std::exp(-.01),ref=reference_attenuation(.01f);
    std::cout<<"attenuation,"<<attenuation<<','<<ref<<','<<std::pow(attenuation/ref,2.)<<'\n';
}
} // namespace

int main(int argc,char **argv) try {
    const bool direction_test=argc==9 && std::string(argv[8])=="--direct";
    const bool limit_test=argc==10 && std::string(argv[8])=="--limits";
    if ((!limit_test && !direction_test && argc!=8) || std::string(argv[1])!="--xyz3")
        throw std::runtime_error("usage: pbrt_layer_events_probe --xyz3 nmX nmY nmZ corpus gold|inner|checker|black|logo|glass trials [--direct|--limits eta]");
    const float nm[]{std::stof(argv[2]),std::stof(argv[3]),std::stof(argv[4])};
    for (float x:nm) if (!(x>=360.f && x<=830.f)) throw std::runtime_error("invalid wavelength");
    const auto root=std::filesystem::path(argv[5]);
    const std::string name=argv[6];
    const auto count=unsigned(std::stoul(argv[7]));
    if (count<256u || count>1048576u) throw std::runtime_error("trials outside test bounds");
    Fixture p{Family::plastic};
    p.remap=true;
    if (name=="gold") {
        const auto spd=root/"killeroos"/"spds";
        p.family=Family::coated_metal;
        p.n=layer_spd((spd/"Au.eta.spd").string().c_str(),nm);
        p.k=layer_spd((spd/"Au.k.spd").string().c_str(),nm);
        p.x=p.y=.02f;
        p.base_x=p.base_y=.002f;
    } else if (name=="glass" && direction_test) {
        p.family=Family::glass;
        p.x=p.y=.1f;
    } else if (name=="inner") {
        p.x=p.y=.025f;
        p.reflectance=layer_srgb({.2f,.3f,.7f},nm);
    } else if (name=="checker" || name=="black" || name=="logo") {
        p.eta=1.01f;
        p.x=p.y=name=="logo" ? .010408f:.005f;
        // Endpoint probes for 0 and 255 texels times the authored scale .8.
        const float r=name=="checker" ? .8f:name=="black" ? 0.f:.4f;
        p.reflectance={r,r,r};
    } else throw std::runtime_error("unknown control");
    std::cout<<std::setprecision(9)<<"model,"<<name<<",trials,"<<count<<",nm,"<<V{nm[0],nm[1],nm[2]}
             <<",alpha,"<<axes(p,false).x<<','<<axes(p,true).x<<",eta,"<<p.eta
             <<",n,"<<p.n<<",k,"<<p.k<<",reflectance,"<<p.reflectance<<'\n';
    if (limit_test) {
        if (name!="gold") throw std::runtime_error("limits require the gold optical table");
        axis_probe(p);
        limits(p,count,std::stof(argv[9]));
        return 0;
    }
    if (direction_test) {
        angular(p,count);
        return 0;
    }
    std::ofstream events("events.csv"),rows("summary.csv"),lobe("lobes.csv");
    if (!events || !rows || !lobe) throw std::runtime_error("failed to open evidence files");
    events<<std::setprecision(9)<<"angle,mode,stream,trial,index,part,op,support,radiance,"
          <<"vx,vy,vz,ax,ay,az,ref_x,ref_y,ref_z,x,y,z,ref_0,ref_1,ref_2,f0,f1,f2,ref_pdf,pdf,ref_eta,eta\n";
    rows<<std::setprecision(9)<<"angle,mode,metric,ours,pbrt,se_ours,se_pbrt\n";
    lobe<<std::setprecision(9)<<"angle,mode,deviation_deg,ours,pbrt\n";
    for (bool mode:{true,false}) for (float angle:{0.f,40.f,65.f})
        compare(p,count,angle,mode,events,rows,lobe);
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
