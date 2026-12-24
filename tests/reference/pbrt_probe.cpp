// Standalone numerical oracle for experiments. The product targets do not
// depend on PBRT. Build this probe separately against upstream pbrt_lib.
#include "pbrt_oracle.h"
#include <psycles/render/shaders/nodes/cloud.h>
#include <psycles/bridge/pbrt/scene_loader.h>
#include "../../src/bridge/pbrt/measured.h"
#include "pbrt_measured_cpu.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
struct Stats {
    std::vector<double> error;
    double bias{}, mse{}, mean{}, max_error{};
    void add(double actual,double expected) {
        if (!std::isfinite(actual) || !std::isfinite(expected)) { throw std::runtime_error("nonfinite observation"); }
        const double e=actual-expected;
        bias+=e;
        mean+=expected;
        mse+=e*e;
        max_error=std::max(max_error,std::abs(e));
        error.push_back(std::abs(e));
    }
    void print() {
        std::sort(error.begin(),error.end());
        if (error.empty()) { std::cout<<"{\"count\":0}"; return; }
        const double n=double(error.size());
        std::cout<<"{\"count\":"<<error.size()<<",\"oracle_mean\":"<<mean/n
                 <<",\"mean_delta\":"<<bias/n<<",\"rmse\":"<<std::sqrt(mse/n)
                 <<",\"p95_abs\":"<<error[std::size_t(.95*n)]<<",\"max_abs\":"<<max_error<<"}";
    }
};

void cloud(const char *path) {
    // Canonical unit-cube procedural cloud fixture, described by the official
    // clouds/clouds.pbrt. Unit sigma_s exposes the continuous density directly.
    psycles::adapter::pbrt::PbrtSceneSession session;
    auto result=session.load_pbrt_file(path);
    if (!result.ok || result.stats.media!=1) { throw std::runtime_error("failed to load cloud"); }
    const auto &grid=session.snapshot().geometries.begin()->second.volume_grids.at(0);
    if (grid.format==psycles::scene::VolumeGridFormat::procedural_cloud) {
        namespace field=psycles::render::shaders::cloud;
        if (grid.payload.size()!=field::parameter_count*sizeof(float)) {
            throw std::runtime_error("cloud parameters missing");
        }
        std::array<float,3> params{};
        std::memcpy(params.data(),grid.payload.data(),sizeof(params));
        const field::Host ops{};
        Stats interior;
        std::mt19937 rng(0x1937a53bu);
        // Reuse the exact off-grid points of the earlier 192^3 bake test.
        rng.discard(32768u*3u);
        auto random=[&](){return std::generate_canonical<float,24>(rng);};
        for (unsigned i=0;i<131072u;++i) {
            const float x=random(),y=random(),z=random();
            const float density=field::evaluate(ops,x,y,z,params[0],params[1],params[2]);
            interior.add(density,pbrt_oracle::density(x,y,z));
        }
        std::cout<<"{\"continuous\":";
        interior.print();
        std::cout<<"}\n";
        return;
    }
    unsigned dims[4];
    std::memcpy(dims,grid.payload.data(),sizeof(dims));
    const int n=int(dims[0]);
    if (grid.name!="density" || dims[1]!=dims[0] || dims[0]!=dims[2] || dims[3]!=1u || n<2) {
        throw std::runtime_error("expected a cubic scalar density field");
    }
    auto sample=[&](int x,int y,int z){
        float v;
        const std::size_t index=(std::size_t(z)*n+y)*n+x;
        std::memcpy(&v,grid.payload.data()+16u+index*sizeof(float),sizeof(v));
        return v;
    };
    auto trilinear=[&](float x,float y,float z) {
        auto grid_coord=[&](float t){return std::clamp(t*n-.5f,0.f,float(n-1));};
        const auto a=grid_coord(x),b=grid_coord(y),c=grid_coord(z);
        const auto x0=int(a),y0=int(b),z0=int(c);
        auto row=[&](int j,int k){return std::lerp(sample(x0,j,k),sample(std::min(n-1,x0+1),j,k),a-x0);};
        auto plane=[&](int k){return std::lerp(row(y0,k),row(std::min(n-1,y0+1),k),b-y0);};
        return std::lerp(plane(z0),plane(std::min(n-1,z0+1)),c-z0);
    };
    std::mt19937 rng(0x1937a53bu);
    auto random=[&](){return std::generate_canonical<float,24>(rng);};
    auto expected=[&](float x,float y,float z){
        return pbrt_oracle::density(x,y,z);
    };
    Stats centers,interior;
    for (unsigned i=0;i<32768u;++i) {
        const int x=int(random()*n),y=int(random()*n),z=int(random()*n);
        centers.add(sample(x,y,z),expected((x+.5f)/n,(y+.5f)/n,(z+.5f)/n));
    }
    for (unsigned i=0;i<131072u;++i) {
        const float x=random(),y=random(),z=random();
        interior.add(trilinear(x,y,z),expected(x,y,z));
    }
    std::cout<<"{\"resolution\":"<<n<<",\"centers\":";
    centers.print();
    std::cout<<",\"trilinear\":";
    interior.print();
    std::cout<<"}\n";
}

void measured(const char *path) {
    pbrt_oracle::load(path);
    constexpr float rad=3.14159265358979323846f/180.f;
    auto dir=[](float theta,float phi) {
        return pbrt_oracle::V{std::sin(theta)*std::cos(phi),std::sin(theta)*std::sin(phi),std::cos(theta)};
    };
    constexpr float pi=3.14159265358979323846f;
    const auto table=psycles::adapter::pbrt::detail::read_measured(path);
    using Table=psycles::test_support::ScalarMeasured;
    auto coord=[](float theta,float phi) {
        return Table::Point{std::sqrt(theta*(2.f/pi)),phi*(1.f/(2.f*pi))+.5f};
    };
    auto relative=[](float a,float b){return (a-b)/std::max(1.e-5f,std::abs(b));};
    Stats response,pdf,draws,sampled,draw_pdf,consistency,stable_consistency,oracle_consistency;
    Stats stable_response,stable_pdf,resolved_pdf,singular_pdf,singular_absolute,exact_symmetric;
    Stats resolved_response,singular_response;
    std::mt19937 rng(0x164a9u);
    auto uniform=[&](){return std::generate_canonical<float,24>(rng);};
    int disagree=0,rejected=0;
    for (float o : {0.f,10.f,25.f,40.f,55.f,70.f,80.f}) {
        const auto wo=dir(rad*o,0.f);
        const auto theta=std::acos(wo.z);
        const Table model({table},theta);
        const auto out=coord(theta,0.f);
        auto evaluate=[&](pbrt_oracle::V wi,bool use_atan2=false) {
            const auto m=pbrt_oracle::unit(wi+wo);
            const float angle=use_atan2 ? std::atan2(std::sqrt(m.x*m.x+m.y*m.y),m.z)
                                        : std::acos(std::clamp(m.z,0.f,1.f));
            auto u=coord(angle,std::atan2(m.y,m.x));
            u.y-=std::floor(u.y);
            return model.eval(u,out,std::sqrt(m.x*m.x+m.y*m.y),pbrt_oracle::dot(wo,m));
        };
        for (float i : {0.f,10.f,25.f,40.f,55.f,70.f,80.f}) {
            for (float phi : {0.f,45.f,90.f,135.f,170.f,177.f,179.f,180.f}) {
                const auto wi=dir(rad*i,rad*phi);
                const auto ref=pbrt_oracle::evaluate(wo,wi);
                const auto &f=ref.f;
                const auto a=evaluate(wi);
                response.add(relative(a.r/wi.z,f[0]),0);
                response.add(relative(a.g/wi.z,f[1]),0);
                response.add(relative(a.b/wi.z,f[2]),0);
                pdf.add(relative(a.pdf,ref.pdf),0);
                const auto s=evaluate(wi,true);
                stable_response.add(relative(s.r/wi.z,f[0]),0);
                stable_response.add(relative(s.g/wi.z,f[1]),0);
                stable_response.add(relative(s.b/wi.z,f[2]),0);
                stable_pdf.add(relative(s.pdf,ref.pdf),0);
                // Keep the full statistics above. This split identifies the
                // half-vector pole where acos(m.z) can round to zero even
                // though sin(phi=pi) leaves a sub-ulp nonzero y component.
                const auto m=pbrt_oracle::unit(wi+wo);
                const float xy=std::hypot(m.x,m.y);
                const bool polar=xy<.001f && xy>0.f;
                auto &pstat=polar ? singular_pdf:resolved_pdf;
                auto &fstat=polar ? singular_response:resolved_response;
                pstat.add(relative(s.pdf,ref.pdf),0);
                fstat.add(relative(s.r/wi.z,f[0]),0);
                fstat.add(relative(s.g/wi.z,f[1]),0);
                fstat.add(relative(s.b/wi.z,f[2]),0);
                if (polar) {
                    singular_absolute.add(s.pdf,ref.pdf);
                    const pbrt_oracle::V exact{-wo.x,-wo.y,wo.z};
                    const auto sym=evaluate(exact,true);
                    const auto oracle=pbrt_oracle::evaluate(wo,exact);
                    exact_symmetric.add(relative(sym.pdf,oracle.pdf),0);
                    std::cerr<<std::setprecision(9)<<"half-vector pole: view="<<o<<" xy="<<xy
                             <<" acos="<<a.pdf<<" atan2="<<s.pdf<<" pbrt="<<ref.pdf
                             <<" exact="<<sym.pdf<<" exact_pbrt="<<oracle.pdf<<'\n';
                }
            }
        }
        for (int i=0;i<4096;++i) {
            const float x=uniform(),y=uniform();
            const auto ref=pbrt_oracle::sample(wo,x,y);
            const auto d=model.draw({x,y});
            const float theta_m=d.normal.x*d.normal.x*(pi*.5f);
            const auto m=dir(theta_m,(2.f*d.normal.y-1.f)*pi);
            const float c=pbrt_oracle::dot(wo,m);
            const auto wi=2.f*c*m-wo;
            if (bool(ref)!=(wi.z>0.f)) {
                std::cerr<<std::setprecision(9)<<"sample disagreement: view="<<o<<" u="<<x<<','<<y
                         <<" wi.z="<<wi.z<<" PBRT wi.z="<<(ref?ref->wi.z:0.f)<<'\n';
                ++disagree;
                continue;
            }
            if (!ref) { ++rejected; continue; }
            draws.add(pbrt_oracle::length(ref->wi-wi),0);
            const auto a=model.sampled(d,out,std::sin(theta_m),c);
            sampled.add(relative(a.r/wi.z,ref->f[0]),0);
            sampled.add(relative(a.g/wi.z,ref->f[1]),0);
            sampled.add(relative(a.b/wi.z,ref->f[2]),0);
            draw_pdf.add(relative(a.pdf,ref->pdf),0);
            const auto e=evaluate(wi);
            consistency.add(relative(e.pdf,a.pdf),0);
            stable_consistency.add(relative(evaluate(wi,true).pdf,a.pdf),0);
            oracle_consistency.add(relative(pbrt_oracle::evaluate(wo,ref->wi).pdf,ref->pdf),0);
        }
    }
    std::cout<<"{\"words\":"<<table.size()<<",\"rejected\":"<<rejected<<",\"validity_disagreements\":"<<disagree;
    std::cout<<",\"eval_relative\":"; response.print();
    std::cout<<",\"pdf_relative\":"; pdf.print();
    std::cout<<",\"eval_atan2_relative\":"; stable_response.print();
    std::cout<<",\"pdf_atan2_relative\":"; stable_pdf.print();
    std::cout<<",\"eval_away_from_pole_relative\":"; resolved_response.print();
    std::cout<<",\"pdf_away_from_pole_relative\":"; resolved_pdf.print();
    std::cout<<",\"eval_near_pole_relative\":"; singular_response.print();
    std::cout<<",\"pdf_near_pole_relative\":"; singular_pdf.print();
    std::cout<<",\"pdf_near_pole_absolute\":"; singular_absolute.print();
    std::cout<<",\"pdf_exact_mirror_relative\":"; exact_symmetric.print();
    std::cout<<",\"direction_distance\":"; draws.print();
    std::cout<<",\"sample_relative\":"; sampled.print();
    std::cout<<",\"draw_pdf_relative\":"; draw_pdf.print();
    std::cout<<",\"sample_vs_eval_pdf_relative\":"; consistency.print();
    std::cout<<",\"sample_vs_eval_atan2_pdf_relative\":"; stable_consistency.print();
    std::cout<<",\"upstream_sample_vs_eval_pdf_relative\":"; oracle_consistency.print();
    std::cout<<"}\n";
}
} // namespace

int main(int argc,char **argv) try {
    if (argc!=3) { throw std::runtime_error("usage: pbrt_probe cloud <entry> | measured <file.bsdf>"); }
    std::cout<<std::setprecision(10);
    if (std::string(argv[1])=="cloud") { cloud(argv[2]); }
    else if (std::string(argv[1])=="measured") { measured(argv[2]); }
    else { throw std::runtime_error("unknown probe"); }
    return 0;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
