// SPDX-License-Identifier: Apache-2.0
// XYZ3 and four-wavelength material transport through the production SVM dispatcher.
#include "cycles_svm_bsdf.h"
#include "cycles_svm_scattering.h"
#include "cycles_svm_surface_shader.h"
#include <psycles/luisa/cycles_path_state.h>
#include <psycles/compiler/cycles_svm_node_types.h>
#include <bit>
#include <fstream>
#include <iomanip>
#include "path_tracer_bsdf_tables.h"
#include <psycles/compiler/scattering_options.h>
#include <psycles/sampling/layered_surface.h>
#include "luisa_cycles_svm_test_kernel_globals.h"
#include "reference/pbrt_scalar_ops.h"
#include "reference/pbrt_layer_directions.h"
#include <psycles/contract/optical_table.h>
#include <psycles/contract/measured_brdf.h>
#include <psycles/luisa/cycles_bsdf_tables.h>
#include <psycles/luisa/spectrum.h>
#include <psycles/sampling/fiber_scattering.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace luisa::compute;
namespace backend=psycles::luisa_backend;
namespace svm=backend::cycles_svm;
namespace shader=svm::detail;
namespace tag=backend::cycles_closure;
namespace optical=psycles::contract::optical_table;
using S=psycles::sampling::SurfaceScattering<pbrt_oracle::ScalarOps>;
using Fiber=psycles::sampling::FiberScattering<pbrt_oracle::ScalarOps>;
using Layer=psycles::sampling::LayeredSurface<pbrt_oracle::ScalarOps>;
using V=pbrt_oracle::V;
constexpr unsigned glass=tag::type_scattering_dielectric;
constexpr unsigned metal=tag::type_scattering_conductor;
constexpr unsigned hair=tag::type_scattering_fiber;
constexpr unsigned diffuse=tag::type_scattering_diffuse_transmission;
constexpr unsigned painted=tag::type_scattering_coated_diffuse;
constexpr unsigned plated=tag::type_scattering_coated_conductor;
constexpr unsigned types[]{glass,metal,hair,diffuse,painted,plated};
constexpr auto mask=(1ull<<glass)|(1ull<<metal)|(1ull<<hair)|(1ull<<diffuse)|
                    (1ull<<painted)|(1ull<<plated);
constexpr unsigned n=512,count=std::size(types)*n,stride=8;

class Globals final : public psycles::test_support::DefaultCyclesSvmKernelGlobals {
    const BufferFloat &tables;
    const backend::SpectrumInstance &spec;
public:
    Globals(const BufferFloat &t,const backend::SpectrumInstance &s):tables(t),spec(s) {}
    Float cycles_bsdf_data(Expr<unsigned> i) const noexcept override {
        return tables.read(i-backend::cycles45_tables::total_size);
    }
    const backend::SpectrumInstance *spectrum() const noexcept override { return &spec; }
    bool has_dispersive_materials() const noexcept override { return true; }
    bool xyz3_rough_dispersion() const noexcept override { return true; }
};
struct Error {
    double diff{},energy{};
    void add(double lhs,double rhs) {
        if (!std::isfinite(lhs+rhs)) { throw std::runtime_error("nonfinite packet"); }
        diff+=(lhs-rhs)*(lhs-rhs); energy+=rhs*rhs;
    }
    double relative() const { return std::sqrt(diff/std::max(energy,1.e-16)); }
};
std::vector<float> table(bool invert=false) {
    optical::Curves c;
    c.invert=invert;
    c.interface_eta={360,1.71f,515,1.55f,680,1.46f,830,1.44f};
    return c.pack();
}
std::vector<float> conductor() {
    optical::Curves c;
    c.metal_eta={360,.22f,525,.32f,620,.85f,830,1.12f};
    c.metal_k={360,3.32f,525,3.02f,620,2.8f,830,2.61f};
    return c.pack();
}

// Five incident azimuths, two zeniths and two wavelengths. The two
// sampling distributions are uniform, so the directional density has
// a closed form. The response changes with phi_o and wavelength.
std::vector<float> measured_record() {
    namespace m=psycles::contract::measured_brdf;
    std::vector<float> data(m::header_size,2.f);
    const auto mark=[&](m::Header which){data[which]=float(data.size());};
    mark(m::angles);
    data.insert(data.end(),{0.f,.5f*S::pi,-S::pi,-.5f*S::pi,0.f,.5f*S::pi,S::pi});
    for (auto which:{m::ndf,m::sigma}) {
        mark(which);
        data.insert(data.end(),4,1.f);
    }
    for (auto which:{m::visible,m::luminance}) {
        mark(which);
        for (unsigned i=0;i<10;++i) {
            data.insert(data.end(),{1,1,1,1,0,1,0,1,0,1});
        }
    }
    constexpr float value[]{.2f,.4f,.8f,.6f,.2f};
    auto spectra=[&](std::initializer_list<float> waves) {
        for (auto c:value) {
            for (unsigned z=0;z<2;++z) {
                for (auto w:waves) { data.insert(data.end(),4,c*(.5f+(w-360.f)/940.f)); }
            }
        }
    };
    mark(m::colors);
    spectra({610,550,460});
    data.insert(data.end(),{2,360,830});
    spectra({360,830});
    data[m::length]=float(data.size());
    if (!m::valid_table(data) || !m::requires_frame(data)) {
        throw std::runtime_error("invalid directional fixture");
    }
    return data;
}

bool measured(Device &device,bool xyz) {
    using Kind=psycles::contract::SpectrumKind;
    auto stream=device.create_stream();
    backend::SpectrumTableCache cache(device,stream);
    const auto spec=cache.get_or_create({.kind=xyz ? Kind::xyz3:Kind::hero_4},&stream);
    const auto table_data=measured_record();
    constexpr auto measured_mask=1ull<<tag::type_measured;
    Kernel1D kernel=[&](BufferFloat data,BufferFloat4 out) {
        const auto i=dispatch_x();
        const auto swl=spec->sample_wavelengths(.43f);
        const auto normal=make_float3(0.f,0.f,1.f);
        const auto axis=select(make_float3(.96f,0.f,-.28f),make_float3(0.f,1.f,0.f),i>=2u);
        const auto tilted=make_float3(.28f,0.f,.96f);
        const auto identity=make_float4x4(1.f);
        svm::ClosurePool pool{1u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        svm::ShaderData sd{make_float3(0.f),normal,normal,make_float3(.6f,0.f,.8f),
            svm::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,axis,make_float3(0.f,1.f,0.f),identity,identity,0u,&pool};
        $if((i&1u)!=0u) { sd.flag|=svm::shader_data_backfacing; };
        const auto a=pool.allocate(tag::type_measured,make_float3(1.f));
        pool.set_normal(a.index,tilted);
        pool.set_sample_weight(a.index,1.f);
        pool.set_measured(a.index,0u,axis);
        Globals kg(data,*spec);
        const auto wi=make_float3(-.8f,0.f,.6f);
        const auto eval=[&](Float3 direction,backend::BsdfTransport mode) {
            return shader::bsdf_eval_spectral(kg,sd,a.index,direction,*spec,swl,measured_mask,mode);
        };
        const auto r=eval(wi,backend::physical_radiance),t=eval(wi,backend::adjoint_importance);
        const auto invalid=eval(normalize(make_float3(1.f,0.f,-.1f)),backend::adjoint_importance);
        const auto drawn=shader::bsdf_sample_spectral(kg,sd,a.index,make_float3(.3f,.2f,.1f),*spec,
                                                       swl,measured_mask,backend::physical_radiance);
        const auto e=eval(drawn.wo,backend::physical_radiance);
        out.write(6u*i,r.value.chunk_at(0));
        out.write(6u*i+1u,t.value.chunk_at(0));
        out.write(6u*i+2u,swl.lambdas.chunk_at(0));
        out.write(6u*i+3u,make_float4(r.pdf,t.pdf,invalid.pdf,invalid.value.hero()));
        out.write(6u*i+4u,make_float4(drawn.pdf,e.pdf,drawn.value.hero(),e.value.hero()));
        out.write(6u*i+5u,make_float4(drawn.wo,select(0.f,1.f,drawn.terminated_secondary)));
    };
    auto fn=device.compile(kernel,ShaderOption{.enable_cache=false,.enable_fast_math=true});
    auto data=device.create_buffer<float>(table_data.size());
    auto out=device.create_buffer<luisa::float4>(24);
    std::array<luisa::float4,24> values;
    stream<<data.copy_from(table_data.data())<<fn(data,out).dispatch(4)
          <<out.copy_to(values.data())<<synchronize();
    Error response,adjoint,density,consistency;
    const V ns{.28f,0,.96f},view{.6f,0,.8f},next{-.8f,0,.6f};
    using namespace pbrt_oracle;
    const auto h=unit(view+next);
    const auto a=std::acos(dot(ns,h));
    const auto pdf=1./(4*dot(view,h)*2*S::pi*S::pi*std::sqrt(2*a/S::pi)*std::sin(a));
    const auto ratio=(dot(ns,view)*next.z)/(view.z*dot(ns,next));
    const float brightness[]{.8f,.2f,.4f,.4f};
    for (unsigned i=0;i<4;++i) {
        const auto *v=values.data()+6*i;
        for (unsigned l=0;l<spec->dimension();++l) {
            const float f=.25f*brightness[i]*(.5f+(v[2][l]-360.f)/940.f);
            response.add(v[0][l],f);
            adjoint.add(v[1][l],f*ratio);
        }
        density.add(v[3].x,pdf);
        density.add(v[3].y,pdf);
        if (v[3].z!=0 || v[3].w!=0 || !(v[4].x>0) || v[5].w!=0) { return false; }
        consistency.add(v[4].x,v[4].y);
        consistency.add(v[4].z,v[4].w);
    }
    std::cout<<(xyz ? "xyz3,":"hero4,")<<"measured frame,adjoint,pdf,draw_eval: "<<response.relative()<<','
             <<adjoint.relative()<<','<<density.relative()<<','<<consistency.relative()<<'\n';
    return response.relative()<.0001 && adjoint.relative()<.0001 && density.relative()<.0001 &&
           consistency.relative()<.0001;
}

bool run(Device &device,bool radiance,bool xyz) {
    auto stream=device.create_stream();
    backend::SpectrumTableCache cache(device,stream);
    using Kind=psycles::contract::SpectrumKind;
    const auto spec=cache.get_or_create({.kind=xyz ? Kind::xyz3:Kind::hero_4},&stream);
    const unsigned lanes=spec->dimension();
    const auto glass_table=table(),metal_table=conductor();
    auto tables=glass_table;
    const auto metal_handle=unsigned(tables.size()+1);
    tables.insert(tables.end(),metal_table.begin(),metal_table.end());
    const auto inverse_handle=unsigned(tables.size()+1);
    const auto inverse=table(true);
    tables.insert(tables.end(),inverse.begin(),inverse.end());
    std::mt19937 rng(997140);
    auto u=[&] { return (float(rng()>>9)+.5f)*0x1p-23f; };
    std::vector<luisa::float4> values(count*stride),randoms(count);
    for (auto &v:randoms) { v={u(),u(),u(),u()}; }
    const auto mode=radiance ? backend::physical_radiance:backend::adjoint_importance;
    Kernel1D kernel=[&](BufferFloat data,BufferFloat4 input,BufferFloat4 out) {
        const UInt i=dispatch_x(),k=i/n;
        const auto base=select(select(hair,diffuse,k==3u),select(glass,metal,k==1u),k<2u);
        const auto type=select(base,select(painted,plated,k==5u),k>=4u);
        // Cover both sides of both MediumInterface orientations. The
        // imported reciprocal flag and the geometric backface XOR.
        const auto glass_offset=xyz ? select(1u,inverse_handle,(i&2u)!=0u):UInt{1u};
        const auto offset=select(select(0u,glass_offset,k==0u),metal_handle,(k==1u)|(k==5u));
        const Float4 random=input.read(i);
        const auto wavelengths=spec->sample_wavelengths(random.w);
        const auto normal=make_float3(0.f,0.f,1.f),tangent=make_float3(1.f,0.f,0.f);
        const auto identity=make_float4x4(1.f);
        svm::ClosurePool pool{2u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        svm::ShaderData sd{make_float3(0.f),normal,normal,make_float3(.6f,0.f,.8f),
            svm::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,tangent,make_float3(0.f,1.f,0.f),identity,identity,0u,&pool};
        if (xyz) {
            $if((k==0u)&((i&1u)!=0u)) { sd.flag|=svm::shader_data_backfacing; };
        }
        const auto a=pool.allocate(type,make_float3(1.f));
        const auto valid=pool.allocate_extra(a,1u);
        $if(valid) {
            const auto primary=make_float3(.77f,.26f,.08f),secondary=make_float3(.11f,.3f,.74f);
            pool.set_normal(a.index,normal);
            pool.set_sample_weight(a.index,1.f);
            // Unit-index, smooth top. Its Fresnel probability is zero, so
            // terminal substrate weights can be checked for every lane.
            const Bool coated=k>=4u;
            pool.set_scattering(a.index,{tangent,select(.23f,0.f,coated),select(.32f,0.f,coated),
                select(1.5f,1.f,coated),2.f,primary,secondary,
                make_float3(0.f),.1f,0.f,.1f,.1f,8u,1u,offset,false});
            Globals kg(data,*spec);
            const auto s=shader::bsdf_sample_spectral(kg,sd,a.index,random.xyz(),
                                                       *spec,wavelengths,mask,mode);
            const auto e=shader::bsdf_eval_spectral(kg,sd,a.index,s.wo,*spec,wavelengths,mask,mode);
            const auto decoded=spec->decode_scale_invariant_eval(primary,wavelengths);
            const auto r=spec->decode_reflectance_eval(primary,wavelengths);
            const auto t=spec->decode_reflectance_eval(secondary,wavelengths);
            out.write(i*stride,s.value.chunk_at(0));
            out.write(i*stride+1u,make_float4(s.wo,s.pdf));
            out.write(i*stride+2u,e.value.chunk_at(0));
            out.write(i*stride+3u,make_float4(e.pdf,s.eta,select(0.f,1.f,s.terminated_secondary),0.f));
            out.write(i*stride+4u,e.lane_pdf->chunk_at(0));
            out.write(i*stride+5u,wavelengths.lambdas.chunk_at(0));
            out.write(i*stride+6u,select(r.chunk_at(0),decoded.chunk_at(0),type==hair));
            out.write(i*stride+7u,t.chunk_at(0));
        };
    };
    auto fn=device.compile(kernel,ShaderOption{.enable_cache=false,.enable_fast_math=true});
    auto data=device.create_buffer<float>(tables.size());
    auto input=device.create_buffer<luisa::float4>(count);
    auto out=device.create_buffer<luisa::float4>(values.size());
    stream<<data.copy_from(tables.data())<<input.copy_from(randoms.data())
          <<fn(data,input,out).dispatch(count)<<out.copy_to(values.data())<<synchronize();
    bool ok=true;
    const V v{.6f,0,.8f};
    const auto axes=S::ggx(.23f,.32f);
    for (unsigned k=0;k<std::size(types);++k) {
        const auto type=types[k];
        Error direction,energy,density,eval,lane_pdf;
        unsigned disagreement=0,accepted=0;
        for (unsigned j=0;j<n;++j) {
            const auto i=k*n+j;
            const auto *a=values.data()+i*stride;
            const S::Random r{randoms[i].z,randoms[i].x,randoms[i].y};
            const V next{a[1].x,a[1].y,a[1].z};
            const auto lookup=[&](const auto &record,optical::Header h,unsigned lane){
                return optical::sample(optical::HostTable{record},unsigned(record[h]),a[5][lane]);
            };
            const auto lane_eta=[&](unsigned lane) {
                const auto eta=lookup(glass_table,optical::eta,lane);
                const auto flip=xyz && (((j&1)!=0)!=((j&2)!=0));
                return flip ? 1.f/eta:eta;
            };
            Fiber::LobeWeights mass{};
            float maximum_r=0,maximum_t=0;
            for (unsigned l=0;l<lanes;++l) {
                if (type==hair) {
                    Fiber(v,.2f,1.5f,pbrt_oracle::ScalarOps::rgb(a[6][l]),.23f,.32f,2.f)
                        .accumulate_lobes(mass,1);
                }
                maximum_r=std::max(maximum_r,std::clamp(a[6][l],0.f,1.f));
                maximum_t=std::max(maximum_t,std::clamp(a[7][l],0.f,1.f));
            }
            if ((a[3].z>0)!=(type==glass)) { ++disagreement; }
            for (unsigned l=0;l<lanes;++l) {
                S::Sample sample{},direct{};
                if (type==glass) {
                    sample=S::glass_sample(v,axes,lane_eta(0),r,radiance);
                    direct=S::glass_eval(v,next,axes,lane_eta(l),radiance);
                } else if (type==metal) {
                    const auto eta=pbrt_oracle::ScalarOps::rgb(lookup(metal_table,optical::conductor_eta,l));
                    const auto ext=pbrt_oracle::ScalarOps::rgb(lookup(metal_table,optical::conductor_k,l));
                    sample=S::metal_sample(v,axes,eta,ext,r);
                    direct=S::metal_eval(v,next,axes,eta,ext);
                } else if (type==painted || type==plated) {
                    const bool conductor=type==plated;
                    V primary{std::clamp(a[6][l],0.f,1.f),maximum_r,maximum_r};
                    V secondary{};
                    if (conductor) {
                        primary=pbrt_oracle::ScalarOps::rgb(lookup(metal_table,optical::conductor_eta,l));
                        secondary=pbrt_oracle::ScalarOps::rgb(lookup(metal_table,optical::conductor_k,l));
                    }
                    const Layer layer({S::ggx(0,0),S::ggx(.1f,.1f),1.f,conductor,primary,secondary,
                                       {},.1f,0.f,8u,1u},radiance);
                    sample=layer.sample(v,r);
                    direct=layer.eval(v,next);
                } else if (type==diffuse) {
                    const V reflect{std::clamp(a[6][l],0.f,1.f),maximum_r,maximum_r};
                    const V transmit{std::clamp(a[7][l],0.f,1.f),maximum_t,maximum_t};
                    sample=S::diffuse_sample(v,reflect,transmit,r);
                    direct=S::diffuse_eval(v,next,reflect,transmit);
                } else {
                    Fiber model(v,.2f,1.5f,pbrt_oracle::ScalarOps::rgb(a[6][l]),.23f,.32f,2.f);
                    model.set_lobe_weights(mass);
                    sample=model.sample(r);
                    direct=model.eval(next);
                }
                if (!(sample.pdf>0 && a[1].w>0)) {
                    if ((sample.pdf>0)!=(a[1].w>0)) { ++disagreement; }
                    continue;
                }
                if (l==0) {
                    ++accepted;
                    direction.add(next.x,sample.next.x); direction.add(next.y,sample.next.y);
                    direction.add(next.z,sample.next.z); direction.add(a[3].y,sample.eta);
                    density.add(a[1].w,sample.pdf); density.add(a[3].x,direct.pdf);
                }
                energy.add(a[0][l]/a[1].w,sample.value.x/sample.pdf);
                eval.add(a[2][l],direct.value.x);
                lane_pdf.add(a[4][l],direct.pdf);
            }
        }
        std::cout<<(xyz ? "xyz3,":"hero4,")<<(radiance ? "radiance":"importance")<<','<<type<<','<<accepted<<','
                 <<disagreement<<','<<direction.relative()<<','<<energy.relative()<<','
                 <<density.relative()<<','<<eval.relative()<<','<<lane_pdf.relative()<<'\n';
        ok &= accepted>n/2 && !disagreement && direction.relative()<.002 && energy.relative()<.003 &&
              density.relative()<.003 && eval.relative()<.003 && lane_pdf.relative()<.003;
    }
    return ok;
}
// Unclipped shading-frame Lambertian, including directions below Ng.
// Check the active SVM transport modes and the complete mixture PDFs.
bool frame_diffuse_check(Device &device) {
    constexpr unsigned size=4096,rows=6;
    constexpr auto model=tag::type_frame_diffuse;
    constexpr auto cmask=(1ull<<model)|(1ull<<tag::type_diffuse);
    auto stream=device.create_stream();
    backend::SpectrumTableCache cache(device,stream);
    const auto spec=cache.get_or_create({.kind=psycles::contract::SpectrumKind::xyz3},&stream);
    Kernel1D kernel=[&](BufferFloat lut,BufferFloat4 variates,BufferFloat4 out) {
        const auto i=dispatch_x();
        Globals kg(lut,*spec);
        const auto w=spec->sample_wavelengths(.31f);
        const auto ng=make_float3(0.f,0.f,1.f);
        const auto t=make_float3(1.f,0.f,0.f);
        const auto b=make_float3(0.f,1.f,0.f);
        const auto I=make_float4x4(1.f);
        const auto q=variates.read(i);
        const Float z=q.w;
        const Float3 frame=make_float3(sqrt(1.f-z*z),0.f,z);
        svm::ClosurePool f{2u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        svm::ClosurePool r{2u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        const auto add_pair=[&](svm::ClosurePool &pool,Float3 n) {
            auto add=[&](unsigned type,Float3 normal,float weight) {
                const auto a=pool.allocate(type,make_float3(weight));
                pool.set_normal(a.index,normal);
                pool.set_sample_weight(a.index,weight);
            };
            add(model,frame,.25f);
            add(tag::type_diffuse,n,.75f);
        };
        add_pair(f,ng);
        svm::ShaderData sd{make_float3(0.f),ng,ng,ng,svm::primitive_triangle,
            0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,0.f,0.f,0.f,0.f,t,b,I,I,0u,&f};
        sd.spectrum=&*spec;
        sd.wavelengths.emplace(w);
        const auto s=shader::bsdf_sample_spectral(kg,sd,0u,q.xyz(),*spec,w,cmask,backend::physical_radiance);
        const auto wo=s.wo;
        const auto revng=select(ng,-ng,wo.z<0.f);
        add_pair(r,revng);
        svm::ShaderData reverse{make_float3(0.f),revng,revng,wo,svm::primitive_triangle,
            0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,0.f,0.f,0.f,0.f,t,b,I,I,0u,&r};
        reverse.spectrum=&*spec;
        reverse.wavelengths.emplace(w);
        const auto sample_again=shader::bsdf_sample_spectral(kg,sd,0u,q.xyz(),*spec,w,cmask,backend::adjoint_importance);
        const auto eval=shader::bsdf_eval_spectral(kg,sd,0u,wo,*spec,w,cmask,backend::physical_radiance);
        const auto rev=shader::bsdf_eval_spectral(kg,reverse,0u,ng,*spec,w,cmask,backend::adjoint_importance);
        const auto fwd=shader::bsdf_eval_spectral(kg,sd,0u,wo,*spec,w,cmask,backend::adjoint_importance);
        const auto back=shader::bsdf_eval_spectral(kg,reverse,0u,ng,*spec,w,cmask,backend::physical_radiance);
        const auto invalid=shader::bsdf_eval_spectral(kg,sd,0u,-wo,*spec,w,cmask,backend::physical_radiance);
        const auto legacy=shader::bsdf_eval_spectral(kg,sd,1u,wo,*spec,w,cmask,backend::cycles_radiance);
        const auto pp=shader::surface_shader_bsdf_pdf_pair(kg,sd,reverse,cmask);
        UInt sides=0u;
        const auto nee=shader::surface_shader_bsdf_eval(kg,sd,wo,svm::shader_use_mis,
                                                       cmask,backend::physical_radiance,&sides);
        const auto expected_label=tag::label_reflect|tag::label_diffuse;
        out.write(i*rows,make_float4(wo,s.pdf));
        out.write(i*rows+1u,make_float4(s.value.hero(),eval.value.hero(),eval.pdf,sample_again.pdf));
        out.write(i*rows+2u,make_float4(rev.value.hero(),fwd.value.hero(),back.value.hero(),sample_again.value.hero()));
        out.write(i*rows+3u,make_float4(pp.forward,pp.reverse,nee.pdf,legacy.pdf));
        out.write(i*rows+4u,make_float4(invalid.pdf,invalid.value.hero(),legacy.value.hero(),rev.pdf));
        out.write(i*rows+5u,make_float4(select(0.f,1.f,sides==tag::label_reflect),
            select(0.f,1.f,(s.label==expected_label)&(sample_again.label==expected_label)),
            length(wo-sample_again.wo),(*nee.spectral_sum).hero()));
    };
    auto program=device.compile(kernel,ShaderOption{.enable_cache=false,.enable_fast_math=true});
    std::vector<luisa::float4> result(size*rows),variates(size);
    std::mt19937 gen(124101u);
    const auto u=[&] { return (float(gen()>>9u)+.5f)*(1.f/8388608.f); };
    constexpr float cosine[]{1.f,.8f,.5f,.26f,.09f};
    for (unsigned i=0;i<size;++i) variates[i]={u(),u(),u(),cosine[i%std::size(cosine)]};
    auto lut=device.create_buffer<float>(1);
    auto in=device.create_buffer<luisa::float4>(size);
    auto output=device.create_buffer<luisa::float4>(result.size());
    stream<<in.copy_from(variates.data())<<program(lut,in,output).dispatch(size)
          <<output.copy_to(result.data())<<synchronize();
    unsigned below=0;
    double worst=0.;
    for (unsigned i=0;i<size;++i) {
        const auto *v=result.data()+i*rows;
        const auto omega=v[0];
        constexpr double invpi=.31830988618379067;
        const double wi_n=variates[i].w,wi_g=1.;
        const double wo_n=omega.x*std::sqrt(1.-wi_n*wi_n)+omega.z*wi_n,wo_g=std::abs(omega.z);
        const bool cross=omega.z<0.f;
        if (cross) ++below;
        const auto check=[&](double x,double y,const char *name) {
            const double relative=std::abs(x-y)/std::max(.1,std::abs(y));
            worst=std::max(worst,relative);
            if (!(relative<4.e-5))
                throw std::runtime_error(std::string(name)+" sample "+std::to_string(i)+" expected "+
                                         std::to_string(y)+" actual "+std::to_string(x));
        };
        if (!(wo_n>0. && wo_g>0.)) throw std::runtime_error("unsupported direction in shading-frame sample");
        for (double x:{omega.w,v[1].x,v[1].y,v[1].z,v[1].w}) check(x,invpi*wo_n,"forward value/PDF");
        check(v[2].x,invpi*wo_n*wi_g/wo_g,"reverse importance");
        check(v[2].y,invpi*wi_n*wo_g/wi_g,"forward importance");
        check(v[2].z,invpi*wi_n,"reverse radiance");
        check(v[2].w,v[2].y,"importance sample/eval");
        const auto f=invpi*(.25*wo_n+.75*(cross ? 0.:wo_g));
        const auto r=invpi*(.25*wi_n+.75*(cross ? 0.:wi_g));
        check(v[3].x,f,"forward mixture PDF");check(v[3].y,r,"reverse mixture PDF");
        check(v[3].z,f,"NEE mixture PDF");check(v[3].w,invpi*(cross ? 0.:wo_g),"legacy PDF");
        check(v[4].x,0.,"opposite PDF");check(v[4].y,0.,"opposite value");
        check(v[4].z,v[3].w,"legacy diffuse value");check(v[4].w,invpi*wi_n,"reverse PDF");
        check(v[5].x,1.,"NEE reflection side");check(v[5].y,1.,"sample labels");
        check(v[5].z,0.,"importance sample direction");check(v[5].w,f,"NEE mixture value");
    }
    if (below<600) throw std::runtime_error("insufficient support below Ng");
    std::cout<<"XYZ3 frame diffuse passed "<<size<<" samples, below Ng="<<below
             <<", maximum scaled residual="<<worst<<'\n';
    return true;
}

// Exercise the actual SVM scattering packet with literal GGX axes. The
// instruction receives the persistent path bit after a non-delta bounce.
bool regularized_packet(Device &device) {
    namespace path=backend::cycles_path_state;
    constexpr auto history=path::flag_uncorrelated_footprint;
    struct Check {
        unsigned type,flags,enable;
        luisa::float4 input,expected;
        bool has_eval;
    };
    const Check tests[]{
        {glass,0u,1u,{0,0,0,0},{0,0,0,0},false},
        {glass,path::flag_singular,1u,{0,0,0,0},{0,0,0,0},false},
        {glass,history,0u,{0,0,0,0},{0,0,0,0},false},
        {glass,history,1u,{0,0,0,0},{.1f,.1f,0,0},true},
        {glass,history|path::flag_singular,1u,{.08f,.27f,0,0},{.16f,.3f,0,0},true},
        {metal,history|path::flag_transparent,1u,{.06f,.71f,0,0},{.12f,.71f,0,0},true},
        {metal,history,1u,{.2999f,.3001f,0,0},{.3f,.3001f,0,0},true},
        {painted,history,1u,{.01f,.91f,0,0},{.1f,.91f,0,0},true},
        {plated,history,1u,{.05f,.11f,.149f,.15f},{.1f,.22f,.298f,.3f},true},
        {plated,history,0u,{.05f,.11f,.149f,.15f},{.05f,.11f,.149f,.15f},true},
    };
    constexpr unsigned size=std::size(tests), words=23u;
    std::array<unsigned,size*words> code{};
    for (unsigned i=0;i<size;++i) {
        auto &t=tests[i];
        auto *p=code.data()+words*i;
        p[0]=t.type; p[1]=t.flags;
        for (unsigned j=0;j<3u;++j) { p[2+j]=std::bit_cast<unsigned>(.8f); p[5+j]=std::bit_cast<unsigned>(2.f); }
        for (unsigned j=0;j<4u;++j) p[11+j]=std::bit_cast<unsigned>(t.input[j]);
        p[15]=std::bit_cast<unsigned>(1.5f);
        p[16]=std::bit_cast<unsigned>(.01f);
        p[19]=8u; p[20]=1u;
        p[22]=0xffffu|(t.enable<<24u);
    }
    auto stream=device.create_stream();
    backend::SpectrumTableCache cache(device,stream);
    const auto spec=cache.get_or_create({.kind=psycles::contract::SpectrumKind::xyz3},&stream);
    Kernel1D kernel=[&](BufferUInt source,BufferFloat lut,BufferFloat4 out) {
        const UInt i=dispatch_x();
        UInt offset=i*words+2u;
        const auto type=source.read(i*words),flags=source.read(i*words+1u);
        const auto normal=make_float3(0.f,0.f,1.f),tangent=make_float3(1.f,0.f,0.f);
        const auto identity=make_float4x4(1.f);
        svm::ClosurePool pool{2u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        svm::ShaderData sd{make_float3(0.f),normal,normal,make_float3(.6f,0.f,.8f),
            svm::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,tangent,make_float3(0.f,1.f,0.f),identity,identity,0u,&pool};
        shader::Cursor reader{source,offset};
        shader::Stack stack{SVM_STACK_SIZE,3u};
        shader::node_scattering(reader,stack,type,make_float3(1.f),1.f,sd,flags);
        const auto p=pool.scattering(0u);
        out.write(i*2u,make_float4(p.alpha_u,p.alpha_v,p.base_u,p.base_v));
        const Bool eval=(sd.flag&svm::shader_data_bsdf_has_eval)!=0u;
        Float sample_pdf=0.f,eval_pdf=0.f;
        $if(eval & ((type==glass)|(type==metal))) {
            constexpr auto models=(1ull<<glass)|(1ull<<metal);
            Globals kg(lut,*spec);
            const auto w=spec->sample_wavelengths(.14f);
            const auto s=shader::bsdf_sample_spectral(kg,sd,0u,make_float3(.31f,.23f,.80f),*spec,w,models,backend::physical_radiance);
            sample_pdf=s.pdf;
            eval_pdf=shader::bsdf_eval_spectral(kg,sd,0u,s.wo,*spec,w,models,backend::physical_radiance).pdf;
        };
        out.write(i*2u+1u,make_float4(select(0.f,1.f,eval),sample_pdf,eval_pdf,0.f));
    };
    auto program=device.compile(kernel,ShaderOption{.enable_cache=false,.enable_fast_math=true});
    std::array<luisa::float4,size*2u> result{};
    auto source=device.create_buffer<unsigned>(code.size());
    auto lut=device.create_buffer<float>(1);
    auto output=device.create_buffer<luisa::float4>(result.size());
    stream<<source.copy_from(code.data())<<program(source,lut,output).dispatch(size)
          <<output.copy_to(result.data())<<synchronize();
    for (unsigned i=0;i<size;++i) {
        auto &t=tests[i];
        const auto q=result[2u*i],v=result[2u*i+1u];
        for (unsigned j=0;j<4u;++j) {
            if (!(std::abs(q[j]-t.expected[j])<1.e-6f)) throw std::runtime_error("regularized axis "+std::to_string(i));
        }
        if ((v.x!=0.f)!=t.has_eval) throw std::runtime_error("regularized delta classification");
        if (t.has_eval && (t.type==glass || t.type==metal) &&
            !(v.y>0.f && std::abs(v.y-v.z)<2.e-4f*v.y)) {
            throw std::runtime_error("inconsistent PDF after regularization "+std::to_string(i));
        }
    }
    std::cout<<"XYZ3 scattering regularization passed "<<size<<" cases\n";
    return true;
}

#include "reference/pbrt_multi_ggx.inl"
#include "reference/pbrt_layer_packet.inl"
} // namespace

int main(int argc,char **argv) try {
    Context context{argv[0]};
    auto device=context.create_device(argc>1 ? argv[1]:"fallback");
    if (argc>=4 && std::string_view{argv[2]}=="--xyz3-frame") {
        return layer_packet::run(device,argv[3],argc>4 ? std::stof(argv[4]):-1.f,true,true) ? 0:1;
    }
    if (argc>=4 && std::string_view{argv[2]}=="--xyz3-direct") {
        return layer_packet::run(device,argv[3],argc>4 ? std::stof(argv[4]):-1.f,true) ? 0:1;
    }
    if (argc>=4 && std::string_view{argv[2]}=="--xyz3-layer") {
        return layer_packet::run(device,argv[3],argc>4 ? std::stof(argv[4]):-1.f) ? 0:1;
    }
    if (argc>2 && std::string_view{argv[2]}=="--xyz3-frame-diffuse") {
        return frame_diffuse_check(device) ? 0:1;
    }
    if (argc>2 && std::string_view{argv[2]}=="--xyz3-regularize") {
        return regularized_packet(device) ? 0:1;
    }
    if (argc>2 && std::string_view{argv[2]}=="--xyz3-multi") {
        return energy_check::run(device) ? 0:1;
    }
    std::cout<<"spectrum,mode,type,accepted,disagreement,direction_eta,weight,pdf,eval,lane_pdf\n";
    const bool xyz_only=argc>2 && std::string_view{argv[2]}=="--xyz3-only";
    const auto a=xyz_only || run(device,true,false),b=xyz_only || run(device,false,false);
    const auto c=run(device,true,true),d=run(device,false,true);
    const bool frame=measured(device,true) && (xyz_only || measured(device,false));
    return a&&b&&c&&d&&frame ? 0:1;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
