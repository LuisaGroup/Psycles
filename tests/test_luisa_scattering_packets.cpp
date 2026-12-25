// SPDX-License-Identifier: Apache-2.0
// XYZ3 and four-wavelength material transport through the production SVM dispatcher.
#include "../src/render/integrators/transport/surface/bsdf.h"
#include <psycles/render/path_flags.h>
#include <psycles/render/shaders/context/shader.h>
#include "../src/render/integrators/transport/surface/lobes/scattering.h"
#include "../src/render/shaders/closures/surface_nodes.h"
#include "../src/render/integrators/transport/surface/mixture.h"
#include <psycles/render/integrators/transport/state.h>
#include <psycles/compiler/svm/node_types.h>
#include <bit>
#include <fstream>
#include <iomanip>
#include "../src/render/world/bsdf_tables.h"
#include <psycles/compiler/svm/scattering_options.h>
#include <psycles/render/integrators/transport/surface/lobes/layered.h>
#include "luisa_cycles_svm_test_kernel_globals.h"
#include "reference/pbrt_scalar_ops.h"
#include "reference/pbrt_layer_directions.h"
#include <psycles/scene/optical_table.h>
#include <psycles/scene/measured_brdf.h>
#include <psycles/render/shaders/closures/bsdf_tables.h>
#include <psycles/render/spectra/cache.h>
#include <psycles/render/spectra/spectrum.h>
#include <psycles/render/integrators/transport/surface/lobes/fiber.h>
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
namespace render = psycles::render;
namespace bsdf = psycles::render::bsdf;
namespace shaders = render::shaders;
namespace shader=shaders::detail;
namespace tag=render::shaders::closure;
namespace optical=psycles::scene::optical_table;
using S=bsdf::SurfaceScattering<pbrt_oracle::ScalarOps>;
using Fiber=bsdf::FiberScattering<pbrt_oracle::ScalarOps>;
using Layer=bsdf::LayeredSurface<pbrt_oracle::ScalarOps>;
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

class Globals final : public psycles::test_support::DefaultKernelGlobals {
    const BufferFloat &tables;
    const render::SpectrumInstance &spec;
public:
    Globals(const BufferFloat &t,const render::SpectrumInstance &s):tables(t),spec(s) {}
    Float bsdf_lut_data(Expr<unsigned> i) const noexcept override {
        return tables.read(i-render::shaders::closure::bsdf_lut::total_size);
    }
    const render::SpectrumInstance *spectrum() const noexcept override { return &spec; }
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
    namespace m=psycles::scene::measured_brdf;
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
    auto stream=device.create_stream();
    render::SpectrumCache cache(device,stream);
    const auto spec=cache.get_or_create({.plugin_name=xyz ? "xyz3":"hero_4"},&stream);
    const auto table_data=measured_record();
    constexpr auto measured_mask=1ull<<tag::type_measured;
    Kernel1D kernel=[&](BufferFloat data,BufferFloat4 out) {
        const auto i=dispatch_x();
        const auto swl=spec->sample_wavelengths(.43f);
        const auto normal=make_float3(0.f,0.f,1.f);
        const auto axis=select(make_float3(.96f,0.f,-.28f),make_float3(0.f,1.f,0.f),i>=2u);
        const auto tilted=make_float3(.28f,0.f,.96f);
        const auto identity=make_float4x4(1.f);
        shaders::ClosurePool pool{1u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        shaders::ShaderData sd{make_float3(0.f),normal,normal,make_float3(.6f,0.f,.8f),
            shaders::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,axis,make_float3(0.f,1.f,0.f),identity,identity,0u,&pool};
        $if((i&1u)!=0u) { sd.flag|=shaders::shader_data_backfacing; };
        const auto a=pool.allocate(tag::type_measured,make_float3(1.f));
        pool.set_normal(a.index,tilted);
        pool.set_sample_weight(a.index,1.f);
        pool.set_measured(a.index,0u,axis);
        Globals kg(data,*spec);
        const auto wi=make_float3(-.8f,0.f,.6f);
        const auto eval=[&](Float3 direction,render::BsdfTransport mode) {
            return bsdf::bsdf_eval_spectral(kg,sd,a.index,direction,*spec,swl,measured_mask,mode);
        };
        const auto r=eval(wi,render::physical_radiance),t=eval(wi,render::adjoint_importance);
        const auto invalid=eval(normalize(make_float3(1.f,0.f,-.1f)),render::adjoint_importance);
        const auto drawn=bsdf::bsdf_sample_spectral(kg,sd,a.index,make_float3(.3f,.2f,.1f),*spec,
                                                       swl,measured_mask,render::physical_radiance);
        const auto e=eval(drawn.wo,render::physical_radiance);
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
    render::SpectrumCache cache(device,stream);
    const auto spec=cache.get_or_create({.plugin_name=xyz ? "xyz3":"hero_4"},&stream);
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
    const auto mode=radiance ? render::physical_radiance : render::adjoint_importance;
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
        shaders::ClosurePool pool{2u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        shaders::ShaderData sd{make_float3(0.f),normal,normal,make_float3(.6f,0.f,.8f),
            shaders::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,tangent,make_float3(0.f,1.f,0.f),identity,identity,0u,&pool};
        if (xyz) {
            $if((k==0u)&((i&1u)!=0u)) { sd.flag|=shaders::shader_data_backfacing; };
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
            const auto s=bsdf::bsdf_sample_spectral(kg,sd,a.index,random.xyz(),
                                                       *spec,wavelengths,mask,mode);
            const auto e=bsdf::bsdf_eval_spectral(kg,sd,a.index,s.wo,*spec,wavelengths,mask,mode);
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
    render::SpectrumCache cache(device,stream);
    const auto spec=cache.get_or_create({.plugin_name = "xyz3"},&stream);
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
        shaders::ClosurePool f{2u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        shaders::ClosurePool r{2u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        const auto add_pair=[&](shaders::ClosurePool &pool,Float3 n) {
            auto add=[&](unsigned type,Float3 normal,float weight) {
                const auto a=pool.allocate(type,make_float3(weight));
                pool.set_normal(a.index,normal);
                pool.set_sample_weight(a.index,weight);
            };
            add(model,frame,.25f);
            add(tag::type_diffuse,n,.75f);
        };
        add_pair(f,ng);
        shaders::ShaderData sd{make_float3(0.f),ng,ng,ng,shaders::primitive_triangle,
            0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,0.f,0.f,0.f,0.f,t,b,I,I,0u,&f};
        sd.spectrum=&*spec;
        sd.wavelengths.emplace(w);
        const auto s=bsdf::bsdf_sample_spectral(kg,sd,0u,q.xyz(),*spec,w,cmask,render::physical_radiance);
        const auto wo=s.wo;
        const auto revng=select(ng,-ng,wo.z<0.f);
        add_pair(r,revng);
        shaders::ShaderData reverse{make_float3(0.f),revng,revng,wo,shaders::primitive_triangle,
            0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,0.f,0.f,0.f,0.f,t,b,I,I,0u,&r};
        reverse.spectrum=&*spec;
        reverse.wavelengths.emplace(w);
        const auto sample_again=bsdf::bsdf_sample_spectral(kg,sd,0u,q.xyz(),*spec,w,cmask,render::adjoint_importance);
        const auto eval=bsdf::bsdf_eval_spectral(kg,sd,0u,wo,*spec,w,cmask,render::physical_radiance);
        const auto rev=bsdf::bsdf_eval_spectral(kg,reverse,0u,ng,*spec,w,cmask,render::adjoint_importance);
        const auto fwd=bsdf::bsdf_eval_spectral(kg,sd,0u,wo,*spec,w,cmask,render::adjoint_importance);
        const auto back=bsdf::bsdf_eval_spectral(kg,reverse,0u,ng,*spec,w,cmask,render::physical_radiance);
        const auto invalid=bsdf::bsdf_eval_spectral(kg,sd,0u,-wo,*spec,w,cmask,render::physical_radiance);
        const auto legacy=bsdf::bsdf_eval_spectral(kg,sd,1u,wo,*spec,w,cmask,render::reduced_radiance);
        const auto pp=bsdf::mixture_pdf_pair(kg,sd,reverse,cmask);
        UInt sides=0u;
        const auto nee=bsdf::evaluate_mixture(kg,sd,wo,shaders::shader_use_mis,
                                                       cmask,render::physical_radiance,&sides);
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
    namespace path=render::integrators::transport::state;
    constexpr auto history=psycles::render::path_flag::uncorrelated_footprint;
    struct Check {
        unsigned type,flags,enable;
        luisa::float4 input,expected;
        bool has_eval;
    };
    const Check tests[]{
        {glass,0u,1u,{0,0,0,0},{0,0,0,0},false},
        {glass,psycles::render::path_flag::singular,1u,{0,0,0,0},{0,0,0,0},false},
        {glass,history,0u,{0,0,0,0},{0,0,0,0},false},
        {glass,history,1u,{0,0,0,0},{.1f,.1f,0,0},true},
        {glass,history|psycles::render::path_flag::singular,1u,{.08f,.27f,0,0},{.16f,.3f,0,0},true},
        {metal,history|psycles::render::path_flag::transparent,1u,{.06f,.71f,0,0},{.12f,.71f,0,0},true},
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
    render::SpectrumCache cache(device,stream);
    const auto spec=cache.get_or_create({.plugin_name = "xyz3"},&stream);
    Kernel1D kernel=[&](BufferUInt source,BufferFloat lut,BufferFloat4 out) {
        const UInt i=dispatch_x();
        UInt offset=i*words+2u;
        const auto type=source.read(i*words),flags=source.read(i*words+1u);
        const auto normal=make_float3(0.f,0.f,1.f),tangent=make_float3(1.f,0.f,0.f);
        const auto identity=make_float4x4(1.f);
        shaders::ClosurePool pool{2u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        shaders::ShaderData sd{make_float3(0.f),normal,normal,make_float3(.6f,0.f,.8f),
            shaders::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,tangent,make_float3(0.f,1.f,0.f),identity,identity,0u,&pool};
        shader::Cursor reader{source,offset};
        shader::Stack stack{SVM_STACK_SIZE,3u};
        shader::node_scattering(reader,stack,type,make_float3(1.f),1.f,sd,flags);
        const auto p=pool.scattering(0u);
        out.write(i*2u,make_float4(p.alpha_u,p.alpha_v,p.base_u,p.base_v));
        const Bool eval=(sd.flag&shaders::shader_data_bsdf_has_eval)!=0u;
        Float sample_pdf=0.f,eval_pdf=0.f;
        $if(eval & ((type==glass)|(type==metal))) {
            constexpr auto models=(1ull<<glass)|(1ull<<metal);
            Globals kg(lut,*spec);
            const auto w=spec->sample_wavelengths(.14f);
            const auto s=bsdf::bsdf_sample_spectral(kg,sd,0u,make_float3(.31f,.23f,.80f),*spec,w,models,render::physical_radiance);
            sample_pdf=s.pdf;
            eval_pdf=bsdf::bsdf_eval_spectral(kg,sd,0u,s.wo,*spec,w,models,render::physical_radiance).pdf;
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

// SPDX-License-Identifier: Apache-2.0
// A real XYZ3 kernel uses one proposal per paired single/multi draw. Check its
// unmodified PDF and the directional value correction independently on CPU.
namespace energy_check {
namespace tables=render::shaders::closure::bsdf_lut;
namespace opt=psycles::compiler::svm::scattering_options;

struct Case {
    const char *name;
    unsigned type;
    float x,y,mu,eta;
    unsigned handle;
};
constexpr unsigned thin=tag::type_scattering_thin_dielectric;
constexpr auto bare=(1ull<<glass)|(1ull<<metal)|(1ull<<thin);

class Lookup final: public psycles::test_support::DefaultKernelGlobals {
    const BufferFloat &t;
    const render::SpectrumInstance &s;
public:
    Lookup(const BufferFloat &data,const render::SpectrumInstance &spec):t(data),s(spec){}
    Float bsdf_lut_data(Expr<unsigned> i) const noexcept override { return t.read(i); }
    const render::SpectrumInstance *spectrum() const noexcept override { return &s; }
    bool has_dispersive_materials() const noexcept override { return true; }
    bool xyz3_rough_dispersion() const noexcept override { return true; }
};

// Interpolate the versioned tables independently of the shader table reader.
double lookup(const std::vector<float> &data,unsigned offset,unsigned resolution,
              std::initializer_list<double> coords) {
    double value=0.;
    for (unsigned mask=0;mask<(1u<<coords.size());++mask) {
        double weight=1.;
        unsigned stride=1,index=offset,k=0;
        for (auto u:coords) {
            const auto x=std::clamp(u,0.,1.)*(resolution-1u);
            const unsigned a=unsigned(x),upper=(mask>>k++)&1u;
            weight*=upper ? x-a:1.-(x-a);
            index+=stride*std::min(a+upper,resolution-1u);
            stride*=resolution;
        }
        value+=weight*data.at(index);
    }
    return value;
}

double gain(const std::vector<float> &data,const Case &c,double mu,double eta,double n,double k) {
    if (c.type==thin || std::max(c.x,c.y)<.001f || (c.type==glass && eta==1.)) { return 1.; }
    const double roughness=std::pow(double(c.x)*c.y,.25);
    if (c.type==glass) {
        const auto base=eta<1. ? tables::ggx_glass_inv_e_offset:tables::ggx_glass_e_offset;
        const auto z=std::sqrt(std::abs((eta-1.)/(eta+1.)));
        return 1./lookup(data,base,16,{roughness,mu,z});
    }
    const auto e=lookup(data,tables::ggx_e_offset,32,{roughness,mu});
    const auto average=lookup(data,tables::ggx_eavg_offset,32,{roughness});
    const auto f0=S::conductor_channel(1.f,float(n),float(k));
    const auto f82=S::conductor_channel(1.f/7.f,float(n),float(k));
    const double f=6./7.,b=7.*(f0+(1.-f0)*std::pow(f,5)-f82)/std::pow(f,6);
    const double fss=std::clamp(f0+(1.-f0)/21.-b/126.,0.,1.);
    return 1.+(1.-e)/e*fss*average/(1.-fss*(1.-average));
}

bool check(Device &device,bool radiance,unsigned trials) {
    auto stream=device.create_stream();
    render::SpectrumCache cache(device,stream);
    const auto spec=cache.get_or_create({.plugin_name = "xyz3"},&stream);
    const auto stock=render::detail::make_bsdf_lut(psycles::scene::ShaderColorSpace{});
    std::vector<float> data(stock.begin(),stock.end());
    if (data.size()!=tables::total_size || spec->dimension()!=3u) { return false; }
    auto append=[&](const std::vector<float> &record) {
        const auto offset=unsigned(data.size()-tables::total_size+1u);
        data.insert(data.end(),record.begin(),record.end());
        return offset;
    };
    optical::Curves mirror;
    mirror.metal_eta={360,.01f,830,.01f};
    mirror.metal_k={360,20.f,830,20.f};
    const auto clear=table(),colored=conductor();
    const unsigned bright=append(mirror.pack()),varied=append(colored),dispersive=append(clear);
    const Case cases[]{
        {"conducting_furnace",metal,.8f,.8f,.8f,1.f,bright},
        {"glass_enter",glass,.72f,.72f,.8f,1.5f,0u},
        {"glass_leave",glass,.72f,.72f,.8f,1.f/1.5f,0u},
        {"metal_axes",metal,.2f,.68f,.55f,1.f,varied},
        {"metal_oblique",metal,.8f,.8f,.32f,1.f,varied},
        {"glass_dispersive",glass,.2f,.68f,.55f,1.5f,dispersive},
        {"thin",thin,.6f,.6f,.8f,1.5f,0u},
        {"perfect_metal",metal,.0008f,0.f,.8f,1.f,bright},
        {"perfect_glass",glass,0.f,0.f,.8f,1.5f,0u},
        {"unity_glass",glass,.6f,.6f,.8f,1.f,0u}
    };
    constexpr unsigned fields=8;
    const unsigned total=unsigned(std::size(cases))*trials*2u;
    std::vector<luisa::float4> args,randoms(trials),values(total*fields);
    for (auto &c:cases) {
        args.emplace_back(c.x,c.y,c.mu,c.eta);
        args.emplace_back(float(c.type),float(c.handle),0.f,0.f);
    }
    std::mt19937 rng(823916u);
    auto uniform=[&]{return (float(rng()>>9)+.5f)*0x1p-23f;};
    for (auto &x:randoms) { x={uniform(),uniform(),uniform(),uniform()}; }
    const auto mode=radiance ? render::physical_radiance : render::adjoint_importance;
    Kernel1D program=[&](BufferFloat lut,BufferFloat4 inputs,BufferFloat4 random,BufferFloat4 output) {
        const UInt i=dispatch_x(),j=i/2u,h=(j/trials)*2u;
        const auto p=inputs.read(h),m=inputs.read(h+1u),r=random.read(j%trials);
        const UInt type=cast<unsigned>(m.x),offset=cast<unsigned>(m.y);
        const auto wavelengths=spec->sample_wavelengths(r.w);
        const auto normal=make_float3(0.f,0.f,1.f),tangent=make_float3(1.f,0.f,0.f);
        const auto identity=make_float4x4(1.f);
        const auto wi=make_float3(sqrt(1.f-p.z*p.z),0.f,p.z);
        // PBRT axes live in ScatteringParam. Cycles' legacy anisotropic
        // payload requires a full slot. Exercise both valid pool layouts.
        shaders::ClosurePool pool{2u,{.may_have_anisotropic_microfacet=!radiance,
                                 .compact_64b_slots=radiance}};
        shaders::ShaderData sd{make_float3(0.f),normal,normal,wi,
            shaders::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,tangent,make_float3(0.f,1.f,0.f),identity,identity,0u,&pool};
        const auto a=pool.allocate(type,make_float3(1.f));
        const auto ok=pool.allocate_extra(a,1u);
        $if(ok) {
            const auto zero=make_float3(0.f);
            const UInt flags=select(1u,1u|opt::multi_ggx,(i&1u)!=0u);
            pool.set_normal(a.index,normal);
            pool.set_sample_weight(a.index,1.f);
            pool.set_scattering(a.index,{tangent,p.x,p.y,p.w,2.f,zero,zero,zero,.1f,0.f,0.f,0.f,8u,flags,offset,false});
            const Lookup kg(lut,*spec);
            const auto s=bsdf::bsdf_sample_spectral(kg,sd,a.index,r.xyz(),*spec,wavelengths,bare,mode);
            const auto e=bsdf::bsdf_eval_spectral(kg,sd,a.index,s.wo,*spec,wavelengths,bare,mode);
            output.write(i*fields,s.value.chunk_at(0));
            output.write(i*fields+1u,make_float4(s.wo,s.pdf));
            output.write(i*fields+2u,e.value.chunk_at(0));
            output.write(i*fields+3u,make_float4(e.pdf,s.eta,select(0.f,1.f,s.terminated_secondary),cast<float>(s.label)));
            output.write(i*fields+4u,e.lane_pdf->chunk_at(0));
            output.write(i*fields+5u,wavelengths.lambdas.chunk_at(0));
            output.write(i*fields+6u,s.lane_pdf->chunk_at(0));
            output.write(i*fields+7u,make_float4(p.z,0.f,0.f,0.f));
        };
    };
    auto fn=device.compile(program,ShaderOption{.enable_cache=false,.enable_fast_math=true});
    auto lut=device.create_buffer<float>(data.size());
    auto inputs=device.create_buffer<luisa::float4>(args.size());
    auto random=device.create_buffer<luisa::float4>(trials);
    auto output=device.create_buffer<luisa::float4>(values.size());
    stream<<lut.copy_from(data.data())<<inputs.copy_from(args.data())<<random.copy_from(randoms.data())
          <<fn(lut,inputs,random,output).dispatch(total)<<output.copy_to(values.data())<<synchronize();
    bool ok=true;
    for (unsigned id=0;id<std::size(cases);++id) {
        const auto &c=cases[id];
        unsigned proposals=0,accepted=0,invalid=0;
        Error sample_gain,eval_gain,sample_eval,pdf;
        double single=0.,multi=0.,physical=0.;
        for (unsigned i=0;i<trials;++i) {
            const auto *a=&values[(id*trials+i)*2*fields];
            const auto *b=a+fields;
            for (unsigned index:{1u,3u,4u,5u,6u,7u}) {
                const unsigned dimensions=index==1u||index==3u ? 4u:3u;
                for (unsigned j=0;j<dimensions;++j) {
                    if (!std::isfinite(a[index][j]) || a[index][j]!=b[index][j]) { ++proposals; }
                }
            }
            if (!(a[1].w>0.f)) { continue; }
            ++accepted;
            const bool delta=c.type==thin || std::max(c.x,c.y)<.001f || (c.type==glass && c.eta==1.f);
            if (!delta) {
                pdf.add(b[1].w,b[3].x);
            } else if (b[3].x!=0.f) { ++invalid; }
            for (unsigned l=0;l<3u;++l) {
                const auto at=[&](const std::vector<float> &record,optical::Header h) {
                    return optical::sample(optical::HostTable{record},unsigned(record[h]),a[5][l]);
                };
                const float n=c.handle==varied ? at(colored,optical::conductor_eta):.01f;
                const float k=c.handle==varied ? at(colored,optical::conductor_k):20.f;
                const float eta=c.handle==dispersive ? at(clear,optical::eta):c.eta;
                const float mu=radiance ? c.mu:std::abs(a[1].z);
                const float oriented=!radiance && a[1].z<0.f ? 1.f/eta:eta;
                const double weight=gain(data,c,mu,oriented,n,k);
                if (!delta) { eval_gain.add(b[2][l],weight*a[2][l]); }
                if (l && c.handle==dispersive) { continue; } // The sample only retains the hero.
                sample_gain.add(b[0][l],weight*a[0][l]);
                if (!delta) { sample_eval.add(b[0][l]/b[1].w,b[2][l]/b[3].x); }
                if (delta && (a[0][l]!=b[0][l] || b[2][l]!=0.f)) { ++invalid; }
            }
            const double unweighted=double(b[0].x)/b[1].w;
            single+=double(a[0].x)/a[1].w;
            multi+=unweighted;
            // Radiance refraction includes the change of measure. Remove
            // precisely that factor to test a lossless interface's energy.
            physical+=unweighted*(radiance ? double(b[3].y)*b[3].y:1.);
        }
        const auto corrected=physical/trials;
        std::cout<<c.name<<','<<(radiance ? "radiance":"importance")<<','<<trials<<','<<accepted<<','
                 <<proposals<<','<<invalid<<','<<sample_gain.relative()<<','<<eval_gain.relative()<<','
                 <<sample_eval.relative()<<','<<pdf.relative()<<','<<single/trials<<','<<multi/trials<<','
                 <<corrected<<'\n';
        const bool furnace=radiance && id<=2u;
        ok&=accepted>0 && proposals==0 && invalid==0 && sample_gain.relative()<2.e-5 &&
            eval_gain.relative()<2.e-5 && sample_eval.relative()<1.e-3 && pdf.relative()<1.e-3 &&
            (!furnace || std::abs(corrected-1.)<.04);
    }
    return ok;
}
bool run(Device &device) {
    std::cout<<"case,mode,trials,accepted,proposal_differences,delta_differences,sample_gain_rel,"
                "eval_gain_rel,weight_rel,pdf_rel,single,multi,eta_corrected\n";
    const bool r=check(device,true,16384u);
    const bool i=check(device,false,16384u);
    return r && i;
}
} // namespace energy_check
// SPDX-License-Identifier: Apache-2.0
// Consume compiler words, not a serialized replacement scene. Tests use the
// original material's literal input words and optical curves. For a texture
// input, the caller supplies an explicit post-texture endpoint for the stack.
// Neither the image filter nor geometry intersection is exercised here.
namespace layer_packet {
// Trace the 0.99999 VNDF tangent switch for incidence near the local pole.
// A one-ULP change in normalisation can rotate the entire random azimuth.
// Replay one crossed comparison in a copy of the host test, while keeping
// the unmodified device and host residuals in the evidence.
struct TangentAudit : pbrt_oracle::ScalarOps {
    static inline thread_local unsigned choice=0,steps=0;
    static inline thread_local float z=0.f,switched=0.f;
    static V unit(V v) {
        const auto w=pbrt_oracle::ScalarOps::unit(v);
        if (v.z!=0.f) z=std::abs(w.z);
        return w;
    }
    static V pick3(bool yes,V a,V b) {
        if (b.x==1.f && b.y==0.f && b.z==0.f && a.z==0.f &&
            std::abs(z-.99999f)<=4.f*0x1p-24f && ++steps==choice) {
            switched=z;
            yes=!yes;
        }
        return yes ? a:b;
    }
};
using Replay=bsdf::LayeredSurface<TangentAudit>;

bool run(Device &device,const char *path,float endpoint,bool angular=false,bool tilted=false) {
    constexpr unsigned fields=10,angles=3u;
    std::ifstream f(path,std::ios::binary);
    std::uint32_t info[4]{};
    f.read(reinterpret_cast<char *>(info),sizeof(info));
    if (!f || info[0]!=0x534d5631u || (info[1]!=painted && info[1]!=plated && !(angular && info[1]==glass)) ||
        info[2]!=21u || info[3]>1048576u) throw std::runtime_error("invalid SVM fixture");
    std::vector<unsigned> code(info[2]);
    std::vector<float> tables(info[3]);
    f.read(reinterpret_cast<char *>(code.data()),code.size()*sizeof(unsigned));
    if (!tables.empty()) f.read(reinterpret_cast<char *>(tables.data()),tables.size()*sizeof(float));
    if (!f || f.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("bad SVM record length");
    const bool mapped=(code[0]>>8u)==(SVM_INPUT_STACK_OFFSET_MASK>>8u);
    const auto type=info[1];
    const bool coated_metal=type==plated;
    const bool bare=type==glass;
    namespace direct=pbrt_oracle::direct;
    const auto sets=direct::sets(bare);
    const unsigned trials=angular?8192u:32768u;
    const unsigned total=trials*(angular?unsigned(sets.size()):angles);
    const auto handle=code[19],normal_slot=code[20]&255u,texture_slot=code[0]&255u;
    if (mapped!=(endpoint>=0.f) || endpoint>1.f ||
        (normal_slot>252u && normal_slot!=255u) || (mapped && texture_slot>252u) ||
        (code[20]>>8u)!=255u || code[17]!=10u || code[18]!=1u ||
        (coated_metal && (handle!=1u || !optical::valid_table(tables))) ||
        (!coated_metal && handle!=0u)) throw std::runtime_error("unsupported SVM test input");
    for (unsigned i=unsigned(mapped);i<17u;++i) {
        if (!std::isfinite(std::bit_cast<float>(code[i]))) throw std::runtime_error("need literal layer input");
    }
    auto stream=device.create_stream();
    render::SpectrumCache cache(device,stream);
    const auto spec=cache.get_or_create({.plugin_name = "xyz3"},&stream);
    std::vector<luisa::float4> in(total*(angular?3u:2u)),values(total*fields);
    if (angular) {
        for (unsigned k=0;k<sets.size();++k) {
            direct::Draw proposals,independent;
            independent.state.seed(701731u);
            for (unsigned j=0;j<trials;++j) {
                const auto i=k*trials+j;
                const auto ray=proposals.next(sets[k]);
                in[2u*i]={independent.uniform(),independent.uniform(),independent.uniform(),.43f/3.f};
                in[2u*i+1u]={ray.v.x,ray.v.y,ray.v.z,ray.back?1.f:0.f};
                in[2u*total+i]={ray.d.x,ray.d.y,ray.d.z,ray.q};
            }
        }
    } else
    for (unsigned a=0;a<angles;++a) {
        std::mt19937 gen(711025);
        auto u=[&]{return (float(gen()>>9)+.5f)*0x1p-23f;};
        const float theta=std::array{0.f,40.f,65.f}[a]*S::pi/180.f;
        for (unsigned j=0;j<trials;++j) {
            const auto i=a*trials+j;
            // Decode hero 0 and .43 within its stratum, as in the host XYZ3 oracle.
            in[2u*i]={u(),u(),u(),.43f/3.f};
            const float z=u(),phi=2.f*S::pi*u();
            in[2u*i+1u]={std::sin(theta),std::cos(theta),z,phi};
        }
    }
    const auto model_mask=1ull<<type;
    Kernel1D program=[&](BufferUInt words,BufferFloat lut,BufferFloat4 inputs,BufferFloat4 out) {
        const UInt i=dispatch_x();
        const auto r=inputs.read(i*2u),u=inputs.read(i*2u+1u);
        const auto wavelengths=spec->sample_wavelengths(r.w);
        const Float3 normal=tilted ? make_float3(.36f,.48f,.8f):make_float3(0.f,0.f,1.f);
        const Float3 tangent=tilted ? make_float3(.8f,-.6f,0.f):make_float3(1.f,0.f,0.f);
        const auto binormal=cross(normal,tangent);
        const auto world=[&](Float3 v)->Float3 {
            if (!tilted) return v;
            return v.x*tangent+v.y*binormal+v.z*normal;
        };
        const auto identity=make_float4x4(1.f);
        const Float3 wi=angular?world(u.xyz()):make_float3(u.x,0.f,u.y);
        shaders::ClosurePool pool{2u,{.may_have_anisotropic_microfacet=false,.compact_64b_slots=true}};
        shaders::ShaderData sd{make_float3(0.f),normal,normal,wi,
            shaders::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,tangent,binormal,identity,identity,0u,&pool};
        if (angular) {
            $if(u.w>0.f) { sd.flag|=shaders::shader_data_backfacing; };
        }
        UInt cursor_offset=0u;
        shader::Cursor reader{words,cursor_offset};
        shader::Stack stack{SVM_STACK_SIZE,3u};
        if (normal_slot!=255u) shader::stack_store_float3(stack,normal_slot,normal);
        if (mapped) shader::stack_store_float3(stack,texture_slot,make_float3(endpoint));
        shader::node_scattering(reader,stack,type,make_float3(1.f),1.f,sd);
        const auto p=pool.scattering(0u);
        const auto spectral=spec->decode_reflectance_eval(p.primary,wavelengths);
        const Globals kg(lut,*spec);
        const auto s=bsdf::bsdf_sample_spectral(kg,sd,0u,r.xyz(),*spec,wavelengths,
                                                  model_mask,render::physical_radiance);
        const Float3 d=angular?world(inputs.read(2u*total+i).xyz()):
            make_float3(sqrt(1.f-u.z*u.z)*cos(u.w),sqrt(1.f-u.z*u.z)*sin(u.w),u.z);
        const auto e=bsdf::bsdf_eval_spectral(kg,sd,0u,d,*spec,wavelengths,model_mask,
                                                render::physical_radiance);
        out.write(i*fields,s.value.chunk_at(0));
        const Float3 local=tilted ? make_float3(dot(s.wo,tangent),dot(s.wo,binormal),dot(s.wo,normal)):s.wo;
        out.write(i*fields+1u,make_float4(local,s.pdf));
        out.write(i*fields+2u,e.value.chunk_at(0));
        out.write(i*fields+3u,make_float4(e.pdf,p.ior,p.thickness,cast<float>(pool.common(0u).type)));
        out.write(i*fields+4u,make_float4(p.alpha_u,p.alpha_v,p.base_u,p.base_v));
        out.write(i*fields+5u,wavelengths.lambdas.chunk_at(0));
        out.write(i*fields+6u,spectral.chunk_at(0));
        out.write(i*fields+7u,make_float4(p.primary,cast<float>(p.optical_table)));
        out.write(i*fields+8u,make_float4(p.secondary,cast<float>(p.samples)));
        if (angular) {
            Float again=0.f;
            $if(s.pdf>0.f) {
                const auto replay=bsdf::bsdf_eval_spectral(kg,sd,0u,s.wo,*spec,wavelengths,model_mask,
                                                               render::physical_radiance);
                again=replay.pdf;
            };
            out.write(i*fields+9u,make_float4(again,0.f,0.f,0.f));
        }
    };
    auto fn=device.compile(program,ShaderOption{.enable_cache=false,.enable_fast_math=true});
    if (tables.empty()) tables.push_back(0.f);
    auto lut=device.create_buffer<float>(tables.size());
    auto words=device.create_buffer<unsigned>(code.size());
    auto input=device.create_buffer<luisa::float4>(in.size());
    auto output=device.create_buffer<luisa::float4>(values.size());
    stream<<words.copy_from(code.data())<<lut.copy_from(tables.data())<<input.copy_from(in.data())
          <<fn(words,lut,input,output).dispatch(total)<<output.copy_to(values.data())<<synchronize();
    auto xyz=[](auto v){return V{v.x,v.y,v.z};};
    auto get=[&](unsigned index){return std::bit_cast<float>(code.at(index));};
    const auto alpha=values[4],nm=values[5];
    const auto spectrum=[&](optical::Header h) {
        const auto offset=unsigned(tables.at(h));
        const auto query=[&](float w){return optical::sample(optical::HostTable{tables},offset,w);};
        return V{query(nm.x),query(nm.y),query(nm.z)};
    };
    const auto primary=coated_metal?spectrum(optical::conductor_eta):xyz(values[6]);
    const auto secondary=coated_metal?spectrum(optical::conductor_k):V{};
    const Layer reference({S::ggx(get(9),get(10)),S::ggx(get(11),get(12)),get(13),coated_metal,
        primary,secondary,{},get(14),get(15),code[17],code[18]},true);
    std::cout<<std::setprecision(9)<<"params,"<<type<<','<<alpha.x<<','<<alpha.y<<','<<alpha.z<<','
             <<alpha.w<<','<<values[3].y<<','<<values[3].z<<','<<values[7].w<<','<<values[8].w
             <<"\nnm,"<<nm.x<<','<<nm.y<<','<<nm.z<<"\nprimary,"<<primary.x<<','<<primary.y<<','
             <<primary.z<<"\nsecondary,"<<secondary.x<<','<<secondary.y<<','<<secondary.z<<'\n';
    if (angular) {
        std::ofstream rows("direct.csv"),pairs("directions.csv");
        if (!rows || !pairs) throw std::runtime_error("cannot write direct evidence");
        direct::Stats::header(rows);
        std::ofstream result("combined.csv");
        if (!result) throw std::runtime_error("cannot write combined estimator");
        direct::Complement::header(result);
        pairs<<std::setprecision(9)<<"set,i,vx,vy,vz,dx,dy,dz,q,device0,device1,device2,pdf,host0,host1,host2,host_pdf\n";
        bool pass=true;
        std::cout<<"set,eval_rel,pdf_rel,sample_weight_rel,sample_pdf_rel,accepted,disagree,branches\n";
        for (unsigned k=0;k<sets.size();++k) {
            direct::Stats observed,host;
            direct::Complement hit;
            Error eval,pdf,weight,sampled_pdf;
            unsigned accepted=0,disagree=0,branches=0;
            const float eta=sets[k].back ? 1.f/get(13):get(13);
            for (unsigned j=0;j<trials;++j) {
                const auto i=k*trials+j;
                const auto *p=&values[i*fields];
                const auto r=in[2*i],u=in[2*i+1],d=in[2*total+i];
                const direct::Ray ray{xyz(u),xyz(d),d.w,u.w>0.f};
                const S::Random variates{r.z,r.x,r.y};
                if (p[4].x!=get(9) || p[4].y!=get(10) || p[4].z!=get(11) || p[4].w!=get(12) ||
                    std::abs(p[3].y-eta)>2.e-6f || p[3].z!=get(14) || p[3].w!=float(type) ||
                    p[7].w!=float(handle) || p[8].w!=float(code[18])) throw std::runtime_error("bad material route");
                const auto e=bare ? S::glass_eval(ray.v,ray.d,S::ggx(get(9),get(10)),eta,true):
                                    reference.eval(ray.v,ray.d);
                const auto s=bare ? S::glass_sample(ray.v,S::ggx(get(9),get(10)),eta,variates,true):
                                    reference.sample(ray.v,variates);
                observed.add(ray,xyz(p[2]),p[3].x);
                hit.add(sets[k],ray,xyz(p[2]),p[3].x,xyz(p[1]),xyz(p[0]),p[1].w,p[1].w,p[9].x);
                host.add(ray,e.value,e.pdf);
                const auto w1=p[1].w>0.f ? xyz(p[0])/p[1].w:V{};
                const auto w2=s.pdf>0.f ? s.value/s.pdf:V{};
                for (const auto c : {&V::x,&V::y,&V::z}) {
                    eval.add(xyz(p[2]).*c,e.value.*c);
                    weight.add(w1.*c,w2.*c);
                }
                pdf.add(p[3].x,e.pdf);
                sampled_pdf.add(p[1].w,s.pdf);
                accepted+=p[1].w>0.f;
                disagree+=(p[1].w>0.f)!=(s.pdf>0.f);
                branches+=p[1].w>0.f && s.pdf>0.f && (p[1].z>0.f)!=(s.next.z>0.f);
                if (j<32u) pairs<<sets[k].tag<<','<<j<<','<<u.x<<','<<u.y<<','<<u.z<<','
                    <<d.x<<','<<d.y<<','<<d.z<<','<<d.w<<','<<p[2].x<<','<<p[2].y<<','
                    <<p[2].z<<','<<p[3].x<<','<<e.value.x<<','<<e.value.y<<','<<e.value.z<<','<<e.pdf<<'\n';
            }
            observed.write(rows,sets[k].tag,"device");
            hit.write(result,sets[k].tag,tilted?"tilted":"identity",observed);
            host.write(rows,sets[k].tag,"host");
            std::cout<<sets[k].tag<<','<<eval.relative()<<','<<pdf.relative()<<','<<weight.relative()
                     <<','<<sampled_pdf.relative()<<','<<accepted<<','<<disagree<<','<<branches<<'\n';
            // A full frame rotation changes the bit-wise walk sequence of
            // layered paths. Compare their statistics and the on-device
            // recomputation. The analytic glass has no such sequence.
            if (!tilted || bare) pass&=disagree<4u && branches<4u;
            if (bare) pass&=eval.relative()<.001 && pdf.relative()<.001;
        }
        return pass;
    }
    using Sweep=bsdf::SurfaceScattering<TangentAudit>;
    const Replay counterfactual({Sweep::ggx(get(9),get(10)),Sweep::ggx(get(11),get(12)),get(13),coated_metal,
        primary,secondary,{},get(14),get(15),code[17],code[18]},true);
    std::cout<<"angle,accepted,disagree,weight_rel,direction_rms,direction_outliers,pole_switch,device,host,eval,pdf,median,p90\n";
    bool valid=true;
    for (unsigned a=0;a<angles;++a) {
        double host=0,device_sum=0,projected=0,density=0;
        unsigned accepted=0,disagree=0,outliers=0,near_pole=0;
        Error weight;
        double rms_sum=0;
        std::array<double,180> bins{};
        for (unsigned j=0;j<trials;++j) {
            const auto i=a*trials+j;
            const auto *p=&values[i*fields];
            const auto r=in[2*i],u=in[2*i+1];
            const V view{u.x,0.f,u.y};
            if (p[4].x!=get(9) || p[4].y!=get(10) || p[4].z!=get(11) || p[4].w!=get(12) ||
                p[3].y!=get(13) || p[3].z!=get(14) || p[3].w!=float(type) ||
                p[7].w!=float(handle) || p[8].w!=float(code[18])) throw std::runtime_error("SVM mismatch");
            const auto s=reference.sample(view,{r.z,r.x,r.y});
            const float pdf=p[1].w;
            const auto w=pdf>0.f ? xyz(p[0])/pdf:V{};
            const auto expected=s.pdf>0.f ? s.value/s.pdf:V{};
            weight.add(w.x,expected.x);weight.add(w.y,expected.y);weight.add(w.z,expected.z);
            disagree+=(s.pdf>0.f)!=(pdf>0.f);
            if (pdf>0.f && s.pdf>0.f) {
                const auto dv=s.next-xyz(p[1]);
                const double delta=pbrt_oracle::dot(dv,dv);
                rms_sum+=delta;
                if (delta>1.e-4) {
                    ++outliers;
                    for (unsigned which=1;which<=code[17]+1u;++which) {
                        TangentAudit::choice=which;
                        TangentAudit::steps=0;
                        const auto alternate=counterfactual.sample(view,{r.z,r.x,r.y});
                        if (TangentAudit::steps<which) break;
                        const auto drift=alternate.next-xyz(p[1]);
                        if (alternate.pdf>0.f && pbrt_oracle::dot(drift,drift)<1.e-8f) {
                            ++near_pole;
                            std::cout<<"pole,"<<a<<','<<j<<','<<TangentAudit::switched<<','
                                     <<std::sqrt(delta)<<','<<pbrt_oracle::length(drift)<<'\n';
                            break;
                        }
                    }
                }
            }
            accepted+=pdf>0.f;
            auto avg=[](V x){return (double(x.x)+x.y+x.z)/3.;};
            host+=avg(expected);
            device_sum+=avg(w);
            projected+=avg(xyz(p[2]))*(2.*S::pi);
            density+=p[3].x*(2.*S::pi);
            const auto cosine=std::clamp(double(dot(xyz(p[1]),V{-u.x,0.f,u.y})),-1.,1.);
            bins[unsigned(std::min(179.,std::acos(cosine)*180./S::pi))]+=avg(w);
        }
        auto quantile=[&](double q) {
            double sum=0.;
            for (unsigned k=0;k<bins.size();++k) {
                sum+=bins[k]; if (sum>=q*device_sum) return k+1u;
            }
            return 180u;
        };
        const double rms=std::sqrt(rms_sum/std::max(1u,accepted));
        std::cout<<std::array{0,40,65}[a]<<','<<accepted<<','<<disagree<<','<<weight.relative()
                 <<','<<rms<<','<<outliers<<','<<near_pole<<','<<device_sum/trials<<','<<host/trials<<','<<projected/trials
                 <<','<<density/trials<<','<<quantile(.5)<<','<<quantile(.9)<<'\n';
        valid&=std::isfinite(projected+density+device_sum) &&
               std::abs(device_sum-host)/trials<.003 && disagree<8u &&
               weight.relative()<.001 && outliers-near_pole<8u;
    }
    return valid;
}
} // namespace layer_packet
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
