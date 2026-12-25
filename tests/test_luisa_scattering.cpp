// SPDX-License-Identifier: Apache-2.0
// Exercise the production pool layout and BSDF dispatch, independently of
// camera and lighting. Reference templates also have a pinned PBRT oracle.
#include "../src/render/integrators/transport/surface/bsdf.h"
#include <psycles/render/shaders/context/shader.h>
#include "luisa_cycles_svm_test_kernel_globals.h"
#include "reference/pbrt_scalar_ops.h"
#include <psycles/render/integrators/transport/surface/lobes/fiber.h>
#include <psycles/render/integrators/transport/surface/lobes/layered.h>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace luisa::compute;
namespace render = psycles::render;
namespace bsdf = psycles::render::bsdf;
namespace shaders = render::shaders;
namespace tag=render::shaders::closure;
using Ops=pbrt_oracle::ScalarOps;
using V=pbrt_oracle::V;
using S=bsdf::SurfaceScattering<Ops>;
using Layer=bsdf::LayeredSurface<Ops>;
using Fiber=bsdf::FiberScattering<Ops>;
constexpr unsigned draws=1024u;
constexpr unsigned first=tag::type_scattering_dielectric;
constexpr unsigned last=tag::type_scattering_fresnel_exit;
constexpr unsigned count=draws*(last-first+1u);

bool layered(unsigned type) {
    return type==tag::type_scattering_coated_diffuse || type==tag::type_scattering_coated_conductor;
}

S::Sample reference(unsigned type,unsigned index,luisa::float4 xi,bool radiance,bool evaluate,
                    V next={-.8f,0.f,.6f}) {
    const V view{.6f,0.f,.8f};
    const S::Random r{xi.z,xi.x,xi.y};
    const bool smooth=(index&3u)==0u;
    const auto a=S::ggx(smooth ? 0.f:.12f,smooth ? 0.f:.28f);
    const bool converted=(index&1u)!=0;
    const V primary{.55f,.32f,.19f},secondary{.36f,.4f,.16f};
    const auto n=converted ? Ops::rgb(1.f):primary;
    const auto k=converted ? S::metal_k_from_reflectance(primary):secondary;
    switch (type) {
        case tag::type_scattering_dielectric:
        case tag::type_scattering_subsurface:
            return evaluate ? S::glass_eval(view,next,a,1.5f,radiance):
                              S::glass_sample(view,a,1.5f,r,radiance);
        case tag::type_scattering_thin_dielectric:
            return evaluate ? S::Sample{}:S::thin_sample(view,1.5f,r);
        case tag::type_scattering_conductor:
            return evaluate ? S::metal_eval(view,next,a,n,k):S::metal_sample(view,a,n,k,r);
        case tag::type_scattering_coated_diffuse:
        case tag::type_scattering_coated_conductor: {
            const bool metal=type==tag::type_scattering_coated_conductor;
            const Layer layer({a,S::ggx(.26f,.31f),1.5f,metal,metal ? n:primary,metal ? k:secondary,
                               {.15f,.15f,.15f},.25f,.2f,8,2},radiance);
            return evaluate ? layer.eval(view,next):layer.sample(view,r);
        }
        case tag::type_scattering_fiber: {
            const auto b=smooth ? 0.f:.28f;
            const Fiber hair(view,.2f,1.5f,converted ? Fiber::absorption(primary,b):primary,
                             smooth ? 0.f:.12f,b,2.f);
            return evaluate ? hair.eval(next):hair.sample(r);
        }
        case tag::type_scattering_diffuse_transmission:
            return evaluate ? S::diffuse_eval(view,next,primary,secondary):
                              S::diffuse_sample(view,primary,secondary,r);
        case tag::type_scattering_fresnel_exit: {
            auto s=evaluate ? S::diffuse_eval(view,next,Ops::rgb(1.f),{}):
                              S::diffuse_sample(view,Ops::rgb(1.f),{},r);
            s.value=s.value*(S::pi*S::fresnel_exit(s.next.z,1.5f,.25f,radiance));
            return s;
        }
        default: throw std::runtime_error("unknown physical model");
    }
}

struct Error {
    double square{},energy{};
    void add(double a,double b) {
        if (!std::isfinite(a+b)) { throw std::runtime_error("non-finite kernel observation"); }
        square+=(a-b)*(a-b); energy+=b*b;
    }
    double relative() const { return std::sqrt(square/std::max(energy,1.e-10)); }
};

bool run(Device &device,bool radiance) {
    auto stream=device.create_stream();
    std::mt19937 rng(284731);
    auto u=[&] { return (float(rng()>>9)+.5f)*0x1p-23f; };
    std::vector<luisa::float4> values(count*3),randoms(count);
    std::vector<luisa::uint4> metadata(count);
    for (auto &random:randoms) { random={u(),u(),u(),0}; }
    const auto transport=radiance ? render::physical_radiance : render::adjoint_importance;
    Kernel1D kernel=[&](BufferFloat4 random,BufferFloat4 output,BufferUInt4 meta) {
        const UInt i=dispatch_x(),type=i/draws+first;
        const Bool smooth=(i&3u)==0u;
        const Bool convert=((i&1u)!=0u) & ((type==tag::type_scattering_conductor) |
            (type==tag::type_scattering_coated_conductor) | (type==tag::type_scattering_fiber));
        const auto normal=make_float3(0.f,0.f,1.f),tangent=make_float3(1.f,0.f,0.f);
        const auto identity=make_float4x4(1.f);
        // Match the production allocation policy. Cycles' anisotropic
        // microfacet tangent would require a fifth vec4 in the wide stride.
        shaders::ClosurePool pool{2u,{.may_have_anisotropic_microfacet=!radiance,
                                  .compact_64b_slots=radiance}};
        shaders::ShaderData sd{make_float3(0.f),normal,normal,make_float3(.6f,0.f,.8f),
            shaders::primitive_triangle,0u,0u,0u,0u,0.f,.6f,0u,0.f,1.f,0.f,0.f,
            0.f,0.f,0.f,0.f,tangent,make_float3(0.f,1.f,0.f),identity,identity,0u,&pool};
        const auto a=pool.allocate(type,make_float3(1.f));
        const auto valid=pool.allocate_extra(a,1u);
        $if(valid) {
            pool.set_normal(a.index,normal);
            pool.set_sample_weight(a.index,1.f);
            pool.set_scattering(a.index,{tangent,select(.12f,0.f,smooth),select(.28f,0.f,smooth),
                1.5f,2.f,make_float3(.55f,.32f,.19f),make_float3(.36f,.4f,.16f),
                make_float3(.15f),.25f,.2f,.26f,.31f,8u,2u,0u,convert});
            psycles::test_support::DefaultKernelGlobals kg;
            const auto sample=bsdf::bsdf_sample(kg,sd,a.index,random.read(i).xyz(),
                                                   tag::scattering_mask,transport);
            const auto eval=bsdf::bsdf_eval(kg,sd,a.index,make_float3(-.8f,0.f,.6f),
                                               tag::scattering_mask,transport);
            output.write(3u*i,make_float4(sample.value,sample.pdf));
            output.write(3u*i+1u,make_float4(sample.wo,sample.eta));
            output.write(3u*i+2u,make_float4(eval.value,eval.pdf));
            meta.write(i,make_uint4(pool.count(),pool.left(),pool.common(a.index).type,sample.label));
        };
    };
    auto shader_fn=device.compile(kernel,ShaderOption{.enable_cache=false,.enable_fast_math=true});
    auto input=device.create_buffer<luisa::float4>(count);
    auto output=device.create_buffer<luisa::float4>(values.size());
    auto meta=device.create_buffer<luisa::uint4>(count);
    stream<<input.copy_from(randoms.data())<<shader_fn(input,output,meta).dispatch(count)
          <<output.copy_to(values.data())<<meta.copy_to(metadata.data())<<synchronize();
    bool ok=true;
    for (unsigned type=first;type<=last;++type) {
        Error direction,throughput,direct,pdf,matched_pdf;
        unsigned disagreement=0;
        double observed=0,expected=0;
        for (unsigned j=0;j<draws;++j) {
            const auto i=(type-first)*draws+j;
            const auto s=reference(type,j,randoms[i],radiance,false);
            const auto e=reference(type,j,randoms[i],radiance,true);
            const auto f=values[3*i],d=values[3*i+1],g=values[3*i+2];
            if (metadata[i].x!=1 || metadata[i].y!=0 || metadata[i].z!=type) {
                throw std::runtime_error("two-slot closure allocation failed");
            }
            if ((s.pdf>0)!=(f.w>0)) { ++disagreement; }
            if (s.pdf>0 && f.w>0) {
                direction.add(d.x,s.next.x); direction.add(d.y,s.next.y); direction.add(d.z,s.next.z);
                direction.add(d.w,s.eta);
                throughput.add(f.x/f.w,s.value.x/s.pdf);
                throughput.add(f.y/f.w,s.value.y/s.pdf);
                throughput.add(f.z/f.w,s.value.z/s.pdf);
                pdf.add(f.w,s.pdf);
                if (!s.delta) {
                    const auto fixed=reference(type,j,randoms[i],radiance,true,{d.x,d.y,d.z});
                    matched_pdf.add(f.w,fixed.pdf);
                }
                if (s.delta!=((metadata[i].w&tag::label_singular)!=0)) { ++disagreement; }
            }
            if (f.w>0) { observed+=f.x/f.w; }
            if (s.pdf>0) { expected+=s.value.x/s.pdf; }
            direct.add(g.x,e.value.x); direct.add(g.y,e.value.y); direct.add(g.z,e.value.z);
            direct.add(g.w,e.pdf);
        }
        const double dmean=(observed-expected)/draws;
        std::cout<<(radiance ? "radiance":"importance")<<','<<type<<','<<disagreement<<','
                 <<direction.relative()<<','<<throughput.relative()<<','<<pdf.relative()<<','
                 <<direct.relative()<<','<<dmean<<','<<matched_pdf.relative()<<'\n';
        // Hashes of replayed layer directions can change with rounding. Check
        // their statistical weight independently from the fixed input eval.
        ok &= matched_pdf.relative()<.006;
        if (layered(type)) { ok &= std::abs(dmean)<.04 && direct.relative()<.003; }
        else {
            ok &= disagreement<=1 && direction.relative()<.002 && throughput.relative()<.003 &&
                  direct.relative()<.003 && pdf.relative()<.006;
        }
    }
    return ok;
}
} // namespace

int main(int argc,char **argv) try {
    Context context{argv[0]};
    auto device=context.create_device(argc>1 ? argv[1]:"fallback");
    std::cout<<"mode,type,classification_diff,direction_eta_relative,weight_relative,"
                "sample_pdf_relative,eval_relative,weight_bias,matched_direction_pdf_relative\n";
    const bool camera=run(device,true),adjoint=run(device,false);
    return camera && adjoint ? 0:1;
} catch (const std::exception &e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
