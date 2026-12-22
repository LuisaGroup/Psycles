// SPDX-License-Identifier: Apache-2.0
#include "cycles_svm_scattering.h"
#include "cycles_svm_scattering_ops.h"
#include "cycles_svm_microfacet.h"
#include <psycles/contract/optical_table.h>
#include <psycles/compiler/scattering_options.h>
#include <psycles/contract/beam_diffusion.h>
#include <psycles/luisa/cycles_sample_mapping.h>
#include <psycles/luisa/cycles_path_state.h>
#include <psycles/sampling/surface_scattering.h>
#include <psycles/sampling/layered_surface.h>
#include <psycles/sampling/fiber_scattering.h>
#include <vector>

namespace psycles::luisa_backend::cycles_svm {
using namespace luisa::compute;
namespace tag=cycles_closure;

// Both the compact (64-byte) and full (80-byte) layouts use two slots.
// Keep the roughness, IOR and auxiliary-slot index at the same offsets as
// the microfacet layout. No type-punning of other fields is required.
void ClosurePool::set_scattering(Expr<unsigned> i,const ScatteringParam &p) noexcept {
    const auto tail=load_word(i,56u);
    store_float(i,32u,p.alpha_u);
    store_float(i,36u,p.alpha_v);
    store_float(i,40u,p.ior);
    store_float3(i,44u,p.tangent);
    store_float(i,60u,p.tilt);
    store_float3(tail,0u,p.primary);
    store_float3(tail,12u,p.secondary);
    store_float3(tail,24u,p.albedo);
    store_float(tail,36u,p.thickness);
    store_float(tail,40u,p.phase_g);
    store_float(tail,44u,p.base_u);
    store_float(tail,48u,p.base_v);
    // The compiler bounds integration counts to positive int32 values.
    // Packing the source flag keeps the two-slot payload unchanged.
    store_word(tail,52u,p.depth|select(0u,0x80000000u,p.from_reflectance));
    store_word(tail,56u,p.samples);
    store_word(tail,60u,p.optical_table);
}
ScatteringParam ClosurePool::scattering(Expr<unsigned> i) const noexcept {
    const auto tail=load_word(i,56u);
    const auto source_depth=load_word(tail,52u);
    return {load_float3(i,44u),load_float(i,32u),load_float(i,36u),load_float(i,40u),load_float(i,60u),
            load_float3(tail,0u),load_float3(tail,12u),load_float3(tail,24u),
            load_float(tail,36u),load_float(tail,40u),load_float(tail,44u),load_float(tail,48u),
            source_depth&0x7fffffffu,load_word(tail,56u),load_word(tail,60u),
            (source_depth&0x80000000u)!=0u};
}

namespace detail {
using namespace compiler::cycles_svm;
static_assert(tag::type_scattering_dielectric==CLOSURE_BSDF_SCATTERING_DIELECTRIC_ID);
static_assert(tag::type_scattering_subsurface==CLOSURE_BSDF_SCATTERING_SUBSURFACE_ID);
static_assert(tag::type_scattering_fresnel_exit==CLOSURE_BSDF_SCATTERING_FRESNEL_EXIT_ID);
static_assert(tag::type_scattering_thin_dielectric==CLOSURE_BSDF_SCATTERING_THIN_DIELECTRIC_ID);
static_assert(tag::type_scattering_conductor==CLOSURE_BSDF_SCATTERING_CONDUCTOR_ID);
static_assert(tag::type_scattering_coated_diffuse==CLOSURE_BSDF_SCATTERING_COATED_DIFFUSE_ID);
static_assert(tag::type_scattering_coated_conductor==CLOSURE_BSDF_SCATTERING_COATED_CONDUCTOR_ID);
static_assert(tag::type_scattering_fiber==CLOSURE_BSDF_SCATTERING_FIBER_ID);
static_assert(tag::type_scattering_diffuse_transmission==CLOSURE_BSDF_SCATTERING_DIFFUSE_TRANSMISSION_ID);

void node_scattering(Cursor &cursor,Stack &stack,Expr<unsigned> type,
                     Expr<luisa::float3> weight,Expr<float> mix,ShaderData &sd,
                     Expr<unsigned> path_flags) noexcept {
    auto read3=[&]() {
        const auto x=cursor.word(),y=cursor.word(),z=cursor.word();
        return stack_load_input_float3(stack,x,y,z);
    };
    auto read=[&](){return stack_load_input_float(stack,cursor.word());};
    const Float3 primary=read3(),secondary=read3(),albedo=read3();
    Float alpha_u=read(),alpha_v=read(),base_u=read(),base_v=read();
    const Float ior=read(),thickness=read(),phase_g=read(),tilt=read();
    const auto depth=cursor.word(),samples=cursor.word(),optical=cursor.word(),packed=cursor.word();
    if (!sd.closure) { return; }
    auto &pool=*sd.closure;
    const auto a=bsdf_allocate(sd,weight*mix);
    const Bool valid=pool.allocate_extra(a,1u);
    $if(valid) {
        const auto normal=stack_load_float3_default(stack,cursor.byte(packed,0u),sd.N);
        const auto tangent=stack_load_float3_default(stack,cursor.byte(packed,1u),sd.dPdu);
        const auto n=native_vector_math::safe_normalize_nonzero_or(normal,sd.N);
        const auto t=native_vector_math::safe_normalize_nonzero_or(
            tangent-dot(tangent,n)*n,cycles_sample_mapping::make_orthonormals(n).tangent);
        const Bool back=(sd.flag&shader_data_backfacing)!=0u;
        const Bool glass=(type==tag::type_scattering_dielectric)|(type==tag::type_scattering_subsurface);
        const Bool thin=type==tag::type_scattering_thin_dielectric;
        const Bool diffuse=type==tag::type_scattering_diffuse_transmission;
        const Float e=select(1.f,ior,ior>0.f);
        const Float eta=select(e,1.f/e,glass&back);
        const Bool from_reflectance=cursor.byte(packed,2u)!=0u;
        // Apply the integrator's optional regularization to the resolved
        // GGX axes before deciding whether this closure is delta. Evaluation,
        // sampling and PDFs all consume the same, once-adjusted values.
        const Bool regularize=(cursor.byte(packed,3u)!=0u) &
            ((path_flags & cycles_path_state::flag_uncorrelated_footprint)!=0u);
        const auto adjusted=[](Float a) {
            return select(a,clamp(2.f*a,.1f,.3f),a<.3f);
        };
        $if(regularize) {
            alpha_u=adjusted(alpha_u);
            alpha_v=adjusted(alpha_v);
            $if(type==tag::type_scattering_coated_conductor) {
                base_u=adjusted(base_u);
                base_v=adjusted(base_v);
            };
        };
        pool.set_type(a.index,type);
        pool.set_normal(a.index,n);
        pool.set_scattering(a.index,{t,alpha_u,alpha_v,eta,tilt,primary,secondary,
            clamp(albedo,0.f,1.f),max(thickness,1.e-20f),clamp(phase_g,-1.f,1.f),
            base_u,base_v,depth,samples,optical,from_reflectance});
        sd.flag|=shader_data_bsdf;
        $if(type==tag::type_scattering_subsurface) { sd.flag|=unsigned(SD_BSSRDF); };
        const Bool smooth=luisa::compute::max(alpha_u,alpha_v)<1.e-3f;
        const Bool delta=thin | (glass&(smooth|(eta==1.f))) |
                         ((type==tag::type_scattering_conductor)&smooth);
        $if(!delta) { sd.flag|=shader_data_bsdf_has_eval; };
        $if(glass|thin|diffuse|(type==tag::type_scattering_fiber)) {
            sd.flag|=shader_data_bsdf_has_transmission;
        };
    };
}

void setup_diffusion_exit(ShaderData &sd,const KernelGlobals &kg,Expr<unsigned> table,
                          Expr<luisa::float3> normal) noexcept {
    namespace beam=contract::beam_diffusion;
    auto &pool=*sd.closure;
    const auto a=bsdf_allocate(sd,make_float3(1.f));
    const Bool valid=pool.allocate_extra(a,1u);
    $if(valid) {
        const UInt offset=cycles45_tables::total_size+table-1u;
        const Float eta=kg.cycles_bsdf_data(offset+unsigned(beam::ior));
        const Float norm=kg.cycles_bsdf_data(offset+unsigned(beam::exit_normalization));
        const auto t=cycles_sample_mapping::make_orthonormals(normal).tangent;
        pool.set_type(a.index,tag::type_scattering_fresnel_exit);
        pool.set_normal(a.index,normal);
        pool.set_scattering(a.index,{t,1.f,1.f,eta,0.f,make_float3(1.f),make_float3(0.f),
                                    make_float3(0.f),norm,0.f,0.f,0.f,0u,0u,0u});
        sd.flag|=shader_data_bsdf|shader_data_bsdf_has_eval;
    };
}

namespace {
using S=psycles::sampling::SurfaceScattering<DeviceScatteringOps>;
struct Frame {
    Float3 t,b,n;
    Frame(Float3 normal,Float3 tangent):t(tangent),b(cross(normal,tangent)),n(normal) {}
    Float3 local(Float3 v) const { return make_float3(dot(v,t),dot(v,b),dot(v,n)); }
    Float3 world(Float3 v) const { return v.x*t+v.y*b+v.z*n; }
};
constexpr bool enabled(ClosureTypeMask mask,unsigned type) { return (mask&(ClosureTypeMask(1)<<type))!=0; }

using Fiber=psycles::sampling::FiberScattering<DeviceScatteringOps>;
Fiber make_fiber(const ShaderData &sd,Float3 view,const ScatteringParam &p) {
    // Ribbons store 2*v-1. A round primitive has no intersection
    // v, so recover the same signed offset from its radial frame.
    const Float h=select(2.f*sd.v-1.f,
        select(sd.v,Fiber::circular_offset(view),(sd.type&primitive_curve_thick)!=0u),
        (sd.type&primitive_curve)!=0u);
    Float3 sigma=max(p.primary,make_float3(0.f));
    $if(p.from_reflectance) { sigma=Fiber::absorption(p.primary,p.alpha_v); };
    return Fiber(view,h,p.ior,sigma,p.alpha_u,p.alpha_v,p.tilt);
}

// This is a directional *value* correction. Keep the sampled direction,
// event mass, density, eta, and random dimensions of the original proposal.
// Importance transport uses the direction from which the adjoint radiance
// path would have arrived. For transmission this reverses the IOR as well.
void compensate_glass(S::Sample &s,const KernelGlobals &kg,const ScatteringParam &p,
                      const S::Alpha &a,Float3 view,Float eta,bool radiance) {
    const Bool enabled=(p.samples&scattering_options::multi_ggx)!=0u;
    $if(enabled & !a.smooth & (eta!=1.f) & (s.pdf>0.f)) {
        const Float z=radiance ? view.z:s.next.z;
        s.value*=scattering_glass_energy_scale(kg,abs(z),sqrt(sqrt(a.x*a.y)),S::facing_eta(z,eta));
    };
}

template<bool Sample>
S::Sample scatter(const ShaderData &sd,const ShaderClosureCommon &common,const ScatteringParam &p,
                  Float3 input,ClosureTypeMask types,BsdfTransport transport,const KernelGlobals *kg) {
    const bool radiance=transport.mode==TransportMode::radiance;
    const Frame frame(common.N,p.tangent);
    const auto view=frame.local(sd.wi);
    const auto a=S::ggx(p.alpha_u,p.alpha_v);
    const S::Random r{input.z,input.x,input.y};
    const auto d=Sample ? make_float3(0.f) : frame.local(input);
    Float3 primary=p.primary,secondary=p.secondary;
    if (enabled(types,tag::type_scattering_conductor) ||
        enabled(types,tag::type_scattering_coated_conductor)) {
        $if(p.from_reflectance & ((common.type==tag::type_scattering_conductor) |
                                 (common.type==tag::type_scattering_coated_conductor))) {
            secondary=S::metal_k_from_reflectance(p.primary);
            primary=make_float3(1.f);
        };
    }
    S::Sample s;
    $switch(common.type) {
        if (enabled(types,tag::type_scattering_dielectric) || enabled(types,tag::type_scattering_subsurface)) {
            const std::uint32_t models[]{tag::type_scattering_dielectric,tag::type_scattering_subsurface};
            luisa::compute::detail::SwitchCaseStmtBuilder{luisa::span<const std::uint32_t>{models}} % [&] {
                if constexpr (Sample) { s=S::glass_sample(view,a,p.ior,r,radiance); }
                else { s=S::glass_eval(view,d,a,p.ior,radiance); }
                if (kg && enabled(types,tag::type_scattering_dielectric)) {
                    $if(common.type==tag::type_scattering_dielectric) {
                        compensate_glass(s,*kg,p,a,view,p.ior,radiance);
                    };
                }
            };
        }
        if (enabled(types,tag::type_scattering_fresnel_exit)) {
            $case(tag::type_scattering_fresnel_exit) {
                const Float3 one=make_float3(1.f),zero=make_float3(0.f);
                if constexpr (Sample) { s=S::diffuse_sample(view,one,zero,r); }
                else { s=S::diffuse_eval(view,d,one,zero); }
                s.value*=S::pi*S::fresnel_exit(s.next.z,p.ior,p.thickness,radiance);
            };
        }
        if (enabled(types,tag::type_scattering_thin_dielectric)) {
            $case(tag::type_scattering_thin_dielectric) {
                if constexpr (Sample) { s=S::thin_sample(view,p.ior,r); }
            };
        }
        if (enabled(types,tag::type_scattering_conductor)) {
            $case(tag::type_scattering_conductor) {
                if constexpr (Sample) { s=S::metal_sample(view,a,primary,secondary,r); }
                else { s=S::metal_eval(view,d,a,primary,secondary); }
                if (kg) {
                    $if(((p.samples&scattering_options::multi_ggx)!=0u) & !a.smooth & (s.pdf>0.f)) {
                        const Float z=radiance ? view.z:s.next.z;
                        s.value*=scattering_conductor_energy_scale(*kg,abs(z),sqrt(sqrt(a.x*a.y)),
                                                                   primary,secondary);
                    };
                }
            };
        }
        if (enabled(types,tag::type_scattering_diffuse_transmission)) {
            $case(tag::type_scattering_diffuse_transmission) {
                const auto ref=S::sat3(p.primary),trans=S::sat3(p.secondary);
                if constexpr (Sample) { s=S::diffuse_sample(view,ref,trans,r); }
                else { s=S::diffuse_eval(view,d,ref,trans); }
            };
        }
        if (enabled(types,tag::type_scattering_coated_diffuse) ||
            enabled(types,tag::type_scattering_coated_conductor)) {
            const std::uint32_t models[]{tag::type_scattering_coated_diffuse,tag::type_scattering_coated_conductor};
            luisa::compute::detail::SwitchCaseStmtBuilder{luisa::span<const std::uint32_t>{models}} % [&] {
                using Layer=psycles::sampling::LayeredSurface<DeviceScatteringOps>;
                const Bool metal=common.type==tag::type_scattering_coated_conductor;
                const Layer layer({a,S::ggx(p.base_u,p.base_v),p.ior,metal,primary,secondary,
                                   p.albedo,p.thickness,p.phase_g,p.depth,p.samples&scattering_options::sample_count},radiance);
                if constexpr (Sample) { s=layer.sample(view,r); }
                else { s=layer.eval(view,d); }
            };
        }
        if (enabled(types,tag::type_scattering_fiber)) {
            $case(tag::type_scattering_fiber) {
                const auto fiber=make_fiber(sd,view,p);
                if constexpr (Sample) { s=fiber.sample(r); }
                else { s=fiber.eval(d); }
            };
        }
        $default {};
    };
    s.next=frame.world(s.next);
    return s;
}
} // namespace

BsdfSample scattering_sample(const ShaderData &sd,const ShaderClosureCommon &common,const ScatteringParam &p,
                             Expr<luisa::float3> random,ClosureTypeMask types,BsdfTransport transport,
                             const KernelGlobals *kg) noexcept {
    const auto s=scatter<true>(sd,common,p,random,types,transport,kg);
    const Bool diffuse=tag::is_bsdf_diffuse(common.type);
    const UInt kind=select(select(tag::label_glossy,tag::label_singular,s.delta),tag::label_diffuse,diffuse);
    const UInt side=select(tag::label_reflect,tag::label_transmit,dot(common.N,s.next)<0.f);
    const Float2 roughness=select(make_float2(p.alpha_u,p.alpha_v),make_float2(1.f),diffuse);
    return {.value=s.value,.wo=s.next,.pdf=s.pdf,.sampled_roughness=roughness,.eta=s.eta,
            .label=select(tag::label_none,kind|side,s.pdf>0.f)};
}
BsdfEvaluation scattering_eval(const ShaderData &sd,const ShaderClosureCommon &common,const ScatteringParam &p,
                               Expr<luisa::float3> next,ClosureTypeMask types,BsdfTransport transport,
                               const KernelGlobals &kg) noexcept {
    const auto s=scatter<false>(sd,common,p,next,types,transport,&kg);
    return {.value=s.value,.pdf=s.pdf};
}
#include "cycles_svm_scattering_spectrum.inl"
} // namespace detail
} // namespace psycles::luisa_backend::cycles_svm
