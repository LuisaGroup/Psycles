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
// SPDX-License-Identifier: Apache-2.0
namespace {
namespace table=contract::optical_table;

struct OpticalReader {
    using Float=luisa::compute::Float;
    using UInt=luisa::compute::UInt;
    const KernelGlobals &kg;
    UInt base;
    Float load(UInt i) const { return kg.cycles_bsdf_data(base+i); }
    static UInt index(Float v) { return cast<unsigned>(v); }
    static UInt min(UInt a,UInt b) { return luisa::compute::min(a,b); }
    static Float max(Float a,Float b) { return luisa::compute::max(a,b); }
    static Float pick(Bool c,Float a,Float b) { return select(b,a,c); }
    template<class Fetch>
    static UInt interval(UInt n,Float target,Fetch f) {
        UInt a=0u,b=n-1u;
        $while(b-a>1u) {
            const UInt mid=(a+b)/2u;
            $if(target<f(mid)) { b=mid; }
            $else { a=mid; };
        };
        return a;
    }
};

struct SpectralInputs {
    SampledSpectrum primary,secondary,albedo,ior;
    Bool dispersive=false;

    SpectralInputs(const KernelGlobals &kg,const ShaderData &sd,const ShaderClosureCommon &common,
                   const ScatteringParam &p,const SpectrumInstance &spec,const SampledWavelengths &w,
                   ClosureTypeMask mask)
        :primary(spec.zero()),secondary(spec.zero()),albedo(spec.zero()),ior(spec.constant(p.ior)) {
        const bool coat=enabled(mask,tag::type_scattering_coated_conductor) ||
                        enabled(mask,tag::type_scattering_coated_diffuse);
        const bool metal=enabled(mask,tag::type_scattering_conductor) ||
                         enabled(mask,tag::type_scattering_coated_conductor);
        const bool dye=enabled(mask,tag::type_scattering_fiber) ||
                       enabled(mask,tag::type_scattering_diffuse_transmission);
        // Reflectance and transmittance are bounded spectra. Complex
        // index and absorption inputs are unbounded. Convert R to k or
        // fiber attenuation only after active-wavelength evaluation.
        if (coat || metal || dye) {
            const Bool diffuse=common.type==tag::type_scattering_diffuse_transmission;
            $if(p.from_reflectance | diffuse | (common.type==tag::type_scattering_coated_diffuse)) {
                primary=spec.decode_reflectance_eval(p.primary,w);
            } $else {
                primary=spec.decode_scale_invariant_eval(p.primary,w);
            };
        }
        // Only conductor-family closures and diffuse transmission consume
        // secondary; fiber and coated diffuse ignore its value.
        if (metal || enabled(mask,tag::type_scattering_diffuse_transmission)) {
            const Bool diffuse=common.type==tag::type_scattering_diffuse_transmission;
            $if(diffuse) {
                secondary=spec.decode_reflectance_eval(p.secondary,w);
            } $else {
                secondary=spec.decode_scale_invariant_eval(p.secondary,w);
            };
        }
        if (coat) {
            $if((common.type==tag::type_scattering_coated_diffuse) |
                (common.type==tag::type_scattering_coated_conductor)) {
                albedo=spec.decode_reflectance_eval(p.albedo,w);
            };
        }
        if (!metal && !coat && !enabled(mask,tag::type_scattering_dielectric) &&
            !enabled(mask,tag::type_scattering_thin_dielectric)) { return; }
        $if((p.optical_table!=0u)&(common.type!=tag::type_scattering_subsurface)) {
            const OpticalReader r{kg,cycles45_tables::total_size+p.optical_table-1u};
            const auto lookup=[&](table::Header channel,SampledSpectrum &dst) {
                const UInt offset=r.index(r.load(static_cast<unsigned>(channel)));
                $if(offset!=0u) {
                    for (unsigned i=0;i<dst.dim();++i) {
                        const Float v=table::sample(r,offset,w.lambdas.lane(i));
                        dst.set_lane(i,v);
                    }
                };
                return offset!=0u;
            };
            if (metal) {
                lookup(table::conductor_eta,primary);
                lookup(table::conductor_k,secondary);
            }
            dispersive=lookup(table::eta,ior);
            $if(dispersive) {
                const Bool inside=((sd.flag&shader_data_backfacing)!=0u)&
                                  (common.type==tag::type_scattering_dielectric);
                const Bool flip=inside!=(r.load(static_cast<unsigned>(table::reciprocal))!=0.f);
                for (unsigned i=0;i<ior.dim();++i) {
                    const Float value=ior.lane(i);
                    const Float eta=select(1.f,value,value>0.f);
                    ior.set_lane(i,select(eta,1.f/eta,flip));
                }
            };
        };
    }
    // Group spectral channels in threes for the shared vector algebra.
    // Pad short groups by repeating the first channel in the group.
    static Float3 pack(const SampledSpectrum &v,unsigned first) {
        return make_float3(v.lane(first),v.lane(first+1u<v.dim() ? first+1u:first),
                           v.lane(first+2u<v.dim() ? first+2u:first));
    }
    void batch(ScatteringParam &p,unsigned first) const {
        p.primary=pack(primary,first);
        p.secondary=pack(secondary,first);
        p.albedo=pack(albedo,first);
        p.ior=ior.hero();
    }
};

void put_group(SampledSpectrum &dst,unsigned start,Float3 v) {
    dst.set_lane(start,v.x);
    if (start+1u<dst.dim()) { dst.set_lane(start+1u,v.y); }
    if (start+2u<dst.dim()) { dst.set_lane(start+2u,v.z); }
}

// An achromatic interface refracts all wavelengths along the same ray.
// Only storage and color arithmetic depend on the selected spectrum.
struct LayerPacket {
    using Color=SampledSpectrum;
    struct Sample {
        Float3 next;
        Color value;
        Float pdf,eta;
        Bool delta;
    };
    static Color black(const Color &ref) { return Color::zero(ref.dim()); }
    static Color saturate(const Color &v) { return spec_clamp(v,0.f,1.f); }
    static Float peak(const Color &v) { return max_component(v); }
    static Sample grey(const S::Sample &s,const Color &ref) {
        return {s.next, Color::constant(ref.dim(),s.value.x), s.pdf,s.eta,s.delta};
    }
    // All groups receive the same VNDF sample. The metal sampling density
    // depends only on the microfacet axes and direction, never on eta or k.
    template<class Draw>
    static Sample metal(const Color &n,const Color &k,Draw &&draw) {
        const auto base=draw(SpectralInputs::pack(n,0u),SpectralInputs::pack(k,0u));
        auto result=grey(base,n);
        put_group(result.value,0u,base.value);
        for (unsigned i=3u;i<n.dim();i+=3u) {
            const auto s=draw(SpectralInputs::pack(n,i),SpectralInputs::pack(k,i));
            put_group(result.value,i,s.value);
        }
        return result;
    }
};

constexpr auto layer_types=(ClosureTypeMask{1u}<<tag::type_scattering_coated_diffuse) |
                           (ClosureTypeMask{1u}<<tag::type_scattering_coated_conductor);

// Each batch stores up to three wavelength values, but it is not an
// independent path. The whole packet drives the shared directional proposal.
constexpr auto packet_types=layer_types | (ClosureTypeMask{1u}<<tag::type_scattering_fiber) |
                            (ClosureTypeMask{1u}<<tag::type_scattering_diffuse_transmission);

template<bool Sample,class Result>
void packet_response(Result &result,const ShaderData &sd,const ShaderClosureCommon &common,
    ScatteringParam p,const SpectralInputs &inputs,Float3 x,ClosureTypeMask mask,BsdfTransport transport) {
    const Frame frame(common.N,p.tangent);
    const auto view=frame.local(sd.wi);
    const auto d=Sample ? make_float3(0.f):frame.local(x);
    const S::Random r{x.z,x.x,x.y};
    S::Sample s{};
    if (enabled(mask,tag::type_scattering_diffuse_transmission)) {
        $if(common.type==tag::type_scattering_diffuse_transmission) {
            const auto refl=spec_clamp(inputs.primary,0.f,1.f);
            const auto trans=spec_clamp(inputs.secondary,0.f,1.f);
            // DiffuseTransmissionBxDF selects with the maximum component,
            // including any channel beyond the first batch of three.
            const auto a=make_float3(max_component(refl)),b=make_float3(max_component(trans));
            if constexpr (Sample) { s=S::diffuse_sample(view,a,b,r); }
            else { s=S::diffuse_eval(view,d,a,b); }
            result.value=spec_select(trans,refl,s.next.z*view.z>0.f)*(abs(s.next.z)*S::inv_pi);
        };
    }
    if (enabled(mask,tag::type_scattering_fiber)) {
        $if(common.type==tag::type_scattering_fiber) {
            const auto n=result.value.dim();
            Fiber::LobeWeights sum{0.f,0.f,0.f,0.f};
            // All kinematics (h, eta, tilt, view, sigma-independent lobes)
            // are shared across wavelength groups. Host/JIT temporaries only;
            // no device-side allocation or extra path draws.
            inputs.batch(p,0u);
            Fiber base=make_fiber(sd,view,p);
            base.accumulate_lobes(sum,n);
            std::vector<Fiber::Attenuations> extra_att;
            extra_att.reserve((n+2u)/3u);
            for (unsigned i=3u;i<n;i+=3u) {
                inputs.batch(p,i);
                Float3 sigma=max(p.primary,make_float3(0.f));
                $if(p.from_reflectance) { sigma=Fiber::absorption(p.primary,p.alpha_v); };
                auto att=base.attenuations_for_sigma(sigma);
                Fiber::accumulate_attenuations(sum,att,n-i);
                extra_att.push_back(att);
            }
            base.set_lobe_weights(sum);
            // Longitudinal and azimuthal densities are wavelength-independent
            // and are evaluated once for the common sampled/evaluated direction.
            if constexpr (Sample) {
                Fiber::Densities densities;
                s=base.sample_with_densities(r,densities);
                put_group(result.value,0u,s.value);
                for (unsigned i=3u;i<n;i+=3u) {
                    put_group(result.value,i,base.value_with_densities(extra_att[(i-3u)/3u],densities));
                }
            } else {
                const auto densities=base.eval_densities(d);
                s=base.eval_with_densities(d,densities);
                put_group(result.value,0u,s.value);
                for (unsigned i=3u;i<n;i+=3u) {
                    put_group(result.value,i,base.value_with_densities(extra_att[(i-3u)/3u],densities));
                }
            }
        };
    }
    if (mask&layer_types) {
        $if((common.type==tag::type_scattering_coated_diffuse) |
            (common.type==tag::type_scattering_coated_conductor)) {
            auto n=inputs.primary,k=inputs.secondary;
            const Bool metal=common.type==tag::type_scattering_coated_conductor;
            $if(metal & p.from_reflectance) {
                for (unsigned i=0;i<n.dim();i+=3u) {
                    put_group(k,i,S::metal_k_from_reflectance(SpectralInputs::pack(n,i)));
                }
                n=SampledSpectrum::one(n.dim());
            };
            using Layer=psycles::sampling::LayeredSurface<DeviceScatteringOps,LayerPacket>;
            const Layer layer({S::ggx(p.alpha_u,p.alpha_v),S::ggx(p.base_u,p.base_v),
                               inputs.ior.hero(),metal,n,k,inputs.albedo,p.thickness,p.phase_g,
                               p.depth,p.samples&scattering_options::sample_count},transport.mode==TransportMode::radiance);
            const auto response=[&] {
                if constexpr (Sample) { return layer.sample(view,r); }
                else { return layer.eval(view,d); }
            }();
            s.next=response.next;
            s.pdf=response.pdf;
            s.delta=response.delta;
            result.value=response.value;
        };
    }
    result.pdf=s.pdf;
    if (result.lane_pdf) { *result.lane_pdf=SampledSpectrum::constant(result.value.dim(),s.pdf); }
    if constexpr (Sample) {
        result.terminated_secondary=inputs.dispersive;
        result.wo=frame.world(s.next);
        result.eta=1.f;
        const Bool diffuse=common.type==tag::type_scattering_diffuse_transmission;
        result.sampled_roughness=select(make_float2(p.alpha_u,p.alpha_v),make_float2(1.f),diffuse);
        const auto kind=select(select(tag::label_glossy,tag::label_singular,s.delta),tag::label_diffuse,diffuse);
        const auto side=select(tag::label_reflect,tag::label_transmit,s.next.z<0.f);
        result.label=select(tag::label_none,kind|side,s.pdf>0.f);
    }
}

template<bool Sample,class Result,class Body>
void dispatch_packet(Result &result,const ShaderData &sd,const ShaderClosureCommon &common,
    const ScatteringParam &p,const SpectralInputs &inputs,Float3 x,ClosureTypeMask types,BsdfTransport transport,Body ordinary) {
    if (result.value.dim()==3u || !(types&packet_types)) { ordinary(types); return; }
    const ClosureTypeMask rest=types&~packet_types;
    if (!rest) {
        packet_response<Sample>(result,sd,common,p,inputs,x,types,transport);
    } else {
        $if((common.type==tag::type_scattering_fiber) |
            (common.type==tag::type_scattering_diffuse_transmission) |
            (common.type==tag::type_scattering_coated_diffuse) |
            (common.type==tag::type_scattering_coated_conductor)) {
            packet_response<Sample>(result,sd,common,p,inputs,x,types,transport);
        }
        $else { ordinary(rest); };
    }
}
} // namespace

void scattering_sample_spectral(BsdfSpectralSample &result,const KernelGlobals &kg,
    const ShaderData &sd,const ShaderClosureCommon &common,ScatteringParam p,
    Expr<luisa::float3> random,const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,ClosureTypeMask types,BsdfTransport transport) noexcept {
    const SpectralInputs inputs(kg,sd,common,p,spectrum,swl,types);
    dispatch_packet<true>(result,sd,common,p,inputs,random,types,transport,[&](ClosureTypeMask mask) {
        inputs.batch(p,0u);
        const auto s=scattering_sample(sd,common,p,random,mask,transport,&kg);
        result.wo=s.wo;
        result.pdf=s.pdf;
        result.label=s.label;
        result.sampled_roughness=s.sampled_roughness;
        result.eta=s.eta;
        result.terminated_secondary=inputs.dispersive;
        if (result.lane_pdf) { *result.lane_pdf=spectrum.constant(s.pdf); }
        result.value=spectrum.constant(s.value.x);
        put_group(result.value,0u,s.value);
        if (result.value.dim()>3u) {
            const Bool metal=common.type==tag::type_scattering_conductor;
            if (enabled(mask,tag::type_scattering_conductor)) {
                $if(metal) {
                    for (unsigned i=3u;i<result.value.dim();i+=3u) {
                        inputs.batch(p,i);
                        constexpr auto bare=ClosureTypeMask{1u}<<tag::type_scattering_conductor;
                        const auto v=scattering_sample(sd,common,p,random,bare,transport,&kg);
                        put_group(result.value,i,v.value);
                    }
                };
            }
        }
    });
}

void scattering_eval_spectral(BsdfSpectralEvaluation &result,const KernelGlobals &kg,
    const ShaderData &sd,const ShaderClosureCommon &common,ScatteringParam p,
    Expr<luisa::float3> next,const SpectrumInstance &spectrum,
    const SampledWavelengths &swl,ClosureTypeMask types,BsdfTransport transport) noexcept {
    const SpectralInputs inputs(kg,sd,common,p,spectrum,swl,types);
    dispatch_packet<false>(result,sd,common,p,inputs,next,types,transport,[&](ClosureTypeMask mask) {
        for (unsigned i=0u;i<result.value.dim();i+=3u) {
            inputs.batch(p,i);
            const auto a=scattering_eval(sd,common,p,next,mask,transport,kg);
            put_group(result.value,i,a.value);
            if (!i) {
                result.pdf=a.pdf;
                if (result.lane_pdf) { *result.lane_pdf=spectrum.constant(a.pdf); }
            }
        }
        if (enabled(mask,tag::type_scattering_dielectric)) {
            // Direct light can still have a full packet at a dispersive surface.
            // Evaluate the transmission Jacobian at every wavelength.
            $if(inputs.dispersive & (common.type==tag::type_scattering_dielectric)) {
                const Frame frame(common.N,p.tangent);
                const auto view=frame.local(sd.wi),d=frame.local(next);
                const auto a=S::ggx(p.alpha_u,p.alpha_v);
                for (unsigned i=1u;i<result.value.dim();++i) {
                    const auto eta=inputs.ior.lane(i);
                    const bool radiance=transport.mode==TransportMode::radiance;
                    auto v=S::glass_eval(view,d,a,eta,radiance);
                    compensate_glass(v,kg,p,a,view,eta,radiance);
                    result.value.set_lane(i,v.value.x);
                    if (result.lane_pdf) { result.lane_pdf->set_lane(i,v.pdf); }
                }
            };
        }
    });
}
} // namespace detail
} // namespace psycles::luisa_backend::cycles_svm
