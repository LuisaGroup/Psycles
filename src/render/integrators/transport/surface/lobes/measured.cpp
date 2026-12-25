#include "measured.h"
#include <psycles/render/shaders/context/shader.h>

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/core/device/directions.h>
#include <psycles/core/device/vector_math.h>
#include <psycles/render/integrators/transport/surface/lobes/measured.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::bsdf {
using namespace luisa::compute;

namespace {
constexpr float pi=3.14159265358979323846f;

struct DeviceTable {
    using Float=luisa::compute::Float;
    using UInt=luisa::compute::UInt;

    const shaders::KernelGlobals &globals;
    UInt base;

    [[nodiscard]] Float load(UInt index) const noexcept {
        return globals.bsdf_lut_data(shaders::closure::bsdf_lut::total_size+base+index);
    }
    [[nodiscard]] UInt index(Float v) const noexcept { return cast<std::uint32_t>(v); }
    [[nodiscard]] Float scalar(UInt v) const noexcept { return cast<float>(v); }
    [[nodiscard]] UInt min(UInt x,UInt y) const noexcept { return luisa::compute::min(x,y); }
    [[nodiscard]] Float max(Float x,Float y) const noexcept { return luisa::compute::max(x,y); }
    [[nodiscard]] Float root(Float v) const noexcept { return sqrt(v); }
    [[nodiscard]] Float clamp01(Float x) const noexcept { return clamp(x,0.f,1.f); }
    [[nodiscard]] Float open(Float x) const noexcept { return clamp(x,0x1p-24f,1.f-0x1p-24f); }
    template<class Body> void when(Bool c,Body body) const { $if(c) { body(); }; }
    template<typename Fetch>
    [[nodiscard]] UInt interval(UInt n,Float target,Fetch f) const noexcept {
        UInt a=0u,b=n-1u;
        $while(b-a>1u) {
            const UInt mid=(a+b)/2u;
            $if(f(mid)<target) { a=mid; }
            $else { b=mid; };
        };
        return a;
    }
};
using Table=psycles::render::bsdf::MeasuredBrdf<DeviceTable>;

void store_spectral(const Table &model,const Table::Response &response,
                    const MeasuredSpectralOutput *output) {
    if (!output) { return; }
    $if(model.has_spectrum()) {
        for (unsigned i=0;i<output->value.dim();++i) {
            const auto f=model.spectral(response,output->swl.lambdas.lane(i));
            output->value.set_lane(i,f);
        }
    }
    $else {
        // Keep compatibility with pre-existing RGB-only records.
        const auto rgb=make_float3(response.r,response.g,response.b);
        output->value=output->spectrum.decode_reflectance_eval(rgb,output->swl);
    };
}

// A single-azimuth tensor needs only the azimuth relative to the incident
// direction. Otherwise use the material's parameterization as the frame.
struct Frame {
    Float3 tangent,bitangent;
    Float theta,phi;
    Table::Point view;
};
[[nodiscard]] Frame view_frame(Float3 n,Float3 wi,Float cos_view,Float3 t,Bool back) noexcept {
    const auto fallback=core::sampling::make_orthonormals(n);
    const Bool oriented=dot(t,t)>0.f;
    const Float3 b=core::vector_math::safe_normalize_nonzero_or(
        cross(n,select(wi,t,oriented)),fallback.bitangent);
    // PBRT negates all three local components on a back hit. The
    // face-forwarded N already reversed B, leaving T to reverse here.
    const Float3 t0=cross(b,n);
    const Float3 a=select(t0,-t0,oriented&back);
    const Float theta=acos(clamp(cos_view,0.f,1.f));
    const Float x=dot(wi,a),y=dot(wi,b);
    Float phi=0.f;
    $if(oriented & ((x!=0.f)|(y!=0.f))) { phi=atan2(y,x); };
    return {a,b,theta,phi,{sqrt(theta*(2.f/pi)),phi*(.5f/pi)+.5f}};
}
} // namespace

BsdfEvaluation bsdf_measured_eval(const shaders::KernelGlobals &globals, const shaders::MeasuredClosure &closure,
                                  Expr<luisa::float3> wi, Expr<luisa::float3> wo,Expr<bool> back,
                                  const MeasuredSpectralOutput *output) noexcept {
    Float3 value=make_float3(0.f);
    Float pdf=0.f;
    const auto n=closure.common.N;
    const Float cos_view=dot(n,wi);
    $if((cos_view>0.f) & (dot(n,wo)>0.f)) {
        const auto frame=view_frame(n,wi,cos_view,closure.tangent,back);
        const Table model({globals,closure.table_offset},frame.theta,frame.phi);
        const auto m=normalize(wi+wo);
        const Float x=dot(m,frame.tangent),y=dot(m,frame.bitangent);
        // On narrow measured peaks the normal component can round to 1
        // while the tangent components remain resolvable. Retain those
        // components in both the angular inverse and the Jacobian.
        const Float sine=sqrt(x*x+y*y);
        const Float theta=atan2(sine,clamp(dot(n,m),0.f,1.f));
        Float phi=0.f;
        $if((x!=0.f) | (y!=0.f)) { phi=atan2(y,x); };
        const Float u=(phi-select(0.f,frame.phi,model.isotropic()))*(.5f/pi)+.5f;
        const auto result=model.eval({sqrt(theta*(2.f/pi)),u-floor(u)},frame.view,
                                     sine,dot(wi,m));
        value=make_float3(result.r,result.g,result.b);
        pdf=result.pdf;
        store_spectral(model,result,output);
    };
    return {.value=value,.pdf=pdf};
}

BsdfSample bsdf_measured_sample(const shaders::KernelGlobals &globals,const shaders::MeasuredClosure &closure,
                                Expr<luisa::float3> ng,Expr<luisa::float3> wi,
                                Expr<luisa::float2> random,Expr<bool> back,
                                const MeasuredSpectralOutput *output) noexcept {
    Float3 value=make_float3(0.f),wo=make_float3(0.f);
    Float pdf=0.f;
    UInt label=shaders::closure::label_none;
    const auto n=closure.common.N;
    const Float cos_view=dot(n,wi);
    $if(cos_view>0.f) {
        const auto frame=view_frame(n,wi,cos_view,closure.tangent,back);
        const Table model({globals,closure.table_offset},frame.theta,frame.phi);
        const auto d=model.draw({random.x,random.y});
        const Float phi=(2.f*d.normal.y-1.f)*pi+select(0.f,frame.phi,model.isotropic());
        const Float theta=d.normal.x*d.normal.x*(.5f*pi);
        const Float st=sin(theta);
        const Float3 m=cos(theta)*n+st*(cos(phi)*frame.tangent+sin(phi)*frame.bitangent);
        const Float c=dot(wi,m);
        wo=(2.f*c)*m-wi;
        $if((dot(ng,wo)>0.f) & (dot(n,wo)>0.f)) {
            const auto result=model.sampled(d,frame.view,st,c);
            value=make_float3(result.r,result.g,result.b);
            pdf=result.pdf;
            store_spectral(model,result,output);
            label=shaders::closure::label_reflect | shaders::closure::label_glossy;
        };
    };
    // This model has no scalar GGX alpha. As for other tabulated glossy
    // closures, retain the default roughness metadata for ray differentials.
    return {.value=value,.wo=wo,.pdf=pdf,.sampled_roughness=make_float2(1.f),.eta=1.f,.label=label};
}

} // namespace psycles::render::bsdf
