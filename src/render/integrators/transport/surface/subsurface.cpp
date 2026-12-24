#include <psycles/core/constants.h>
#include <psycles/render/samplers/address.h>
#include <psycles/render/integrators/transport/dimensions.h>
#include "../../../world/geometry/indexed_quad_subsurface.h"
#include "../../../schedule/builder.h"
#include "subsurface_intersection.h"
#include "triangle_geometry.h"
#include "subsurface_random_walk_component.h"

#include <psycles/compiler/svm/closure_usage.h>
#include <psycles/platform/lookup3.h>
#include <psycles/render/integrators/transport/state.h>
#include <psycles/platform/directions.h>
#include <psycles/render/spectra/spectral_tables.h>
#include <psycles/render/shaders/context/shader.h>
#include <psycles/render/surfaces/beam_diffusion.h>
#include <psycles/render/surfaces/bsdf_tables.h>

#include <array>
#include <utility>

namespace psycles::render::detail {
namespace {

inline constexpr std::uint32_t maximum_hits = 4u;
inline constexpr float burley_truncate = 16.0f;
inline constexpr float burley_truncate_cdf =
    0.9963790093708328f;
inline constexpr std::uint32_t local_intersection_scramble =
    0x68bc21ebu;

[[nodiscard]] Float burley_root(Float xi) noexcept {
    Float radius = select(
        15.0f,
        exp(xi * xi * 2.4f) - 1.0f,
        xi <= 0.9f);
    Bool active = true;
    for (auto iteration = 0u; iteration < 10u; ++iteration) {
        const auto exp_third = exp(-radius / 3.0f);
        const auto exp_full = exp_third * exp_third * exp_third;
        const auto value = 1.0f - 0.25f * exp_full -
                           0.75f * exp_third - xi;
        const auto derivative =
            0.25f * exp_full + 0.25f * exp_third;
        const auto update = active & (abs(value) >= 1.0e-6f) &
                            (derivative != 0.0f);
        radius = select(
            radius,
            max(radius - value / max(derivative, 1.0e-20f), 0.0f),
            update);
        active &= update;
    }
    return radius;
}

[[nodiscard]] Float burley_pdf(Float radius, Float distance) noexcept {
    const auto valid = (radius > 0.0f) & (distance != 0.0f) &
                       (distance < burley_truncate * radius);
    const auto safe_radius = max(radius, 1.0e-20f);
    const auto exp_third = exp(-distance / (3.0f * safe_radius));
    const auto exp_full = exp_third * exp_third * exp_third;
    const auto value = (exp_full + exp_third) /
                       (4.0f * safe_radius * burley_truncate_cdf);
    return select(0.0f, value, valid);
}

[[nodiscard]] Float3 burley_profile(
    Float3 radius, Float distance) noexcept {
    return make_float3(
        burley_pdf(radius.x, distance),
        burley_pdf(radius.y, distance),
        burley_pdf(radius.z, distance));
}

[[nodiscard]] Float4 burley_profile_4(
    Float4 radius, Float distance) noexcept {
    return make_float4(
        burley_pdf(radius.x, distance),
        burley_pdf(radius.y, distance),
        burley_pdf(radius.z, distance),
        burley_pdf(radius.w, distance));
}

[[nodiscard]] Float channel_count(Float3 radius) noexcept {
    return select(0.0f, 1.0f, radius.x > 0.0f) +
           select(0.0f, 1.0f, radius.y > 0.0f) +
           select(0.0f, 1.0f, radius.z > 0.0f);
}

[[nodiscard]] Float channel_count_4(Float4 radius) noexcept {
    return select(0.0f, 1.0f, radius.x > 0.0f) +
           select(0.0f, 1.0f, radius.y > 0.0f) +
           select(0.0f, 1.0f, radius.z > 0.0f) +
           select(0.0f, 1.0f, radius.w > 0.0f);
}

struct BurleyDiskSample {
    Float radius;
    Float height;
};

[[nodiscard]] BurleyDiskSample sample_burley_disk(
    Float3 radius, Float random) noexcept {
    const auto channels = channel_count(radius);
    Float channel_random = random * channels;
    Float selected_radius = 0.0f;
    Float profile_random = 0.0f;
    Float accumulated = 0.0f;
    Bool selected = false;
    const auto consider = [&](Float value) noexcept {
        const auto enabled = value > 0.0f;
        const auto next = accumulated + select(0.0f, 1.0f, enabled);
        const auto choose = !selected & enabled & (channel_random < next);
        selected_radius = select(selected_radius, value, choose);
        profile_random = select(
            profile_random, channel_random - accumulated, choose);
        selected |= choose;
        accumulated = next;
    };
    consider(radius.x);
    consider(radius.y);
    consider(radius.z);
    const auto scaled = burley_root(
        profile_random * burley_truncate_cdf);
    const auto disk_radius = scaled * selected_radius;
    const auto maximum_radius = burley_truncate * selected_radius;
    return {
        .radius = disk_radius,
        .height = sqrt(max(maximum_radius * maximum_radius -
                               disk_radius * disk_radius,
                           0.0f))};
}

[[nodiscard]] BurleyDiskSample sample_burley_disk_4(
    Float4 radius, Float random) noexcept {
    const auto channels = channel_count_4(radius);
    Float channel_random = random * channels;
    Float selected_radius = 0.0f;
    Float profile_random = 0.0f;
    Float accumulated = 0.0f;
    Bool selected = false;
    const auto consider = [&](Float value) noexcept {
        const auto enabled = value > 0.0f;
        const auto next = accumulated + select(0.0f, 1.0f, enabled);
        const auto choose = !selected & enabled & (channel_random < next);
        selected_radius = select(selected_radius, value, choose);
        profile_random = select(
            profile_random, channel_random - accumulated, choose);
        selected |= choose;
        accumulated = next;
    };
    consider(radius.x);
    consider(radius.y);
    consider(radius.z);
    consider(radius.w);
    const auto scaled = burley_root(
        profile_random * burley_truncate_cdf);
    const auto disk_radius = scaled * selected_radius;
    const auto maximum_radius = burley_truncate * selected_radius;
    return {
        .radius = disk_radius,
        .height = sqrt(max(maximum_radius * maximum_radius -
                               disk_radius * disk_radius,
                           0.0f))};
}

[[nodiscard]] UInt lcg_step(UInt &state) noexcept {
    state = 1103515245u * state + 12345u;
    return state;
}

template<typename Value>
void conditional_swap(Value &left, Value &right, Bool predicate) noexcept {
    const auto left_value = left;
    const auto right_value = right;
    left = select(left_value, right_value, predicate);
    right = select(right_value, left_value, predicate);
}

// SPDX-License-Identifier: Apache-2.0
namespace beam=scene::beam_diffusion;

struct BeamReader {
    using Float=luisa::compute::Float;
    using UInt=luisa::compute::UInt;
    using Bool=luisa::compute::Bool;
    const luisa::compute::Buffer<float> &buffer;
    UInt base;
    Float load(UInt index) const { return buffer->read(base+index); }
    static UInt min(UInt a,UInt b) { return luisa::compute::min(a,b); }
    static Float max(Float a,Float b) { return luisa::compute::max(a,b); }
    static Float abs(Float x) { return luisa::compute::abs(x); }
    static Float pick(Bool c,Float a,Float b) { return select(b,a,c); }
    template<class Body>
    static void when(Bool c,Body body) { $if(c) { body(); }; }
    template<class Body>
    static void walk(UInt count,const Bool &active,Body body) {
        UInt i=0u;
        $while((i<count)&active) { body(i); i+=1u; };
    }
    template<class Fetch>
    static UInt interval(UInt count,Float x,Fetch f) {
        UInt left=0u,right=count-1u;
        $while(right-left>1u) {
            const UInt middle=(left+right)/2u;
            $if(x<f(middle)) { right=middle; } $else { left=middle; };
        };
        return left;
    }
};

[[nodiscard]] bool beam_enabled(const LuisaSceneData &scene) {
    return scene.cycles_svm && (scene.cycles_svm->compilation.surface_closure_usage.surface_closure_mask &
        compiler::cycles_svm::ClosureUsage::bit(shaders::closure::type_scattering_subsurface))!=0ull;
}

struct BeamIntersection {
    UInt count=0u,instance=0u,primitive=0u;
    Float2 bary=make_float2(0.f);
    Float distance=0.f;
};

// PBRT accepts probes on any primitive with the same material, even on
// separate meshes. A single uniform reservoir has no local hit-count cap.
[[nodiscard]] BeamIntersection sample_beam_intersection(PathSampleContext &path,
        const TriangleGeometryComponent &triangles,const Var<luisa::compute::Ray> &probe) {
    const auto &scene=path.invocation.config.scene;
    const auto &pending=path.pending_subsurface_hit;
    const auto entry=triangles.emit(scene,pending.instance,pending.primitive);
    const auto &material=entry.primitive.material_binding;
    BeamIntersection out;
    UInt state=platform::lookup3::hash(path.rng_hash ^ local_intersection_scramble,
                                       path.cycles_rng_offset,path.sample_index);
    const auto consider=[&](UInt instance,UInt triangle,Float distance,Float2 uv) {
        const auto point=triangles.emit(scene,instance,triangle);
        const auto &candidate=point.primitive.material_binding;
        const auto matches=select(candidate.cycles_shader_index==material.cycles_shader_index,
            candidate.material_identity==material.material_identity,material.material_identity!=~0u);
        $if(matches) {
            out.count+=1u;
            const Float u=cast<float>(lcg_step(state)>>8u)*0x1p-24f;
            $if(u*cast<float>(out.count)<1.f) {
                out.instance=instance;
                out.primitive=triangle;
                out.distance=distance;
                out.bary=uv;
            };
        };
    };
    const auto surface=[&](luisa::compute::SurfaceCandidate &candidate) noexcept {
        const auto hit=candidate.hit();
        consider(subsurface_primary_instance(scene,hit->inst),hit->prim,hit->committed_ray_t,hit->bary);
    };
    if (scene->indexed_quads) {
        const auto procedural=[&](auto &candidate) noexcept {
            const auto hit=candidate.hit();
            const auto instance=subsurface_primary_instance(scene,hit->inst);
            const auto base=scene->instance_buffer->read(instance).cycles_primitive_offset;
            indexed::visit_block(*scene,candidate.object_ray(),base,hit->prim,
                [&](Expr<luisa::uint> tri,Expr<float> t,Expr<luisa::float2> bary,Bool &) {
                    consider(instance,tri,t,bary);
                });
        };
        static_cast<void>((*scene->subsurface_accel)->traverse(probe,{.visibility_mask=~0u})
            .on_surface_candidate(surface).on_procedural_candidate(procedural).trace());
    } else {
        static_cast<void>((*scene->subsurface_accel)->traverse(probe,{.visibility_mask=~0u})
            .on_surface_candidate(surface).trace());
    }
    return out;
}

[[nodiscard]] Bool transport_beam(PathSampleContext &path,const SubsurfaceTransportState &state,
                                  const TriangleGeometryComponent &triangles) {
    const auto &scene=path.invocation.config.scene;
    auto &pending=path.pending_subsurface_hit;
    const BeamReader reader{scene->cycles_bsdf_table_buffer,surfaces::bsdf_lut::total_size+pending.diffusion_table-1u};
    const surfaces::BeamDiffusion<BeamReader> model{reader};
    const Bool invert=reader.load(unsigned(beam::from_reflectance))>0.f;
    const bool spectral=path.is_spectral();
    auto a=spectral ? SampledSpectrum::zero(path.spectrum().dimension())
                    : SampledSpectrum::from_vec3(state.albedo);
    auto b=spectral ? SampledSpectrum::zero(path.spectrum().dimension())
                    : SampledSpectrum::from_vec3(state.radius);
    if (spectral) {
        const auto wave=path.effective_wavelengths();
        $if(invert) { a.assign_or_rebind(path.spectrum().decode_reflectance_eval(state.albedo,wave)); }
        $else { a.assign_or_rebind(path.spectrum().decode_scale_invariant_eval(state.albedo,wave)); };
        b.assign_or_rebind(path.spectrum().decode_scale_invariant_eval(state.radius,wave));
    }
    auto rho=SampledSpectrum::zero(a.dim()),sigma=SampledSpectrum::zero(a.dim());
    for (unsigned i=0;i<a.dim();++i) {
        const Float x=max(a.lane(i),0.f),y=max(b.lane(i),0.f);
        Float total=x+y,albedo=y/max(total,1.e-30f);
        $if(invert) {
            total=select(0.f,1.f/max(y,1.e-30f),y>0.f);
            albedo=model.albedo(min(1.f,x));
        };
        rho.set_lane(i,albedo);
        sigma.set_lane(i,total);
    }
    const auto u=path.invocation.config.sampler->sample_2d(path.sample_index,path.rng_hash,
        samplers::path_state_dimension(path.cycles_rng_offset,0u));
    // Hero-wavelength sampling for spectral paths. In RGB mode the channel
    // is a uniform 3-way mixture and all three proposal PDFs contribute.
    Float albedo=rho.hero(),extinction=sigma.hero(),radial_quantile=u.x;
    if (!spectral) {
        const Float c=min(u.x*3.f,3.f-0x1p-22f);
        const UInt channel=cast<unsigned>(c);
        const Float3 rv=rho.vec3(),sv=sigma.vec3();
        albedo=select(select(rv.x,rv.y,channel==1u),rv.z,channel==2u);
        extinction=select(select(sv.x,sv.y,channel==1u),sv.z,channel==2u);
        radial_quantile=c-cast<float>(channel);
    }
    const auto sampled=model.sample_with_bound(albedo,extinction,radial_quantile,.999f);
    const Float radius=sampled.radius,bound=sampled.bound;
    Bool success=false;
    $if((radius<bound)&(radius>=0.f)) {
        const Float3 center=path.ray->origin(),n=state.normal;
        const Float s=select(-1.f,1.f,n.z>=0.f),k=-1.f/(s+n.z),h=n.x*n.y*k;
        const Float3 t=make_float3(1.f+s*n.x*n.x*k,s*h,-s*n.x);
        const Float3 b=make_float3(h,s+n.y*n.y*k,-n.y);
        const Bool first=u.y<.25f,second=(!first)&(u.y<.5f);
        const auto x=select(select(t,n,first),b,second);
        const auto y=select(select(b,t,first),n,second);
        const auto z=select(select(n,b,first),t,second);
        const Float a=select((u.y-.5f)*2.f,select(4.f*u.y,4.f*u.y-1.f,second),u.y<.5f);
        const Float phi=a*(2.f*core::pi);
        const Float half_length=sqrt(max(bound*bound-radius*radius,0.f));
        const Float3 start=center+radius*(cos(phi)*x+sin(phi)*y)-half_length*z;
        const auto probe=make_ray(start,z,0.f,2.f*half_length);
        const auto hit=sample_beam_intersection(path,triangles,probe);
        $if(hit.count!=0u) {
            const auto geometry=triangles.emit(scene,hit.instance,hit.primitive);
            const auto to_world=instance_normal_to_world(scene,hit.instance,geometry.primitive.instance);
            const auto unnormalized=cross(geometry.p1-geometry.p0,geometry.p2-geometry.p0);
            const auto normal=normalize((to_world*make_float4(unnormalized,0.f)).xyz());
            const Float3 point=start+z*hit.distance,delta=point-center;
            const Float d=luisa::compute::length(delta);
            const Float dt=dot(t,delta),db=dot(b,delta),dn=dot(n,delta);
            const Float rt=sqrt(db*db+dn*dn),rb=sqrt(dt*dt+dn*dn),rn=sqrt(dt*dt+db*db);
            const Float pt=.25f*abs(dot(t,normal)),pb=.25f*abs(dot(b,normal)),pn=.5f*abs(dot(n,normal));
            auto f=SampledSpectrum::zero(rho.dim()),pdf=SampledSpectrum::zero(rho.dim());
            for (unsigned i=0;i<rho.dim();++i) {
                const auto rc=model.prepare_rho(rho.lane(i));
                const Float si=sigma.lane(i);
                f.set_lane(i,model.eval_prepared(rc,si,d).value);
                pdf.set_lane(i,pt*model.eval_prepared(rc,si,rt).pdf+
                              pb*model.eval_prepared(rc,si,rb).pdf+
                              pn*model.eval_prepared(rc,si,rn).pdf);
            }
            Float density=spectral ? pdf.hero():average(pdf);
            if (path.is_xyz3() && path.spectrum_state.pdf_ratio) {
                auto &ratio=*path.spectrum_state.pdf_ratio;
                const auto p=path.spectrum_from_eval(pdf).vec3();
                const Float3 weighted=p*ratio;
                const Float sum=weighted.x+weighted.y+weighted.z;
                $if(!path.spectral_secondary_terminated() & (sum>0.f)) {
                    density=sum/max(ratio.x+ratio.y+ratio.z,1.e-30f);
                    ratio=weighted*(3.f/sum);
                };
            }
            $if((density>0.f)&any_nonzero(f)) {
                const auto factor=f*(cast<float>(hit.count)/density);
                path.throughput*=spectral ? path.spectrum_from_eval(factor):factor;
                pending.store_surface(hit.instance,hit.primitive,hit.bary,hit.distance);
                path.pending_subsurface_exit=true;
                path.ray=make_ray(point+2.f*normal,-normal,0.f,1.f);
                path.ray_dD=0.f;
                path.cycles_rng_offset+=integrators::transport::state::bounce_dimension_count;
                success=true;
            };
        };
    };
    return success;
}

// The reservoir lives in fixed-size ArrayVar locals whose elements are only
// promoted to SSA registers by XIR SROA when every index is a compile-time
// constant. Runtime reservoir writes/reads are therefore lowered to
// host-unrolled select networks over the constant-indexed slots. Since every
// generated predicate is `index == i` for i < maximum_hits, an out-of-range
// index leaves all slots unchanged (matching the guarded dynamic store).
template<typename Value, typename Rhs>
void store_reservoir_slot(
    luisa::compute::Var<std::array<Value, maximum_hits>> &slots,
    Expr<std::uint32_t> index, Rhs &&value) noexcept {
    for (std::uint32_t i = 0u; i < maximum_hits; ++i) {
        slots[i] = select(slots[i], value, index == i);
    }
}

template<typename Value>
[[nodiscard]] luisa::compute::Var<Value> load_reservoir_slot(
    const luisa::compute::Var<std::array<Value, maximum_hits>> &slots,
    Expr<std::uint32_t> index) noexcept {
    luisa::compute::Var<Value> value = slots[0u];
    for (std::uint32_t i = 1u; i < maximum_hits; ++i) {
        value = select(value, slots[i], index == i);
    }
    return value;
}

class SubsurfaceTransportStageImpl final
    : public SubsurfaceTransportStage {

private:
    std::shared_ptr<const TriangleGeometryComponent>
        _triangle_geometry{
            make_triangle_geometry_component()};
    SubsurfaceRandomWalkComponent _random_walk;

public:
    SubsurfaceTransportPreparation
    prepare(DirectLightingContext &context,
            const SurfaceSample &closure_sample) const noexcept override {
        auto &bounce = context.bounce;
        auto &path = bounce.sample;
        auto &invocation = path.invocation;
        const auto &scene = invocation.config.scene;
        const auto &parameters = invocation.parameters;
        auto &surface = context.surface;
        const bool may_have_burley =
            !scene->cycles_svm ||
            (scene->cycles_svm->compilation.surface_closure_usage
                 .surface_closure_mask &
             compiler::cycles_svm::ClosureUsage::bit(
                 shaders::closure::type_bssrdf_burley)) != 0ull;
        const bool may_have_skin =
            !scene->cycles_svm ||
            (scene->cycles_svm->compilation.surface_closure_usage
                 .surface_closure_mask &
             compiler::cycles_svm::ClosureUsage::bit(
                 shaders::closure::type_bssrdf_random_walk_skin)) != 0ull;
        const bool may_have_legacy_or_skin =
            !scene->cycles_svm ||
            (scene->cycles_svm->compilation.surface_closure_usage
                 .surface_closure_mask &
             (compiler::cycles_svm::ClosureUsage::bit(
                  shaders::closure::type_bssrdf_random_walk_legacy) |
              compiler::cycles_svm::ClosureUsage::bit(
                  shaders::closure::type_bssrdf_random_walk_skin))) != 0ull;
        const bool may_have_beam=beam_enabled(*scene);
        const bool may_have_disk=may_have_burley || may_have_beam;
        const Bool beam_path=may_have_beam ?
            closure_sample.bssrdf_method==static_cast<std::uint32_t>(SurfaceBssrdfMethod::beam_diffusion) :
            Bool{false};
        const Bool is_disk=beam_path | (closure_sample.bssrdf_method==
                                      static_cast<std::uint32_t>(SurfaceBssrdfMethod::burley));

        // Cycles samples the random-walk entry while ShaderData is still
        // available. Doing the same here proves that neither SurfacePoint nor
        // the full closure array is live across INTERSECT_SUBSURFACE.
        Float3 entry_direction = path.ray->direction();
        Float3 transport_normal = surface.point.geometric_normal;
        Bool valid = true;
        if (!may_have_disk) {
            const auto entry_random = invocation.config.sampler->sample_2d(
                path.sample_index,
                path.rng_hash,
                samplers::path_state_dimension(
                    path.cycles_rng_offset,
                    psycles::render::integrators::transport::subsurface_bsdf_dimension));
            const auto entry = _random_walk.sample_entry(
                surface.point, closure_sample, entry_random, may_have_skin);
            entry_direction = entry.direction;
            valid = entry.valid;
            transport_normal = context.shading.shading_normal;
        } else {
            $if(!is_disk) {
                const auto entry_random = invocation.config.sampler->sample_2d(
                    path.sample_index,
                    path.rng_hash,
                    samplers::path_state_dimension(
                        path.cycles_rng_offset,
                        psycles::render::integrators::transport::subsurface_bsdf_dimension));
                const auto entry = _random_walk.sample_entry(
                    surface.point, closure_sample, entry_random, may_have_skin);
                entry_direction = entry.direction;
                valid = entry.valid;
                transport_normal = context.shading.shading_normal;
            };
        }

        path.ray = make_ray(surface.point.position,
                            entry_direction,
                            0.0f,
                            ray_maximum);
        path.ray_dD = 0.0f;
        path.ray_source_object = surface.cycles_object_index;
        path.ray_source_primitive = surface.cycles_primitive_index;
        // The canonical pending-hit storage is also Cycles' intersection
        // state. Before transport it names the entry primitive; successful
        // transport replaces it atomically with the selected exit.
        path.pending_subsurface_hit.store_surface(bounce.hit);
        if (may_have_beam) {
            path.pending_subsurface_hit.diffusion_table=select(0u,closure_sample.bssrdf_table,beam_path);
            transport_normal=select(transport_normal,closure_sample.bssrdf_normal,beam_path);
        }
        path.path_flags &= ~integrators::transport::state::flag_subsurface;
        path.path_flags |=
            may_have_disk
                ? select(integrators::transport::state::flag_subsurface_random_walk,
                         integrators::transport::state::flag_subsurface_disk,
                         is_disk)
                : UInt{integrators::transport::state::flag_subsurface_random_walk};
        path.path_flags |= select(
            0u,
            integrators::transport::state::flag_subsurface_backfacing,
            surface.point.back_facing);
        $if(valid & (path.path_depth == 0u)) {
            path.path_diffuse_weight = make_float3(1.0f);
            path.path_glossy_weight = make_float3(0.0f);
        };

        Float encoded_anisotropy = closure_sample.bssrdf_anisotropy;
        if (may_have_legacy_or_skin) {
            const auto modern =
                closure_sample.bssrdf_method ==
                static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk);
            encoded_anisotropy += select(2.0f, 0.0f, modern);
        }
        return {
            .state = {
                .albedo = closure_sample.bssrdf_albedo,
                .radius = closure_sample.bssrdf_radius,
                .encoded_anisotropy = std::move(encoded_anisotropy),
                .normal = std::move(transport_normal)},
            .valid = std::move(valid)};
    }

    Bool emit(PathSampleContext &path,
              const SubsurfaceTransportState &state) const noexcept override {
        const auto &scene=path.invocation.config.scene;
        if (!scene->subsurface_accel) { return false; }
        if (!beam_enabled(*scene)) { return emit_cycles(path,state); }
        const auto mask=scene->cycles_svm->compilation.surface_closure_usage.surface_closure_mask;
        constexpr auto methods=compiler::cycles_svm::ClosureUsage::bit(shaders::closure::type_bssrdf_burley) |
            compiler::cycles_svm::ClosureUsage::bit(shaders::closure::type_bssrdf_random_walk) |
            compiler::cycles_svm::ClosureUsage::bit(shaders::closure::type_bssrdf_random_walk_legacy) |
            compiler::cycles_svm::ClosureUsage::bit(shaders::closure::type_bssrdf_random_walk_skin);
        Bool success=false;
        $if(path.pending_subsurface_hit.diffusion_table!=0u) {
            success=transport_beam(path,state,*_triangle_geometry);
        } $else {
            if ((mask&methods)!=0ull) { success=emit_cycles(path,state); }
        };
        return success;
    }

private:
    Bool emit_cycles(PathSampleContext &path,const SubsurfaceTransportState &state) const noexcept {
        auto &invocation = path.invocation;
        const auto &scene = invocation.config.scene;
        const auto &parameters = invocation.parameters;
        auto &rng_offset = path.cycles_rng_offset;
        auto &ray = path.ray;
        auto &ray_dD = path.ray_dD;
        auto &throughput = path.throughput;
        auto &pending_exit = path.pending_subsurface_exit;
        auto &pending_hit = path.pending_subsurface_hit;

        if (!scene->subsurface_accel) {
            // A BSSRDF closure on a non-triangle object follows Cycles'
            // local-intersection early-out: it has no spatial exit support.
            return false;
        }
        const auto &subsurface_accel = *scene->subsurface_accel;

        const bool may_have_burley =
            !scene->cycles_svm ||
            (scene->cycles_svm->compilation.surface_closure_usage
                 .surface_closure_mask &
             compiler::cycles_svm::ClosureUsage::bit(
                 shaders::closure::type_bssrdf_burley)) != 0ull;
        if (!may_have_burley) {
            return _random_walk.transport(path, state);
        }

        Bool success = false;
        const auto is_burley =
            (path.path_flags & integrators::transport::state::flag_subsurface_disk) != 0u;
        $if(is_burley) {
            const auto random_disk = invocation.config.sampler->sample_2d(
                path.sample_index,
                path.rng_hash,
                samplers::path_state_dimension(rng_offset, 0u));
            auto disk_random_y = random_disk.y;

            const auto basis = platform::sampling::make_orthonormals(
                state.normal);
            Float3 disk_normal = state.normal;
            Float3 disk_tangent = basis.tangent;
            Float3 disk_bitangent = basis.bitangent;
            Float pick_pdf_normal = 0.5f;
            Float pick_pdf_tangent = 0.25f;
            Float pick_pdf_bitangent = 0.25f;

            const auto tangent_axis =
                (disk_random_y >= 0.5f) & (disk_random_y < 0.75f);
            const auto bitangent_axis = disk_random_y >= 0.75f;
            disk_normal = select(disk_normal, basis.tangent, tangent_axis);
            disk_tangent = select(disk_tangent,
                                  state.normal,
                                  tangent_axis);
            pick_pdf_normal = select(
                pick_pdf_normal, 0.25f, tangent_axis);
            pick_pdf_tangent = select(
                pick_pdf_tangent, 0.5f, tangent_axis);
            disk_random_y = select(
                disk_random_y,
                (disk_random_y - 0.5f) * 4.0f,
                tangent_axis);

            disk_normal = select(
                disk_normal, basis.bitangent, bitangent_axis);
            disk_bitangent = select(
                disk_bitangent,
                state.normal,
                bitangent_axis);
            pick_pdf_normal = select(
                pick_pdf_normal, 0.25f, bitangent_axis);
            pick_pdf_bitangent = select(
                pick_pdf_bitangent, 0.5f, bitangent_axis);
            disk_random_y = select(
                disk_random_y,
                (disk_random_y - 0.75f) * 4.0f,
                bitangent_axis);
            disk_random_y = select(
                disk_random_y,
                disk_random_y * 2.0f,
                (!tangent_axis) & (!bitangent_axis));

            Float4 spectral_radius = make_float4(0.0f);
            if (path.is_spectral()) {
                const auto sec_term =
                    path.spectrum().dimension() == 1u
                        ? Bool{true}
                        : (path.is_xyz3()
                               ? Bool{false}
                               : path.spectral_secondary_terminated());
                const auto r4 =
                    clamp_nonnegative(path.spectrum().decode_scale_invariant_eval(
                                          state.radius,
                                          path.effective_wavelengths()))
                        .chunk_at(0u);
                spectral_radius = select(
                    r4, make_float4(r4.x, 0.0f, 0.0f, 0.0f), sec_term);
            }
            const auto disk = path.is_spectral()
                                  ? sample_burley_disk_4(spectral_radius,
                                                         random_disk.x)
                                  : sample_burley_disk(state.radius,
                                                       random_disk.x);
            const auto phi = 2.0f * core::pi *
                             disk_random_y;
            const auto disk_offset =
                disk_tangent * (disk.radius * cos(phi)) +
                disk_bitangent * (disk.radius * sin(phi));
            Var<luisa::compute::Ray> probe = make_ray(
                ray->origin() + disk_normal * disk.height +
                    disk_offset,
                -disk_normal,
                0.0f,
                2.0f * disk.height);

            luisa::compute::ArrayUInt<maximum_hits> hit_instances;
            luisa::compute::ArrayUInt<maximum_hits> hit_primitives;
            luisa::compute::ArrayFloat2<maximum_hits> hit_barycentrics;
            luisa::compute::ArrayFloat<maximum_hits> hit_distances;
            for (auto index = 0u; index < maximum_hits; ++index) {
                hit_instances[index] = pending_hit.instance;
                hit_primitives[index] = pending_hit.primitive;
                hit_barycentrics[index] = pending_hit.barycentric;
                hit_distances[index] = 0.0f;
            }

            UInt hit_count = 0u;
            UInt lcg_state = platform::lookup3::hash(
                path.rng_hash ^ local_intersection_scramble,
                rng_offset,
                path.sample_index);
            if (scene->indexed_quads) {
                indexed::visit_subsurface(*scene, probe, pending_hit.instance, path.ray_source_object,
                    [&](Expr<luisa::uint> primary, Expr<luisa::uint>, Expr<luisa::uint> tri,
                        Expr<float> t, Expr<luisa::float2> bary) {
                        Bool duplicate = false;
                        for (auto i = 0u; i < maximum_hits; ++i) {
                            duplicate |= (i < min(hit_count, maximum_hits)) & (hit_distances[i] == t);
                        }
                        $if(!duplicate) {
                            hit_count += 1u;
                            UInt record = hit_count - 1u;
                            $if(hit_count > maximum_hits) { record = lcg_step(lcg_state) % hit_count; };
                            store_reservoir_slot(hit_instances, record, primary);
                            store_reservoir_slot(hit_primitives, record, tri);
                            store_reservoir_slot(hit_barycentrics, record, bary);
                            store_reservoir_slot(hit_distances, record, t);
                        };
                    });
            } else if (scene->primary_to_subsurface_local_buffer.has_value() &&
                scene->traversal_object_instance_buffer.has_value()) {
                const UInt entry_primary_instance = pending_hit.instance;
                UInt entry_local_instance = surface_ray::invalid_primitive;
                const auto table_size = static_cast<std::uint32_t>(
                    scene->primary_to_subsurface_local_host.size());
                $if(entry_primary_instance < table_size) {
                    entry_local_instance =
                        (*scene->primary_to_subsurface_local_buffer)
                            ->read(entry_primary_instance);
                };
                $if(entry_local_instance != surface_ray::invalid_primitive) {
                    const auto handle_subsurface_probe =
                        [&](luisa::compute::SurfaceCandidate
                                &candidate) noexcept {
                            const auto hit = candidate.hit();
                            $if(hit->inst == entry_local_instance) {
                                Bool duplicate = false;
                                for (auto index = 0u;
                                     index < maximum_hits;
                                     ++index) {
                                    duplicate |=
                                        (index <
                                         min(hit_count, maximum_hits)) &
                                        (hit_distances[index] ==
                                         hit->committed_ray_t);
                                }
                                $if(!duplicate) {
                                    hit_count += 1u;
                                    UInt record = hit_count - 1u;
                                    $if(hit_count > maximum_hits) {
                                        record = lcg_step(lcg_state) %
                                                 hit_count;
                                    };
                                    store_reservoir_slot(
                                        hit_instances, record,
                                        entry_primary_instance);
                                    store_reservoir_slot(
                                        hit_primitives, record,
                                        hit->prim);
                                    store_reservoir_slot(
                                        hit_barycentrics, record,
                                        hit->bary);
                                    store_reservoir_slot(
                                        hit_distances, record,
                                        hit->committed_ray_t);
                                };
                            };
                        };
                    const UInt instance_mask =
                        1u << (entry_local_instance & 7u);
                    const auto ignored =
                        subsurface_accel
                            ->traverse(probe,
                                       {.visibility_mask = instance_mask})
                            .on_surface_candidate(handle_subsurface_probe)
                            .trace();
                    static_cast<void>(ignored);
                };
            } else {
                const auto ignored =
                    subsurface_accel
                        ->traverse(
                            probe,
                            {.visibility_mask = ~0u})
                        .on_surface_candidate(
                            [&](luisa::compute::SurfaceCandidate
                                    &candidate) noexcept {
                                const auto hit = candidate.hit();
                                const auto primary_instance =
                                    subsurface_primary_instance(
                                        scene, hit->inst);
                                const auto instance =
                                    scene->instance_buffer->read(
                                        primary_instance);
                                const auto object = select(
                                    primary_instance,
                                    instance.cycles_object_index,
                                    instance.cycles_object_index !=
                                        ~0u);
                                Bool duplicate = false;
                                for (auto index = 0u;
                                     index < maximum_hits;
                                     ++index) {
                                    duplicate |=
                                        (index < min(hit_count,
                                                     maximum_hits)) &
                                        (hit_distances[index] ==
                                         hit->committed_ray_t);
                                }
                                $if((object ==
                                     path.ray_source_object) &
                                    !duplicate) {
                                    hit_count += 1u;
                                    UInt record = hit_count - 1u;
                                    $if(hit_count > maximum_hits) {
                                        record =
                                            lcg_step(lcg_state) %
                                            hit_count;
                                    };
                                    store_reservoir_slot(
                                        hit_instances, record,
                                        primary_instance);
                                    store_reservoir_slot(
                                        hit_primitives, record,
                                        hit->prim);
                                    store_reservoir_slot(
                                        hit_barycentrics, record,
                                        hit->bary);
                                    store_reservoir_slot(
                                        hit_distances, record,
                                        hit->committed_ray_t);
                                };
                            })
                        .trace();
                static_cast<void>(ignored);
            }
            const auto evaluated_hits = min(hit_count, maximum_hits);

            // Cycles sorts the retained local reservoir so CPU, HIP and
            // Vulkan do not inherit their BVH traversal order downstream.
            for (auto pass = 0u; pass + 1u < maximum_hits; ++pass) {
                for (auto index = 0u;
                     index + 1u < maximum_hits - pass;
                     ++index) {
                    const auto swap =
                        (index + 1u < evaluated_hits) &
                        (hit_distances[index] > hit_distances[index + 1u]);
                    conditional_swap(
                        hit_instances[index], hit_instances[index + 1u], swap);
                    conditional_swap(
                        hit_primitives[index], hit_primitives[index + 1u], swap);
                    conditional_swap(hit_barycentrics[index],
                                     hit_barycentrics[index + 1u],
                                     swap);
                    conditional_swap(
                        hit_distances[index], hit_distances[index + 1u], swap);
                }
            }

            luisa::compute::ArrayFloat3<maximum_hits> hit_normals;
            auto finalize_burley = [&]<bool Spectral>() noexcept {
                using WeightT = std::conditional_t<Spectral, Float4, Float3>;
                using WeightArrayT = std::conditional_t<
                    Spectral,
                    luisa::compute::ArrayFloat4<maximum_hits>,
                    luisa::compute::ArrayFloat3<maximum_hits>>;
                WeightArrayT hit_weights;
                Float weight_sum = 0.0f;
                const auto zero_w = []() noexcept -> WeightT {
                    if constexpr (Spectral) {
                        return make_float4(0.0f);
                    } else {
                        return make_float3(0.0f);
                    }
                };
                const auto sec_term = [&]() noexcept -> Bool {
                    if constexpr (Spectral) {
                        return path.spectrum().dimension() == 1u
                                   ? Bool{true}
                                   : (path.is_xyz3()
                                          ? Bool{false}
                                          : path.spectral_secondary_terminated());
                    } else {
                        return false;
                    }
                }();
                const Float disk_pdf = [&]() noexcept {
                    if constexpr (Spectral) {
                        const auto channels = channel_count_4(spectral_radius);
                        const auto disk_profile = burley_profile_4(
                            spectral_radius, disk.radius);
                        return (disk_profile.x + disk_profile.y +
                                disk_profile.z + disk_profile.w) /
                               max(channels, 1.0f);
                    } else {
                        const auto channels = channel_count(state.radius);
                        const auto disk_profile = burley_profile(
                            state.radius, disk.radius);
                        return (disk_profile.x + disk_profile.y + disk_profile.z) /
                               max(channels, 1.0f);
                    }
                }();
                const auto avg_weight = [&](const WeightT &w) noexcept -> Float {
                    if constexpr (Spectral) {
                        return spectra::avg_active(abs(w), sec_term, 4u);
                    } else {
                        return (abs(w.x) + abs(w.y) + abs(w.z)) / 3.0f;
                    }
                };
                for (auto index = 0u; index < maximum_hits; ++index) {
                    const auto geometry = _triangle_geometry->emit(
                        scene,
                        hit_instances[index],
                        hit_primitives[index]);
                    const auto normal_to_world = instance_normal_to_world(
                        scene, hit_instances[index], geometry.primitive.instance);
                    const auto object_normal = normalize(cross(
                        geometry.p1 - geometry.p0,
                        geometry.p2 - geometry.p0));
                    auto hit_normal = normalize(
                        (normal_to_world * make_float4(object_normal, 0.0f)).xyz());
                    hit_normal = select(
                        hit_normal,
                        -hit_normal,
                        (path.path_flags &
                         integrators::transport::state::flag_subsurface_backfacing) != 0u);
                    hit_normals[index] = hit_normal;

                    const auto hit_position =
                        probe->origin() +
                        probe->direction() * hit_distances[index];
                    const auto distance = luisa::compute::length(
                        hit_position - ray->origin());
                    const auto pdf_normal =
                        pick_pdf_normal * abs(dot(disk_normal, hit_normal));
                    const auto pdf_tangent =
                        pick_pdf_tangent * abs(dot(disk_tangent, hit_normal));
                    const auto pdf_bitangent =
                        pick_pdf_bitangent * abs(dot(disk_bitangent, hit_normal));
                    auto mis_weight = pdf_normal /
                                      max(pdf_normal * pdf_normal +
                                              pdf_tangent * pdf_tangent +
                                              pdf_bitangent * pdf_bitangent,
                                          1.0e-20f);
                    mis_weight *= select(
                        1.0f,
                        cast<float>(hit_count) /
                            static_cast<float>(maximum_hits),
                        hit_count > maximum_hits);
                    WeightT weight = [&]() noexcept {
                        if constexpr (Spectral) {
                            return burley_profile_4(spectral_radius, distance) *
                                   (mis_weight / max(disk_pdf, 1.0e-20f));
                        } else {
                            return burley_profile(state.radius, distance) *
                                   (mis_weight / max(disk_pdf, 1.0e-20f));
                        }
                    }();
                    weight = select(
                        zero_w(),
                        weight,
                        (index < evaluated_hits) & (disk_pdf > 0.0f));
                    hit_weights[index] = weight;
                    weight_sum += avg_weight(weight);
                }

                const auto resample_random = invocation.config.sampler->sample_1d(
                    path.sample_index,
                    path.rng_hash,
                    samplers::path_state_dimension(rng_offset, 1u));
                const auto target = resample_random * weight_sum;
                Float partial = 0.0f;
                UInt selected_index = 0u;
                Float selected_sample_weight = 0.0f;
                Bool selected = false;
                for (auto index = 0u; index < maximum_hits; ++index) {
                    const auto weight = hit_weights[index];
                    const auto sample_weight = avg_weight(weight);
                    const auto next = partial + sample_weight;
                    const auto choose = !selected &
                                        (index < evaluated_hits) &
                                        (target < next);
                    selected_index = select(
                        selected_index,
                        static_cast<std::uint32_t>(index),
                        choose);
                    selected_sample_weight = select(
                        selected_sample_weight, sample_weight, choose);
                    selected |= choose;
                    partial = next;
                }

                success = selected & (weight_sum > 0.0f);
                $if(success) {
                    const auto selected_weight =
                        load_reservoir_slot(hit_weights, selected_index);
                    const auto weight_factor =
                        selected_weight * weight_sum /
                        max(selected_sample_weight, 1.0e-20f);
                    if constexpr (Spectral) {
                        throughput *=
                            path.spectrum_canon_from_chunk0(weight_factor);
                    } else {
                        throughput = SampledSpectrum::from_vec3(
                            throughput.vec3() * weight_factor);
                    }
                    const auto selected_instance =
                        load_reservoir_slot(hit_instances, selected_index);
                    const auto selected_primitive =
                        load_reservoir_slot(hit_primitives, selected_index);
                    const auto selected_barycentric =
                        load_reservoir_slot(hit_barycentrics, selected_index);
                    const auto selected_distance =
                        load_reservoir_slot(hit_distances, selected_index);
                    pending_hit.store_surface(
                        selected_instance,
                        selected_primitive,
                        selected_barycentric,
                        selected_distance);
                    pending_exit = true;

                    const auto exit_normal =
                        load_reservoir_slot(hit_normals, selected_index);
                    const auto exit_position =
                        probe->origin() + probe->direction() *
                                              selected_distance;
                    ray = make_ray(exit_position + 2.0f * exit_normal,
                                   -exit_normal,
                                   0.0f,
                                   1.0f);
                    ray_dD = 0.0f;
                    rng_offset += integrators::transport::state::bounce_dimension_count;
                };
            };
            if (path.is_spectral()) {
                finalize_burley.template operator()<true>();
            } else {
                finalize_burley.template operator()<false>();
            }
        }
        $else {
            success = _random_walk.transport(path, state);
        };
        // Cycles retains PATH_RAY_SUBSURFACE through shader evaluation at
        // the exit. The surface stage clears it only after replacing the
        // material closures with the exit diffuse closure.
        return success;
    }
};

}// namespace

std::unique_ptr<SubsurfaceTransportStage>
make_subsurface_transport_stage() {
    return std::make_unique<SubsurfaceTransportStageImpl>();
}

}// namespace psycles::render::detail
