// SPDX-License-Identifier: Apache-2.0
// Included by path_kernel_subsurface.cpp inside its anonymous namespace.
namespace beam=contract::beam_diffusion;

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
        compiler::cycles_svm::ClosureUsage::bit(cycles_closure::type_scattering_subsurface))!=0ull;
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
    UInt state=cycles_noise::hash_uint3(path.rng_hash ^ local_intersection_scramble,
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
    const BeamReader reader{scene->cycles_bsdf_table_buffer,cycles45_tables::total_size+pending.diffusion_table-1u};
    const sampling::BeamDiffusion<BeamReader> model{reader};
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
        cycles_sampler::path_state_dimension(path.cycles_rng_offset,0u));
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
        const Float phi=a*(2.f*cycles_sample_mapping::pi);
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
                path.cycles_rng_offset+=cycles_path_state::bounce_dimension_count;
                success=true;
            };
        };
    };
    return success;
}
