#include "sppm_internal.h"
#include "manifold_walk_core.h"
#include "../cycles_svm_surface_shader.h"

#include "../detail/indexed_quad_access.h"
#include "../ooc_accel_cache.h"
#include "../ooc_instance_partition_cache.h"
#include "../path_camera_footprint.h"
#include "../path_kernel_area_light.h"
#include "../path_kernel_volume_shadow.h"
#include "../path_light_links.h"
#include "../path_tracer_geometry.h"
#include "../path_tracer_cycles_svm_emission.h"
#include "../virtual_texture_cache.h"

#include <psycles/luisa/analytic_light_sampling.h>
#include <psycles/luisa/cycles_light.h>
#include <psycles/luisa/cycles_noise.h>
#include <psycles/luisa/cycles_path_state.h>
#include <psycles/luisa/cycles_sample_mapping.h>
#include <psycles/luisa/cycles_sampler.h>
#include <psycles/luisa/cycles_svm.h>

namespace psycles::luisa_backend::detail {
namespace {

using namespace luisa::compute;
namespace svm = cycles_svm;
namespace abi = compiler::cycles_svm;

// Integer sampling with rejection keeps triangles beyond 2^24 reachable.
// The dimension is independent of traversal order and VT replay counts.
struct PhotonSampler {
    UInt key;
    UInt dimension{0u};

    [[nodiscard]] UInt bits() noexcept {
        UInt value = cycles_noise::hash_uint3(key, dimension, 0x5ce85b11u);
        dimension += 1u;
        return value;
    }
    [[nodiscard]] UInt index(UInt size) noexcept {
        const auto threshold = (0u - size) % size;
        UInt u = bits();
        $while(u < threshold) { u = bits(); };
        return u % size;
    }
    [[nodiscard]] Float2 pair() noexcept {
        const auto x = bits() >> 8u;
        const auto y = bits() >> 8u;
        return make_float2(x.cast<float>(), y.cast<float>()) * 0x1p-24f;
    }
};

[[nodiscard]] svm::TriangleVertices partitioned_world_triangle(
    const LuisaSceneData &scene, const PathCyclesSvmKernelGlobals &kg,
    const MnTraceHit &hit, const Bool &is_part,
    const Float4 &r0, const Float4 &r1, const Float4 &r2) noexcept {
    const auto instance = scene.instance_buffer->read(hit.inst);
    const auto indices = kg.triangle_vertex_indices(
        instance.cycles_primitive_offset + hit.prim);
    const auto obj = scene.cycles_svm->objects->read_object(hit.cycles_object);
    const auto base = obj.position_offset.cast<unsigned>();
    svm::TriangleVertices v{
        indexed::position(scene, base + indices.x),
        indexed::position(scene, base + indices.y),
        indexed::position(scene, base + indices.z)};
    $if(is_part | ((hit.object_flags & unsigned(abi::SD_OBJECT_TRANSFORM_APPLIED)) == 0u)) {
        const auto &t = obj.tfm;
        const auto buf_m = svm::detail::transform_from_rows(
            make_float4(t.x.x, t.x.y, t.x.z, t.x.w),
            make_float4(t.y.x, t.y.y, t.y.z, t.y.w),
            make_float4(t.z.x, t.z.y, t.z.z, t.z.w));
        const auto m = partition_select_float4x4(
            buf_m, partition_o2w_from_rows(r0, r1, r2), is_part);
        v.v0 = cycles_transform::point(m, v.v0);
        v.v1 = cycles_transform::point(m, v.v1);
        v.v2 = cycles_transform::point(m, v.v2);
    };
    return v;
}

[[nodiscard]] svm::TriangleVertices world_triangle(
    const LuisaSceneData &scene, const PathCyclesSvmKernelGlobals &kg,
    const MnTraceHit &hit) noexcept {
    const auto instance = scene.instance_buffer->read(hit.inst);
    const auto indices = kg.triangle_vertex_indices(
        instance.cycles_primitive_offset + hit.prim);
    const auto obj = scene.cycles_svm->objects->read_object(hit.cycles_object);
    const auto base = obj.position_offset.cast<unsigned>();
    svm::TriangleVertices v{
        indexed::position(scene, base + indices.x),
        indexed::position(scene, base + indices.y),
        indexed::position(scene, base + indices.z)};
    $if((hit.object_flags & unsigned(abi::SD_OBJECT_TRANSFORM_APPLIED)) == 0u) {
        const auto &t = obj.tfm;
        const auto m = svm::detail::transform_from_rows(
            make_float4(t.x.x, t.x.y, t.x.z, t.x.w),
            make_float4(t.y.x, t.y.y, t.y.z, t.y.w),
            make_float4(t.z.x, t.z.y, t.z.z, t.z.w));
        v.v0 = cycles_transform::point(m, v.v0);
        v.v1 = cycles_transform::point(m, v.v1);
        v.v2 = cycles_transform::point(m, v.v2);
    };
    return v;
}

// An unbiased line integral for the photon flux in a kernel support
// volume uses a uniform distance on the refracted track. Clip against
// *all* medium bounds. Opaque geometry is tested only up to that point.
// A background medium has unbounded support, so use a rational tail.
struct MediumDomain {
    luisa::float3 lo{};
    luisa::float3 hi{};
    float scale{};
    bool unbounded{};

    explicit MediumDomain(const LuisaSceneData &scene, float radius)
        : scale{radius * 16.f}, unbounded{scene.volume_metadata.has_world_volume} {
        bool first = true;
        for (const auto &object : scene.volume_metadata.objects) {
            const auto &b = object.bounds;
            if (!b.valid) { continue; }
            const luisa::float3 a{b.minimum.x, b.minimum.y, b.minimum.z};
            const luisa::float3 z{b.maximum.x, b.maximum.y, b.maximum.z};
            lo = first ? a : luisa::min(lo, a);
            hi = first ? z : luisa::max(hi, z);
            first = false;
        }
    }

    [[nodiscard]] Float2 sample(Float3 origin, Float3 direction, Float u, Float end) const noexcept {
        if (unbounded) {
            const Float limit = end / (end + scale);
            const Float s = u * limit;
            const Float inv = 1.f / (1.f - s);
            return make_float2(scale * s * inv, scale * limit * inv * inv);
        }
        // A parallel axis contributes either the full interval or none.
        Float t0 = 0.f;
        Float t1 = end;
        const auto slab = [&](Float o, Float d, float lower, float upper) noexcept {
            $if(d == 0.f) {
                $if((o < lower) | (o > upper)) { t1 = 0.f; };
            }
            $else {
                const auto a = (lower - o) / d;
                const auto b = (upper - o) / d;
                t0 = luisa::compute::max(t0, luisa::compute::min(a, b));
                t1 = luisa::compute::min(t1, luisa::compute::max(a, b));
            };
        };
        slab(origin.x, direction.x, lo.x, hi.x);
        slab(origin.y, direction.y, lo.y, hi.y);
        slab(origin.z, direction.z, lo.z, hi.z);
        const auto extent = max(0.f, t1 - t0);
        return make_float2(t0 + u * extent, extent);
    }
};

struct PhotonAttempt {
    UInt vt{vt_invalid_page};
    UInt geometry{ooc_invalid_geometry};
    UInt partition{ooc_part_invalid_id};
    Bool through{false};
    Bool received{false};
    UInt2 medium{make_uint2(0u)};
    Bool attenuated{false};
    Bool unsupported{false};

    [[nodiscard]] Bool missed() const noexcept {
        return (vt != vt_invalid_page) | (geometry != ooc_invalid_geometry) |
               (partition != ooc_part_invalid_id);
    }
};

struct IncidentLight {
    Float3 wi{make_float3(0.f)};
    Float distance{cycles_light::distant_ray_length};
    Float factor{0.f};
};

[[nodiscard]] IncidentLight sample_incident(
    const Var<LightGpu> &light, Float3 p, Float2 xi) noexcept {
    IncidentLight s;
    $if(light.type == unsigned(LightType::area)) {
        const auto l = AreaLightSampling{}.from_position(area_light_sample_input(light, p, xi));
        $if(l.valid & (l.conditional_pdf > 0.f)) {
            s.wi = l.direction;
            s.distance = l.distance;
            s.factor = l.evaluation_factor / l.conditional_pdf;
        };
    }
    $else {
        const auto l = analytic_light_sampling::sample_distant_light(
            light.axis_z, light.angle, xi, (light.flags & light_flag_normalize) != 0u);
        s.wi = l.direction;
        s.factor = l.evaluation_factor / l.conditional_pdf;
    };
    return s;
}

// Keep light factors and the photon record in wavelength evaluation order.
[[nodiscard]] SampledSpectrum emitted_radiance(
    const PathKernelConfig &path, const CausticsSpectralContext &ctx,
    const Var<LightGpu> &light) noexcept {
    Float3 emission = make_float3(1.f);
    $if(light.surface_tag != ~0u) {
        const auto constant = cycles_svm_constant_emission(
            *path.scene, light.cycles_shader_id, emission);
        assume(constant);
    };
    if (ctx.swl) {
        return path.spectrum->decode_reflectance_eval(light.color, *ctx.swl) *
               path.spectrum->decode_illuminant_eval(emission, *ctx.swl) * light.power;
    }
    return SampledSpectrum::from_vec3(light.color * emission * light.power);
}

// Light subpaths sample the same SVM closure mixture as the eye, restricted
// to specular interfaces. The pick remaps z, then the chosen microfacet uses
// that variate for its Fresnel branch. Continuous weights include all
// eligible lobes; atoms carry the joint (closure, branch) mass.
[[nodiscard]] SampledSpectrum scatter_photon(
    const CausticsTaskEvaluator &eval, const CausticsSpectralContext &ctx,
    const Var<CausticTaskCall> &task, const Var<RenderKernelParameters> &parameters,
    const MnTraceHit &caster, const Var<luisa::compute::Ray> &incoming, Float3 xi,
    Float3 &direction, Float3 &origin, Bool &transmission, Bool &straight,
    PhotonAttempt &attempt) noexcept {
    auto weight = SampledSpectrum::zero(ctx.spec_dim);
    evaluate_caster_surface_svm(
        eval, ctx, task, parameters, caster, incoming,
        [&](svm::ShaderData &sd, const svm::ClosurePool &pool,
            const svm::TransformState &, const svm::TriangleVertices &,
            const svm::TriangleNormals &) noexcept {
            namespace bsdf = cycles_svm::detail;
            namespace cc = cycles_closure;
            using Usage = compiler::cycles_svm::ClosureUsage;
            constexpr auto types =
                Usage::bit(cc::type_microfacet_ggx) |
                Usage::bit(cc::type_microfacet_ggx_refraction) |
                Usage::bit(cc::type_microfacet_ggx_glass) |
                Usage::bit(cc::type_microfacet_beckmann) |
                Usage::bit(cc::type_microfacet_beckmann_refraction) |
                Usage::bit(cc::type_microfacet_beckmann_glass) |
                Usage::bit(cc::type_thin_glass_transmission) |
                                   Usage::bit(cc::type_transparent);
            $if(pool.count() > 0u) {
                const auto pick = bsdf::surface_shader_bsdf_bssrdf_pick(
                    sd, xi, photon_importance.domain);
                const auto type = pool.closure_type(pick.index);
                const auto eligible = cc::is_glass_microfacet(type) |
                    cc::is_refraction_microfacet(type) | cc::is_reflection_microfacet(type) |
                    (type == cc::type_thin_glass_transmission) | (type == cc::type_transparent);
                $if(eligible & (pool.closure_sample_weight(pick.index) > 0.f)) {
                    const auto sample = bsdf::surface_shader_bsdf_sample_closure(
                        ctx.kg_caster, sd, pick,
                        types & ctx.kg_caster.closure_usage().surface_closure_mask,
                        photon_importance);
                    const auto &f = sample.evaluation;
                    $if(f.pdf > 0.f) {
                        direction = normalize(sample.wo);
                        transmission = (sample.label & cc::label_transmit) != 0u;
                        straight = (sample.label & cc::label_transparent) != 0u;
                        const auto ng = select(sd.Ng, -sd.Ng, transmission);
                        origin = offset_ray_origin(sd.P, ng);
                        weight = (ctx.spectral ? *f.spectral_sum
                                               : SampledSpectrum::from_vec3(f.sum)) / f.pdf;
                    };
                }
                $elif(type != cc::type_transparent) { attempt.unsupported = true; };
            };
        }, true);
    return weight;
}

// Evaluate each segment once. Use the same shadow queue operations as the
// eye paths, including transparent continuations and light/shadow linking.
// A cache miss invalidates the whole attempt, never a fraction of its flux.
[[nodiscard]] SampledSpectrum visibility_segment(
    const PathKernelConfig &path, const DirectLightTaskEvaluator &shadow,
    const CausticsSpectralContext &ctx, Var<CausticTaskCall> &task,
    const Var<RenderKernelParameters> &parameters, UInt inst, UInt prim,
    UInt part_gid, Float3 from, Float3 dir, Float distance, Bool in_medium,
    PhotonAttempt &attempt) noexcept {
    auto weight = SampledSpectrum::one(ctx.spec_dim);
    // One exit path for opaque blockers, VT/OOC replay and extinguished edges.
    $for(once, 1u) {
        (void)once;
        const auto i = task.path_depth;
        const auto instance = path.scene->instance_buffer->read(inst);
        const auto ray = make_ray(from, dir, 0.f, distance);
        const Bool is_part = !in_medium & (part_gid != ooc_part_invalid_id);
        Var<DirectLightTaskCall> d{};
        d.ray_origin = from;
        d.ray_direction = dir;
        d.ray_maximum = distance;
        d.ray_time = task.ray_time;
        d.rng_hash = task.rng_hash;
        d.rng_offset = task.rng_offset;
        d.transparent_depth = task.transparent_depth.cast<std::uint16_t>();
        d.sample_index = task.sample_index;
        d.source_object = select(
            select(instance.cycles_object_index,
                   ooc_part_source_object_bit | part_gid, is_part),
            ~0u, in_medium);
        d.source_primitive = select(instance.cycles_primitive_offset + prim, ~0u, in_medium);
        d.light_object = task.light_cycles_object;
        d.light_primitive = task.light_index;
        d.shader_flags = task.light_shader_flags;
        d.path_depth = i;
        d.path_flags = task.path_flags;
        d.path_visibility = task.path_visibility;
        d.transmission_depth = task.transmission_depth;
        d.glossy_depth = task.glossy_depth;
        d.shadow_mis_weight = 1.f;
        std::optional<DirectLightSpectrumExtension> ext;
        if (ctx.swl) {
            ext.emplace(DirectLightSpectrumExtension{
                .unshadowed_contribution = path.spectrum->zero(),
                .nee_path_throughput = path.spectrum->zero(),
                .light_shader = path.spectrum->zero(),
                .shadow_throughput = path.spectrum->from_eval_order(weight, *ctx.swl),
                .u_lambda = task.u_lambda});
        }
        d.shadow_throughput = (ext ? ext->shadow_throughput : weight).chunk_at(0u).xyz();
        if (shadow.ooc_part_cache) {
            UInt4 lo = make_uint4(0u);
            UInt4 hi = make_uint4(0u);
            const auto step = shadow.ooc_part_cache->emit_trace_shadow_any_step(
                ray, shadow_visibility, d.source_object, d.source_primitive, lo, hi,
                d.light_object);
            $if(step.occluded) { weight = SampledSpectrum::zero(ctx.spec_dim); $break; };
            $if(step.miss_cell != ooc_part_invalid_id) {
                attempt.partition = step.miss_cell;
                $break;
            };
        }
        Bool active = true;
        Bool visible = false;
        UInt2 previous = make_uint2(~0u);
        $while(active) {
            const auto batch = shadow.intersect(d, parameters, previous);
            $if(batch->blocked == shadow_result_ooc_miss) {
                attempt.geometry = batch->total;
                $break;
            };
            const auto step = shadow.shade_shadow(
                d, batch, parameters, &attempt.vt, ext ? &*ext : nullptr, &previous);
            $if(attempt.vt != vt_invalid_page) { $break; };
            active = step.continue_shadow;
            visible = step.visible;
        };
        $if(!visible) { weight = SampledSpectrum::zero(ctx.spec_dim); $break; };
        task.transparent_depth = d.transparent_depth.cast<unsigned>();
        task.rng_offset = d.rng_offset;
        weight = ctx.swl ? path.spectrum->to_eval_order(ext->shadow_throughput, *ctx.swl)
                         : SampledSpectrum::from_vec3(d.shadow_throughput);
        if (path.volume_state) {
            UInt2 medium = make_uint2(0u);
            const auto transfer = photon_volume_transmittance(
                path, task, parameters, ray, select(inst, ~0u, in_medium | is_part),
                select(prim, ~0u, in_medium | is_part), i,
                path.sppm.volume ? &medium : nullptr);
            if (path.sppm.volume) {
                $if(in_medium) {
                    attempt.medium = medium;
                    attempt.attenuated = any(transfer.chunk_at(0u).xyz() < make_float3(1.f));
                    $if(all(medium == make_uint2(0u))) {
                        weight = SampledSpectrum::zero(ctx.spec_dim);
                        $break;
                    };
                };
            }
            // Volume transport already returns spectral coefficients in evaluation order.
            weight *= transfer;
        }
        $if(!any_nonzero(weight)) { $break; };
    };
    return weight;
}

} // namespace

void CausticPhotonMap::compile_emitter(
    const PathKernelConfig &path, const PathKernelExecutorConfig &options) {
    using namespace luisa::compute;
    // The two edge queries have identical traversal and miss semantics.
    // Keep query lifetime local to one call, independent of the caller's
    // loop exits and of spectral/volume control flow. Only POD hits escape.
    Callable<luisa::uint4(luisa::compute::Ray, luisa::uint, luisa::uint,
                          luisa::uint, luisa::uint, luisa::float3 &, luisa::uint &)>
        intersect = [scene = _scene](Var<luisa::compute::Ray> ray, UInt inst, UInt prim,
                                     UInt target, UInt light, Float3 &uvt, UInt &miss) noexcept {
            const auto h = trace_mnee_surface(scene, ray, inst, prim, ~0u, ~0u,
                                              target, light, &miss);
            uvt = make_float3(h.bary, h.t);
            return make_uint4(h.inst, h.prim, h.cycles_object, h.object_flags);
        };
    const auto trace = [&](const Var<luisa::compute::Ray> &ray, const MnTraceHit &source,
                           UInt target, UInt light, UInt &miss) noexcept {
        Float3 uvt = make_float3(0.f);
        const auto h = intersect(ray, source.inst, source.prim, target, light, uvt, miss);
        return MnTraceHit{.hit = h.x != surface_ray::invalid_primitive, .inst = h.x, .prim = h.y,
                          .bary = uvt.xy(), .t = uvt.z, .cycles_object = h.z, .object_flags = h.w};
    };
    auto eval = make_caustics_task_evaluator(path);
    eval.refractive_caustics = true;
    // This is an independent launch. Staged camera executors install their
    // shadow callables later and their queue storage cannot be shared here.
    auto shadow = make_direct_light_task_evaluator(path, false);
    auto local = make_shadow_trace_callables(
        _scene, path.light_transport.safe_normalize, {},
        path.enable_virtual_texture_cache && _scene->virtual_texture_cache &&
            _scene->virtual_texture_cache->has_virtual_images(),
        _scene->ooc_accel_cache && _scene->ooc_accel_cache->has_ooc_geometries());
    shadow.intersect_shadow = std::move(local.intersect);
    shadow.shade_shadow_surface = std::move(local.shade_surface);
    shadow.trace_shadow = std::move(local.trace);
    const auto triangle_count = _scene->caustics_caster_triangle_count;
    const MediumDomain media{*_scene, _settings.volume_radius};
    Kernel1D emitter = [&](Var<RenderKernelParameters> parameters, UInt iteration,
                           BufferUInt lights, UInt light_count, BufferUInt indices,
                           BufferUInt out, UInt round, UInt active_count, UInt domain) noexcept {
        set_block_size(64u);
        UInt id = dispatch_x();
        $if(id >= active_count) { $return(); };
        $if(round != 0u) { id = indices.read(id); };
        const auto volume = _volume_records ? (domain != 0u) : def(false);
        const auto salt = select(0x79c58a1bu, 0x36bd712fu, volume);
        PhotonSampler random{cycles_noise::hash_uint3(id, iteration, parameters.seed ^ salt)};
        PhotonAttempt attempt;
        Var<CausticTaskCall> task{};
        task.rng_hash = random.key;
        task.sample_index = iteration;
        task.path_visibility = svm::path_ray_visibility_glossy;
        if (path.is_spectral() && (_scene->has_dispersive_materials || path.xyz3_force_collapse)) {
            // Share one wavelength with every eye path in this iteration.
            // Camera importance/PDF compensation is deferred to the merge.
            task.path_flags |= path.spectrum->is_xyz3()
                ? cycles_path_state::flag_spectral_collapsed
                : cycles_path_state::flag_spectral_secondary_terminated;
        }
        if (path.spectrum && path.spectrum->has_wavelength_state()) {
            task.u_lambda = path.sampler->sample_1d(iteration, parameters.seed ^ 0x51a7b9d3u, 0u);
        }
        CausticsSpectralContext ctx{eval, task, parameters, false, nullptr, nullptr,
                                    _scene->virtual_texture_cache ? &attempt.vt : nullptr};
        task.light_index = lights.read(random.index(light_count));
        const auto l = _scene->light_buffer->read(task.light_index);
        task.light_cycles_object = l.cycles_object_index;
        task.light_shader_flags = l.cycles_shader_flags;
        const auto t = (*_scene->caustics_caster_triangles)->read(random.index(triangle_count));
        MnTraceHit caster;
        caster.hit = true;
        caster.cycles_object = t.cycles_object_index;
        caster.inst = t.instance_id;
        caster.prim = t.primitive_id;
        caster.object_flags = _scene->cycles_svm->objects->object_flag_buffer->read(t.cycles_object_index);
        const auto v = world_triangle(*_scene, ctx.kg_caster, caster);
        const auto a = v.v1 - v.v0;
        const auto b = v.v2 - v.v0;
        const auto uv = random.pair();
        caster.bary = make_float2(uv.y, 1.f - uv.y) * sqrt(uv.x);
        const auto p = v.v0 + caster.bary.x * a + caster.bary.y * b;
        const auto light = sample_incident(l, p, random.pair());
        const auto ng = cross(a, b);
        // Uniform triangle selection followed by a uniform area sample.
        const auto area_cos = 0.5f * abs(dot(ng, light.wi));
        Bool valid = (area_cos > 0.f) & (light.factor > 0.f);
        $if(valid) {
            // Sampling a point on each possible first interface must not also
            // start a path on an interface behind it. Include shadow-only
            // casters in this ownership test, before applying visibility.
            const auto toward_light = select(ng, -ng, dot(ng, light.wi) < 0.f);
            const auto start = offset_ray_origin(p, normalize(toward_light));
            const auto incident = make_ray(start, light.wi, 0.f, light.distance);
            const auto previous = trace(incident, caster, kTargetAnyCausticsCaster,
                                        task.light_cycles_object, attempt.geometry);
            valid &= !previous.hit & !attempt.missed();

            auto power = emitted_radiance(path, ctx, l) *
                (light.factor * area_cos * float(triangle_count) * light_count.cast<float>());
            Float3 from = start;
            Float3 dir = light.wi;
            Float distance = light.distance;
            Var<luisa::compute::Ray> incoming = make_ray(p, -light.wi, 0.f, ray_maximum);
            Float3 wo = make_float3(0.f);
            Float3 hit_p = p;
            Float3 rnormal = make_float3(0.f);
            Bool at_receiver = false;

            // Reservoir of one distance sample from each outgoing track.
            // Conditional selection with weights 1/p(t) makes the estimator
            // sum_i integral_i flux dt, using one record per launched path.
            // In particular, a blocked later edge cannot erase earlier tracks.
            Float track_sum = 0.f;
            Float3 track_origin = make_float3(0.f);
            Float3 track_point = make_float3(0.f);
            Float3 track_direction = make_float3(0.f);
            auto track_power = SampledSpectrum::zero(ctx.spec_dim);
            UInt4 track_depth = make_uint4(0u);
            UInt track_inst = caster.inst;
            UInt track_prim = caster.prim;
            UInt caster_part_gid = ooc_part_invalid_id;

            $for(pass, _volume_records ? 2u : 1u) {
                const Bool connection = pass != 0u;
                if (_volume_records) {
                    $if(connection) {
                        $if(!volume | (track_sum == 0.f) | attempt.missed() |
                            attempt.unsupported) { $break; };
                        valid = true;
                        from = track_point;
                        hit_p = track_point;
                        wo = track_direction;
                        dir = -track_direction;
                        distance = length(track_origin - track_point);
                        power = track_power * track_sum;
                        caster.inst = track_inst;
                        caster.prim = track_prim;
                        caster_part_gid = ooc_part_invalid_id;
                        task.transmission_depth = track_depth.x;
                        task.glossy_depth = track_depth.y;
                        task.path_depth = track_depth.x + track_depth.y;
                        task.transparent_depth = track_depth.z;
                    task.path_visibility = track_depth.w;
                    task.rng_offset = (task.path_depth + task.transparent_depth) *
                                      cycles_path_state::bounce_dimension_count;
                    };
                }
                $while(valid & !attempt.missed()) {
                    const auto transfer = visibility_segment(
                        path, shadow, ctx, task, parameters, caster.inst, caster.prim,
                        caster_part_gid, from, dir, distance, connection, attempt);
                    power *= transfer;
                    $if(attempt.missed() | !any_nonzero(power)) { $break; };
                    $if(connection | at_receiver) {
                        attempt.received = true;
                        // Records carry evaluation order. The gather converts
                        // to the camera's canonical wavelength order once.
                        const auto depth = make_uint4(task.transmission_depth, task.glossy_depth,
                                                      task.transparent_depth, task.light_index);
                        const auto store_surface = [&]() noexcept {
                            Var<SppmPhoton> photon{};
                            const auto next = _heads->atomic(hash_cell(cell(hit_p))).exchange(id);
                            photon.position_receiver = make_float4(hit_p, caster.cycles_object.bitcast<float>());
                            photon.incoming_next = make_float4(-wo, next.bitcast<float>());
                            photon.normal_flags = make_float4(rnormal, l.cycles_shader_flags.bitcast<float>());
                            photon.flux = power.chunk_at(0u);
                            photon.path = depth;
                            _records->write(id, photon);
                            count(deposited);
                            $if(task.glossy_depth != 0u) { count(reflected); };
                            $if(task.path_depth > 1u) { count(multi); };
                        };
                        if (_volume_records) {
                            $if(connection) {
                                Var<SppmVolumePhoton> photon{};
                                const auto c = volume_cell(hit_p, volume_radius(iteration));
                                const auto next = (*_volume_heads)->atomic(hash_cell(c)).exchange(id);
                                photon.position_medium = make_float4(hit_p, attempt.medium.x.bitcast<float>());
                                photon.incoming_next = make_float4(-wo, next.bitcast<float>());
                                photon.flux = power.chunk_at(0u);
                                photon.path = make_uint4(depth.xyz(), attempt.medium.y);
                                (*_volume_records)->write(id, photon);
                                count(volume_stored);
                                $if(attempt.attenuated) { count(volume_attenuated); };
                                $if(task.path_depth > 1u) { count(volume_multi); };
                            }
                            $else { store_surface(); };
                        } else {
                            store_surface();
                        }
                        $break;
                    };
                    Float3 origin = make_float3(0.f);
                    Bool transmission = false;
                    Bool straight = false;
                    const auto xy = random.pair();
                    const auto z = (random.bits() >> 8u).cast<float>() * 0x1p-24f;
                    // A zero spatial differential makes SVM's height gradient
                    // singular. Use the same projected footprint as secondary
                    // shading, independent of photon count and queue size.
                    task.ray_dP = projected_pixel_width(path.camera_projection, parameters, hit_p);
                    const auto f = scatter_photon(eval, ctx, task, parameters, caster, incoming,
                                                   make_float3(xy, z), wo, origin, transmission, straight, attempt);
                    $if(attempt.missed() | attempt.unsupported | !any_nonzero(f)) { $break; };
                    power *= f;
                    // Null coverage is a discrete continuation. Keep the first
                    // true scattering event responsible for light linking.
                    task.rng_offset += cycles_path_state::bounce_dimension_count;
                    $if(straight) {
                        task.transparent_depth += 1u;
                        $if(task.transparent_depth >= parameters.transparent_max_bounces) { $break; };
                    }
                    $else {
                        if (_scene->has_receiver_links) {
                            $if(!attempt.through & excludes_light_path(
                                    *_scene, l.cycles_object_index, caster.cycles_object, false)) { $break; };
                        }
                        task.path_depth += 1u;
                        task.transmission_depth += select(0u, 1u, transmission);
                        task.glossy_depth += select(1u, 0u, transmission);
                        task.path_visibility = select(svm::path_ray_visibility_glossy,
                                                      svm::path_ray_visibility_transmit, transmission);
                        $if((task.path_depth >= parameters.max_bounces) |
                            (task.transmission_depth > parameters.max_transmission_bounces) |
                            (task.glossy_depth > parameters.max_glossy_bounces)) { $break; };
                        attempt.through = true;
                    };
                    incoming = make_ray(origin, wo, 0.f, ray_maximum);
                    const auto target = select(kTargetAnyCausticsCaster, kTargetCausticsVertex, attempt.through);
                    auto vertex = trace(incoming, caster, target,
                                        task.light_cycles_object, attempt.geometry);
                    $if(attempt.missed()) { $break; };
                    Bool vertex_is_part = false;
                    UInt vertex_part_gid = ooc_part_invalid_id;
                    Float4 part_r0 = make_float4(1.f, 0.f, 0.f, 0.f);
                    Float4 part_r1 = make_float4(0.f, 1.f, 0.f, 0.f);
                    Float4 part_r2 = make_float4(0.f, 0.f, 1.f, 0.f);
                    if (_scene->ooc_instance_partition_cache &&
                        _scene->ooc_instance_partition_cache->has_caustics_receiver_templates(*_scene)) {
                        $if(attempt.through) {
                            Float part_best_t = select(ray_maximum, vertex.t, vertex.hit);
                            UInt4 tested_lo = make_uint4(0u);
                            UInt4 tested_hi = make_uint4(0u);
                            UInt part_tpl_inst = 0u;
                            UInt part_prim = 0u;
                            Float2 part_bary = make_float2(0.f);
                            const auto caster_cinst = _scene->instance_buffer->read(caster.inst);
                            const auto src_obj = select(
                                caster.cycles_object,
                                ooc_part_source_object_bit | caster_part_gid,
                                caster_part_gid != ooc_part_invalid_id);
                            const auto src_prim = caster_cinst.cycles_primitive_offset + caster.prim;
                            _scene->ooc_instance_partition_cache->emit_trace_caustics_receiver_step(
                                *_scene, incoming, 0xffu, src_obj, src_prim,
                                tested_lo, tested_hi, part_best_t, vertex_is_part,
                                part_tpl_inst, part_prim, vertex_part_gid, part_bary,
                                part_r0, part_r1, part_r2, &attempt.partition);
                            $if(attempt.missed()) { $break; };
                            $if(vertex_is_part) {
                                vertex.hit = true;
                                vertex.inst = part_tpl_inst;
                                vertex.prim = part_prim;
                                vertex.bary = part_bary;
                                vertex.t = part_best_t;
                                const auto pinst = _scene->instance_buffer->read(part_tpl_inst);
                                vertex.cycles_object = pinst.cycles_object_index;
                                vertex.object_flags =
                                    _scene->cycles_svm->objects->object_flag_buffer->read(
                                        vertex.cycles_object);
                            };
                        };
                    }
                    if (_volume_records) {
                        $if(volume & attempt.through) {
                            const auto u = ((random.bits() >> 9u).cast<float>() + 0.5f) * 0x1p-23f;
                            const auto track = media.sample(origin, wo, u,
                                                            select(ray_maximum, vertex.t, vertex.hit));
                            const auto pt = origin + track.x * wo;
                            $if((track.y > 0.f) & any(pt != origin)) {
                                track_sum += track.y;
                                const auto coin = (random.bits() >> 8u).cast<float>() * 0x1p-24f;
                                $if(coin * track_sum < track.y) {
                                    track_point = pt;
                                    track_origin = origin;
                                    track_direction = wo;
                                    track_power = power;
                                    track_depth = make_uint4(task.transmission_depth, task.glossy_depth,
                                                         task.transparent_depth, task.path_visibility);
                                    track_inst = caster.inst;
                                    track_prim = caster.prim;
                                };
                            };
                        };
                    }
                    $if(!vertex.hit) { $break; };
                    const auto is_caster =
                        (vertex.object_flags & unsigned(abi::SD_OBJECT_CAUSTICS_CASTER)) != 0u;
                    at_receiver = !is_caster;
                    $if(at_receiver & volume) { $break; };
                    caster = vertex;
                    caster_part_gid = vertex_part_gid;
                    const auto rv = partitioned_world_triangle(
                        *_scene, ctx.kg_caster, caster, vertex_is_part,
                        part_r0, part_r1, part_r2);
                    const auto rn = normalize(cross(rv.v1 - rv.v0, rv.v2 - rv.v0));
                    rnormal = select(rn, -rn, dot(rn, wo) > 0.f);
                    hit_p = origin + caster.t * wo;
                    from = offset_ray_origin(hit_p, rnormal);
                    const auto delta = origin - from;
                    distance = length(delta);
                    $if(distance <= 0.f) { $break; };
                    dir = delta / distance;
                };
            };
        };
        $if(attempt.missed()) {
            if (_scene->virtual_texture_cache) {
                $if(attempt.vt != vt_invalid_page) {
                    _scene->virtual_texture_cache->record_aux_miss(attempt.vt);
                };
            }
            if (_scene->ooc_accel_cache) {
                $if(attempt.geometry != ooc_invalid_geometry) {
                    _scene->ooc_accel_cache->record_aux_miss(attempt.geometry);
                };
            }
            if (_scene->ooc_instance_partition_cache) {
                $if(attempt.partition != ooc_part_invalid_id) {
                    _scene->ooc_instance_partition_cache->record_aux_miss(attempt.partition);
                };
            }
            const auto index = _counters->atomic(unsigned(retry)).fetch_add(1u);
            out.write(index, id);
        }
        $else {
            $if(attempt.unsupported) { count(unsupported); };
            $if(volume) {
                $if(attempt.through) { count(volume_through); };
                $if(any(attempt.medium != make_uint2(0u))) { count(volume_points); };
            }
            $else {
                $if(attempt.through) { count(refracted); };
                $if(attempt.received) { count(found_receiver); };
            };
        };
    };
    _emit = _scene->device.compile(emitter, options.shader_option);
}

} // namespace psycles::luisa_backend::detail
