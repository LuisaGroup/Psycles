#include "photon_map.h"
#include "../../../schedule/coro/coro_transitions.h"
#include "../../../schedule/coro/residency.h"
#include "../../../shaders/context/transform.h"
#include "../../../schedule/queues/warp_append_task_queue.h"
#include "../caustics/manifold_walk_core.h"
#include "../../../surfaces/mixture.h"

#include "../../../world/geometry/indexed_quad_access.h"
#include "../../../schedule/memory/ooc/accel_cache.h"
#include "../../../schedule/memory/ooc/instance_partition_cache.h"
#include "../../../sensors/footprint.h"
#include "../../../lights/area_light.h"
#include "../../../lights/environment.h"
#include <psycles/render/lights/background_sampling.h>
#include "../volume/boundary.h"
#include "../volume/shadow.h"
#include "../../../lights/light_links.h"
#include "../surface/geometry.h"
#include "../../../shaders/context/emission.h"
#include "../../../schedule/memory/vt/cache.h"

#include <psycles/render/lights/analytic_light_sampling.h>
#include <psycles/render/lights/light.h>
#include <psycles/platform/lookup3.h>
#include <psycles/render/integrators/transport/state.h>
#include <psycles/platform/directions.h>
#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail {
namespace {

using namespace luisa::compute;
namespace abi = compiler::svm;

// Integer sampling with rejection keeps triangles beyond 2^24 reachable.
// The dimension is independent of traversal order and VT replay counts.
struct PhotonSampler {
    UInt key;
    UInt dimension{0u};

    [[nodiscard]] UInt bits() noexcept {
        UInt value = platform::lookup3::hash(key, dimension, 0x5ce85b11u);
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

[[nodiscard]] shaders::TriangleVertices partitioned_world_triangle(
    const SceneData &scene, const SceneKernelGlobals &kg,
    const MnTraceHit &hit, const Bool &is_part,
    const Float4 &r0, const Float4 &r1, const Float4 &r2) noexcept {
    const auto instance = scene.instance_buffer->read(hit.inst);
    const auto indices = kg.triangle_vertex_indices(
        instance.cycles_primitive_offset + hit.prim);
    const auto obj = scene.shader_runtime->objects->read_object(hit.cycles_object);
    const auto base = obj.position_offset.cast<unsigned>();
    shaders::TriangleVertices v{
        indexed::position(scene, base + indices.x),
        indexed::position(scene, base + indices.y),
        indexed::position(scene, base + indices.z)};
    $if(is_part | ((hit.object_flags & unsigned(abi::SD_OBJECT_TRANSFORM_APPLIED)) == 0u)) {
        const auto buf_m = shaders::detail::unpack_transform(obj.tfm);
        const auto m = partition_select_float4x4(
            buf_m, partition_o2w_from_rows(r0, r1, r2), is_part);
        v.v0 = platform::transform::point(m, v.v0);
        v.v1 = platform::transform::point(m, v.v1);
        v.v2 = platform::transform::point(m, v.v2);
    };
    return v;
}

[[nodiscard]] shaders::TriangleVertices world_triangle(
    const SceneData &scene, const SceneKernelGlobals &kg,
    const MnTraceHit &hit) noexcept {
    const auto instance = scene.instance_buffer->read(hit.inst);
    const auto indices = kg.triangle_vertex_indices(
        instance.cycles_primitive_offset + hit.prim);
    const auto obj = scene.shader_runtime->objects->read_object(hit.cycles_object);
    const auto base = obj.position_offset.cast<unsigned>();
    shaders::TriangleVertices v{
        indexed::position(scene, base + indices.x),
        indexed::position(scene, base + indices.y),
        indexed::position(scene, base + indices.z)};
    $if((hit.object_flags & unsigned(abi::SD_OBJECT_TRANSFORM_APPLIED)) == 0u) {
        const auto m = shaders::detail::unpack_transform(obj.tfm);
        v.v0 = platform::transform::point(m, v.v0);
        v.v1 = platform::transform::point(m, v.v1);
        v.v2 = platform::transform::point(m, v.v2);
    };
    return v;
}

[[nodiscard]] shaders::TriangleVertices world_triangle_direct(
    const SceneData &scene, const Var<CausticsCasterTriangleGpu> &tri,
    UInt &object_flags) noexcept {
    const auto instance = scene.instance_buffer->read(tri.instance_id);
    const auto indices = indexed::triangle(
        scene, instance.cycles_primitive_offset + tri.primitive_id);
    const auto obj = scene.shader_runtime->objects->read_object(tri.cycles_object_index);
    object_flags = scene.shader_runtime->objects->object_flag_buffer->read(tri.cycles_object_index);
    const auto base = obj.position_offset.cast<unsigned>();
    shaders::TriangleVertices v{
        indexed::position(scene, base + indices.x),
        indexed::position(scene, base + indices.y),
        indexed::position(scene, base + indices.z)};
    $if((object_flags & unsigned(abi::SD_OBJECT_TRANSFORM_APPLIED)) == 0u) {
        const auto m = shaders::detail::unpack_transform(obj.tfm);
        v.v0 = platform::transform::point(m, v.v0);
        v.v1 = platform::transform::point(m, v.v1);
        v.v2 = platform::transform::point(m, v.v2);
    };
    return v;
}

// Soft camera-frustum prior with a strictly positive off-frustum floor so
// off-screen secondary casters remain reachable with zero bias.
[[nodiscard]] Float camera_frustum_weight(
    CameraProjection projection, const Var<RenderKernelParameters> &parameters,
    Float3 p) noexcept {
    if (projection == CameraProjection::panorama) { return 1.0f; }
    constexpr float kOffFrustumFloor = 0.015f;
    const auto clip = parameters.camera_world_to_ndc * make_float4(p, 1.0f);
    Float weight = kOffFrustumFloor;
    $if(clip.w > 1.0e-5f) {
        const auto uv = clip.xy() / clip.w;
        const auto excess = max(max(-0.20f - uv.x, uv.x - 1.20f),
                                max(-0.20f - uv.y, uv.y - 1.20f));
        const auto t = clamp(excess / 0.65f, 0.0f, 1.0f);
        const auto s = t * t * (3.0f - 2.0f * t);
        weight = lerp(1.0f, kOffFrustumFloor, s);
    };
    return weight;
}

// Projective screen-pixel solid angle prior (area / pixel_world_width^2),
// preventing distant horizon triangles (area proportional to z^2) from
// dominating adaptively subdivided foreground casters while preserving relative
// area at fixed depth.
[[nodiscard]] Float triangle_screen_prior(
    CameraProjection projection, const Var<RenderKernelParameters> &parameters,
    Float area, Float3 centroid) noexcept {
    const auto h_px = max(projected_pixel_width(projection, parameters, centroid), 1.0e-6f);
    const auto px_area = clamp(area / (h_px * h_px), 1.0e-8f, 256.0f);
    return px_area * camera_frustum_weight(projection, parameters, centroid);
}

[[nodiscard]] UInt pack_oct_normal(Float3 n) noexcept {
    const auto l1 = max(abs(n.x) + abs(n.y) + abs(n.z), 1.0e-20f);
    auto p = n.xy() / l1;
    $if(n.z < 0.0f) {
        const auto sx = select(-1.0f, 1.0f, p.x >= 0.0f);
        const auto sy = select(-1.0f, 1.0f, p.y >= 0.0f);
        p = (1.0f - abs(p.yx())) * make_float2(sx, sy);
    };
    const auto u = clamp(round((p + 1.0f) * 32767.0f), 0.0f, 65534.0f).cast<luisa::uint2>();
    return u.x | (u.y << 16u);
}

[[nodiscard]] Float3 unpack_oct_normal(UInt packed) noexcept {
    const auto px = (packed & 0xffffu).cast<float>() * (1.0f / 32767.0f) - 1.0f;
    const auto py = (packed >> 16u).cast<float>() * (1.0f / 32767.0f) - 1.0f;
    Float3 n = make_float3(px, py, 1.0f - abs(px) - abs(py));
    $if(n.z < 0.0f) {
        const auto ox = (1.0f - abs(n.y)) * select(-1.0f, 1.0f, n.x >= 0.0f);
        const auto oy = (1.0f - abs(n.x)) * select(-1.0f, 1.0f, n.y >= 0.0f);
        n.x = ox;
        n.y = oy;
    };
    return normalize(n);
}

[[nodiscard]] UInt binary_search_cdf(
    const Buffer<float> &cdf, UInt begin, UInt count, Float u) noexcept {
    UInt lo = 0u;
    UInt hi = max(count, 1u) - 1u;
    $while(lo < hi) {
        const auto mid = (lo + hi) >> 1u;
        $if(cdf->read(begin + mid) <= u) { lo = mid + 1u; }
        $else { hi = mid; };
    };
    return lo;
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

    explicit MediumDomain(const SceneData &scene, float radius)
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

// The BSDF visibility test runs from the receiver towards the light.
// An explicitly assigned medium is directional, though: an open interface
// changes the state of subsequent edges, even when neither endpoint itself
// is a boundary. Keep the actual forward segment and its starting medium.
struct PhotonMediumEdge {
    VolumeStack stack;
    Var<luisa::compute::Ray> ray{};
    explicit PhotonMediumEdge(std::size_t n) noexcept : stack{n} { stack.clear(); }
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
    Float distance{lights::distant_ray_length};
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
        const auto l = lights::analytic::sampling::sample_distant_light(
            light_gpu_axis_z(light), light_gpu_angle(light), xi, (light.flags & light_flag_normalize) != 0u);
        s.wi = l.direction;
        s.factor = l.evaluation_factor / l.conditional_pdf;
    };
    return s;
}

// Uniform object selection prevents dense tessellation of a second interface
// from starving a large, simple first interface. Mix conditional area and
// uniform triangle sampling: even triangles lost to float CDF rounding retain
// strictly positive mass. The Jacobian below uses the actual world area.
struct CasterChoice {
    UInt index;
    Float inverse_probability;
};

[[nodiscard]] CasterChoice choose_world_caster(
    const SceneData &scene, PhotonSampler &random) noexcept {
    const auto n = scene.caustics_caster_object_count;
    const auto obj = (*scene.caustics_caster_objects)->read(random.index(n));
    const auto base = obj.tri_offset;
    const auto size = obj.tri_count;
    const auto &tris = *scene.caustics_caster_triangles;
    const auto coin = random.bits();
    const auto target = random.pair().x;
    UInt i = random.index(size);
    $if((coin & 1u) != 0u) {
        UInt lo = 0u;
        UInt hi = size - 1u;
        $while(lo < hi) {
            const auto mid = lo + ((hi - lo) >> 1u);
            const auto end = tris->read(base + mid).cdf;
            $if(end <= target) { lo = mid + 1u; }
            $else { hi = mid; };
        };
        i = lo;
    };
    Float prev = 0.0f;
    $if(i > 0u) { prev = tris->read(base + i - 1u).cdf; };
    const auto interval = max(0.0f, tris->read(base + i).cdf - prev);
    return {base + i, (2.0f * float(n)) / (interval + 1.0f / size.cast<float>())};
}

[[nodiscard]] IncidentLight sample_world(
    const PathKernelConfig &path, PhotonSampler &random) noexcept {
    const auto &map = *path.background_sampling;
    const auto &frame = *path.scene->background_equal_area_frame;
    const auto size = path.scene->background_map_width;
    const auto uniform = (random.bits() & 63u) == 0u;
    const auto xi = random.pair();
    const auto draw = lights::background::sample_equal_area(
        map.conditional, map.marginal, size, frame, xi);
    // A small uniform mixture supplies support at seams and on very dim
    // texels where the exclusive float CDF can have coincident endpoints.
    IncidentLight light;
    light.wi = draw.direction;
    Float map_pdf = draw.pdf;
    $if(uniform) {
        light.wi = lights::background::sample_uniform_sphere(xi);
        map_pdf = lights::background::equal_area_pdf(
            map.conditional, map.marginal, size, frame, light.wi);
    };
    light.factor = 64.0f / (63.0f * map_pdf + lights::background::uniform_sphere_pdf);
    return light;
}

[[nodiscard]] SampledSpectrum world_radiance(
    const PathKernelConfig &path, const CausticsSpectralContext &ctx,
    const Var<RenderKernelParameters> &parameters, Float3 p, Float3 wi,
    UInt key, PhotonAttempt &attempt) noexcept {
    const shaders::PathState state{0u, shaders::path_ray_emission};
    auto *miss = path.scene->virtual_texture_cache ? &attempt.vt : nullptr;
    if (ctx.swl) {
        return evaluate_environment_emission_spectral(
            path.scene, parameters, p, wi, 0.f, 0.5f, state, key,
            BackgroundEvaluation::light, *path.spectrum, *ctx.swl, miss);
    }
    return SampledSpectrum::from_vec3(evaluate_environment_emission(
        path.scene, parameters, p, wi, 0.f, 0.5f, state, key,
        BackgroundEvaluation::light, miss));
}

// Keep light factors and the photon record in wavelength evaluation order.
[[nodiscard]] SampledSpectrum emitted_radiance(
    const PathKernelConfig &path, const CausticsSpectralContext &ctx,
    const Var<LightGpu> &light) noexcept {
    Float3 emission = make_float3(1.f);
    $if(light.surface_tag != ~0u) {
        const auto constant = lookup_constant_emission(
            *path.scene, light.cycles_shader_id, emission);
        assume(constant);
    };
    if (ctx.swl) {
        return path.spectrum->decode_reflectance_eval(light_gpu_color(light), *ctx.swl) *
               path.spectrum->decode_illuminant_eval(emission, *ctx.swl) * light_gpu_power(light);
    }
    return SampledSpectrum::from_vec3(light_gpu_color(light) * emission * light_gpu_power(light));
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
        [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
            const shaders::TransformState &, const shaders::TriangleVertices &,
            const shaders::TriangleNormals &) noexcept {
            namespace bsdf = shaders::detail;
            namespace cc = shaders::closure;
            using Usage = compiler::svm::ClosureUsage;
            constexpr auto types =
                Usage::bit(cc::type_microfacet_ggx) |
                Usage::bit(cc::type_microfacet_ggx_refraction) |
                Usage::bit(cc::type_microfacet_ggx_glass) |
                Usage::bit(cc::type_microfacet_beckmann) |
                Usage::bit(cc::type_microfacet_beckmann_refraction) |
                Usage::bit(cc::type_microfacet_beckmann_glass) |
                Usage::bit(cc::type_thin_glass_transmission) |
                Usage::bit(cc::type_scattering_dielectric) |
                Usage::bit(cc::type_scattering_thin_dielectric) |
                Usage::bit(cc::type_scattering_conductor) |
                Usage::bit(cc::type_transparent);
            $if(pool.count() > 0u) {
                const auto pick = bsdf::surface_shader_bsdf_bssrdf_pick(
                    sd, xi, photon_importance.domain);
                const auto type = pool.closure_type(pick.index);
                const auto eligible = cc::is_glass_microfacet(type) |
                    cc::is_refraction_microfacet(type) | cc::is_reflection_microfacet(type) |
                    (type == cc::type_scattering_dielectric) |
                    (type == cc::type_scattering_thin_dielectric) |
                    (type == cc::type_scattering_conductor) |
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
    PhotonAttempt &attempt, PhotonMediumEdge *forward) noexcept {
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
                path, task, parameters, forward ? forward->ray : ray,
                select(inst, ~0u, in_medium | is_part),
                select(prim, ~0u, in_medium | is_part), i,
                path.sppm.volume ? &medium : nullptr, forward ? &forward->stack : nullptr);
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

void CausticPhotonMap::compile_guiding_kernels(
    const PathKernelConfig &path, const PathKernelExecutorConfig &options) {
    using namespace luisa::compute;
    const auto triangle_count = _scene->caustics_caster_triangle_count;
    const auto block_count = _buffers.block_count;
    const auto super_count = _buffers.super_count;
    if (triangle_count > 0u && (_buffers.prior_weights.has_value() || _buffers.caster_tri_cache.has_value())) {
        Kernel1D init_prior = [scene = _scene, triangle_count, block_count,
                               projection = path.camera.projection,
                               prior_weights = _buffers.prior_weights,
                               caster_cache = _buffers.caster_tri_cache,
                               ws = _scene->device.compute_warp_size()](
                                  Var<RenderKernelParameters> parameters) noexcept {
            set_block_size(sppm::kGuidingBlockTris);
            const auto b = block_x();
            const auto lane = thread_x();
            const auto tri_idx = b * sppm::kGuidingBlockTris + lane;
            Float w = 0.0f;
            $if(tri_idx < triangle_count) {
                const auto t = (*scene->caustics_caster_triangles)->read(tri_idx);
                UInt flags = 0u;
                const auto v = world_triangle_direct(*scene, t, flags);
                const auto ng_raw = cross(v.v1 - v.v0, v.v2 - v.v0);
                const auto ng_len = length(ng_raw);
                const auto area = 0.5f * ng_len;
                const auto valid_tri = area > 1.0e-12f;
                const auto centroid = (v.v0 + v.v1 + v.v2) * (1.0f / 3.0f);
                w = select(0.0f,
                           triangle_screen_prior(projection, parameters, area, centroid),
                           valid_tri);
                if (caster_cache) {
                    const auto unit_ng = select(make_float3(0.0f, 0.0f, 1.0f),
                                                ng_raw / max(ng_len, 1.0e-20f), valid_tri);
                    (*caster_cache)->write(
                        tri_idx, make_uint2(pack_oct_normal(unit_ng), w.bitcast<unsigned>()));
                }
            };
            if (prior_weights) {
                const bool use_warp_reduce =
                    ws >= 16u && ws <= 64u &&
                    (sppm::kGuidingBlockTris % ws) == 0u;
                if (use_warp_reduce) {
                    const auto num_warps = sppm::kGuidingBlockTris / ws;
                    std::uint32_t warp_shift = 0u;
                    for (auto v = ws; v > 1u; v >>= 1u) { ++warp_shift; }
                    const auto warp_id = lane >> warp_shift;
                    const auto lane_id = lane & (ws - 1u);
                    const auto wsum = warp_active_sum(w);
                    Shared<float> warp_sums{num_warps};
                    $if(lane_id == ws - 1u) {
                        warp_sums[warp_id] = wsum;
                    };
                    sync_block();
                    $if(lane == 0u) {
                        Float total = 0.0f;
                        for (std::uint32_t ww = 0u; ww < num_warps; ++ww) {
                            total += warp_sums[ww];
                        };
                        $if(b < block_count) {
                            (*prior_weights)->write(b, max(total, 1.0e-12f));
                        };
                    };
                } else {
                    Shared<float> sh{sppm::kGuidingBlockTris};
                    sh[lane] = w;
                    sync_block();
                    for (std::uint32_t stride = sppm::kGuidingBlockTris >> 1u; stride > 0u; stride >>= 1u) {
                        $if(lane < stride) { sh[lane] = sh[lane] + sh[lane + stride]; };
                        sync_block();
                    }
                    $if((lane == 0u) & (b < block_count)) {
                        (*prior_weights)->write(b, max(sh[0u], 1.0e-12f));
                    };
                };
            }
        };
        _init_prior = _scene->device.compile(init_prior, options.shader_option);
    }
    if (block_count == 0u || super_count == 0u || !_buffers.prior_weights) { return; }

    Kernel1D reduce_blocks = [block_count, super_count,
                              prior_weights = *_buffers.prior_weights,
                              ws = _scene->device.compute_warp_size()](
                                 BufferFloat block_ema, BufferFloat block_weight,
                                 BufferUInt block_hits, BufferUInt block_emitted,
                                 BufferUInt domain_counts, BufferFloat super_ema,
                                 UInt reset) noexcept {
        set_block_size(sppm::kGuidingSuperBlocks);
        const auto s = block_x();
        const auto lane = thread_x();
        const auto b = s * sppm::kGuidingSuperBlocks + lane;
        Float val = 0.0f;
        $if(b < block_count) {
            const auto prior = prior_weights->read(b);
            $if(reset != 0u) {
                block_ema.write(b, -1.0f);
                block_hits.write(b, 0u);
                block_emitted.write(b, 0u);
                val = prior;
            }
            $else {
                const auto tot_hits = domain_counts.read(0u).cast<float>();
                const auto tot_em = domain_counts.read(1u).cast<float>();
                const auto has_global = (tot_em > 0.0f) & (tot_hits > 0.0f);
                const auto mean_eta = select(0.0f, tot_hits / max(tot_em, 1.0f), has_global);
                const auto em = block_emitted.read(b);
                const auto hits = min(block_hits.read(b), em);
                const auto prev_ema = block_ema.read(b);
                Float eta = prev_ema;
                $if(em > 0u) {
                    const auto em_f = em.cast<float>();
                    const auto obs_eta = hits.cast<float>() / em_f;
                    $if(prev_ema < 0.0f) {
                        eta = (hits.cast<float>() + 1.0f * mean_eta) / (em_f + 1.0f);
                    }
                    $else {
                        const auto alpha = 0.50f * (em_f / (em_f + 2.0f));
                        eta = clamp((1.0f - alpha) * prev_ema + alpha * obs_eta, 0.0f, 1.0f);
                    };
                };
                block_ema.write(b, eta);
                block_hits.write(b, 0u);
                block_emitted.write(b, 0u);
                // Unobserved blocks (eta < 0) decay to floor 0 so they never out-weight
                // observed active blocks; if global tot_hits == 0, fall back to norm_eta = 1.
                const auto eff_eta = select(0.0f, eta, eta >= 0.0f);
                const auto norm_eta = select(
                    1.0f,
                    clamp(eff_eta / max(mean_eta, 1.0e-5f), 0.0f, 1.0f),
                    has_global);
                constexpr float kDefensivePriorFloor = 0.04f;
                val = prior * (kDefensivePriorFloor + (1.0f - kDefensivePriorFloor) * norm_eta);
            };
            block_weight.write(b, val);
        };
        const bool use_warp_reduce =
            ws >= 16u && ws <= 64u &&
            (sppm::kGuidingSuperBlocks % ws) == 0u;
        if (use_warp_reduce) {
            const auto num_warps = sppm::kGuidingSuperBlocks / ws;
            std::uint32_t warp_shift = 0u;
            for (auto v = ws; v > 1u; v >>= 1u) { ++warp_shift; }
            const auto warp_id = lane >> warp_shift;
            const auto lane_id = lane & (ws - 1u);
            const auto wsum = warp_active_sum(val);
            Shared<float> warp_sums{num_warps};
            $if(lane_id == ws - 1u) {
                warp_sums[warp_id] = wsum;
            };
            sync_block();
            $if(lane == 0u) {
                Float total = 0.0f;
                for (std::uint32_t ww = 0u; ww < num_warps; ++ww) {
                    total += warp_sums[ww];
                };
                $if(s < super_count) {
                    super_ema.write(s, max(total, 1.0e-20f));
                };
            };
        } else {
            Shared<float> sh{sppm::kGuidingSuperBlocks};
            sh[lane] = val;
            sync_block();
            for (std::uint32_t stride = sppm::kGuidingSuperBlocks >> 1u; stride > 0u; stride >>= 1u) {
                $if(lane < stride) { sh[lane] = sh[lane] + sh[lane + stride]; };
                sync_block();
            }
            $if((lane == 0u) & (s < super_count)) {
                super_ema.write(s, max(sh[0u], 1.0e-20f));
            };
        };
    };

    const std::uint32_t tiles =
        (super_count + sppm::kGuidingSuperBlocks - 1u) / sppm::kGuidingSuperBlocks;
    Kernel1D build_super_cdf = [block_count, super_count, tiles,
                                   ws = _scene->device.compute_warp_size()](
                                   BufferFloat super_ema, BufferFloat super_cdf,
                                   BufferFloat4 totals, BufferUInt domain_counts,
                                   UInt reset) noexcept {
        set_block_size(sppm::kGuidingSuperBlocks);
        const auto lane = thread_x();
        Shared<float> s_scalar{2u};
        $if(lane == 0u) { s_scalar[0u] = 0.0f; };
        sync_block();
        const bool use_warp_scan =
            ws >= 16u && ws <= 64u &&
            (sppm::kGuidingSuperBlocks % ws) == 0u;
        if (use_warp_scan) {
            const auto num_warps = sppm::kGuidingSuperBlocks / ws;
            std::uint32_t warp_shift = 0u;
            for (auto v = ws; v > 1u; v >>= 1u) { ++warp_shift; }
            const auto warp_id = lane >> warp_shift;
            const auto lane_id = lane & (ws - 1u);
            Shared<float> warp_sums{num_warps + 1u};
            $for(tile, tiles) {
                const auto s = tile * sppm::kGuidingSuperBlocks + lane;
                Float v = 0.0f;
                $if(s < super_count) { v = max(super_ema.read(s), 0.0f); };
                const auto wp = warp_prefix_sum(v);
                $if(lane_id == ws - 1u) {
                    warp_sums[warp_id] = wp + v;
                };
                sync_block();
                $if(lane == 0u) {
                    Float tile_total = 0.0f;
                    for (std::uint32_t ww = 0u; ww < num_warps; ++ww) {
                        tile_total += warp_sums[ww];
                    };
                    s_scalar[0u] = s_scalar[0u] + tile_total;
                };
                sync_block();
            };
            $if(lane == 0u) {
                const auto total_ema = max(s_scalar[0u], 1.0e-20f);
                const auto prior_sum = select(totals.read(0u).y, total_ema, reset != 0u);
                totals.write(0u, make_float4(total_ema, prior_sum, 0.0f, 0.0f));
                domain_counts.write(0u, 0u);
                domain_counts.write(1u, 0u);
                s_scalar[1u] = total_ema;
                s_scalar[0u] = 0.0f;
            };
            sync_block();
            const auto total_ema = s_scalar[1u];
            $for(tile, tiles) {
                const auto s = tile * sppm::kGuidingSuperBlocks + lane;
                Float p = 0.0f;
                $if(s < super_count) {
                    const auto rem = block_count - s * sppm::kGuidingSuperBlocks;
                    const auto n_b = min(rem, UInt{sppm::kGuidingSuperBlocks});
                    p = 0.998f * (max(super_ema.read(s), 0.0f) / total_ema) +
                        0.002f * (n_b.cast<float>() / float(block_count));
                };
                const auto wp = warp_prefix_sum(p);
                $if(lane_id == ws - 1u) {
                    warp_sums[warp_id] = wp + p;
                };
                sync_block();
                $if(lane == 0u) {
                    Float running = 0.0f;
                    for (std::uint32_t ww = 0u; ww < num_warps; ++ww) {
                        const auto wt = warp_sums[ww];
                        warp_sums[ww] = running;
                        running += wt;
                    };
                    warp_sums[num_warps] = running;
                };
                sync_block();
                const auto base = s_scalar[0u];
                const auto inclusive = warp_sums[warp_id] + wp + p;
                $if(s < super_count) {
                    const auto cdf = select(min(base + inclusive, 1.0f), 1.0f,
                                            s + 1u == super_count);
                    super_cdf.write(s, cdf);
                };
                $if(lane == 0u) {
                    s_scalar[0u] = base + warp_sums[num_warps];
                };
                sync_block();
            };
        } else {
            Shared<float> sh{sppm::kGuidingSuperBlocks};
            $for(tile, tiles) {
                const auto s = tile * sppm::kGuidingSuperBlocks + lane;
                Float v = 0.0f;
                $if(s < super_count) { v = max(super_ema.read(s), 0.0f); };
                sh[lane] = v;
                sync_block();
                for (std::uint32_t stride = sppm::kGuidingSuperBlocks >> 1u; stride > 0u; stride >>= 1u) {
                    $if(lane < stride) { sh[lane] = sh[lane] + sh[lane + stride]; };
                    sync_block();
                }
                $if(lane == 0u) { s_scalar[0u] = s_scalar[0u] + sh[0u]; };
                sync_block();
            };
            $if(lane == 0u) {
                const auto total_ema = max(s_scalar[0u], 1.0e-20f);
                const auto prior_sum = select(totals.read(0u).y, total_ema, reset != 0u);
                totals.write(0u, make_float4(total_ema, prior_sum, 0.0f, 0.0f));
                domain_counts.write(0u, 0u);
                domain_counts.write(1u, 0u);
                s_scalar[1u] = total_ema;
                s_scalar[0u] = 0.0f;
            };
            sync_block();
            const auto total_ema = s_scalar[1u];
            $for(tile, tiles) {
                const auto s = tile * sppm::kGuidingSuperBlocks + lane;
                Float p = 0.0f;
                $if(s < super_count) {
                    const auto rem = block_count - s * sppm::kGuidingSuperBlocks;
                    const auto n_b = min(rem, UInt{sppm::kGuidingSuperBlocks});
                    p = 0.998f * (max(super_ema.read(s), 0.0f) / total_ema) +
                        0.002f * (n_b.cast<float>() / float(block_count));
                };
                Float val = p;
                sh[lane] = val;
                sync_block();
                for (std::uint32_t offset = 1u; offset < sppm::kGuidingSuperBlocks; offset <<= 1u) {
                    Float add = 0.0f;
                    $if(lane >= offset) { add = sh[lane - offset]; };
                    sync_block();
                    val = val + add;
                    sh[lane] = val;
                    sync_block();
                }
                const auto base = s_scalar[0u];
                $if(s < super_count) {
                    const auto cdf = select(min(base + val, 1.0f), 1.0f, s + 1u == super_count);
                    super_cdf.write(s, cdf);
                };
                $if(lane == 0u) { s_scalar[0u] = base + sh[sppm::kGuidingSuperBlocks - 1u]; };
                sync_block();
            };
        };
    };

    Kernel1D build_block_cdfs = [block_count, super_count,
                                    ws = _scene->device.compute_warp_size()](
                                    BufferFloat block_ema, BufferFloat super_cdf,
                                    BufferFloat block_cdf, BufferFloat block_prob) noexcept {
        set_block_size(sppm::kGuidingSuperBlocks);
        const auto s = block_x();
        const auto lane = thread_x();
        const auto b = s * sppm::kGuidingSuperBlocks + lane;
        const auto active_super = s < super_count;
        const auto rem = select(0u, block_count - min(s * sppm::kGuidingSuperBlocks, block_count),
                                active_super);
        const auto n_b = min(rem, UInt{sppm::kGuidingSuperBlocks});
        Float w = 0.0f;
        $if(active_super & (lane < n_b)) { w = max(block_ema.read(b), 0.0f); };
        const bool use_warp_scan =
            ws >= 16u && ws <= 64u &&
            (sppm::kGuidingSuperBlocks % ws) == 0u;
        if (use_warp_scan) {
            const auto num_warps = sppm::kGuidingSuperBlocks / ws;
            std::uint32_t warp_shift = 0u;
            for (auto v = ws; v > 1u; v >>= 1u) { ++warp_shift; }
            const auto warp_id = lane >> warp_shift;
            const auto lane_id = lane & (ws - 1u);
            Shared<float> warp_sums{num_warps + 1u};
            const auto wp = warp_prefix_sum(w);
            $if(lane_id == ws - 1u) {
                warp_sums[warp_id] = wp + w;
            };
            sync_block();
            $if(lane == 0u) {
                Float running = 0.0f;
                for (std::uint32_t ww = 0u; ww < num_warps; ++ww) {
                    const auto wt = warp_sums[ww];
                    warp_sums[ww] = running;
                    running += wt;
                };
                warp_sums[num_warps] = running;
            };
            sync_block();
            const auto sum_w = warp_sums[num_warps];
            const auto inclusive = warp_sums[warp_id] + wp + w;
            $if(active_super & (lane < n_b)) {
                const auto s_clamped = min(s, super_count - 1u);
                const auto p_super = max(
                    super_cdf.read(s_clamped) -
                        select(0.0f, super_cdf.read(max(s_clamped, 1u) - 1u), s_clamped > 0u),
                    0.0f);
                const auto n_b_f = n_b.cast<float>();
                const auto inv_nb = 1.0f / n_b_f;
                const auto has_sum = sum_w > 1.0e-20f;
                const auto norm_w = select(inv_nb, w / max(sum_w, 1.0e-20f), has_sum);
                const auto norm_incl = select(
                    (lane + 1u).cast<float>() * inv_nb,
                    inclusive / max(sum_w, 1.0e-20f), has_sum);
                const auto cond_p = 0.998f * norm_w + 0.002f * inv_nb;
                const auto cond_cdf = select(
                    min(0.998f * norm_incl + 0.002f * (lane + 1u).cast<float>() * inv_nb, 1.0f),
                    1.0f, lane + 1u == n_b);
                block_cdf.write(b, cond_cdf);
                block_prob.write(b, p_super * cond_p);
            };
        } else {
            Float val = w;
            Shared<float> sh{sppm::kGuidingSuperBlocks};
            sh[lane] = val;
            sync_block();
            for (std::uint32_t offset = 1u; offset < sppm::kGuidingSuperBlocks; offset <<= 1u) {
                Float add = 0.0f;
                $if(lane >= offset) { add = sh[lane - offset]; };
                sync_block();
                val = val + add;
                sh[lane] = val;
                sync_block();
            }
            $if(active_super & (lane < n_b)) {
                const auto s_clamped = min(s, super_count - 1u);
                const auto p_super = max(
                    super_cdf.read(s_clamped) -
                        select(0.0f, super_cdf.read(max(s_clamped, 1u) - 1u), s_clamped > 0u),
                    0.0f);
                const auto sum_w = sh[max(n_b, 1u) - 1u];
                const auto n_b_f = n_b.cast<float>();
                const auto inv_nb = 1.0f / n_b_f;
                const auto has_sum = sum_w > 1.0e-20f;
                const auto norm_w = select(inv_nb, w / max(sum_w, 1.0e-20f), has_sum);
                const auto norm_incl = select((lane + 1u).cast<float>() * inv_nb,
                                              val / max(sum_w, 1.0e-20f), has_sum);
                const auto cond_p = 0.998f * norm_w + 0.002f * inv_nb;
                const auto cond_cdf = select(
                    min(0.998f * norm_incl + 0.002f * (lane + 1u).cast<float>() * inv_nb, 1.0f),
                    1.0f, lane + 1u == n_b);
                block_cdf.write(b, cond_cdf);
                block_prob.write(b, p_super * cond_p);
            };
        };
    };

    _reduce_blocks = _scene->device.compile(reduce_blocks, options.shader_option);
    _build_super_cdf = _scene->device.compile(build_super_cdf, options.shader_option);
    _build_block_cdfs = _scene->device.compile(build_block_cdfs, options.shader_option);
}

void CausticPhotonMap::update_guiding_cdfs(
    Stream &stream, const RenderKernelParameters &parameters, bool reset) {
    if (_buffers.block_count == 0u || _buffers.super_count == 0u) { return; }
    if (!_prior_initialized) {
        if (_init_prior) {
            stream << (*_init_prior)(parameters).dispatch(_buffers.block_count * sppm::kGuidingBlockTris);
        }
        _prior_initialized = true;
    }
    const luisa::uint rst = reset ? 1u : 0u;
    for (const auto &dom : _buffers.guiding) {
        if (!dom) { continue; }
        if (_reduce_blocks) {
            stream << (*_reduce_blocks)(dom->block_ema, dom->block_weight,
                                        dom->block_hits, dom->block_emitted,
                                        dom->domain_counts, dom->super_ema, rst)
                          .dispatch(_buffers.super_count * sppm::kGuidingSuperBlocks);
        }
        if (_build_super_cdf) {
            stream << (*_build_super_cdf)(dom->super_ema, dom->super_cdf,
                                          dom->totals, dom->domain_counts, rst)
                          .dispatch(sppm::kGuidingSuperBlocks);
        }
        if (_build_block_cdfs) {
            stream << (*_build_block_cdfs)(dom->block_weight, dom->super_cdf,
                                           dom->block_cdf, dom->block_prob)
                          .dispatch(_buffers.super_count * sppm::kGuidingSuperBlocks);
        }
    }
}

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
        return MnTraceHit{.hit = h.x != surfaces::ray::invalid_primitive, .inst = h.x, .prim = h.y,
                          .bary = uvt.xy(), .t = uvt.z, .cycles_object = h.z, .object_flags = h.w};
    };
    auto eval = make_caustics_task_evaluator(path);
    eval.refractive_caustics = true;
    // This is an independent launch. Staged camera executors install their
    // shadow callables later and their queue storage cannot be shared here.
    auto shadow = make_direct_light_task_evaluator(path, false);
    auto local = make_shadow_trace_callables(
        _scene, {},
        path.enable_virtual_texture_cache && _scene->virtual_texture_cache &&
            _scene->virtual_texture_cache->has_virtual_images(),
        _scene->ooc_accel_cache && _scene->ooc_accel_cache->has_ooc_geometries());
    shadow.intersect_shadow = std::move(local.intersect);
    shadow.shade_shadow_surface = std::move(local.shade_surface);
    shadow.trace_shadow = std::move(local.trace);
    const auto triangle_count = _scene->caustics_caster_triangle_count;
    const auto block_count = _buffers.block_count;
    const auto super_count = _buffers.super_count;
    const MediumDomain media{*_scene, _settings.volume_radius};
    // Both execution modes record the same attempt. The photon ID, iteration
    // and domain determine its complete random stream, including RIS.
    const auto record = [&](PathCoroutineCutPolicy cuts, PhotonAttempt &attempt,
                            Var<RenderKernelParameters> &parameters, UInt iteration,
                            BufferUInt &lights, BufferFloat2 &light_meta, UInt light_count,
                            UInt id, UInt domain, UInt ris_candidates) noexcept {
        const auto volume = _buffers.volume_records ? (domain != 0u) : def(false);
        const auto salt = select(0x79c58a1bu, 0x36bd712fu, volume);
        PhotonSampler random{platform::lookup3::hash(id, iteration, parameters.seed ^ salt)};
        Var<CausticTaskCall> task{};
        task.rng_hash = random.key;
        task.sample_index = iteration;
        task.path_visibility = shaders::path_ray_visibility_glossy;
        if (path.is_spectral() && (_scene->has_dispersive_materials || path.xyz3_force_collapse)) {
            // Share one wavelength with every eye path in this iteration.
            // Camera importance/PDF compensation is deferred to the merge.
            task.path_flags |= path.spectrum->is_xyz3()
                ? integrators::transport::state::flag_spectral_collapsed
                : integrators::transport::state::flag_spectral_secondary_terminated;
        }
        if (path.spectrum && path.spectrum->has_wavelength_state()) {
            task.u_lambda = path.sampler->sample_1d(iteration, parameters.seed ^ 0x51a7b9d3u, 0u);
        }
        CausticsSpectralContext ctx{eval, task, parameters, false, nullptr, nullptr,
                                    _scene->virtual_texture_cache ? &attempt.vt : nullptr};

        Bool use_guiding = def(false);
        if (_buffers.guiding[0] && _buffers.guiding[1]) {
            use_guiding = def(true);
        } else if (_buffers.guiding[0]) {
            use_guiding = !volume;
        } else if (_buffers.guiding[1]) {
            use_guiding = volume;
        }

        Var<LightGpu> l{};
        MnTraceHit caster{};
        shaders::TriangleVertices v{};
        Float3 p = make_float3(0.f);
        IncidentLight light{};
        Float3 ng = make_float3(0.f);
        Float area_cos = 0.f;
        Float ris_geom_weight = 0.f;
        UInt win_block = 0u;
        Bool has_guiding_block = false;
        Bool valid = false;

        const auto emit_single = [&]() noexcept {
            UInt tri = 0u;
            Float inv_tri_pdf = float(triangle_count);
            if (_settings.environment_only) {
                task.light_index = ~0u;
                task.light_cycles_object = _scene->cycles_background_object_index;
                task.light_shader_flags = _scene->cycles_background_shader_flags;
                const auto selected = choose_world_caster(*_scene, random);
                tri = selected.index;
                inv_tri_pdf = selected.inverse_probability;
            } else {
                task.light_index = lights.read(random.index(light_count));
                l = _scene->light_buffer->read(task.light_index);
                task.light_cycles_object = l.cycles_object_index;
                task.light_shader_flags = l.cycles_shader_flags;
                tri = random.index(triangle_count);
            }
            const auto t = (*_scene->caustics_caster_triangles)->read(tri);
            caster.hit = true;
            caster.cycles_object = t.cycles_object_index;
            caster.inst = t.instance_id;
            caster.prim = t.primitive_id;
            caster.object_flags = _scene->shader_runtime->objects->object_flag_buffer->read(t.cycles_object_index);
            v = world_triangle(*_scene, ctx.kg_caster, caster);
            const auto a = v.v1 - v.v0;
            const auto b = v.v2 - v.v0;
            const auto uv = random.pair();
            caster.bary = make_float2(uv.y, 1.f - uv.y) * sqrt(uv.x);
            p = v.v0 + caster.bary.x * a + caster.bary.y * b;
            light = _settings.environment_only
                ? sample_world(path, random)
                : sample_incident(l, p, random.pair());
            ng = cross(a, b);
            area_cos = 0.5f * abs(dot(ng, light.wi));
            ris_geom_weight = light.factor * area_cos * inv_tri_pdf * light_count.cast<float>();
            valid = (area_cos > 0.f) & (light.factor > 0.f);
        };
        const auto emit_ris = [&]() noexcept {
            // Advance baseline proposal dimensions identically regardless of M
            // or guiding rejection so scattering dimensions stay clean.
            random.dimension += 8u;
            const auto n_cand = max(ris_candidates, 1u);
            UInt win_light_index = 0u;
            UInt win_tri_idx = 0u;
            Float2 win_tri_uv = make_float2(0.f);
            Float2 win_light_uv = make_float2(0.f);
            Float win_p_hat = 0.f;
            Float w_sum = 0.f;
            Bool has_win = false;

            const auto sample_guiding_block = [&](const GuidingDomainBuffers &g, Float u_s, Float u_b,
                                                  UInt &out_block, Float &out_p_block, Float &out_s_prior) noexcept {
                const auto s = binary_search_cdf(g.super_cdf, 0u, super_count, u_s);
                const auto b_start = s * sppm::kGuidingSuperBlocks;
                const auto n_b = min(UInt{sppm::kGuidingSuperBlocks}, block_count - b_start);
                const auto local_b = binary_search_cdf(g.block_cdf, b_start, n_b, u_b);
                out_block = min(b_start + local_b, block_count - 1u);
                out_p_block = g.block_prob->read(out_block);
                out_s_prior = max(g.totals->read(0u).x, 1.0e-20f);
            };

            $for(cand, n_cand) {
                PhotonSampler cand_rng{platform::lookup3::hash(random.key, cand, 0x9e3779b9u)};
                const auto light_slot = cand_rng.index(light_count);
                const auto cand_light_idx = lights.read(light_slot);
                const auto l_c = _scene->light_buffer->read(cand_light_idx);
                const auto meta_c = light_meta.read(light_slot);

                UInt cand_tri_idx = 0u;
                UInt cand_block = 0u;
                Float inv_tri_pdf = float(triangle_count);
                Float guide_boost = 1.0f;

                $if(use_guiding) {
                    if (_buffers.guiding[0] || _buffers.guiding[1]) {
                        const auto u_hier = cand_rng.pair();
                        UInt picked_block = 0u;
                        Float p_block = 1.0f;
                        Float s_prior = 1.0f;
                        if (_buffers.guiding[0] && _buffers.guiding[1]) {
                            $if(volume) {
                                sample_guiding_block(*_buffers.guiding[1], u_hier.x, u_hier.y,
                                                     picked_block, p_block, s_prior);
                            }
                            $else {
                                sample_guiding_block(*_buffers.guiding[0], u_hier.x, u_hier.y,
                                                     picked_block, p_block, s_prior);
                            };
                        } else if (_buffers.guiding[0]) {
                            sample_guiding_block(*_buffers.guiding[0], u_hier.x, u_hier.y,
                                                 picked_block, p_block, s_prior);
                        } else {
                            sample_guiding_block(*_buffers.guiding[1], u_hier.x, u_hier.y,
                                                 picked_block, p_block, s_prior);
                        }
                        const auto tri_start = picked_block * sppm::kGuidingBlockTris;
                        const auto m_b = min(UInt{sppm::kGuidingBlockTris}, triangle_count - tri_start);
                        const auto local_tri = cand_rng.index(m_b);
                        cand_tri_idx = tri_start + local_tri;
                        cand_block = picked_block;
                        inv_tri_pdf = m_b.cast<float>() / max(p_block, 1.0e-30f);
                        const auto prior_b = max((*_buffers.prior_weights)->read(picked_block), 1.0e-20f);
                        guide_boost = max((p_block * s_prior) / prior_b, 1.0e-12f);
                    }
                }
                $else {
                    cand_tri_idx = cand_rng.index(triangle_count);
                    cand_block = cand_tri_idx / sppm::kGuidingBlockTris;
                };

                Bool link_ok = def(true);
                Var<CausticsCasterTriangleGpu> tri_c{};
                const bool loaded_tri_desc = _scene->has_receiver_links;
                if (loaded_tri_desc) {
                    tri_c = (*_scene->caustics_caster_triangles)->read(cand_tri_idx);
                    link_ok = !excludes_light_path(
                        *_scene, l_c.cycles_object_index, tri_c.cycles_object_index, false);
                }
                Float2 tri_uv_c = make_float2(0.f);
                Float2 light_uv_c = make_float2(0.f);
                Float p_hat = 0.f;
                $if(link_ok) {
                    tri_uv_c = cand_rng.pair();
                    light_uv_c = cand_rng.pair();
                    const auto compute_uncached = [&]() noexcept {
                        if (!loaded_tri_desc) {
                            tri_c = (*_scene->caustics_caster_triangles)->read(cand_tri_idx);
                        }
                        UInt flags_c = 0u;
                        const auto v_c = world_triangle_direct(*_scene, tri_c, flags_c);
                        const auto a_c = v_c.v1 - v_c.v0;
                        const auto b_c = v_c.v2 - v_c.v0;
                        const auto bary_c = make_float2(tri_uv_c.y, 1.f - tri_uv_c.y) * sqrt(tri_uv_c.x);
                        const auto p_c = v_c.v0 + bary_c.x * a_c + bary_c.y * b_c;
                        const auto light_c = sample_incident(l_c, p_c, light_uv_c);
                        const auto ng_c = cross(a_c, b_c);
                        const auto ng_len_c = length(ng_c);
                        const auto area_c = 0.5f * ng_len_c;
                        const auto cos_i = clamp(abs(dot(ng_c, light_c.wi)) / max(ng_len_c, 1.0e-12f), 0.f, 1.f);
                        const auto cand_ok = (area_c > 1.0e-12f) & (cos_i > 0.f) & (light_c.factor > 0.f);
                        const auto tri_prior_c = triangle_screen_prior(path.camera.projection, parameters, area_c, p_c);
                        const auto fresnel_proxy = 0.15f + 0.85f * (1.0f - 0.96f * pow(1.0f - cos_i, 5.0f));
                        p_hat = select(
                            0.f,
                            tri_prior_c * cos_i * light_c.factor * meta_c.x * meta_c.y *
                                fresnel_proxy * guide_boost,
                            cand_ok);
                    };
                    if (_buffers.caster_tri_cache) {
                        $if(l_c.type != unsigned(LightType::area)) {
                            const auto cached = (*_buffers.caster_tri_cache)->read(cand_tri_idx);
                            const auto dl = lights::analytic::sampling::sample_distant_light(
                                light_gpu_axis_z(l_c), light_gpu_angle(l_c), light_uv_c,
                                (l_c.flags & light_flag_normalize) != 0u);
                            const auto factor_c = dl.evaluation_factor / dl.conditional_pdf;
                            const auto unit_ng_c = unpack_oct_normal(cached.x);
                            const auto cos_i = clamp(abs(dot(unit_ng_c, dl.direction)), 0.f, 1.f);
                            const auto eff_cos_i = max(cos_i, 1.0e-4f);
                            const auto tri_prior_c = cached.y.bitcast<float>();
                            const auto cand_ok = (tri_prior_c > 0.f) & (factor_c > 0.f);
                            const auto fresnel_proxy =
                                0.15f + 0.85f * (1.0f - 0.96f * pow(1.0f - eff_cos_i, 5.0f));
                            p_hat = select(
                                0.f,
                                tri_prior_c * eff_cos_i * factor_c * meta_c.x * meta_c.y *
                                    fresnel_proxy * guide_boost,
                                cand_ok);
                        }
                        $else {
                            compute_uncached();
                        };
                    } else {
                        compute_uncached();
                    }
                };
                const auto w_ris = select(0.f, p_hat * inv_tri_pdf * light_count.cast<float>(), p_hat > 0.f);
                const auto u_coin = (cand_rng.bits() >> 8u).cast<float>() * 0x1p-24f;
                w_sum += w_ris;
                $if((w_ris > 0.f) & (!has_win | (u_coin * w_sum < w_ris))) {
                    has_win = true;
                    win_light_index = cand_light_idx;
                    win_tri_idx = cand_tri_idx;
                    win_tri_uv = tri_uv_c;
                    win_light_uv = light_uv_c;
                    win_block = cand_block;
                    win_p_hat = p_hat;
                };
            };

            $if(has_win & (w_sum > 0.f) & (win_p_hat > 0.f)) {
                task.light_index = win_light_index;
                l = _scene->light_buffer->read(task.light_index);
                task.light_cycles_object = l.cycles_object_index;
                task.light_shader_flags = l.cycles_shader_flags;
                const auto t = (*_scene->caustics_caster_triangles)->read(win_tri_idx);
                caster.hit = true;
                caster.cycles_object = t.cycles_object_index;
                caster.inst = t.instance_id;
                caster.prim = t.primitive_id;
                UInt flags = 0u;
                v = world_triangle_direct(*_scene, t, flags);
                caster.object_flags = flags;
                const auto a = v.v1 - v.v0;
                const auto b = v.v2 - v.v0;
                caster.bary = make_float2(win_tri_uv.y, 1.f - win_tri_uv.y) * sqrt(win_tri_uv.x);
                p = v.v0 + caster.bary.x * a + caster.bary.y * b;
                light = sample_incident(l, p, win_light_uv);
                ng = cross(a, b);
                area_cos = 0.5f * abs(dot(ng, light.wi));
                ris_geom_weight = (light.factor * area_cos) *
                                  (w_sum / (n_cand.cast<float>() * win_p_hat));
                has_guiding_block = use_guiding;
                valid = (area_cos > 0.f) & (light.factor > 0.f) & (ris_geom_weight > 0.f);
            };
        };
        if (_settings.environment_only) {
            emit_single();
        } else {
            $if((ris_candidates <= 1u) & !use_guiding) { emit_single(); }
            $else { emit_ris(); };
        }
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

            const auto emission = _settings.environment_only
                ? world_radiance(path, ctx, parameters, p, light.wi, random.key, attempt)
                : emitted_radiance(path, ctx, l);
            auto power = emission * ris_geom_weight;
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
            std::optional<PhotonMediumEdge> forward;
            std::optional<VolumeStack> saved_medium;
            if (path.volume_state && _scene->volume_metadata.outgoing_medium) {
                forward.emplace(path.volume_stack_size);
                if (_buffers.volume_records) { saved_medium.emplace(path.volume_stack_size); }
                // Infinite lights have no finite origin. Begin in vacuum
                // upstream of every bounded interface. Avoid subtracting a
                // renderer ray maximum from the scene position.
                const auto span = max(abs(start - make_float3(media.lo)),
                                      abs(start - make_float3(media.hi)));
                const auto reach = min(distance, length(span) * 2.f + 1.f);
                forward->ray = make_ray(start + reach * dir, -dir, 0.f, reach);
            }
            UInt track_inst = caster.inst;
            UInt track_prim = caster.prim;
            UInt caster_part_gid = ooc_part_invalid_id;

            $for(pass, _buffers.volume_records ? 2u : 1u) {
                const Bool connection = pass != 0u;
                if (_buffers.volume_records) {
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
                        if (forward) {
                            forward->stack.copy_from(*saved_medium);
                            forward->ray = make_ray(track_origin, track_direction, 0.f, distance);
                        }
                        caster.inst = track_inst;
                        caster.prim = track_prim;
                        caster_part_gid = ooc_part_invalid_id;
                        task.transmission_depth = track_depth.x;
                        task.glossy_depth = track_depth.y;
                        task.path_depth = track_depth.x + track_depth.y;
                        task.transparent_depth = track_depth.z;
                    task.path_visibility = track_depth.w;
                    task.rng_offset = (task.path_depth + task.transparent_depth) *
                                      integrators::transport::state::bounce_dimension_count;
                    };
                }
                $while(valid & !attempt.missed()) {
                    // No ray query is live at this boundary. Each continuation
                    // advances one surface edge or the volume connection.
                    maybe_suspend(cuts, path_transition::photon_segment);
                    const auto transfer = visibility_segment(
                        path, shadow, ctx, task, parameters, caster.inst, caster.prim,
                        caster_part_gid, from, dir, distance, connection, attempt,
                        forward ? &*forward : nullptr);
                    power *= transfer;
                    $if(attempt.missed() | !any_nonzero(power)) { $break; };
                    $if(connection | at_receiver) {
                        attempt.received = true;
                        // Records carry evaluation order. The gather converts
                        // to the camera's canonical wavelength order once.
                        const auto depth = make_uint4(task.transmission_depth, task.glossy_depth,
                                                      task.transparent_depth, task.light_index);
                        const auto store_surface = [&]() noexcept {
                            Var<SppmPhotonCold> photon{};
                            const auto bucket = hash_cell(cell(hit_p));
                            _buffers.unsorted_hot->write(
                                id, make_float4(hit_p, caster.cycles_object.bitcast<float>()));
                            _buffers.unsorted_cell->write(id, bucket);
                            warp_atomic_histogram_add(
                                luisa::compute::Expr<
                                    luisa::compute::Buffer<luisa::uint>>{
                                    _buffers.cell_counts},
                                bucket,
                                _scene->device.compute_warp_size());
                            photon.incoming_flags = make_float4(-wo, task.light_shader_flags.bitcast<float>());
                            photon.normal_pad = make_float4(rnormal, 0.f);
                            photon.flux = power.chunk_at(0u);
                            photon.path = depth;
                            _buffers.records->write(id, photon);
                            if (_buffers.guiding[0]) { _buffers.guiding[0]->photon_block->write(id, win_block & 0x7fffffffu); }
                            count_active(deposited, def(true));
                            count_active(reflected, task.glossy_depth != 0u);
                            count_active(multi, task.path_depth > 1u);
                        };
                        if (_buffers.volume_records) {
                            $if(connection) {
                                Var<SppmVolumePhotonCold> photon{};
                                const auto c = volume_cell(hit_p, volume_radius(iteration));
                                const auto bucket = hash_cell(c);
                                _buffers.unsorted_hot->write(
                                    id, make_float4(hit_p, attempt.medium.x.bitcast<float>()));
                                _buffers.unsorted_cell->write(id, bucket);
                                warp_atomic_histogram_add(
                                    luisa::compute::Expr<
                                        luisa::compute::Buffer<luisa::uint>>{
                                        _buffers.cell_counts},
                                    bucket,
                                    _scene->device.compute_warp_size());
                                photon.incoming_pad = make_float4(-wo, 0.f);
                                photon.flux = power.chunk_at(0u);
                                photon.path = make_uint4(depth.xyz(), attempt.medium.y);
                                (*_buffers.volume_records)->write(id, photon);
                                if (_buffers.guiding[1]) { _buffers.guiding[1]->photon_block->write(id, win_block & 0x7fffffffu); }
                                count_active(volume_stored, def(true));
                                count_active(volume_attenuated, attempt.attenuated);
                                count_active(volume_multi, task.path_depth > 1u);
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
                    task.ray_dP = projected_pixel_width(path.camera.projection, parameters, hit_p);
                    const auto f = scatter_photon(eval, ctx, task, parameters, caster, incoming,
                                                   make_float3(xy, z), wo, origin, transmission, straight, attempt);
                    $if(attempt.missed() | attempt.unsupported | !any_nonzero(f)) { $break; };
                    power *= f;
                    // Null coverage is a discrete continuation. Keep the first
                    // true scattering event responsible for light linking.
                    task.rng_offset += integrators::transport::state::bounce_dimension_count;
                    $if(straight) {
                        task.transparent_depth += 1u;
                        $if(task.transparent_depth >= parameters.transparent_max_bounces) { $break; };
                    }
                    $else {
                        if (_scene->has_receiver_links) {
                            $if(!attempt.through & excludes_light_path(
                                    *_scene, task.light_cycles_object, caster.cycles_object, false)) { $break; };
                        }
                        task.path_depth += 1u;
                        task.transmission_depth += select(0u, 1u, transmission);
                        task.glossy_depth += select(1u, 0u, transmission);
                        task.path_visibility = select(shaders::path_ray_visibility_glossy,
                                                      shaders::path_ray_visibility_transmit, transmission);
                        $if((task.path_depth >= parameters.max_bounces) |
                            (task.transmission_depth > parameters.max_transmission_bounces) |
                            (task.glossy_depth > parameters.max_glossy_bounces)) { $break; };
                        attempt.through = true;
                    };
                    if (forward) {
                        // Use the actual geometric winding. Reflection and
                        // refraction can select different outgoing media.
                        const auto b = make_triangle_volume_boundary_component()->resolve(
                            _scene, caster.inst, caster.prim, wo);
                        forward->stack.assign_medium(b.primitive.volume_stack_entry(),
                                                     b.primitive.has_volume, !b.back_facing);
                    }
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
                                    _scene->shader_runtime->objects->object_flag_buffer->read(
                                        vertex.cycles_object);
                            };
                        };
                    }
                    if (_buffers.volume_records) {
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
                                    if (forward) { saved_medium->copy_from(forward->stack); }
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
                    if (forward) { forward->ray = make_ray(origin, wo, 0.f, vertex.t); }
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
        $if(!attempt.missed()) {
            const auto record_emitted = [&](const GuidingDomainBuffers &g) noexcept {
                $if(has_guiding_block) {
                    warp_atomic_histogram_add(
                        luisa::compute::Expr<
                            luisa::compute::Buffer<luisa::uint>>{
                            g.block_emitted},
                        win_block, _scene->device.compute_warp_size());
                };
                if (_scene->device.compute_warp_size() > 1u) {
                    const auto em_n = warp_active_count_bits(has_guiding_block);
                    $if((em_n > 0u) & warp_is_first_active_lane()) {
                        g.domain_counts->atomic(1u).fetch_add(em_n);
                    };
                } else {
                    $if(has_guiding_block) { g.domain_counts->atomic(1u).fetch_add(1u); };
                }
            };
            if (_buffers.guiding[0] && _buffers.guiding[1]) {
                $if(volume) { record_emitted(*_buffers.guiding[1]); }
                $else { record_emitted(*_buffers.guiding[0]); };
            } else if (_buffers.guiding[0]) {
                record_emitted(*_buffers.guiding[0]);
            } else if (_buffers.guiding[1]) {
                record_emitted(*_buffers.guiding[1]);
            }
            count_active(unsupported, attempt.unsupported);
            $if(volume) {
                count_active(volume_through, attempt.through);
                count_active(volume_points, any(attempt.medium != make_uint2(0u)));
            }
            $else {
                count_active(refracted, attempt.through);
                count_active(found_receiver, attempt.received);
            };
        };
    };

    if (_buffers.frames.capacity) {
        const scheduler::ReplayStages replay{
            .textures = path.enable_virtual_texture_cache && _scene->virtual_texture_cache &&
                        _scene->virtual_texture_cache->has_virtual_images(),
            .geometry = path.enable_ooc_accel_cache && _scene->ooc_accel_cache &&
                        _scene->ooc_accel_cache->has_ooc_geometries(),
            .partitions = path.enable_ooc_instance_partition &&
                          _scene->ooc_instance_partition_cache != nullptr};
        auto &program = _staged.emplace();
        program.compile(_scene->device, [&](PathCoroutineCutPolicy cuts) {
            return [&, cuts](Var<RenderKernelParameters> parameters, UInt iteration,
                             BufferUInt lights, BufferFloat2 light_meta, UInt light_count,
                             UInt domain, UInt ris_candidates) noexcept {
                const UInt id = dispatch_x();
                const auto run = [&](PhotonAttempt &attempt) noexcept {
                    record(cuts, attempt, parameters, iteration, lights, light_meta,
                           light_count, id, domain, ris_candidates);
                };
                if (!replay.active()) {
                    PhotonAttempt attempt;
                    run(attempt);
                    return;
                }
                UInt rounds = 0u;
                $loop {
                    PhotonAttempt attempt;
                    run(attempt);
                    $if(!attempt.missed()) { $break; };
                    rounds += 1u;
                    if (_settings.statistics) {
                        _buffers.counters->atomic(unsigned(retry)).fetch_max(rounds);
                    }
                    $if(rounds > max_replays) {
                        _buffers.counters->atomic(unsigned(retry)).fetch_max(rounds);
                        $break;
                    };
                    if (replay.textures) {
                        $if(attempt.vt != vt_invalid_page) {
                            scheduler::wait_texture(attempt.vt);
                        };
                    }
                    if (replay.geometry) {
                        $if(attempt.geometry != ooc_invalid_geometry) {
                            scheduler::wait_geometry(attempt.geometry);
                        };
                    }
                    if (replay.partitions) {
                        $if(attempt.partition != ooc_part_invalid_id) {
                            scheduler::wait_partition(*_scene->ooc_instance_partition_cache,
                                                      attempt.partition);
                        };
                    }
                };
            };
        }, "sppm_photons", options, {path_transition::photon_segment}, _buffers.frames);
        if (replay.active() && options.on_before_register_extensions) {
            options.on_before_register_extensions();
        }
        program.bind_residency(replay, *_scene);
        return;
    }

    Kernel1D emitter = [&](Var<RenderKernelParameters> parameters, UInt iteration,
                           BufferUInt lights, BufferFloat2 light_meta, UInt light_count,
                           BufferUInt indices, BufferUInt out, UInt round,
                           UInt active_count, UInt domain, UInt ris_candidates) noexcept {
        set_block_size(64u);
        UInt id = dispatch_x();
        $if(id >= active_count) { $return(); };
        $if(round != 0u) { id = indices.read(id); };
        PhotonAttempt attempt;
        record(PathCoroutineCutPolicy::none, attempt, parameters, iteration, lights, light_meta,
               light_count, id, domain, ris_candidates);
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
            const auto index = warp_append_slot(
                _buffers.counters, static_cast<std::uint32_t>(retry),
                _scene->device.compute_warp_size());
            out.write(index, id);
        };
    };
    _emit = _scene->device.compile(emitter, options.shader_option);
}

} // namespace psycles::render::detail
