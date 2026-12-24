#include "../../../world/geometry/indexed_quad_access.h"
#include "../../../lights/cylinder_light.h"
#include "../../../schedule/builder.h"
#include <psycles/platform/device_execution.h>
#include "../../../shaders/context/shader_identity.h"
#include "../surface/curve_primitive.h"
#include "../surface/triangle_primitive.h"
#include "../../../world/upload.h"

#include <psycles/render/lights/analytic_light_intersection.h>
#include <psycles/render/surfaces/surface_ray.h>

#include <utility>

namespace psycles::render::detail {
namespace {

class ClosestEventStageImpl final
    : public ClosestEventStage {

  private:
    bool _analytic_light_endpoints;
    bool _ambient_occlusion_bounce_approximation;
    ScenePrimitiveStagePlan _primitive_plan;
    std::shared_ptr<const TrianglePrimitiveComponent>
        _triangles;
    std::shared_ptr<const CurvePrimitiveComponent>
        _curves;

  public:
    explicit ClosestEventStageImpl(
        bool analytic_light_endpoints,
        ScenePrimitiveStagePlan primitive_plan,
        bool ambient_occlusion_bounce_approximation) noexcept
        : _analytic_light_endpoints{
              analytic_light_endpoints},
          _ambient_occlusion_bounce_approximation{
              ambient_occlusion_bounce_approximation},
          _primitive_plan{primitive_plan},
          _triangles{
              primitive_plan.triangles
                  ? make_triangle_primitive_component()
                  : nullptr},
          _curves{
              primitive_plan.curves
                  ? make_curve_primitive_component()
                  : nullptr} {}

    ClosestPathEvent
    emit(
        PathBounceContext &bounce,
        Expr<std::uint32_t>
            excluded_analytic_light)
        const noexcept override {
        auto &sample = bounce.sample;
        const auto &config =
            sample.invocation.config;
        const auto &scene = config.scene;
        auto &ray = sample.ray;
        const auto ray_visibility =
            sample.traversal_ray_visibility();
        auto &previous_mis_origin_normal =
            sample.previous_mis_origin_normal;
        auto &path_flags = sample.path_flags;
        auto &continuation_probability =
            sample.continuation_probability;
        auto &throughput = sample.throughput;
        auto &path_depth = sample.path_depth;
        auto &transparent_depth = sample.transparent_depth;
        const auto &parameters =
            sample.invocation.parameters;

        Bool light_hit = false;
        // Unified traversal defines committed_ray_t for every result: the
        // exact selected distance for a hit and ray.t_max() for a miss.
        // Keeping a second distance in PathBounceContext would duplicate the
        // same value across the surface suspension.
        Float event_distance =
            bounce.hit->committed_ray_t;
        UInt light_hit_index =
            surfaces::ray::invalid_primitive;
        Float3 light_hit_position =
            make_float3(0.0f);
        Float3 light_hit_normal =
            make_float3(0.0f);
        Float2 light_hit_uv =
            make_float2(0.0f);
        Float light_hit_pdf = 0.0f;
        Float light_hit_evaluation_factor =
            0.0f;

        if (_analytic_light_endpoints &&
            scene != nullptr &&
            scene->intersectable_light_count > 0u) {
            const bool outline_lights =
                static_cast<bool>(scene->device) &&
                platform::execution_policy(scene->device).is_wide_cpu();
            const Float3 ray_origin = ray->origin();
            const Float3 ray_direction = ray->direction();
            const Float ray_t_min = ray->t_min();
            const Bool camera_path =
                (ray_visibility & camera_visibility) != 0u;
            const Bool had_transmission =
                (path_flags &
                 integrators::transport::state::flag_mis_had_transmission) != 0u;
            const UInt excluded_light = excluded_analytic_light;
            const std::uint32_t type_mask =
                scene->intersectable_light_type_mask;
            const bool has_area =
                (type_mask & (1u << static_cast<std::uint32_t>(
                                  LightType::area))) != 0u;
            const bool has_point =
                (type_mask & (1u << static_cast<std::uint32_t>(
                                  LightType::point))) != 0u;
            const bool has_spot =
                (type_mask & (1u << static_cast<std::uint32_t>(
                                  LightType::spot))) != 0u;
            const bool has_point_or_spot = has_point | has_spot;
            // OPT-12: host-stage choice. Scenes whose BVH was not built
            // (intersectable_light_bvh_node_count == 0) keep the linear
            // bounding-sphere loop unchanged.
            const bool use_light_bvh =
                scene->intersectable_light_count >
                    intersectable_light_bvh_threshold() &&
                scene->intersectable_light_bvh_node_count > 0u &&
                scene->intersectable_light_bvh_max_depth > 0u &&
                static_cast<bool>(
                    scene->intersectable_light_bvh_nodes);
            const bool need_loop_guard =
                !scene->any_intersectable_light_camera_visible ||
                !scene->any_intersectable_light_indirect_mis;
            Bool run_light_loop = true;
            if (!scene->any_intersectable_light_camera_visible &&
                !scene->any_intersectable_light_indirect_mis) {
                run_light_loop =
                    camera_path & (ray_visibility != camera_visibility);
            } else if (!scene->any_intersectable_light_camera_visible) {
                run_light_loop = ray_visibility != camera_visibility;
            } else if (!scene->any_intersectable_light_indirect_mis) {
                run_light_loop = camera_path;
            }
            auto run_loop = [&]() {
                const Float inv_dir_len_sq =
                    1.0f / max(dot(ray_direction, ray_direction), 1.0e-30f);
                // OPT-12: the clamped upper distance bound only changes
                // when a light candidate shrinks event_distance, so hoist
                // it out of the per-light loop and keep it in sync on
                // valid hits instead of recomputing per light.
                Float max_t = max(event_distance, ray_t_min);
                auto test_light_at = [&](const auto &compact_index) {
                    const Float4 bound =
                        scene->intersectable_light_bounds->read(compact_index);
                    const Float3 oc = bound.xyz() - ray_origin;
                    const Float t_proj =
                        dot(oc, ray_direction) * inv_dir_len_sq;
                    const Float t_clamped =
                        min(max(t_proj, ray_t_min), max_t);
                    const Float3 diff = oc - ray_direction * t_clamped;
                    $if(dot(diff, diff) <= bound.w) {
                        const UInt light_index =
                            scene->intersectable_light_indices->read(
                                compact_index);
                        $if(light_index != excluded_light) {
                            Var<LightGpu> light =
                                scene->light_buffer->read(light_index);
                            const auto use_mis =
                                (light.flags & light_flag_use_mis) != 0u;
                            const auto visible =
                                (light.visibility_mask & ray_visibility) != 0u;
                            const auto eligible =
                                // Cycles lights_intersect_impl checks camera
                                // exclusion here, but indirect shader
                                // visibility in shade_light. Even an excluded
                                // diffuse/glossy lamp is an endpoint.
                                select(use_mis, visible, camera_path);
                            auto emit_area = [&]() {
                                const auto ellipse =
                                    (light.flags & light_flag_ellipse) != 0u;
                                const auto normalize_power =
                                    (light.flags & light_flag_normalize) != 0u;
                                const auto candidate =
                                    lights::analytic::intersection::intersect_area(
                                        ray_origin,
                                        ray_direction,
                                        ray_t_min,
                                        event_distance,
                                        light_gpu_position(light),
                                        light_gpu_axis_x(light),
                                        light_gpu_size_u(light),
                                        light_gpu_axis_y(light),
                                        light_gpu_size_v(light),
                                        light_gpu_axis_z(light),
                                        ellipse,
                                        light.area,
                                        normalize_power,
                                        // A second emitting face owns the reverse hit.
                                        camera_path & ((light.flags & (light_flag_opaque_to_camera |
                                            light_flag_two_sided)) == light_flag_opaque_to_camera));
                                $if(candidate.valid) {
                                    light_hit = true;
                                    event_distance = candidate.distance;
                                    max_t = max(event_distance, ray_t_min);
                                    light_hit_index = light_index;
                                    light_hit_position = candidate.position;
                                    light_hit_normal = candidate.normal;
                                    light_hit_uv = candidate.uv;
                                    light_hit_pdf = candidate.conditional_pdf;
                                    light_hit_evaluation_factor =
                                        candidate.evaluation_factor;
                                };
                            };
                            auto emit_point_spot = [&]() {
                                const auto sphere =
                                    (light.flags & light_flag_sphere) != 0u;
                                const auto normalize_power =
                                    (light.flags & light_flag_normalize) != 0u;
                                lights::analytic::intersection::PointIntersection
                                    candidate{
                                        .valid = false,
                                        .distance = 0.0f,
                                        .position = make_float3(0.0f),
                                        .normal = make_float3(0.0f),
                                        .uv = make_float2(0.0f),
                                        .conditional_pdf = 0.0f,
                                        .evaluation_factor = 0.0f};
                                if (has_spot && has_point) {
                                    const auto is_spot =
                                        light.type ==
                                        static_cast<std::uint32_t>(
                                            LightType::spot);
                                    $if(is_spot) {
                                        candidate =
                                            lights::analytic::intersection::
                                                intersect_spot(
                                                    ray_origin,
                                                    ray_direction,
                                                    ray_t_min,
                                                    event_distance,
                                                    light_gpu_position(light),
                                                    light_gpu_radius(light),
                                                    sphere,
                                                    light_gpu_axis_x(light),
                                                    light_gpu_axis_y(light),
                                                    light_gpu_axis_z(light),
                                                    light_gpu_axis_scale(light),
                                                    light.spot,
                                                    normalize_power,
                                                    previous_mis_origin_normal,
                                                    had_transmission);
                                    }
                                    $else {
                                        candidate =
                                            lights::analytic::intersection::
                                                intersect_point(
                                                    ray_origin,
                                                    ray_direction,
                                                    ray_t_min,
                                                    event_distance,
                                                    light_gpu_position(light),
                                                    light_gpu_radius(light),
                                                    sphere,
                                                    light_gpu_axis_x(light),
                                                    light_gpu_axis_y(light),
                                                    light_gpu_axis_z(light),
                                                    light_gpu_axis_scale(light),
                                                    normalize_power,
                                                    previous_mis_origin_normal,
                                                    had_transmission);
                                    };
                                } else if (has_spot) {
                                    candidate =
                                        lights::analytic::intersection::
                                            intersect_spot(
                                                ray_origin,
                                                ray_direction,
                                                ray_t_min,
                                                event_distance,
                                                light_gpu_position(light),
                                                light_gpu_radius(light),
                                                sphere,
                                                light_gpu_axis_x(light),
                                                light_gpu_axis_y(light),
                                                light_gpu_axis_z(light),
                                                light_gpu_axis_scale(light),
                                                light.spot,
                                                normalize_power,
                                                previous_mis_origin_normal,
                                                had_transmission);
                                } else if (has_point) {
                                    candidate =
                                        lights::analytic::intersection::
                                            intersect_point(
                                                ray_origin,
                                                ray_direction,
                                                ray_t_min,
                                                event_distance,
                                                light_gpu_position(light),
                                                light_gpu_radius(light),
                                                sphere,
                                                light_gpu_axis_x(light),
                                                light_gpu_axis_y(light),
                                                light_gpu_axis_z(light),
                                                light_gpu_axis_scale(light),
                                                normalize_power,
                                                previous_mis_origin_normal,
                                                had_transmission);
                                }
                                $if(candidate.valid) {
                                    light_hit = true;
                                    event_distance = candidate.distance;
                                    max_t = max(event_distance, ray_t_min);
                                    light_hit_index = light_index;
                                    light_hit_position = candidate.position;
                                    light_hit_normal = candidate.normal;
                                    light_hit_uv = candidate.uv;
                                    light_hit_pdf = candidate.conditional_pdf;
                                    light_hit_evaluation_factor =
                                        candidate.evaluation_factor;
                                };
                            };
                            $if(eligible) {
                                auto emit_other = [&]() {
                                    if (has_area && has_point_or_spot) {
                                        $if(light.type ==
                                            static_cast<std::uint32_t>(
                                                LightType::area)) {
                                            emit_area();
                                        }
                                        $elif((light.type ==
                                               static_cast<std::uint32_t>(
                                                   LightType::point)) |
                                              (light.type ==
                                               static_cast<std::uint32_t>(
                                                   LightType::spot))) {
                                            emit_point_spot();
                                        };
                                    } else if (has_area) {
                                        emit_area();
                                    } else if (has_point_or_spot) {
                                        emit_point_spot();
                                    }
                                };
                                if ((type_mask & cylinder_light::bit) != 0u) {
                                    $if(light.type == cylinder_light::type) {
                                        const auto candidate = cylinder_light::intersect(
                                            light, ray_origin, ray_direction, ray_t_min, event_distance);
                                        $if(candidate.valid) {
                                            light_hit = true;
                                            event_distance = candidate.distance;
                                            max_t = max(event_distance, ray_t_min);
                                            light_hit_index = light_index;
                                            light_hit_position = candidate.position;
                                            light_hit_normal = candidate.normal;
                                            light_hit_uv = candidate.uv;
                                            light_hit_pdf = candidate.conditional_pdf;
                                            light_hit_evaluation_factor = candidate.evaluation_factor;
                                        };
                                    }
                                    $else { emit_other(); };
                                } else {
                                    emit_other();
                                }

                            };
                        };
                    };
                };
                if (use_light_bvh) {
                    const std::uint32_t bvh_max_depth =
                        scene->intersectable_light_bvh_max_depth > 24u
                            ? 24u
                            : (scene->intersectable_light_bvh_max_depth == 0u
                                   ? 1u
                                   : scene->intersectable_light_bvh_max_depth);
                    luisa::vector<UInt> bvh_stack;
                    bvh_stack.reserve(bvh_max_depth);
                    for (std::uint32_t i = 0u; i < bvh_max_depth; ++i) {
                        bvh_stack.emplace_back(UInt{0u});
                    }
                    // Safe reciprocals keep the slab test NaN-free for
                    // zero ray-direction components while preserving signs.
                    const Float3 bvh_dir_sign = select(
                        make_float3(-1.0f), make_float3(1.0f),
                        ray_direction >= make_float3(0.0f));
                    const Float3 bvh_inv_dir =
                        make_float3(1.0f) /
                        (bvh_dir_sign *
                         max(max(ray_direction, -ray_direction),
                             make_float3(1.0e-20f)));
                    const Float3 bvh_neg_origin_inv_dir =
                        -ray_origin * bvh_inv_dir;
                    UInt bvh_stack_size = 0u;
                    UInt bvh_entry = 0u;
                    Bool bvh_running = true;
                    const auto bvh_pop_or_finish = [&]() {
                        $if(bvh_stack_size > 0u) {
                            bvh_stack_size = bvh_stack_size - 1u;
                            bvh_entry = bvh_stack[0];
                            for (std::uint32_t i = 0u;
                                 i + 1u < bvh_max_depth; ++i) {
                                bvh_stack[i] = bvh_stack[i + 1u];
                            }
                        } $else {
                            bvh_running = false;
                        };
                    };
                    $while(bvh_running) {
                        $if((bvh_entry & 0x80000000u) != 0u) {
                            const auto first = bvh_entry & 0x0FFFFFFFu;
                            const auto cnt = (bvh_entry >> 28u) & 7u;
                            $for(bvh_leaf_index, cnt) {
                                test_light_at(first + bvh_leaf_index);
                            };
                            bvh_pop_or_finish();
                        } $else {
                            const UInt node_base = bvh_entry * 4u;
                            const luisa::compute::UInt4 c0_min_ref =
                                scene->intersectable_light_bvh_nodes->read(
                                    node_base + 0u);
                            const luisa::compute::UInt4 c0_max_cnt =
                                scene->intersectable_light_bvh_nodes->read(
                                    node_base + 1u);
                            const luisa::compute::UInt4 c1_min_ref =
                                scene->intersectable_light_bvh_nodes->read(
                                    node_base + 2u);
                            const luisa::compute::UInt4 c1_max_cnt =
                                scene->intersectable_light_bvh_nodes->read(
                                    node_base + 3u);
                            const auto ref0 = c0_min_ref.w;
                            const auto cnt0 = c0_max_cnt.w;
                            const auto ref1 = c1_min_ref.w;
                            const auto cnt1 = c1_max_cnt.w;
                            const auto bvh_slab_hit =
                                [&](const auto &bmin, const auto &bmax,
                                    Float &entry_t) -> Bool {
                                const auto t0 =
                                    bmin * bvh_inv_dir +
                                    bvh_neg_origin_inv_dir;
                                const auto t1 =
                                    bmax * bvh_inv_dir +
                                    bvh_neg_origin_inv_dir;
                                const auto lo = make_float3(min(t0.x, t1.x),
                                                            min(t0.y, t1.y),
                                                            min(t0.z, t1.z));
                                const auto hi = make_float3(max(t0.x, t1.x),
                                                            max(t0.y, t1.y),
                                                            max(t0.z, t1.z));
                                entry_t = max(
                                    max(lo.x, lo.y),
                                    max(lo.z, ray_t_min));
                                const auto tmax = min(
                                    min(hi.x, hi.y),
                                    min(hi.z, max_t));
                                return entry_t <= tmax;
                            };
                            Float tmin0 = 0.0f;
                            Float tmin1 = 0.0f;
                            const Bool hit0 = bvh_slab_hit(
                                make_float3(c0_min_ref.x.as<float>(),
                                            c0_min_ref.y.as<float>(),
                                            c0_min_ref.z.as<float>()),
                                make_float3(c0_max_cnt.x.as<float>(),
                                            c0_max_cnt.y.as<float>(),
                                            c0_max_cnt.z.as<float>()),
                                tmin0);
                            const Bool hit1 = bvh_slab_hit(
                                make_float3(c1_min_ref.x.as<float>(),
                                            c1_min_ref.y.as<float>(),
                                            c1_min_ref.z.as<float>()),
                                make_float3(c1_max_cnt.x.as<float>(),
                                            c1_max_cnt.y.as<float>(),
                                            c1_max_cnt.z.as<float>()),
                                tmin1);
                            $if(hit0 | hit1) {
                                const Bool swap_children =
                                    hit1 & (!hit0 | (tmin1 < tmin0));
                                const auto near_ref =
                                    select(ref0, ref1, swap_children);
                                const auto near_cnt =
                                    select(cnt0, cnt1, swap_children);
                                const auto far_ref =
                                    select(ref1, ref0, swap_children);
                                const auto far_cnt =
                                    select(cnt1, cnt0, swap_children);
                                const Bool far_hit =
                                    select(hit1, hit0, swap_children);
                                $if(far_hit) {
                                    const auto far_entry = select(
                                        far_ref,
                                        (far_cnt << 28u) | far_ref |
                                            0x80000000u,
                                        far_cnt != 0u);
                                    for (std::uint32_t i = bvh_max_depth;
                                         i-- > 1u;) {
                                        bvh_stack[i] = bvh_stack[i - 1u];
                                    }
                                    bvh_stack[0] = far_entry;
                                    bvh_stack_size = bvh_stack_size + 1u;
                                };
                                bvh_entry = select(
                                    near_ref,
                                    (near_cnt << 28u) | near_ref |
                                        0x80000000u,
                                    near_cnt != 0u);
                            } $else {
                                bvh_pop_or_finish();
                            };
                        };
                    };
                } else {
                    $for(compact_index, scene->intersectable_light_count) {
                        test_light_at(compact_index);
                    };
                }
            };
            $outline_when_with_name(outline_lights,
                                    "simd_intersect_analytic_lights") {
                if (need_loop_guard) {
                    $if(run_light_loop) {
                        run_loop();
                    };
                } else {
                    run_loop();
                }
            };
        }

        const auto surface =
            (!light_hit) &
            (!bounce.hit->miss());
        const auto background =
            (!light_hit) &
            bounce.hit->miss();
        Bool surface_may_emit = false;
        Bool surface_has_transparent_shadow = false;
        UInt surface_shader_id = 0u;
        Bool has_surface_shader_id = false;
        const bool use_native_shader_table =
            !_primitive_plan.empty() &&
            scene != nullptr &&
            scene->shader_runtime != nullptr &&
            scene->shader_runtime->geometry != nullptr &&
            scene->shader_runtime->kernel_shader_buffer.has_value();
        Bool surface_flags_loaded = false;
        const auto ensure_surface_flags = [&]() noexcept {
            $if(!surface_flags_loaded) {
                namespace abi = compiler::svm;
                const auto sflags =
                    (*scene->shader_runtime->kernel_shader_buffer)
                        ->read(surface_shader_id)
                        .flags.cast<std::uint32_t>();
                surface_may_emit =
                    (sflags & static_cast<std::uint32_t>(abi::SD_HAS_EMISSION)) != 0u;
                surface_has_transparent_shadow =
                    (sflags & static_cast<std::uint32_t>(
                                  abi::SD_HAS_TRANSPARENT_SHADOW)) != 0u;
                surface_flags_loaded = true;
            };
        };
        if (use_native_shader_table) {
            const auto &native = *scene->shader_runtime->geometry;
            $if(surface) {
                Var<InstanceGpu> instance =
                    scene->instance_buffer->read(bounce.hit->inst);
                const auto resolve_curve_shader = [&] {
                    Var<GeometryGpu> geometry =
                        scene->geometry_buffer->read(instance.geometry_index);
                    const auto segment =
                        scene->heap->buffer<CurveSegmentGpu>(geometry.bindless_base)
                            .read(bounce.hit->prim);
                    return native.curve_buffer
                        .read(geometry.cycles_primitive_offset +
                              curve_segment_curve_index(segment))
                        .shader_id.cast<std::uint32_t>();
                };
                const auto resolve_triangle_shader = [&] {
                    return indexed::shader(*scene,
                        instance.cycles_primitive_offset + bounce.hit->prim);
                };
                UInt raw_shader = 0u;
                if (_primitive_plan.mixed()) {
                    $if(bounce.hit->is_procedural()) {
                        raw_shader = resolve_curve_shader();
                    }
                    $else {
                        raw_shader = resolve_triangle_shader();
                    };
                } else if (_primitive_plan.curves) {
                    raw_shader = resolve_curve_shader();
                } else {
                    raw_shader = resolve_triangle_shader();
                }
                surface_shader_id =
                    raw_shader & shaders::identity::shader_mask;
                has_surface_shader_id = true;
            };
        } else if (!_primitive_plan.empty()) {
            const auto resolve_curve = [&] {
                const auto primitive =
                    _curves->emit(
                        scene,
                        bounce.hit->inst,
                        bounce.hit->prim);
                surface_may_emit =
                    primitive.may_emit;
                surface_has_transparent_shadow =
                    primitive.has_transparent_shadow;
            };
            const auto resolve_triangle = [&] {
                const auto primitive =
                    _triangles->emit(
                        scene,
                        bounce.hit->inst,
                        bounce.hit->prim);
                surface_may_emit =
                    primitive.may_emit;
                surface_has_transparent_shadow =
                    primitive.has_transparent_shadow;
            };
            $if(surface) {
                if (_primitive_plan.mixed()) {
                    $if(bounce.hit->is_procedural()) {
                        resolve_curve();
                    }
                    $else {
                        resolve_triangle();
                    };
                } else if (_primitive_plan.curves) {
                    resolve_curve();
                } else {
                    resolve_triangle();
                }
            };
        }
        Bool inside_volume = false;
        if (config.volume_state) {
            inside_volume = !sample.volume.stack->empty();
        }
        Bool terminated = false;
        if (_ambient_occlusion_bounce_approximation) {
            const auto ambient_occlusion_bounce =
                integrators::transport::state::ambient_occlusion_bounce(
                    path_depth,
                    sample.transmission_depth,
                    sample.glossy_depth,
                    parameters.ambient_occlusion_bounces);
            if (use_native_shader_table) {
                $if(ambient_occlusion_bounce & surface) {
                    ensure_surface_flags();
                };
            }
            const auto ambient_occlusion_decision =
                integrators::transport::state::decide_ambient_occlusion_continuation(
                    ambient_occlusion_bounce,
                    surface,
                    surface_may_emit | surface_has_transparent_shadow,
                    inside_volume);
            path_flags |= ambient_occlusion_decision.deferred_flags;
            terminated =
                ambient_occlusion_decision.terminate_immediately;
        }
        // This is Cycles' integrator_intersect_terminate transfer. A surface
        // needs the decision even in vacuum; a lamp or background endpoint
        // needs it only while an active volume segment still contributes.
        $if((surface | inside_volume) & !terminated) {
            continuation_probability =
                integrators::transport::state::continuation_probability(
                    path_flags,
                    path_depth,
                    transparent_depth,
                    parameters.min_bounces,
                    parameters.transparent_min_bounces,
                    throughput,
                    sample.spectral_secondary_terminated(),
                    config.spectrum.get());
            Float terminate_sample = 0.0f;
            $if((continuation_probability != 1.0f) &
                (continuation_probability != 0.0f)) {
                terminate_sample = sample.continuation_terminate_sample();
            };
            if (use_native_shader_table) {
                const auto rr_failed =
                    (continuation_probability != 1.0f) &
                    ((continuation_probability == 0.0f) |
                     (terminate_sample >= continuation_probability));
                $if(surface & rr_failed) {
                    ensure_surface_flags();
                };
            }
            const auto decision =
                integrators::transport::state::decide_closest_continuation(
                    continuation_probability,
                    terminate_sample,
                    surface_may_emit,
                    inside_volume);
            path_flags |= decision.deferred_flags;
            terminated = decision.terminate_immediately;
        };
        return {
            bounce,
            std::move(light_hit),
            std::move(surface),
            std::move(background),
            std::move(event_distance),
            std::move(light_hit_index),
            std::move(light_hit_position),
            std::move(light_hit_normal),
            std::move(light_hit_uv),
            std::move(light_hit_pdf),
            std::move(
                light_hit_evaluation_factor),
            std::move(terminated),
            std::move(surface_may_emit),
            std::move(surface_shader_id),
            std::move(has_surface_shader_id)};
    }
};

}// namespace

std::unique_ptr<ClosestEventStage>
make_closest_event_stage(
    bool analytic_light_endpoints,
    ScenePrimitiveStagePlan primitive_plan,
    bool ambient_occlusion_bounce_approximation) {
    return std::make_unique<
        ClosestEventStageImpl>(
        analytic_light_endpoints,
        primitive_plan,
        ambient_occlusion_bounce_approximation);
}

}// namespace psycles::render::detail
