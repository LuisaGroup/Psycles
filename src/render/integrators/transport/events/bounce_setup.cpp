#include "../../../schedule/builder.h"
#include "../traversal/scene.h"

#include <psycles/render/integrators/transport/surface/ray.h>

#include <utility>

namespace psycles::render::detail {
namespace {

class PathBounceSetupStageImpl final
    : public PathBounceSetupStage {

  private:
    std::shared_ptr<const SceneTraversalComponent> _traversal;
    bool _has_subsurface;
    bool _ambient_occlusion_bounce_approximation;

  public:
    explicit PathBounceSetupStageImpl(
        SceneTraversalStagePlan plan,
        bool has_subsurface,
        bool ambient_occlusion_bounce_approximation)
        : _traversal{
              make_scene_traversal_component(
                  plan)},
          _has_subsurface{has_subsurface},
          _ambient_occlusion_bounce_approximation{
              ambient_occlusion_bounce_approximation} {}

    PathBounceContext
    emit(PathSampleContext &sample,
         const UInt &path_step,
         const std::function<void()> &before_closest_trace = {}) const noexcept override {
        auto &invocation = sample.invocation;
        const auto &config = invocation.config;
        const auto &scene = config.scene;
        auto &continuation_probability =
            sample.continuation_probability;
        auto &ray = sample.ray;
        auto &ray_source_object =
            sample.ray_source_object;
        auto &ray_source_primitive =
            sample.ray_source_primitive;
        auto &pending_subsurface_exit =
            sample.pending_subsurface_exit;
        auto &pending_subsurface_hit =
            sample.pending_subsurface_hit;
        continuation_probability = 1.0f;
        // `has_subsurface` is proved over all reachable material graphs and
        // their bound parameters while constructing the immutable scene. If
        // false, no scatter can produce a BSSRDF exit, so the pending state is
        // inductively false and recording its state machine would only widen
        // every coroutine transition.
        Bool subsurface_exit = false;
        subsurface_exit.set_name(
            "path_bounce_subsurface_exit");
        Var<luisa::compute::CommittedHit> hit;
        hit.set_name("path_bounce_hit");
        std::optional<Float> effective_tmax;
        if (scene && scene->ooc_instance_partition_cache) {
            effective_tmax.emplace(0.0f);
        }
        const auto run_trace = [&]() noexcept {
            // Emit the coroutine `intersect_closest` cut inside the same
            // non-subsurface branch as `_traversal->closest`, so traversal is
            // strictly dominated by the suspend and never leaks ray-tracing
            // (OptiX) requirements into non-tracing continuations such as
            // `shade_surface` buckets or `raygen`.
            if (before_closest_trace) {
                before_closest_trace();
            }
            // Project the retained path flags here to avoid carrying a second
            // visibility mask across the closest-hit suspension.
            const auto ray_visibility = sample.traversal_ray_visibility();
            if (effective_tmax.has_value()) {
                *effective_tmax = ray->t_max();
            }
            if (_ambient_occlusion_bounce_approximation) {
                const auto &parameters = invocation.parameters;
                const auto ambient_occlusion_bounce =
                    integrators::transport::state::ambient_occlusion_bounce(
                        sample.path_depth,
                        sample.transmission_depth,
                        sample.glossy_depth,
                        parameters.ambient_occlusion_bounces);
                Float ambient_occlusion_distance =
                    parameters.ambient_occlusion_distance;
                const auto has_object_distance =
                    (parameters.ambient_occlusion_object_distance_count != 0u) &
                    (ray_source_object != surface_ray::invalid_primitive) &
                    (ray_source_object <
                     parameters.ambient_occlusion_object_distance_count);
                $if(ambient_occlusion_bounce & has_object_distance) {
                    const Expr<Buffer<float>> object_distances{
                        scene->ambient_occlusion_object_distance_buffer};
                    const auto object_distance =
                        object_distances->read(ray_source_object);
                    ambient_occlusion_distance = select(
                        ambient_occlusion_distance,
                        object_distance,
                        object_distance != 0.0f);
                };
                Var<luisa::compute::Ray> traversal_ray = make_ray(
                    ray->origin(), ray->direction(), ray->t_min(), ray->t_max());
                $if(ambient_occlusion_bounce) {
                    traversal_ray->set_t_max(ambient_occlusion_distance);
                    if (effective_tmax.has_value()) {
                        *effective_tmax = ambient_occlusion_distance;
                    }
                };
                hit = _traversal->closest(
                    scene, traversal_ray, ray_visibility,
                    {.object = ray_source_object,
                     .primitive = ray_source_primitive},
                    static_cast<bool>(sample.ooc_wait_resident));
            } else {
                // Match Cycles' RaySelfPrimitives contract: the previous
                // committed primitive is rejected by identity during
                // traversal. This remains independent of the geometric
                // origin offset.
                hit = _traversal->closest(
                    scene, ray, ray_visibility,
                    {.object = ray_source_object,
                     .primitive = ray_source_primitive},
                    static_cast<bool>(sample.ooc_wait_resident));
            }
        };
        if (_has_subsurface) {
            subsurface_exit = pending_subsurface_exit;
            $if(subsurface_exit) {
                // The local BSSRDF traversal has already selected the
                // exact intersection. Preserve it directly, as Cycles
                // does between INTERSECT_SUBSURFACE and SHADE_SURFACE.
                hit = pending_subsurface_hit.materialize_surface();
                pending_subsurface_exit = false;
            }
            $else {
                run_trace();
            };
        } else {
            run_trace();
        }

        return {
            .sample = sample,
            .path_step = path_step,
            .random_state = nullptr,
            .hit = std::move(hit),
            .subsurface_exit = std::move(subsurface_exit),
            .effective_tmax = std::move(effective_tmax)};
    }
};

}// namespace

std::unique_ptr<PathBounceSetupStage>
make_path_bounce_setup_stage(
    SceneTraversalStagePlan plan,
    bool has_subsurface,
    bool ambient_occlusion_bounce_approximation) {
    return std::make_unique<
        PathBounceSetupStageImpl>(
            plan,
            has_subsurface,
            ambient_occlusion_bounce_approximation);
}

}// namespace psycles::render::detail
