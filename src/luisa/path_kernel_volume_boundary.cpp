#include "path_kernel_volume_boundary.h"

#include "../render/shaders/context/shader_identity.h"
#include "detail/path_kernel_contexts.h"

#include <psycles/luisa/surface_ray.h>

#include <algorithm>
#include <limits>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

class TriangleVolumeBoundaryComponentImpl final
    : public TriangleVolumeBoundaryComponent {

  private:
    std::shared_ptr<const TrianglePrimitiveComponent>
        _primitive;

  public:
    explicit TriangleVolumeBoundaryComponentImpl(
        std::shared_ptr<
            const TrianglePrimitiveComponent>
            primitive) noexcept
        : _primitive{std::move(primitive)} {}

    Bool has_volume(
        const std::shared_ptr<LuisaSceneData> &scene,
        Expr<std::uint32_t> instance_id,
        Expr<std::uint32_t> primitive_id)
        const noexcept override {
        return _primitive
            ->emit(
                scene,
                instance_id,
                primitive_id)
            .has_volume;
    }

    TriangleVolumeBoundary resolve(
        const std::shared_ptr<LuisaSceneData> &scene,
        Expr<std::uint32_t> instance_id,
        Expr<std::uint32_t> primitive_id,
        Expr<luisa::float3> ray_direction)
        const noexcept override {
        auto primitive = _primitive->emit(
            scene,
            instance_id,
            primitive_id);
        const auto positions =
            scene->heap->buffer<luisa::float3>(
                primitive.geometry.bindless_base +
                1u);
        const auto p0 =
            positions.read(primitive.triangle.i0);
        const auto p1 =
            positions.read(primitive.triangle.i1);
        const auto p2 =
            positions.read(primitive.triangle.i2);
        const auto object_geometric_normal =
            normalize(
                cross(
                    p1 - p0,
                    p2 - p0));
        const auto normal_to_world =
            instance_normal_to_world(
                scene,
                instance_id,
                primitive.instance);
        Float3 geometric_normal =
            normalize(
                (normal_to_world *
                 make_float4(
                     object_geometric_normal,
                     0.0f))
                    .xyz());
        Bool back_facing =
            dot(
                geometric_normal,
                -ray_direction) < 0.0f;
        return {
            .primitive =
                std::move(primitive),
            .geometric_normal =
                std::move(geometric_normal),
            .back_facing =
                std::move(back_facing)};
    }
};

// Visit the closest eligible crossing of each closed instance. Keeping
// the ray fixed matters when different objects share a face. Each word
// covers a group of local TLAS indices, not a scene-wide instance cap.
template<typename Visitor>
void visit_volume_instances(const std::shared_ptr<LuisaSceneData> &scene,
                            const TriangleVolumeBoundaryComponent &boundary,
                            const Var<luisa::compute::Ray> &probe,
                            Expr<std::uint32_t> visibility,
                            const Visitor &visit,
                            const Float *at = nullptr,
                            const UInt *skip = nullptr) noexcept {
    const auto &accel = *scene->volume_boundary_accel;
    const auto groups = static_cast<unsigned>((accel.size() + 31u) / 32u);
    UInt group = 0u;
    UInt seen = 0u;
    $while(group < groups) {
        const auto hit = accel->traverse(probe, {.visibility_mask = visibility})
            .on_surface_candidate([&](luisa::compute::SurfaceCandidate &candidate) noexcept {
                const auto h = candidate.hit();
                const auto index = h->inst;
                Bool accept = ((index >> 5u) == group) &
                              ((seen & (UInt{1u} << (index & 31u))) == 0u);
                if (at) {
                    const auto t = h->committed_ray_t;
                    accept &= (t >= *at) & (t <= surface_ray::intersection_t_offset(*at));
                }
                if (skip || !scene->all_volume_boundary_primitives_have_volume) {
                    const auto primary = accel->instance_user_id(index);
                    if (skip) { accept &= (primary != *skip); }
                    if (!scene->all_volume_boundary_primitives_have_volume) {
                        accept &= boundary.has_volume(scene, primary, h->prim);
                    }
                }
                $if(accept) { candidate.commit(); };
            }).trace();
        $if(hit->miss()) {
            group += 1u;
            seen = 0u;
        }
        $else {
            seen |= UInt{1u} << (hit->inst & 31u);
            visit(boundary.resolve(scene, accel->instance_user_id(hit->inst),
                                   hit->prim, probe->direction()));
        };
    };
}

class CameraVolumeStackComponentImpl final
    : public CameraVolumeStackComponent {

  private:
    std::shared_ptr<
        const TriangleVolumeBoundaryComponent>
        _boundary;

    void _initialize_background(
        const std::shared_ptr<LuisaSceneData> &scene,
        VolumeStack &stack) const noexcept {
        if (!scene->world_surface) {
            return;
        }
        const auto &binding =
            *scene->world_surface;
        const auto has_volume =
            (binding.flags &
             material_flag_has_volume) != 0u;
        const auto has_object_identity =
            scene->cycles_background_object_index !=
            cycles_shader_identity::invalid_index;
        const auto base_shader =
            binding.cycles_shader_index !=
                    cycles_shader_identity::
                        invalid_index
                ? binding.cycles_shader_index
                : binding.material_identity;
        const auto has_shader_identity =
            base_shader !=
            cycles_shader_identity::invalid_index;
        if (!has_volume ||
            !has_object_identity ||
            !has_shader_identity) {
            return;
        }
        stack.initialize_background(
            VolumeStackEntry{
                .object =
                    scene
                        ->cycles_background_object_index,
                .shader =
                    cycles_shader_identity::surface(
                        base_shader,
                        false),
                .surface_tag =
                    binding.surface_tag,
                .parameter_block =
                    binding.parameter_block,
                .instance_id =
                    invalid_volume_identity,
                .sample_method =
                    static_cast<std::uint32_t>(
                        binding.volume_sampling),
                .valid = true},
            true);
    }

  public:
    explicit CameraVolumeStackComponentImpl(
        std::shared_ptr<
            const TriangleVolumeBoundaryComponent>
            boundary) noexcept
        : _boundary{std::move(boundary)} {}

    void initialize_background(
        const std::shared_ptr<LuisaSceneData> &scene,
        VolumeStack &stack) const noexcept override {
        _initialize_background(scene, stack);
    }

    CameraVolumeStackInitialization
    initialize(
        const std::shared_ptr<LuisaSceneData> &scene,
        Expr<luisa::float3> camera_origin,
        Expr<std::uint32_t> visibility,
        VolumeStack &stack) const noexcept override {
        stack.clear();
        _initialize_background(
            scene, stack);
        if (scene->volume_metadata.outgoing_medium) {
            // Explicit interfaces inherit the camera's declared medium.
            // A reverse-side hit along an arbitrary probe says nothing
            // about the camera's initial medium in an open scene.
            return {.intersection_count = 0u, .enclosed_count = 0u};
        }
        VolumeStackCameraInitializer initializer{
            stack};
        UInt intersection_count = 0u;
        UInt source_instance =
            surface_ray::invalid_primitive;
        UInt source_primitive =
            surface_ray::invalid_primitive;
        Bool active = true;
        Var<luisa::compute::Ray> probe =
            make_ray(
                camera_origin,
                make_float3(
                    camera_volume_probe_direction),
                0.0f,
                std::numeric_limits<float>::
                    max());
        if (scene->volume_boundary_accel) {
            visit_volume_instances(
                scene, *_boundary, probe, visibility,
                [&](const TriangleVolumeBoundary &b) noexcept {
                    initializer.observe(b.primitive.volume_stack_entry(),
                                        b.back_facing, b.primitive.has_volume);
                    intersection_count += 1u;
                });
            return {.intersection_count = std::move(intersection_count),
                    .enclosed_count = initializer.enclosed_count()};
        }
        $while(
            active &
            initializer.can_continue(
                intersection_count)) {
            const auto hit = scene->accel
                    ->traverse(
                        probe,
                        {.visibility_mask =
                             visibility})
                    .on_surface_candidate(
                        [&](auto &candidate) noexcept {
                            const auto candidate_hit =
                                candidate.hit();
                            const auto distinct =
                                !surface_ray::
                                    same_primitive(
                                        candidate_hit
                                            ->inst,
                                        candidate_hit
                                            ->prim,
                                        source_instance,
                                        source_primitive);
                            const auto has_volume =
                                _boundary
                                    ->has_volume(
                                        scene,
                                        candidate_hit
                                            ->inst,
                                        candidate_hit
                                            ->prim);
                            $if(
                                distinct &
                                has_volume) {
                                candidate.commit();
                            };
                        })
                    .on_procedural_candidate(
                        [](auto &) noexcept {})
                    .trace();
            $if(hit->miss()) {
                active = false;
            }
            $else {
                const auto resolved_inst = hit->inst;
                auto boundary =
                    _boundary->resolve(
                        scene,
                        resolved_inst,
                        hit->prim,
                        probe->direction());
                initializer.observe(
                    boundary.primitive
                        .volume_stack_entry(),
                    boundary.back_facing,
                    boundary.primitive
                        .has_volume);
                source_instance =
                    hit->inst;
                source_primitive =
                    hit->prim;
                probe = make_ray(
                    probe->origin(),
                    probe->direction(),
                    surface_ray::
                        intersection_t_offset(
                            max(probe->t_min(),
                                hit->committed_ray_t)),
                    probe->t_max());
                intersection_count += 1u;
            };
        };
        return {
            .intersection_count =
                std::move(intersection_count),
            .enclosed_count =
                initializer.enclosed_count()};
    }
};

}// namespace

void assign_outgoing_medium(
    VolumeStack &stack, const SurfaceGeometryContext &surface,
    Expr<luisa::float3> direction) noexcept {
    // geometric_normal is face-forwarded to the incident ray. Undo that
    // flip for the medium test. Grazing directions choose the negative side.
    const auto c = dot(surface.geometric_normal, direction);
    const auto into_medium = select(c <= 0.0f, c >= 0.0f, surface.point.back_facing);
    stack.assign_medium(surface.volume_stack_entry, surface.surface_has_volume, into_medium);
}

void cross_coincident_volume_boundaries(
    const std::shared_ptr<LuisaSceneData> &scene, VolumeStack &stack,
    const Var<luisa::compute::Ray> &ray, Expr<std::uint32_t> visibility,
    UInt primary, Float distance) noexcept {
    // With an explicit medium interface only the committed interaction
    // chooses a medium, even when multiple faces have the same hit distance.
    if (scene->volume_metadata.outgoing_medium) { return; }
    // The committed event is already accounted for. A continuation
    // advances t_min by one ULP. The lower bound of a traversal may
    // be exclusive. Process the complete range a continuation can skip,
    // including an event exactly at the new minimum. A repeated enter or
    // exit is idempotent. Do not use a scene-scale epsilon.
    if (!scene->volume_boundary_accel || scene->volume_boundary_accel->size() < 2u) { return; }
    const auto &objects = scene->volume_metadata.objects;
    if (std::none_of(objects.begin(), objects.end(), [](const auto &v) {
            return v.intersects_volume;
        })) { return; }
    const auto boundary = make_triangle_volume_boundary_component();
    // Reuse the ray interval that produced the primary hit. Clipping
    // t_max tightly to the hit can discard a transformed instance in
    // the BVH box test. Only the candidate's distance decides membership.
    visit_volume_instances(
        scene, *boundary, ray, visibility,
        [&](const TriangleVolumeBoundary &b) noexcept {
            stack.cross_boundary(b.primitive.volume_stack_entry(), b.back_facing,
                                 b.primitive.has_volume, true);
        }, &distance, &primary);
}

std::shared_ptr<const TriangleVolumeBoundaryComponent>
make_triangle_volume_boundary_component(
    std::shared_ptr<const TrianglePrimitiveComponent>
        primitive) {
    if (!primitive) {
        primitive =
            make_triangle_primitive_component();
    }
    return std::make_shared<
        TriangleVolumeBoundaryComponentImpl>(
        std::move(primitive));
}

std::shared_ptr<const CameraVolumeStackComponent>
make_camera_volume_stack_component() {
    return std::make_shared<
        CameraVolumeStackComponentImpl>(
        make_triangle_volume_boundary_component());
}

}// namespace psycles::luisa_backend::detail
