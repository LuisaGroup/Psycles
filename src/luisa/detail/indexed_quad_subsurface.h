#pragma once

#include "indexed_quad_traversal.h"

namespace psycles::luisa_backend::detail::indexed {

// Local transport ignores the main ray visibility mask. Use the same compact
// object id and mask as the dense local TLAS. Both kinds of BLAS produce local
// triangle numbers and the same barycentric convention for the two estimators.
template<typename Visit>
inline void visit_subsurface(const LuisaSceneData &scene, const Var<luisa::compute::Ray> &ray,
                             Expr<luisa::uint> primary, Expr<luisa::uint> source_object,
                             Visit &&visit) noexcept {
    const auto &accel = *scene.subsurface_accel;
    const bool direct = scene.primary_to_subsurface_local_buffer.has_value() &&
                        scene.traversal_object_instance_buffer.has_value();
    UInt local = ~0u;
    UInt mask = ~0u;
    if (direct) {
        $if(primary < static_cast<luisa::uint>(scene.primary_to_subsurface_local_host.size())) {
            local = (*scene.primary_to_subsurface_local_buffer)->read(primary);
        };
        mask = 1u << (local & 7u);
    }
    const auto match = [&](Expr<luisa::uint> instance, auto &&accept) {
        if (direct) {
            $if(instance == local) { accept(primary); };
        } else {
            const auto id = accel->instance_user_id(instance);
            const auto record = scene.instance_buffer->read(id);
            const auto obj = select(id, record.cycles_object_index, record.cycles_object_index != ~0u);
            $if(obj == source_object) { accept(id); };
        }
    };
    const auto surface = [&](auto &candidate) noexcept {
        const auto hit = candidate.hit();
        match(hit->inst, [&](Expr<luisa::uint> id) {
            visit(id, hit->inst, hit->prim, hit->committed_ray_t, hit->bary);
        });
    };
    const auto procedural = [&](auto &candidate) noexcept {
        const auto hit = candidate.hit();
        match(hit->inst, [&](Expr<luisa::uint> id) {
            const auto base = scene.instance_buffer->read(id).cycles_primitive_offset;
            visit_block(scene, candidate.object_ray(), base, hit->prim,
                        [&](Expr<luisa::uint> tri, Expr<float> t, Expr<luisa::float2> bary, Bool &) {
                            visit(id, hit->inst, tri, t, bary);
                        });
        });
    };
    static_cast<void>(accel->traverse(ray, {.visibility_mask = mask})
        .on_surface_candidate(surface)
        .on_procedural_candidate(procedural)
        .trace());
}

} // namespace psycles::luisa_backend::detail::indexed
