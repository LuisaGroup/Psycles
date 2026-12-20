#pragma once

#include "indexed_quad_traversal.h"

namespace psycles::luisa_backend::detail::indexed {

template<typename Accept, typename OnSurface, typename OnProcedural>
inline void traverse_subsurface_impl(const LuisaSceneData &scene, const Var<luisa::compute::Ray> &ray,
                                     Expr<luisa::uint> primary, Expr<luisa::uint> source_object,
                                     OnSurface &&on_surface, OnProcedural &&on_procedural,
                                     Accept &&) noexcept {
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
        on_surface(candidate, match);
    };
    const auto procedural = [&](auto &candidate) noexcept {
        on_procedural(candidate, match);
    };
    static_cast<void>(accel->traverse(ray, {.visibility_mask = mask})
        .on_surface_candidate(surface)
        .on_procedural_candidate(procedural)
        .trace());
}

// Local transport ignores the main ray visibility mask. Use the same compact
// object id and mask as the dense local TLAS. Both kinds of BLAS produce local
// triangle numbers and the same barycentric convention for the two estimators.
template<typename Visit>
inline void visit_subsurface(const LuisaSceneData &scene, const Var<luisa::compute::Ray> &ray,
                             Expr<luisa::uint> primary, Expr<luisa::uint> source_object,
                             Visit &&visit) noexcept {
    const auto on_surface = [&](auto &candidate, auto &&match) noexcept {
        const auto hit = candidate.hit();
        match(hit->inst, [&](Expr<luisa::uint> id) {
            visit(id, hit->inst, hit->prim, hit->committed_ray_t, hit->bary);
        });
    };
    const auto on_procedural = [&](auto &candidate, auto &&match) noexcept {
        const auto hit = candidate.hit();
        match(hit->inst, [&](Expr<luisa::uint> id) {
            const auto base = scene.instance_buffer->read(id).cycles_primitive_offset;
            visit_block(scene, candidate.object_ray(), base, hit->prim,
                        [&](Expr<luisa::uint> tri, Expr<float> t, Expr<luisa::float2> bary, Bool &) {
                            visit(id, hit->inst, tri, t, bary);
                        });
        });
    };
    traverse_subsurface_impl(scene, ray, primary, source_object, on_surface, on_procedural, 0);
}

// Random-walk subsurface tracing needs only the closest accepted surface/procedural
// intersection and must commit candidates so hardware BVH traversal prunes distant nodes.
template<typename Filter>
inline void trace_closest_subsurface(const LuisaSceneData &scene, const Var<luisa::compute::Ray> &ray,
                                     Expr<luisa::uint> primary, Expr<luisa::uint> source_object,
                                     Var<luisa::compute::CommittedHit> &out_hit,
                                     UInt &out_primary, Filter &&accept_hit) noexcept {
    out_hit->hit_type = static_cast<std::uint32_t>(luisa::compute::HitType::Miss);
    out_hit->committed_ray_t = ray->t_max();
    Float best_t = ray->t_max();
    const auto on_surface = [&](auto &candidate, auto &&match) noexcept {
        const auto hit = candidate.hit();
        match(hit->inst, [&](Expr<luisa::uint> id) {
            $if(accept_hit(id, hit->prim) & (hit->committed_ray_t < best_t)) {
                best_t = hit->committed_ray_t;
                out_hit->inst = hit->inst;
                out_hit->prim = hit->prim;
                out_hit->bary = hit->bary;
                out_hit->hit_type = static_cast<std::uint32_t>(luisa::compute::HitType::Surface);
                out_hit->committed_ray_t = hit->committed_ray_t;
                out_primary = id;
                candidate.commit();
            };
        });
    };
    const auto on_procedural = [&](auto &candidate, auto &&match) noexcept {
        const auto hit = candidate.hit();
        match(hit->inst, [&](Expr<luisa::uint> id) {
            const auto base = scene.instance_buffer->read(id).cycles_primitive_offset;
            Bool block_found = false;
            visit_block(scene, candidate.object_ray(), base, hit->prim,
                        [&](Expr<luisa::uint> tri, Expr<float> t, Expr<luisa::float2> bary, Bool &) {
                            $if(accept_hit(id, tri) & (t < best_t)) {
                                best_t = t;
                                out_hit->inst = hit->inst;
                                out_hit->prim = tri;
                                out_hit->bary = bary;
                                out_hit->hit_type = static_cast<std::uint32_t>(luisa::compute::HitType::Surface);
                                out_hit->committed_ray_t = t;
                                out_primary = id;
                                block_found = true;
                            };
                        },
                        &best_t);
            $if(block_found) {
                candidate.commit(best_t);
            };
        });
    };
    traverse_subsurface_impl(scene, ray, primary, source_object, on_surface, on_procedural, 0);
}

} // namespace psycles::luisa_backend::detail::indexed
