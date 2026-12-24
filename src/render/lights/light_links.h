#pragma once
#include "../schedule/session_internal.h"
#include <psycles/render/transport/path_state.h>

namespace psycles::luisa_backend::detail {

// Keep the object space of the emitting endpoint distinct from the source
// placement IDs used for self-intersection. Both columns and rows are indexed
// by the canonical Cycles object ID, with a sentinel for primary rays.
[[nodiscard]] inline UInt light_link_column(
    const LuisaSceneData &scene, Expr<luisa::uint> emitter) noexcept {
    const auto count = scene.light_link_object_count;
    return (*scene.light_link_table)->read(count + 1u + min(emitter, count));
}

[[nodiscard]] inline Bool uses_linked_shadows(
    const LuisaSceneData &scene, Expr<luisa::uint> emitter) noexcept {
    return (light_link_column(scene, emitter) & 0x80000000u) != 0u;
}

[[nodiscard]] inline Bool excludes_light_path(
    const LuisaSceneData &scene, Expr<luisa::uint> emitter,
    Expr<luisa::uint> object, bool shadow) noexcept {
    const auto col = light_link_column(scene, emitter) & 0x7fffffffu;
    const auto base = (*scene.light_link_table)->read(min(object, scene.light_link_object_count));
    const auto word = (*scene.light_link_table)->read(base + (col >> 4u));
    return ((word >> ((col & 15u) * 2u)) & (shadow ? 2u : 1u)) != 0u;
}

[[nodiscard]] inline Bool excluded_shadow_instance(
    const LuisaSceneData &scene, Expr<luisa::uint> emitter,
    Expr<luisa::uint> instance) noexcept {
    const auto object = scene.traversal_instance_buffer->read(instance).cycles_object_index;
    return excludes_light_path(scene, emitter, object, true);
}

[[nodiscard]] inline Float2 light_contribution_weights(
    const LuisaSceneData &scene, Expr<luisa::uint> emitter) noexcept {
    return (*scene.light_contributions)->read(min(emitter, scene.light_link_object_count));
}

// Match the lobe factors used at direct light sampling. Do not tint
// primary or transmitted views of the emitter by the reflection control.
[[nodiscard]] inline Float forward_light_contribution(
    const LuisaSceneData &scene, Expr<luisa::uint> emitter,
    Expr<luisa::uint> visibility, Expr<luisa::uint> flags) noexcept {
    namespace path = cycles_path_state;
    const auto w = light_contribution_weights(scene, emitter);
    Float factor = 1.f;
    $if((visibility & path::visibility_diffuse) != 0u) { factor = w.x; }
    $elif(((visibility & path::visibility_glossy) != 0u) &
          ((flags & path::flag_reflect) != 0u)) { factor = w.y; };
    return factor;
}

} // namespace psycles::luisa_backend::detail
