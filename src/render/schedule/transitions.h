#pragma once

namespace psycles::render::detail::path_transition {

// Semantic queue identities for host/JIT coroutine construction. Keeping
// these names in one place makes scheduler policy refer to the exact cuts
// emitted by PathKernelPipeline without introducing a device-side enum.
inline constexpr char path_bounce[] = "path_bounce";
inline constexpr char residency_entry[] = "residency_entry";
inline constexpr char photon_segment[] = "photon_segment";
inline constexpr char photon_volume_connection[] = "photon_volume_connection";
inline constexpr char intersect_closest[] = "intersect_closest";
inline constexpr char intersect_camera_subpath[] = "intersect_camera_subpath";
inline constexpr char intersect_light_subpath[] = "intersect_light_subpath";
inline constexpr char intersect_proposal_camera[] = "intersect_proposal_camera";
inline constexpr char intersect_proposal_light[] = "intersect_proposal_light";
inline constexpr char veach_lens_ray[] = "veach_lens_ray";
inline constexpr char veach_lens_connect[] = "veach_lens_connect";
inline constexpr char veach_lens_eval[] = "veach_lens_eval";
inline constexpr char veach_caustic_ray[] = "veach_caustic_ray";
inline constexpr char veach_caustic_connect[] = "veach_caustic_connect";
inline constexpr char veach_caustic_eval[] = "veach_caustic_eval";
inline constexpr char veach_multichain_ray[] = "veach_multichain_ray";
inline constexpr char veach_multichain_connect[] = "veach_multichain_connect";
inline constexpr char veach_multichain_eval[] = "veach_multichain_eval";
inline constexpr char veach_manifold_ray[] = "veach_manifold_ray";
inline constexpr char veach_manifold_forward[] = "veach_manifold_forward";
inline constexpr char veach_manifold_connect[] = "veach_manifold_connect";
inline constexpr char veach_manifold_reverse[] = "veach_manifold_reverse";
inline constexpr char veach_manifold_unchanged[] = "veach_manifold_unchanged";
inline constexpr char veach_manifold_eval[] = "veach_manifold_eval";
inline constexpr char veach_manifold_jacobian[] = "veach_manifold_jacobian";
inline constexpr char veach_proposal_connect[] = "veach_proposal_connect";
inline constexpr char veach_proposal_density[] = "veach_proposal_density";
inline constexpr char gdpt_base_subsurface[] = "gdpt_base_subsurface";
inline constexpr char gdpt_base_shadow[] = "gdpt_base_shadow";
inline constexpr char gdpt_base_closest[] = "gdpt_base_closest";
inline constexpr char gdpt_shift_subsurface[] = "gdpt_shift_subsurface";
inline constexpr char gdpt_shift_shadow[] = "gdpt_shift_shadow";
inline constexpr char gdpt_reconnect_visibility[] = "gdpt_reconnect_visibility";
inline constexpr char gdpt_reconnect_surface[] = "gdpt_reconnect_surface";
inline constexpr char gdpt_shift_closest[] = "gdpt_shift_closest";
inline constexpr char intersect_bsdf[] = "intersect_bsdf";
inline constexpr char intersect_partitions[] = "intersect_partitions";
inline constexpr char shade_volume[] = "shade_volume";
inline constexpr char shade_light_forward[] = "shade_light_forward";
inline constexpr char shade_background[] = "shade_background";
inline constexpr char surface_shading[] = "surface_shading";
inline constexpr unsigned max_surface_buckets = 8u;
inline constexpr char shade_surface[] = "shade_surface";
inline constexpr char shade_surface_1[] = "shade_surface_1";
inline constexpr char shade_surface_2[] = "shade_surface_2";
inline constexpr char shade_surface_3[] = "shade_surface_3";
inline constexpr char shade_surface_4[] = "shade_surface_4";
inline constexpr char shade_surface_5[] = "shade_surface_5";
inline constexpr char shade_surface_6[] = "shade_surface_6";
inline constexpr char shade_surface_7[] = "shade_surface_7";
inline constexpr char shade_surface_post[] = "shade_surface_post";

[[nodiscard]] constexpr const char *shade_surface_bucket_name(
    unsigned bucket_index) noexcept {
    switch (bucket_index) {
        case 0u: return shade_surface;
        case 1u: return shade_surface_1;
        case 2u: return shade_surface_2;
        case 3u: return shade_surface_3;
        case 4u: return shade_surface_4;
        case 5u: return shade_surface_5;
        case 6u: return shade_surface_6;
        case 7u: return shade_surface_7;
        default: return shade_surface;
    }
}
// Cycles-compatible side shadow-path state machine. SHADE_SURFACE forks one
// prepared shadow state into SHADE_LIGHT_NEE (only for non-constant
// emitters) or directly into INTERSECT_SHADOW. SHADE_SHADOW may loop back to
// INTERSECT_SHADOW for further transparent hits.
inline constexpr char shade_light_nee[] = "shade_light_nee";
inline constexpr char intersect_shadow[] = "intersect_shadow";
inline constexpr char shade_shadow[] = "shade_shadow";
inline constexpr char intersect_subsurface[] = "intersect_subsurface";
inline constexpr char texture_cache[] = "texture_cache";
inline constexpr char accel_cache[] = "accel_cache";
inline constexpr char accel_part_cache[] = "accel_part_cache";

// Scheduler-only frame ABI. The value exported under this name is not an
// integrator input: it only orders frames already queued at shade_surface.
inline constexpr char scheduler_hint[] = "coro_hint";

}// namespace psycles::render::detail::path_transition
