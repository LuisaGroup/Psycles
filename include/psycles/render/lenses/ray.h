#pragma once

#include <psycles/render/math/transform.h>

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::camera_sampling {

struct CameraToWorldRay {
    luisa::compute::Float3 origin;
    luisa::compute::Float3 direction;
};

// Camera rays participate in the same geometric-predicate contract as
// surface rays. A backend-native matrix lowering may round a product before
// translation and move a ray across a thin or coincident primitive. Preserve
// Cycles' explicit affine FMA tree here; normalization remains a separate
// stage because depth-of-field updates the camera-space direction first.
[[nodiscard]] inline CameraToWorldRay camera_to_world_ray(
    luisa::compute::Float4x4 transform,
    luisa::compute::Float3 origin,
    luisa::compute::Float3 direction) noexcept {
    return {
        .origin = cycles_transform::point(transform, origin),
        .direction = cycles_transform::direction(transform, direction)};
}

// Cycles stores camera rays with the origin already advanced to the near
// clipping plane. The traversal interval therefore starts at zero and ends
// after (far - near), scaled by the camera-space direction cosine for a
// perspective ray. Orthographic and panoramic callers pass cosine = 1.
[[nodiscard]] inline luisa::compute::Float2 camera_clip_range(
    luisa::compute::Float near_clip,
    luisa::compute::Float far_clip,
    luisa::compute::Float direction_cosine) noexcept {
    const auto safe_cosine = luisa::compute::max(
        luisa::compute::abs(direction_cosine),
        1.0e-20f);
    return luisa::compute::make_float2(
        near_clip / safe_cosine,
        (far_clip - near_clip) / safe_cosine);
}

// Advancing a ray origin by distance s changes the positional differential
// by s times the directional differential. Cycles applies this invariant when
// it moves camera rays onto the near clipping plane:
//
//   dP_clipped = dP_camera + s_near * dD_camera.
//
// Keep the compact scalar form here so ray construction cannot advance P
// without advancing its differential by the same parameter distance.
[[nodiscard]] inline luisa::compute::Float
advance_compact_differential_position(
    luisa::compute::Float differential_position,
    luisa::compute::Float differential_direction,
    luisa::compute::Float distance) noexcept {
    return differential_position + distance * differential_direction;
}

} // namespace psycles::luisa_backend::camera_sampling
