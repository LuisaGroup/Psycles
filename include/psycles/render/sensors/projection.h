#pragma once

#include <psycles/scene/camera.h>

namespace psycles::render::sensors {

struct RasterProjection {
  Mat4f raster_to_camera;
  Mat4f world_to_ndc;
  Vec3f dx, dy;
  float aspect{};
  float horizontal_tangent{}, vertical_tangent{};
  float orthographic_vertical_span{};
  float shift_x{}, shift_y{};
};

// Static, non-stereo final-render camera setup, following BlenderSync's
// viewplane/sensor fitting and Camera::update in Cycles 5.2.1. Raster rows use
// Cycles' lower-left convention. All matrix inversions are host setup work.
[[nodiscard]] RasterProjection make_projection(
    const scene::CameraDesc &camera, unsigned width, unsigned height);

} // namespace psycles::render::sensors
