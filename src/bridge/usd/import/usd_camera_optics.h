#pragma once

#include <psycles/contract/scene.h>
#include <psycles/frontend_usd/usd_space.h>

#include <cmath>
#include <optional>

namespace psycles::frontend_usd::detail {

// CameraUtilFit keeps the wider field of view on each axis. Conform the
// gate once, without changing focal length, aperture radius or focus distance.
inline void fit_camera_window(float &width, float &height,
                              std::optional<double> aspect) noexcept {
    if (!aspect || !(*aspect > 0.0) || !std::isfinite(*aspect) ||
        !(width > 0.f && height > 0.f)) { return; }
    const double ratio = *aspect;
    if (width < height * ratio) {
        width = static_cast<float>(height * ratio);
    } else {
        height = static_cast<float>(width / ratio);
    }
}

// Orthographic aperture is a length in tenths of a stage unit. Unlike
// perspective FOV there is no focal length in the denominator to cancel
// the unit conversion. The core camera uses a normalized frame in meters.
[[nodiscard]] inline float orthographic_width(
    float horizontal_aperture, const UsdStageSpace &space) noexcept {
    return horizontal_aperture * 0.1f * space.meters_per_unit;
}

// USD lens lengths are in tenths of a scene unit, and focus distance is
// in scene units. The core camera transform has a unit-length basis, so
// both distances on the ray generator must be expressed in meters.
inline void set_camera_focus(contract::CameraDesc &camera, const UsdStageSpace &space,
                             float lens, float f_stop, float focus_distance) noexcept {
    if (camera.projection != contract::CameraProjection::perspective ||
        !(lens > 0.f && f_stop > 0.f && focus_distance > 0.f)) {
        return;
    }
    const float radius = .05f * space.meters_per_unit * lens / f_stop;
    const float distance = space.meters_per_unit * focus_distance;
    if (radius > 0.f && distance > 0.f && std::isfinite(radius) && std::isfinite(distance)) {
        camera.aperture_radius = radius;
        camera.focal_distance = distance;
    }
}

} // namespace psycles::frontend_usd::detail
