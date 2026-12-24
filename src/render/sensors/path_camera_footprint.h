// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../luisa/path_tracer_types.h"
#include <psycles/contract/scene.h>
#include "../../luisa/surface_math_constants.h"

namespace psycles::luisa_backend::detail {

// A light subpath, like a scattered camera subpath, has no neighboring
// raster ray. Estimate one pixel in world units at the shading position.
// The compact SVM differential is a length, not a solid angle or a PDF.
[[nodiscard]] inline luisa::compute::Float projected_pixel_width(
    contract::CameraProjection projection, const luisa::compute::Var<RenderKernelParameters> &p,
    luisa::compute::Float3 position) noexcept {
    using contract::CameraProjection;
    using namespace luisa::compute;
    if (projection == CameraProjection::orthographic) {
        return 0.5f * (length(p.camera_dx) + length(p.camera_dy));
    }
    const Float distance = length(position - p.camera_transform[3u].xyz());
    const Float width = cast<float>(p.full_width);
    const Float height = cast<float>(p.full_height);
    // Use a unit projection plane so the near clip cancels.
    const Float angle = projection == CameraProjection::perspective
                            ? Float{p.camera_horizontal_tangent / width +
                                    p.camera_vertical_tangent / height}
                            : Float{pi / width + (0.5f * pi) / height};
    return distance * angle;
}

} // namespace psycles::luisa_backend::detail
