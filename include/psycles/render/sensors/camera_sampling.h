#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/sensors/camera_sampling.h> through the Psycles::luisa target."
#endif

#include <psycles/render/film/raster.h>
#include <psycles/render/lenses/aperture.h>
#include <psycles/render/lenses/ray.h>

namespace psycles::luisa_backend::camera_sampling {

struct OrthographicViewplaneSpan {
    float horizontal{};
    float vertical{};
};

// Cycles defines orthographic_scale along the fitted sensor dimension. The
// other dimension follows from the render aspect ratio. Expressing that rule
// once at the host stage keeps camera-ray generation and conservative volume
// bounds on the same viewplane:
//
//   horizontal fit: (scale, scale / aspect)
//   vertical fit:   (scale * aspect, scale)
[[nodiscard]] constexpr OrthographicViewplaneSpan
orthographic_viewplane_span(float scale,
                            float aspect,
                            bool horizontal_fit) noexcept {
    return horizontal_fit
               ? OrthographicViewplaneSpan{scale, scale / aspect}
               : OrthographicViewplaneSpan{scale * aspect, scale};
}

} // namespace psycles::luisa_backend::camera_sampling
