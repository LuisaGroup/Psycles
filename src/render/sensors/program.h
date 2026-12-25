#pragma once

#include <psycles/render/lenses/lens.h>
#include <psycles/render/sensors/sensor.h>

namespace psycles::render::detail {

// Store the resolved instances, never just the display names. Replacing a
// factory produces a distinct JIT key without invalidating recorded sessions.
struct CameraProgram {
    std::shared_ptr<const SensorPlugin> sensor{SensorRegistry::instance().find("raster")};
    std::shared_ptr<const LensPlugin> lens{LensRegistry::instance().find("standard")};
    LensSupport optics{.ideal_projection = true};
    scene::CameraProjection projection{scene::CameraProjection::perspective};
    bool piecewise_filter{};
    bool depth_of_field{};
    std::uint32_t aperture_blades{};
    float aperture_rotation{};

    [[nodiscard]] bool operator==(const CameraProgram &) const noexcept = default;
};

[[nodiscard]] CameraProgram bind_camera(const scene::CameraDesc &camera, bool piecewise,
                                        std::uint32_t full_width = 0, std::uint32_t full_height = 0);

} // namespace psycles::render::detail
