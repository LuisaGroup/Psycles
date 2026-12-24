#pragma once

#include <psycles/render/lenses/lens.h>
#include <psycles/render/sensors/sensor.h>

namespace psycles::luisa_backend::detail {

// Store the resolved instances, never just the display names. Replacing a
// factory produces a distinct JIT key without invalidating recorded sessions.
struct CameraProgram {
    std::shared_ptr<const SensorPlugin> sensor{SensorRegistry::instance().find("raster")};
    std::shared_ptr<const LensPlugin> lens{LensRegistry::instance().find("standard")};
    LensSupport optics{.ideal_projection = true};
    contract::CameraProjection projection{contract::CameraProjection::perspective};
    bool piecewise_filter{};
    bool depth_of_field{};
    std::uint32_t aperture_blades{};
    float aperture_rotation{};

    [[nodiscard]] bool operator==(const CameraProgram &) const noexcept = default;
};

[[nodiscard]] CameraProgram bind_camera(const contract::CameraDesc &camera, bool piecewise);

} // namespace psycles::luisa_backend::detail
