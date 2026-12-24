#pragma once

#include <psycles/core/plugin_registry.h>
#include <psycles/render/spectra/sampled.h>
#include <psycles/scene/camera.h>
#include <luisa/dsl/rtx/ray.h>
#include <luisa/dsl/syntax.h>

#include <cstdint>
#include <memory>
#include <string_view>
#include <variant>

namespace psycles::luisa_backend {

// Borrowed expressions. A lens records into the caller's AST and never binds
// the scene, the scheduler's uniform block, or the layout of a sensor table.
struct LensTable {
    const luisa::compute::BufferFloat &data;
    std::uint32_t offset;
};

struct LensParameters {
    const luisa::compute::UInt &full_width, &full_height;
    const luisa::compute::Float4x4 &camera_transform, &camera_raster_to_camera;
    const luisa::compute::Float3 &camera_dx, &camera_dy;
    const luisa::compute::Float &camera_near, &camera_far;
    const luisa::compute::Float &camera_shift_x, &camera_shift_y;
    const luisa::compute::Float &camera_focal_distance, &camera_aperture_radius;
    const luisa::compute::Float &camera_inv_aperture_ratio, &camera_differential_scale;
    const luisa::compute::Float4 &camera_distortion;
    const luisa::compute::Float2 &camera_film;
};

struct LensSample {
    LensTable calibration;
    LensParameters parameters;
    // Absolute, filtered raster coordinates in the origin requested by the lens.
    const luisa::compute::Float2 &raster;
    const luisa::compute::Float3 &lens_time_sample;
    contract::CameraProjection projection;
    bool depth_of_field;
    std::uint32_t aperture_blades;
    float aperture_rotation;
    const luisa::compute::Callable<luisa::float3(luisa::float3, luisa::float3)> &safe_normalize;
    // Address extra optical choices without advancing the transport sampler.
    const luisa::compute::UInt &rng_hash, &sample_index;
    // Null for a reference-wavelength probe or an achromatic model.
    const SampledSpectrum *wavelengths_nm;
};

// Mutually exclusive. The lens includes its pupil and path probability in
// this factor. Sensor exposure and film normalization stay outside the lens.
using CameraTransmission = std::variant<std::monostate, luisa::compute::Float, SampledSpectrum>;

struct CameraRaySample {
    luisa::compute::Var<luisa::compute::Ray> ray;
    luisa::compute::Float differential_position;
    luisa::compute::Float differential_direction;
    CameraTransmission transmission{};
};

struct LensSupport {
    bool ideal_projection{};
    bool geometric_dispersion{};
    bool spectral_transmission{};
    // Most projections consume bottom-left coordinates. Panoramas use
    // top-left rows with the matching subpixel reflection.
    bool top_left_raster{};
    // Only structural properties enter the JIT key. Calibration constants
    // and coefficient tables remain data supplied at dispatch.
    std::uint64_t specialization{};

    [[nodiscard]] bool operator==(const LensSupport &) const noexcept = default;
};

class LensPlugin {
public:
    virtual ~LensPlugin() noexcept = default;
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual LensSupport support(const contract::CameraDesc &) const = 0;
    [[nodiscard]] virtual CameraRaySample project(const LensSample &) const noexcept = 0;
};

class LensRegistry final : public core::PluginRegistry<LensPlugin> {
    LensRegistry();

public:
    [[nodiscard]] static LensRegistry &instance();
    [[nodiscard]] std::shared_ptr<const LensPlugin> resolve(const contract::CameraDesc &) const;
};

} // namespace psycles::luisa_backend
