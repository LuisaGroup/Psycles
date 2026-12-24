#pragma once

#include "../world/types.h"
#include "../math/normalize.h"

#include <psycles/scene/scene.h>
#include <luisa/dsl/rtx/ray.h>
#include <luisa/dsl/syntax.h>

#include <cstdint>
#include <optional>

namespace psycles::luisa_backend::detail {

using contract::CameraProjection;
using luisa::compute::BufferFloat;
using luisa::compute::Float;
using luisa::compute::Float2;
using luisa::compute::Float3;
using luisa::compute::UInt;
using luisa::compute::Var;

// The byte layout of the preceding sensor data is private to its owner.
// Offsets are in floats and fold into constants during host recording.
struct LensTable {
    const BufferFloat &data;
    std::uint32_t offset;
};

struct CameraRaySample {
    Var<luisa::compute::Ray> ray;
    Float differential_position;
    Float differential_direction;
    // Present only for optical models with a non-unit sensor response.
    std::optional<Float> weight{};
};

// The sensor owns random dimensions and filtering. Projection consumes the
// supplied raster and pupil samples without drawing new random numbers.
// The optical model is selected on the host while recording the kernel.
[[nodiscard]] CameraRaySample project_lens(
    LensTable calibration,
    const Var<RenderKernelParameters> &parameters,
    UInt full_x,
    UInt full_y,
    UInt cycles_y,
    const Float &jitter_x,
    const Float &jitter_y,
    const Float3 &lens_time_sample,
    CameraProjection projection,
    bool depth_of_field,
    std::uint32_t aperture_blades,
    float aperture_rotation,
    const SafeNormalizeCallable &safe_normalize,
    contract::CameraModelKind model,
    const std::optional<Float> &wavelength_nm) noexcept;

}// namespace psycles::luisa_backend::detail
