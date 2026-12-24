#pragma once

#include "program.h"
#include "../../platform/normalize.h"
#include "../world/types.h"

namespace psycles::luisa_backend::detail {

using contract::CameraProjection;
using luisa::compute::BufferFloat;
using luisa::compute::Float;
using luisa::compute::Float2;
using luisa::compute::Float3;
using luisa::compute::UInt;
using luisa::compute::Var;
using ::psycles::luisa_backend::CameraDimensionSample;
using ::psycles::luisa_backend::CameraRaySample;

[[nodiscard]] CameraDimensionSample sample_camera_dimensions(
    const CameraProgram &camera, const SamplerInstance *sampler,
    const Var<RenderKernelParameters> &parameters,
    const UInt &full_x, const UInt &full_y, const UInt &sample_index) noexcept;

[[nodiscard]] CameraRaySample construct_camera_ray(
    const CameraProgram &camera, const BufferFloat &filter_table,
    const Var<RenderKernelParameters> &parameters, const UInt &full_x, const UInt &full_y,
    const CameraDimensionSample &sample, const UInt &sample_index,
    const SafeNormalizeCallable &safe_normalize,
    const SampledSpectrum *wavelengths_nm = nullptr) noexcept;

void apply_camera_transmission(SampledSpectrum &throughput,
                               const CameraTransmission &transmission) noexcept;

} // namespace psycles::luisa_backend::detail
