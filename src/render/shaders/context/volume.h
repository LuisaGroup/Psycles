#pragma once

#include "../../world/scene_data.h"

#include <psycles/render/shaders/closures/coefficients.h>
#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail {

[[nodiscard]] shaders::ShaderData setup_volume_shader_data(
    Float3 origin, Float3 direction, Float minimum, Float time,
    UInt object = shaders::object_none,
    shaders::ClosurePool *closures = nullptr) noexcept;

// Reset per-evaluation outputs while preserving a pending texture miss.
void reset_volume_shader(shaders::ShaderData &sd, const shaders::PathState &state) noexcept;

void evaluate_volume_shader(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    const UInt &object, const UInt &shader, shaders::ShaderData &sd,
    const shaders::PathState &state, bool shadow,
    std::uint32_t node_feature_mask = shaders::kernel_feature_node_mask_volume) noexcept;

[[nodiscard]] VolumeCoefficients extract_volume_coefficients(
    const shaders::ShaderData &sd) noexcept;

// A coefficients-only query reads extinction and emission.
// It uses no phase slots or scattering weights.
[[nodiscard]] VolumeCoefficients evaluate_volume_coefficients(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    const UInt &object, const UInt &shader, shaders::ShaderData &sd,
    const shaders::PathState &state, bool shadow, std::uint32_t node_feature_mask) noexcept;

} // namespace psycles::render::detail
