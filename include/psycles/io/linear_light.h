// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <psycles/core/math.h>
#include <array>
#include <optional>
#include <string>

namespace psycles::io {

enum class LinearLightSpace { rec709, aces2065_1, display_p3, rec2020 };
using Chromaticities = std::array<float, 8>;
[[nodiscard]] std::optional<LinearLightSpace> linear_light_space(
    const Chromaticities &xy) noexcept;
[[nodiscard]] Vec3f linear_light_luminance(LinearLightSpace space) noexcept;
// Absolute radiance, no chromatic adaptation. This is not a display transform.
// Use the matrix on the sampled colour; the image and its mip chain stay native.
[[nodiscard]] const Mat4f &linear_light_matrix(LinearLightSpace space);
[[nodiscard]] bool linear_light_uses_ocio() noexcept;
[[nodiscard]] Vec3f evaluate_color_matrix(const Mat4f &matrix, Vec3f color) noexcept;

// For an explicit, trusted config. Reject dynamic, nonlinear or alpha-dependent
// operators rather than fitting them with a matrix. No environment lookup.
[[nodiscard]] std::optional<Mat4f> ocio_config_matrix(
    const std::string &filename, const std::string &source,
    const std::string &destination, std::string &diagnostic);

} // namespace psycles::io
