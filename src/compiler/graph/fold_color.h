/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/compiler/svm/types.h>
#include <psycles/core/math.h>

namespace psycles::compiler::svm::fold {

[[nodiscard]] Vec3f apply_gamma(Vec3f color, float gamma) noexcept;
[[nodiscard]] Vec3f brightness_contrast(Vec3f color, float brightness,
                                        float contrast) noexcept;
[[nodiscard]] Vec3f invert_color(Vec3f color, float factor) noexcept;
[[nodiscard]] Vec3f combine_color(NodeCombSepColorType type, Vec3f color) noexcept;
[[nodiscard]] Vec3f separate_color(NodeCombSepColorType type, Vec3f color) noexcept;
[[nodiscard]] Vec3f saturate(Vec3f color) noexcept;
[[nodiscard]] Vec3f color_mix(NodeMix type, float t, Vec3f color1,
                              Vec3f color2) noexcept;
[[nodiscard]] Vec3f color_mix_clamped_factor(NodeMix type, float t, Vec3f color1,
                                             Vec3f color2) noexcept;

} // namespace psycles::compiler::svm::fold
