// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace psycles::compiler::node_type {
// Matrix is a column-major affine RGB transform, not a display/view LUT.
inline constexpr auto ocio_matrix = "psycles.color.ocio_matrix";
inline constexpr auto source_illuminant = "psycles.color.source_illuminant";
} // namespace psycles::compiler::node_type
