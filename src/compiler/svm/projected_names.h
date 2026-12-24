/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <string_view>

namespace psycles::compiler::cycles_svm {

[[nodiscard]] std::string_view
projected_node_type(std::string_view type) noexcept;

[[nodiscard]] std::string_view
projected_binary_math_operation(std::string_view type) noexcept;

[[nodiscard]] std::string_view projected_input_name(
    std::string_view node, std::string_view input) noexcept;

[[nodiscard]] std::string_view projected_output_name(
    std::string_view node, std::string_view output) noexcept;

} // namespace psycles::compiler::cycles_svm
