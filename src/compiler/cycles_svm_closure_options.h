/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "cycles_svm_graph.h"
#include "cycles_svm_compiler_internal.h"

#include <optional>
#include <string_view>
#include <variant>

namespace psycles::compiler::cycles_svm {

template<typename T>
[[nodiscard]] std::optional<T> literal(const GraphInput *input,
                                       contract::SocketType type) noexcept {
  if (input == nullptr || input->link != nullptr || !input->value ||
      input->value->type != type) {
    return std::nullopt;
  }
  if (const auto *value = std::get_if<T>(&input->value->value)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<std::string_view> string_property(
    const GraphNode *node, std::string_view name) noexcept;

[[nodiscard]] bool
enum_token_is(std::string_view value,
              std::string_view canonical_uppercase) noexcept;

[[nodiscard]] std::optional<ClosureType>
principled_distribution(const GraphNode *node) noexcept;

[[nodiscard]] std::optional<ClosureType>
glass_distribution(const GraphNode *node) noexcept;

[[nodiscard]] std::optional<ClosureType>
glossy_distribution(const GraphNode *node) noexcept;

[[nodiscard]] std::optional<ClosureType>
refraction_distribution(const GraphNode *node) noexcept;

[[nodiscard]] std::optional<ClosureType>
metallic_distribution(const GraphNode *node) noexcept;

[[nodiscard]] std::optional<ClosureType>
metallic_fresnel_type(const GraphNode *node) noexcept;

[[nodiscard]] std::optional<ClosureType>
sheen_distribution(const GraphNode *node) noexcept;

[[nodiscard]] std::optional<ClosureType>
toon_component(const GraphNode *node) noexcept;

[[nodiscard]] std::optional<ClosureType>
hair_component(const GraphNode *node) noexcept;

[[nodiscard]] std::optional<ClosureType>
subsurface_method(const GraphNode *node,
                  std::string_view property_name) noexcept;

} // namespace psycles::compiler::cycles_svm
