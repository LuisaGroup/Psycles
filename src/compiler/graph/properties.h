/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "graph.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

namespace psycles::compiler::svm {

// Several sockets share a C++ storage type. Check the graph tag as well as
// the variant and leave the choice of default to the node that owns it.
template<typename T>
[[nodiscard]] const T *property_value(const GraphProperties &properties,
                                      std::string_view name,
                                      scene::SocketType type) noexcept {
  const auto it = properties.find(name);
  return it != properties.end() && it->second.type == type
             ? std::get_if<T>(&it->second.value)
             : nullptr;
}

[[nodiscard]] inline std::optional<std::string_view>
string_property(const GraphProperties &properties, std::string_view name) noexcept {
  if (const auto *value = property_value<std::string>(properties, name, scene::SocketType::string)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] inline std::optional<std::string_view>
string_property(const GraphNode *node, std::string_view name) noexcept {
  return string_property(node->properties, name);
}

[[nodiscard]] inline std::optional<bool>
boolean_property(const GraphProperties &properties, std::string_view name) noexcept {
  if (const auto *value = property_value<bool>(properties, name, scene::SocketType::boolean)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] inline std::optional<bool>
boolean_property(const GraphNode *node, std::string_view name) noexcept {
  return boolean_property(node->properties, name);
}

[[nodiscard]] inline std::optional<float>
floating_property(const GraphNode *node, std::string_view name) noexcept {
  if (const auto *value = property_value<float>(node->properties, name, scene::SocketType::floating)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] inline std::optional<std::uint64_t>
unsigned_property(const GraphNode *node, std::string_view name) noexcept {
  if (const auto *value = property_value<std::uint64_t>(node->properties, name, scene::SocketType::unsigned_integer)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] inline std::optional<Vec3f>
vector_property(const GraphNode *node, std::string_view name) noexcept {
  if (const auto *value = property_value<Vec3f>(node->properties, name, scene::SocketType::vector)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] inline std::optional<Mat4f>
transform_property(const GraphNode *node, std::string_view name) noexcept {
  if (const auto *value = property_value<Mat4f>(node->properties, name, scene::SocketType::transform)) {
    return *value;
  }
  return std::nullopt;
}

} // namespace psycles::compiler::svm
