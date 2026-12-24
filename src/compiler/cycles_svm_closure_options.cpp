/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "cycles_svm_closure_options.h"

namespace psycles::compiler::cycles_svm {

[[nodiscard]] std::optional<std::string_view> string_property(
    const GraphNode *node, std::string_view name) noexcept {
  const auto iter = node->properties.find(name);
  if (iter == node->properties.end() ||
      iter->second.type != contract::SocketType::string) {
    return std::nullopt;
  }
  if (const auto *value = std::get_if<std::string>(&iter->second.value)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] bool
enum_token_is(std::string_view value,
              std::string_view canonical_uppercase) noexcept {
  if (value.size() != canonical_uppercase.size()) {
    return false;
  }
  for (auto index = std::size_t{}; index < value.size(); ++index) {
    auto character = value[index];
    if (character >= 'a' && character <= 'z') {
      character = static_cast<char>(character - 'a' + 'A');
    }
    if (character != canonical_uppercase[index]) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::optional<ClosureType>
principled_distribution(const GraphNode *node) noexcept {
  const auto distribution = string_property(node, "Distribution");
  if (distribution == "GGX") {
    return CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID;
  }
  if (distribution == "MULTI_GGX") {
    return CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ClosureType>
glass_distribution(const GraphNode *node) noexcept {
  const auto distribution = string_property(node, "Distribution");
  if (distribution == "BECKMANN") {
    return CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID;
  }
  if (distribution == "GGX") {
    return CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID;
  }
  if (distribution == "MULTI_GGX") {
    return CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ClosureType>
glossy_distribution(const GraphNode *node) noexcept {
  const auto distribution = string_property(node, "Distribution");
  if (distribution == "BECKMANN") {
    return CLOSURE_BSDF_MICROFACET_BECKMANN_ID;
  }
  if (distribution == "GGX") {
    return CLOSURE_BSDF_MICROFACET_GGX_ID;
  }
  if (distribution == "ASHIKHMIN_SHIRLEY") {
    return CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID;
  }
  if (distribution == "MULTI_GGX") {
    return CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ClosureType>
refraction_distribution(const GraphNode *node) noexcept {
  const auto distribution = string_property(node, "Distribution");
  if (distribution == "BECKMANN") {
    return CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID;
  }
  if (distribution == "GGX") {
    return CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ClosureType>
metallic_distribution(const GraphNode *node) noexcept {
  const auto distribution = string_property(node, "Distribution");
  if (distribution == "BECKMANN") {
    return CLOSURE_BSDF_MICROFACET_BECKMANN_ID;
  }
  if (distribution == "GGX") {
    return CLOSURE_BSDF_MICROFACET_GGX_ID;
  }
  if (distribution == "MULTI_GGX") {
    return CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ClosureType>
metallic_fresnel_type(const GraphNode *node) noexcept {
  const auto fresnel_type = string_property(node, "FresnelType");
  if (fresnel_type == "F82") {
    return CLOSURE_BSDF_F82_CONDUCTOR;
  }
  if (fresnel_type == "PHYSICAL_CONDUCTOR") {
    return CLOSURE_BSDF_PHYSICAL_CONDUCTOR;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ClosureType>
sheen_distribution(const GraphNode *node) noexcept {
  const auto distribution = string_property(node, "Distribution");
  if (distribution == "MICROFIBER") {
    return CLOSURE_BSDF_SHEEN_ID;
  }
  if (distribution == "ASHIKHMIN") {
    return CLOSURE_BSDF_ASHIKHMIN_VELVET_ID;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ClosureType>
toon_component(const GraphNode *node) noexcept {
  const auto component = string_property(node, "Component");
  if (component == "DIFFUSE") {
    return CLOSURE_BSDF_DIFFUSE_TOON_ID;
  }
  if (component == "GLOSSY") {
    return CLOSURE_BSDF_GLOSSY_TOON_ID;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ClosureType>
hair_component(const GraphNode *node) noexcept {
  const auto component = string_property(node, "Component");
  if (component && enum_token_is(*component, "REFLECTION")) {
    return CLOSURE_BSDF_HAIR_REFLECTION_ID;
  }
  if (component && enum_token_is(*component, "TRANSMISSION")) {
    return CLOSURE_BSDF_HAIR_TRANSMISSION_ID;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<ClosureType>
subsurface_method(const GraphNode *node,
                  std::string_view property_name) noexcept {
  const auto method = string_property(node, property_name);
  if (method == "BURLEY") {
    return CLOSURE_BSSRDF_BURLEY_ID;
  }
  if (method == "RANDOM_WALK") {
    return CLOSURE_BSSRDF_RANDOM_WALK_ID;
  }
  if (method == "RANDOM_WALK_SKIN") {
    return CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID;
  }
  if (method == "RANDOM_WALK_LEGACY") {
    return CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID;
  }
  return std::nullopt;
}

} // namespace psycles::compiler::cycles_svm
