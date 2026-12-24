/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "cycles_svm_closure_nodes.h"

#include "cycles_svm_compiler_internal.h"
#include "cycles_svm_constant_fold.h"

#include <psycles/compiler/core_nodes.h>
#include <psycles/compiler/cycles_svm_hair.h>
#include <psycles/compiler/scattering_options.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <variant>

namespace psycles::compiler::cycles_svm {
namespace {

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

void disconnect_input(GraphInput *input) noexcept {
  if (input == nullptr || input->link == nullptr) {
    return;
  }
  auto &links = input->link->links;
  links.erase(std::remove(links.begin(), links.end(), input), links.end());
  input->link = nullptr;
}

[[nodiscard]] bool has_non_default_normal(
    const GraphNode *node) noexcept {
  const auto *normal = node->input("Normal");
  return normal != nullptr && normal->link != nullptr &&
         normal->link->parent->special_type != GraphNodeSpecialType::geometry;
}

class BsdfNode : public GraphNode {
private:
  ClosureType _closure;

protected:
  explicit BsdfNode(ClosureType closure) noexcept : _closure{closure} {}

  template<SvmPayload T>
  void compile_bsdf(SVMCompiler &compiler, ClosureType closure,
                    const T &data) {
    auto *color = input("Color");
    if (color == nullptr) {
      compiler.fail("Cycles BSDF Color input is absent");
      return;
    }
    if (color->link != nullptr) {
      compiler.add_node(
          this, NODE_CLOSURE_WEIGHT,
          SVMNodeClosureWeight{.weight_offset =
                                   compiler.input_link("Color"),
                               ._pad = {0u, 0u, 0u}});
    } else {
      const auto value = literal<Vec3f>(color, contract::SocketType::color);
      if (!value) {
        compiler.fail("Cycles BSDF Color input is ill typed");
        return;
      }
      compiler.add_node(
          this, NODE_CLOSURE_SET_WEIGHT,
          SVMNodeClosureSetWeight{
              .rgb = packed_float3{value->x, value->y, value->z}});
    }
    compiler.add_bsdf_node(
        SVMNodeClosureBsdf{
            .closure_type = closure,
            .mix_weight_offset = compiler.closure_mix_weight_offset(),
            ._pad = {0u, 0u, 0u}},
        data);
  }

  template<SvmPayload T>
  void compile_bsdf(SVMCompiler &compiler, const T &data) {
    compile_bsdf(compiler, _closure, data);
  }

public:
  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return _closure;
  }

  [[nodiscard]] std::uint32_t get_feature() const noexcept override {
    return GraphNode::get_feature() | kernel_feature_node_bsdf;
  }
  [[nodiscard]] bool equals(const GraphNode &) const noexcept override {
    return false;
  }
  [[nodiscard]] bool is_linear_operation() const noexcept override {
    return true;
  }
  [[nodiscard]] bool has_spatial_varying() const noexcept override {
    return true;
  }
  [[nodiscard]] bool has_bump() const noexcept override {
    return has_non_default_normal(this);
  }
  [[nodiscard]] ShaderNodeType shader_node_type() const noexcept override {
    return NODE_CLOSURE_BSDF;
  }
};

class DiffuseBsdfNode final : public BsdfNode {
public:
  DiffuseBsdfNode() noexcept : BsdfNode{CLOSURE_BSDF_DIFFUSE_ID} {}

  [[nodiscard]] bool shading_frame() const noexcept {
    const auto it = properties.find("ShadingFrame");
    if (it == properties.end()) { return false; }
    const auto *value = std::get_if<bool>(&it->second.value);
    return value && *value;
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(CLOSURE_BSDF_DIFFUSE_ID);
    const auto roughness =
        literal<float>(input("Roughness"), contract::SocketType::floating);
    if (roughness && std::isfinite(*roughness)) {
      if (*roughness < 1.0e-5f) {
        usage.diffuse_node_mask = ClosureUsage::diffuse_lambertian;
        usage.surface_closure_mask = ClosureUsage::bit(
            shading_frame() ? CLOSURE_BSDF_FRAME_DIFFUSE_ID : CLOSURE_BSDF_DIFFUSE_ID);
      } else {
        usage.diffuse_node_mask = ClosureUsage::diffuse_oren_nayar;
        usage.surface_closure_mask =
            ClosureUsage::bit(CLOSURE_BSDF_OREN_NAYAR_ID);
      }
    } else {
      usage.diffuse_node_mask = ClosureUsage::diffuse_all;
      usage.surface_closure_mask = ClosureUsage::bit(CLOSURE_BSDF_DIFFUSE_ID) |
                                   ClosureUsage::bit(CLOSURE_BSDF_OREN_NAYAR_ID);
    }
    return usage;
  }

  void compile(SVMCompiler &compiler) override {
    const bool frame = shading_frame();
    if (frame) {
      const auto roughness = literal<float>(input("Roughness"), contract::SocketType::floating);
      if (!roughness || !std::isfinite(*roughness) || *roughness != 0.0f) {
        compiler.fail("ShadingFrame requires a Lambertian diffuse BSDF");
        return;
      }
    }
    compile_bsdf(
        compiler,
        SVMNodeDiffuseBsdfData{.color = compiler.input_float3("Color"),
                               .roughness =
                                   compiler.input_float("Roughness"),
                               .normal_offset =
                                   compiler.input_link("Normal"),
                               .shading_frame = static_cast<uint8_t>(frame),
                               ._pad = {0u, 0u}});
  }
};

class TranslucentBsdfNode final : public BsdfNode {
public:
  TranslucentBsdfNode() noexcept
      : BsdfNode{CLOSURE_BSDF_TRANSLUCENT_ID} {}

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(CLOSURE_BSDF_TRANSLUCENT_ID);
    usage.surface_closure_mask = ClosureUsage::bit(CLOSURE_BSDF_TRANSLUCENT_ID);
    return usage;
  }

  void compile(SVMCompiler &compiler) override {
    compile_bsdf(
        compiler,
        SVMNodeSimpleBsdfData{.param1 = {},
                              .normal_offset =
                                  compiler.input_link("Normal"),
                              ._pad = {0u, 0u, 0u}});
  }
};

class TransparentBsdfNode final : public BsdfNode {
public:
  TransparentBsdfNode() noexcept
      : BsdfNode{CLOSURE_BSDF_TRANSPARENT_ID} {}

  [[nodiscard]] bool has_surface_transparent() const noexcept override {
    return true;
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(CLOSURE_BSDF_TRANSPARENT_ID);
    usage.surface_closure_mask = ClosureUsage::bit(CLOSURE_BSDF_TRANSPARENT_ID);
    return usage;
  }

  void compile(SVMCompiler &compiler) override {
    compile_bsdf(compiler, SVMNodeSimpleBsdfData{});
  }
};

class SheenBsdfNode final : public BsdfNode {
public:
  SheenBsdfNode() noexcept : BsdfNode{CLOSURE_BSDF_SHEEN_ID} {}

  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return sheen_distribution(this).value_or(CLOSURE_NONE_ID);
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    const auto distribution = sheen_distribution(this);
    if (!distribution) {
      return ClosureUsage{};
    }
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(*distribution);
    usage.surface_closure_mask = ClosureUsage::bit(*distribution);
    return usage;
  }

  void compile(SVMCompiler &compiler) override {
    const auto distribution = sheen_distribution(this);
    if (!distribution) {
      compiler.fail("Cycles Sheen BSDF distribution is not migrated exactly");
      return;
    }
    compile_bsdf(
        compiler, *distribution,
        SVMNodeSimpleBsdfData{.param1 = compiler.input_float("Roughness"),
                              .normal_offset = compiler.input_link("Normal"),
                              ._pad = {0u, 0u, 0u}});
  }
};

#include "cycles_svm_scattering_node.inl"

class MeasuredBsdfNode final : public BsdfNode {
public:
  MeasuredBsdfNode() noexcept : BsdfNode{CLOSURE_BSDF_MEASURED_ID} {}

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(CLOSURE_BSDF_MEASURED_ID);
    usage.surface_closure_mask = usage.svm_bsdf_node_mask;
    return usage;
  }

  void compile(SVMCompiler &compiler) override {
    const auto it = properties.find("TableOffset");
    const auto *offset = it == properties.end()
        ? nullptr : std::get_if<std::uint64_t>(&it->second.value);
    if (offset == nullptr || *offset > UINT32_MAX) {
      compiler.fail("Invalid measured BRDF table offset");
      return;
    }
    compile_bsdf(compiler,
                 SVMNodeMeasuredBsdfData{.table_offset = static_cast<uint>(*offset),
                                         .normal_offset = compiler.input_link("Normal"),
                                         .tangent_plus_one = static_cast<uint8_t>(compiler.input_link("Tangent")+1u),
                                         ._pad = {0u, 0u}});
  }
};

class ToonBsdfNode final : public BsdfNode {
public:
  ToonBsdfNode() noexcept : BsdfNode{CLOSURE_BSDF_DIFFUSE_TOON_ID} {}

  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return toon_component(this).value_or(CLOSURE_NONE_ID);
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    const auto component = toon_component(this);
    if (!component) {
      return ClosureUsage{};
    }
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(*component);
    usage.surface_closure_mask = ClosureUsage::bit(*component);
    return usage;
  }

  void compile(SVMCompiler &compiler) override {
    const auto component = toon_component(this);
    if (!component) {
      compiler.fail("Cycles Toon BSDF component is not migrated exactly");
      return;
    }
    compile_bsdf(
        compiler, *component,
        SVMNodeToonBsdfData{.size = compiler.input_float("Size"),
                            .smooth = compiler.input_float("Smooth"),
                            .normal_offset = compiler.input_link("Normal"),
                            ._pad = {0u, 0u, 0u}});
  }
};

class RayPortalBsdfNode final : public BsdfNode {
public:
  RayPortalBsdfNode() noexcept : BsdfNode{CLOSURE_BSDF_RAY_PORTAL_ID} {}

  [[nodiscard]] std::uint32_t get_feature() const noexcept override {
    return BsdfNode::get_feature() | kernel_feature_node_portal;
  }

  [[nodiscard]] bool has_surface_transparent() const noexcept override {
    return true;
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(CLOSURE_BSDF_RAY_PORTAL_ID);
    usage.surface_closure_mask = ClosureUsage::bit(CLOSURE_BSDF_RAY_PORTAL_ID);
    return usage;
  }

  void compile(SVMCompiler &compiler) override {
    compile_bsdf(
        compiler, CLOSURE_BSDF_RAY_PORTAL_ID,
        SVMNodeRayPortalBsdfData{
            .direction = compiler.input_float3("Direction"),
            .position_offset = compiler.input_link("Position"),
            ._pad = {0u, 0u, 0u}});
  }
};

class HairBsdfNode final : public BsdfNode {
public:
  HairBsdfNode() noexcept : BsdfNode{CLOSURE_BSDF_HAIR_REFLECTION_ID} {}

  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return hair_component(this).value_or(CLOSURE_NONE_ID);
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    const auto component = hair_component(this);
    if (!component) {
      return ClosureUsage{};
    }
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(*component);
    usage.surface_closure_mask = ClosureUsage::bit(*component);
    return usage;
  }

  void compile(SVMCompiler &compiler) override {
    const auto component = hair_component(this);
    if (!component) {
      compiler.fail("Cycles Hair BSDF component is not migrated exactly");
      return;
    }
    compile_bsdf(
        compiler, *component,
        SVMNodeHairBsdfData{
            .roughness1 = compiler.input_float("RoughnessU"),
            .roughness2 = compiler.input_float("RoughnessV"),
            .offset = compiler.input_float("Offset"),
            .tangent_offset = compiler.input_link("Tangent"),
            ._pad = {0u, 0u, 0u}});
  }
};

[[nodiscard]] std::optional<ClosureType>
principled_hair_model(const GraphNode *node) noexcept {
  const auto model = string_property(node, "Model");
  if (!model || enum_token_is(*model, "CHIANG")) {
    return CLOSURE_BSDF_HAIR_CHIANG_ID;
  }
  if (enum_token_is(*model, "HUANG")) {
    return CLOSURE_BSDF_HAIR_HUANG_ID;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<NodePrincipledHairParametrization>
principled_hair_parametrization(const GraphNode *node) noexcept {
  const auto param = string_property(node, "Parametrization");
  if (!param || enum_token_is(*param, "COLOR") ||
      enum_token_is(*param, "REFLECTANCE")) {
    return NODE_PRINCIPLED_HAIR_REFLECTANCE;
  }
  if (enum_token_is(*param, "MELANIN") ||
      enum_token_is(*param, "PIGMENT_CONCENTRATION")) {
    return NODE_PRINCIPLED_HAIR_PIGMENT_CONCENTRATION;
  }
  if (enum_token_is(*param, "STANDARD_HAIR")) {
    return standard_hair;
  }
  if (enum_token_is(*param, "ABSORPTION") ||
      enum_token_is(*param, "DIRECT_ABSORPTION")) {
    return NODE_PRINCIPLED_HAIR_DIRECT_ABSORPTION;
  }
  return std::nullopt;
}

class PrincipledHairBsdfNode final : public GraphNode {
public:
  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return principled_hair_model(this).value_or(CLOSURE_NONE_ID);
  }

  [[nodiscard]] std::uint32_t get_feature() const noexcept override {
    return GraphNode::get_feature() | kernel_feature_node_bsdf |
           kernel_feature_node_principled_hair;
  }

  [[nodiscard]] bool equals(const GraphNode &) const noexcept override {
    return false;
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    return true;
  }

  [[nodiscard]] bool has_spatial_varying() const noexcept override {
    return true;
  }

  [[nodiscard]] bool has_attribute_dependency() const noexcept override {
    return true;
  }

  [[nodiscard]] ShaderNodeType shader_node_type() const noexcept override {
    return NODE_CLOSURE_BSDF;
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    const auto model = principled_hair_model(this);
    if (!model) {
      return ClosureUsage{};
    }
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(*model);
    usage.surface_closure_mask = ClosureUsage::bit(*model);
    if (*model == CLOSURE_BSDF_HAIR_HUANG_ID) {
      usage.surface_closure_mask |=
          ClosureUsage::bit(CLOSURE_BSDF_TRANSPARENT_ID);
    }
    return usage;
  }

  void attributes(const GraphAttributeContext &context,
                  AttributeRequestSet &requests) const override {
    const auto *random = input("Random");
    if (context.has_surface_link() && random != nullptr &&
        random->link == nullptr) {
      requests.add(ATTR_STD_CURVE_RANDOM);
    }
    if (context.has_surface_link() &&
        principled_hair_model(this) == CLOSURE_BSDF_HAIR_HUANG_ID) {
      requests.add(ATTR_STD_VERTEX_NORMAL);
    }
    GraphNode::attributes(context, requests);
  }

  void compile(SVMCompiler &compiler) override {
    const auto model = principled_hair_model(this);
    const auto parametrization = principled_hair_parametrization(this);
    if (!model || !parametrization ||
        (*parametrization == standard_hair && *model != CLOSURE_BSDF_HAIR_CHIANG_ID)) {
      compiler.fail(
          "Cycles Principled Hair BSDF property is not migrated exactly");
      return;
    }
    compiler.add_node(this, NODE_CLOSURE_SET_WEIGHT,
                      SVMNodeClosureSetWeight{.rgb = {1.0f, 1.0f, 1.0f}});
    const auto *random = input("Random");
    const auto attr_random =
        (random != nullptr && random->link == nullptr)
            ? static_cast<int>(compiler.attribute(ATTR_STD_CURVE_RANDOM))
            : static_cast<int>(ATTR_STD_NONE);
    const auto attr_normal =
        (*model == CLOSURE_BSDF_HAIR_HUANG_ID)
            ? static_cast<int>(compiler.attribute(ATTR_STD_VERTEX_NORMAL))
            : static_cast<int>(ATTR_STD_NONE);
    compiler.add_bsdf_node(
        SVMNodeClosureBsdf{
            .closure_type = *model,
            .mix_weight_offset = compiler.closure_mix_weight_offset(),
            ._pad = {0u, 0u, 0u}},
        SVMNodePrincipledHairBsdfData{
            .parametrization = *parametrization,
            .color = compiler.input_float3("Color"),
            .tint = compiler.input_float3("Tint"),
            .absorption_coefficient =
                compiler.input_float3("AbsorptionCoefficient"),
            .roughness = compiler.input_float("Roughness"),
            .random_roughness = compiler.input_float("RandomRoughness"),
            .offset = compiler.input_float("Offset"),
            .ior = compiler.input_float("IOR"),
            .random = compiler.input_float("Random"),
            .melanin = compiler.input_float("Melanin"),
            .melanin_redness = compiler.input_float("MelaninRedness"),
            .coat = compiler.input_float("Coat"),
            .aspect_ratio = compiler.input_float("AspectRatio"),
            .radial_roughness = compiler.input_float("RadialRoughness"),
            .random_color = compiler.input_float("RandomColor"),
            .R = *parametrization == standard_hair
                ? SVMInputFloat{compiler.input_stack("ReflectionTint")} : compiler.input_float("R"),
            .TT = *parametrization == standard_hair
                ? SVMInputFloat{compiler.input_stack("TransmissionTint")} : compiler.input_float("TT"),
            .TRT = *parametrization == standard_hair
                ? SVMInputFloat{compiler.input_stack("SecondaryReflectionTint")} : compiler.input_float("TRT"),
            .attr_random = attr_random,
            .attr_normal = attr_normal});
  }
};

class GlassBsdfNode final : public BsdfNode {
  [[nodiscard]] bool tinted(std::string_view name) const noexcept {
    const auto *socket = input(name);
    if (socket == nullptr) {
      return false;
    }
    const auto tint = literal<Vec3f>(socket, contract::SocketType::color);
    return !tint || *tint != Vec3f{1.0f, 1.0f, 1.0f};
  }

  [[nodiscard]] uint8_t tint_offset(SVMCompiler &compiler,
                                    std::string_view name) const {
    return tinted(name) ? static_cast<uint8_t>(compiler.input_stack(name) + 1u)
                        : 0u;
  }

public:
  GlassBsdfNode() noexcept
      : BsdfNode{CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID} {}

  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return glass_distribution(this).value_or(CLOSURE_NONE_ID);
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    const auto distribution = glass_distribution(this);
    if (!distribution) {
      return ClosureUsage{};
    }
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(*distribution);
    usage.surface_closure_mask = ClosureUsage::bit(
        *distribution == CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID
            ? CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID
            : CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
    usage.microfacet_fresnel_mask =
        ClosureUsage::fresnel_generalized_schlick |
        ClosureUsage::fresnel_custom_generalized_schlick;
    if (tinted("ReflectionTint") || tinted("TransmissionTint")) {
      usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_split_glass_tint;
    }
    return usage;
  }

  void compile(SVMCompiler &compiler) override {
    const auto distribution = glass_distribution(this);
    if (!distribution) {
      compiler.fail("Cycles Glass BSDF distribution is not migrated exactly");
      return;
    }
    compile_bsdf(
        compiler, *distribution,
        SVMNodeGlassBsdfData{
            .color = compiler.input_float3("Color"),
            .roughness = compiler.input_float("Roughness"),
            .ior = compiler.input_float("IOR"),
            .thin_film_thickness =
                compiler.input_float("ThinFilmThickness"),
            .thin_film_ior = compiler.input_float("ThinFilmIOR"),
            .normal_offset = compiler.input_link("Normal"),
            ._pad = {tint_offset(compiler, "ReflectionTint"),
                     tint_offset(compiler, "TransmissionTint"), 0u}});
  }
};

class GlossyBsdfNode final : public BsdfNode {
private:
  [[nodiscard]] bool is_isotropic() const noexcept {
    const auto anisotropy =
        literal<float>(input("Anisotropy"), contract::SocketType::floating);
    return anisotropy && std::abs(*anisotropy) <= 1.0e-4f;
  }

public:
  GlossyBsdfNode() noexcept
      : BsdfNode{CLOSURE_BSDF_MICROFACET_GGX_ID} {}

  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return glossy_distribution(this).value_or(CLOSURE_NONE_ID);
  }

  [[nodiscard]] std::uint32_t
  get_surface_closure_slots() const noexcept override {
    return glossy_distribution(this).has_value() ? 1u : 0u;
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    const auto distribution = glossy_distribution(this);
    if (!distribution) {
      return ClosureUsage{};
    }
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(*distribution);
    if (*distribution == CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID) {
      usage.surface_closure_mask =
          ClosureUsage::bit(CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID);
    } else {
      usage.surface_closure_mask = ClosureUsage::bit(
          *distribution == CLOSURE_BSDF_MICROFACET_BECKMANN_ID
              ? CLOSURE_BSDF_MICROFACET_BECKMANN_ID
              : CLOSURE_BSDF_MICROFACET_GGX_ID);
      usage.microfacet_fresnel_mask = ClosureUsage::fresnel_none;
      if (!is_isotropic()) {
        usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_anisotropic;
      }
    }
    return usage;
  }

  [[nodiscard]] bool has_attribute_dependency() const noexcept override {
    return true;
  }

  void attributes(const GraphAttributeContext &context,
                  AttributeRequestSet &requests) const override {
    const auto *tangent = input("Tangent");
    if (context.has_surface_link() && tangent != nullptr &&
        tangent->link == nullptr && !is_isotropic()) {
      requests.add(ATTR_STD_GENERATED);
    }
    GraphNode::attributes(context, requests);
  }

  void simplify_settings() override {
    // Direct copy of Cycles 5.2.1 GlossyBsdfNode::simplify_settings. The
    // literal helper also proves that Anisotropy has no authored link.
    if (is_isotropic()) {
      disconnect_input(input("Tangent"));
    }
  }

  void compile(SVMCompiler &compiler) override {
    const auto distribution = glossy_distribution(this);
    if (!distribution) {
      compiler.fail("Cycles Glossy BSDF distribution is not migrated exactly");
      return;
    }
    compile_bsdf(
        compiler, *distribution,
        SVMNodeGlossyBsdfData{
            .color = *distribution == CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID
                         ? compiler.input_float3("Color")
                         : SVMInputFloat3{},
            .roughness = compiler.input_float("Roughness"),
            .anisotropy = compiler.input_float("Anisotropy"),
            .rotation = compiler.input_float("Rotation"),
            .normal_offset = compiler.input_link("Normal"),
            .tangent_offset = compiler.input_link("Tangent"),
            ._pad = {0u, 0u}});
  }
};

class RefractionBsdfNode final : public BsdfNode {
public:
  RefractionBsdfNode() noexcept
      : BsdfNode{CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID} {}

  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return refraction_distribution(this).value_or(CLOSURE_NONE_ID);
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    const auto distribution = refraction_distribution(this);
    if (!distribution) {
      return ClosureUsage{};
    }
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(*distribution);
    usage.surface_closure_mask = ClosureUsage::bit(*distribution);
    usage.microfacet_fresnel_mask = ClosureUsage::fresnel_none;
    return usage;
  }

  void compile(SVMCompiler &compiler) override {
    const auto distribution = refraction_distribution(this);
    if (!distribution) {
      compiler.fail(
          "Cycles Refraction BSDF distribution is not migrated exactly");
      return;
    }
    compile_bsdf(
        compiler, *distribution,
        SVMNodeRefractionBsdfData{
            .roughness = compiler.input_float("Roughness"),
            .ior = compiler.input_float("IOR"),
            .normal_offset = compiler.input_link("Normal"),
            ._pad = {0u, 0u, 0u}});
  }
};

class MetallicBsdfNode final : public BsdfNode {
private:
  [[nodiscard]] bool is_isotropic() const noexcept {
    const auto anisotropy =
        literal<float>(input("Anisotropy"), contract::SocketType::floating);
    return anisotropy && std::abs(*anisotropy) <= 1.0e-4f;
  }

public:
  MetallicBsdfNode() noexcept : BsdfNode{CLOSURE_BSDF_PHYSICAL_CONDUCTOR} {}

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    const auto distribution = metallic_distribution(this);
    const auto fresnel_type = metallic_fresnel_type(this);
    if (!distribution || !fresnel_type) {
      return ClosureUsage{};
    }
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(*fresnel_type);
    usage.surface_closure_mask = ClosureUsage::bit(
        *distribution == CLOSURE_BSDF_MICROFACET_BECKMANN_ID
            ? CLOSURE_BSDF_MICROFACET_BECKMANN_ID
            : CLOSURE_BSDF_MICROFACET_GGX_ID);
    usage.microfacet_fresnel_mask =
        ClosureUsage::fresnel_none |
        (*fresnel_type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR
             ? ClosureUsage::fresnel_conductor
             : ClosureUsage::fresnel_f82_tint);
    if (!is_isotropic()) {
      usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_anisotropic;
    }
    return usage;
  }

  [[nodiscard]] bool has_attribute_dependency() const noexcept override {
    return true;
  }

  void attributes(const GraphAttributeContext &context,
                  AttributeRequestSet &requests) const override {
    const auto *tangent = input("Tangent");
    if (context.has_surface_link() && tangent != nullptr &&
        tangent->link == nullptr && !is_isotropic()) {
      requests.add(ATTR_STD_GENERATED);
    }
    GraphNode::attributes(context, requests);
  }

  void simplify_settings() override {
    // Direct copy of Cycles 5.2.1 MetallicBsdfNode::simplify_settings.
    if (is_isotropic()) {
      disconnect_input(input("Tangent"));
    }
  }

  void compile(SVMCompiler &compiler) override {
    const auto distribution = metallic_distribution(this);
    const auto fresnel_type = metallic_fresnel_type(this);
    if (!distribution || !fresnel_type) {
      compiler.fail("Cycles Metallic BSDF enum property is not migrated exactly");
      return;
    }
    compiler.add_bsdf_node(
        SVMNodeClosureBsdf{
            .closure_type = *fresnel_type,
            .mix_weight_offset = compiler.closure_mix_weight_offset(),
            ._pad = {0u, 0u, 0u}},
        SVMNodeMetallicBsdfData{
            .distribution = *distribution,
            .base_ior = *fresnel_type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR
                            ? compiler.input_float3("IOR")
                            : compiler.input_float3("BaseColor"),
            .edge_tint_k = *fresnel_type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR
                               ? compiler.input_float3("Extinction")
                               : compiler.input_float3("EdgeTint"),
            .roughness = compiler.input_float("Roughness"),
            .anisotropy = compiler.input_float("Anisotropy"),
            .rotation = compiler.input_float("Rotation"),
            .thin_film_thickness =
                compiler.input_float("ThinFilmThickness"),
            .thin_film_ior = compiler.input_float("ThinFilmIOR"),
            .normal_offset = compiler.input_link("Normal"),
            .tangent_offset = compiler.input_link("Tangent"),
            ._pad = {0u, 0u}});
  }
};

class SubsurfaceScatteringNode final : public BsdfNode {
public:
  SubsurfaceScatteringNode() noexcept
      : BsdfNode{CLOSURE_BSSRDF_RANDOM_WALK_ID} {}

  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return subsurface_method(this, "Method").value_or(CLOSURE_NONE_ID);
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    const auto method = subsurface_method(this, "Method");
    if (!method) {
      return ClosureUsage{};
    }
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(*method);
    usage.surface_closure_mask =
        ClosureUsage::bit(*method) | ClosureUsage::bit(CLOSURE_BSDF_DIFFUSE_ID);
    return usage;
  }

  [[nodiscard]] bool has_surface_bssrdf() const noexcept override {
    return true;
  }

  [[nodiscard]] bool has_bssrdf_bump() const noexcept override {
    return has_non_default_normal(this);
  }

  void compile(SVMCompiler &compiler) override {
    const auto method = subsurface_method(this, "Method");
    if (!method) {
      compiler.fail("Cycles BSSRDF method is not migrated exactly");
      return;
    }
    compile_bsdf(
        compiler, *method,
        SVMNodeBssrdfData{
            .radius = compiler.input_float3("Radius"),
            .scale = compiler.input_float("Scale"),
            .ior = compiler.input_float("IOR"),
            .anisotropy = compiler.input_float("Anisotropy"),
            .roughness = compiler.input_float("Roughness"),
            .normal_offset = compiler.input_link("Normal"),
            ._pad = {0u, 0u, 0u}});
  }
};

class PrincipledBsdfNode final : public GraphNode {
public:
  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return CLOSURE_BSDF_PRINCIPLED_ID;
  }

private:
  [[nodiscard]] bool has_nonzero_weight(std::string_view name) const noexcept {
    const auto *weight = input(name);
    if (weight == nullptr || weight->link != nullptr) {
      return true;
    }
    const auto value = literal<float>(weight, contract::SocketType::floating);
    return !value || *value >= CLOSURE_WEIGHT_CUTOFF;
  }

  [[nodiscard]] bool thin_wall() const noexcept {
    const auto *socket = input("ThinWall");
    if (socket == nullptr || socket->link != nullptr || !socket->value) {
      return false;
    }
    if (const auto *value = std::get_if<bool>(&socket->value->value)) {
      return *value;
    }
    if (const auto *value =
            std::get_if<std::int64_t>(&socket->value->value)) {
      return *value != 0;
    }
    if (const auto *value =
            std::get_if<std::uint64_t>(&socket->value->value)) {
      return *value != 0u;
    }
    return false;
  }

  [[nodiscard]] bool has_surface_emission() const noexcept override {
    const auto *color = input("EmissionColor");
    const auto *strength = input("EmissionStrength");
    const auto color_value =
        literal<Vec3f>(color, contract::SocketType::color);
    const auto strength_value =
        literal<float>(strength, contract::SocketType::floating);
    const auto color_nonzero =
        color != nullptr &&
        (color->link != nullptr ||
         (color_value && std::max({color_value->x, color_value->y,
                                  color_value->z}) > CLOSURE_WEIGHT_CUTOFF));
    const auto strength_nonzero =
        strength != nullptr &&
        (strength->link != nullptr ||
         (strength_value && *strength_value > CLOSURE_WEIGHT_CUTOFF));
    return color_nonzero && strength_nonzero;
  }

  [[nodiscard]] bool has_surface_bssrdf() const noexcept override {
    if (thin_wall() || !has_nonzero_weight("SubsurfaceWeight")) {
      return false;
    }
    const auto *scale = input("SubsurfaceScale");
    const auto value =
        literal<float>(scale, contract::SocketType::floating);
    return scale == nullptr || scale->link != nullptr || !value || *value != 0.0f;
  }

  [[nodiscard]] bool has_positive_weight(std::string_view name) const noexcept {
    const auto *weight = input(name);
    if (weight == nullptr || weight->link != nullptr) {
      return true;
    }
    const auto value = literal<float>(weight, contract::SocketType::floating);
    return !value || !std::isfinite(*value) || *value > CLOSURE_WEIGHT_CUTOFF;
  }

  [[nodiscard]] bool is_always_unit_weight(
      std::string_view name) const noexcept {
    const auto *weight = input(name);
    if (weight == nullptr || weight->link != nullptr) {
      return false;
    }
    const auto value = literal<float>(weight, contract::SocketType::floating);
    return value && std::isfinite(*value) && *value >= 1.0f;
  }

  [[nodiscard]] std::optional<std::uint8_t> thin_wall_scattering() const noexcept {
    using Data = SVMNodePrincipledBsdfData;
    const auto mode = string_property(this, "ThinWallScattering");
    if (!mode || mode == "AUTO") {
      return open_pbr_layers() ? Data::sheet_multi : Data::sheet_cycles;
    }
    if (mode == "SINGLE") { return Data::sheet_single; }
    if (mode == "MULTI") { return Data::sheet_multi; }
    if (mode == "CYCLES") { return Data::sheet_cycles; }
    return std::nullopt;
  }

  [[nodiscard]] bool open_pbr_layers() const noexcept {
    return string_property(this, "LayerModel") == "OPENPBR";
  }

  [[nodiscard]] bool thin_wall_possible() const noexcept {
    const auto *socket = input("ThinWall");
    return socket == nullptr || socket->link != nullptr || thin_wall();
  }

  [[nodiscard]] bool alpha_transmission() const noexcept {
    return string_property(this, "AlphaMode") == "TRANSMISSION";
  }

  [[nodiscard]] bool metal_constant_color() const noexcept {
    return string_property(this, "ReflectanceModel") == "METAL_CONSTANT_COLOR";
  }

  [[nodiscard]] bool specular_rgb_f0() const noexcept {
    return string_property(this, "ReflectanceModel") == "SPECULAR_RGB_F0";
  }

  [[nodiscard]] uint8_t principled_flags() const noexcept {
    using Data = SVMNodePrincipledBsdfData;
    uint8_t flags = 0u;
    if (alpha_transmission() && alpha_may_be_transparent()) {
      flags |= Data::alpha_transmission;
    }
    if (metal_constant_color()) {
      flags |= Data::metal_constant_color;
    }
    if (specular_rgb_f0()) { flags |= Data::specular_rgb_f0; }
    if (string_property(this, "ReflectanceModel") == "WEIGHTED_REFLECTION" &&
        (is_nonhalf_float("SpecularIORLevel") || is_nonunit_color("SpecularTint"))) {
      flags |= Data::weighted_reflection;
    }
    if (string_property(this, "TransmissionColorMode") == "INDEPENDENT") {
      flags |= Data::independent_transmission;
    }
    if (string_property(this, "SubsurfaceColorMode") == "INDEPENDENT" &&
        has_positive_weight("SubsurfaceWeight")) {
      flags |= Data::independent_subsurface;
    }
    const auto model = string_property(this, "AnisotropyModel");
    if (model == "OPENPBR" || model == "STANDARD_SURFACE") {
      flags |= Data::anisotropic_transmission;
      if (model == "OPENPBR") { flags |= Data::open_pbr_anisotropy; }
    }
    return flags;
  }

  [[nodiscard]] bool alpha_may_be_transparent() const noexcept {
    const auto *alpha = input("Alpha");
    if (alpha == nullptr || alpha->link != nullptr) {
      return true;
    }
    const auto value = literal<float>(alpha, contract::SocketType::floating);
    return !value || !std::isfinite(*value) || *value < 1.0f;
  }

  [[nodiscard]] bool thin_film_possible() const noexcept {
    const auto *thickness = input("ThinFilmThickness");
    if (thickness == nullptr || thickness->link != nullptr) {
      return true;
    }
    const auto value =
        literal<float>(thickness, contract::SocketType::floating);
    return !value || !std::isfinite(*value) ||
           *value > THINFILM_THICKNESS_CUTOFF;
  }

  [[nodiscard]] bool anisotropic_possible() const noexcept {
    const auto *anisotropic = input("Anisotropic");
    if (anisotropic == nullptr || anisotropic->link != nullptr) {
      return true;
    }
    const auto value =
        literal<float>(anisotropic, contract::SocketType::floating);
    return !value || !std::isfinite(*value) || *value > 0.0f;
  }

  [[nodiscard]] bool diffuse_oren_nayar_possible() const noexcept {
    const auto *roughness = input("DiffuseRoughness");
    if (roughness == nullptr || roughness->link != nullptr) {
      return true;
    }
    const auto value =
        literal<float>(roughness, contract::SocketType::floating);
    return !value || !std::isfinite(*value) || *value >= 1.0e-5f;
  }

  [[nodiscard]] bool emission_possible() const noexcept {
    const auto *color = input("EmissionColor");
    const auto *strength = input("EmissionStrength");
    const auto color_value =
        literal<Vec3f>(color, contract::SocketType::color);
    const auto strength_value =
        literal<float>(strength, contract::SocketType::floating);
    const auto color_zero =
        color != nullptr && color->link == nullptr && color_value &&
        color_value->x == 0.0f && color_value->y == 0.0f &&
        color_value->z == 0.0f;
    const auto strength_zero =
        strength != nullptr && strength->link == nullptr && strength_value &&
        *strength_value == 0.0f;
    return !color_zero && !strength_zero;
  }

  [[nodiscard]] bool is_nonunit_color(std::string_view name) const noexcept {
    const auto *s = input(name);
    if (s == nullptr || s->link != nullptr) {
      return true;
    }
    const auto v = literal<Vec3f>(s, contract::SocketType::color);
    return !v || !std::isfinite(v->x) || !std::isfinite(v->y) ||
           !std::isfinite(v->z) || v->x != 1.0f || v->y != 1.0f ||
           v->z != 1.0f;
  }

  [[nodiscard]] bool is_nonhalf_float(std::string_view name) const noexcept {
    const auto *s = input(name);
    if (s == nullptr || s->link != nullptr) {
      return true;
    }
    const auto v = literal<float>(s, contract::SocketType::floating);
    return !v || !std::isfinite(*v) || *v != 0.5f;
  }

  [[nodiscard]] bool specular_needs_generalized_schlick() const noexcept {
    if (specular_rgb_f0() || is_nonunit_color("SpecularTint") || thin_film_possible() ||
        is_nonhalf_float("SpecularIORLevel") ||
        (alpha_transmission() && alpha_may_be_transparent())) {
      return true;
    }
    const auto *ior = input("IOR");
    if (ior == nullptr || ior->link != nullptr) {
      return true;
    }
    const auto ior_val = literal<float>(ior, contract::SocketType::floating);
    return !ior_val || !std::isfinite(*ior_val) || *ior_val <= 1.0f;
  }

public:
  [[nodiscard]] std::uint32_t
  get_surface_closure_slots() const noexcept override {
    auto slots = std::uint32_t{};
    if (alpha_may_be_transparent()) {
      slots += 1u;
    }
    if (has_positive_weight("SheenWeight")) {
      slots += 1u;
    }
    if (has_positive_weight("CoatWeight")) {
      slots += 1u;
    }
    const auto full_metallic = is_always_unit_weight("Metallic");
    if (has_positive_weight("Metallic")) {
      slots += 2u;
    }
    if (!full_metallic) {
      const auto full_transmission =
          is_always_unit_weight("TransmissionWeight");
      if (has_positive_weight("TransmissionWeight")) {
        slots += 2u;
      }
      if (!full_transmission) {
        slots += (metal_constant_color() || specular_needs_generalized_schlick())
                     ? 2u : 1u;
        const auto full_subsurface = is_always_unit_weight("SubsurfaceWeight");
        if (has_positive_weight("SubsurfaceWeight") &&
            (has_surface_bssrdf() || thin_wall_possible())) {
          slots += 2u;
        }
        if (!full_subsurface) {
          slots += 1u;
        }
      }
    }
    return std::clamp(slots, 1u, 12u);
  }

  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    const auto distribution = principled_distribution(this);
    const auto method = subsurface_method(this, "SubsurfaceMethod");
    if (!distribution || !method) {
      return ClosureUsage{};
    }
    auto usage = ClosureUsage::none();
    usage.svm_bsdf_node_mask = ClosureUsage::bit(CLOSURE_BSDF_PRINCIPLED_ID);
    if (*distribution == CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID) {
      usage.principled_mask |= ClosureUsage::principled_multi_ggx;
    } else {
      usage.principled_mask |= ClosureUsage::principled_single_ggx;
    }

    const auto *coat_normal_in = input("CoatNormal");
    const bool has_coat_normal =
        coat_normal_in != nullptr && coat_normal_in->has_linked_value();

    if (alpha_may_be_transparent()) {
      usage.principled_mask |= ClosureUsage::principled_alpha;
      // Optical transmission and coverage consume different closure
      // types. Only coverage contributes to straight shadow transmittance.
      if (alpha_transmission()) {
        usage.principled_mask |= ClosureUsage::principled_alpha_transmission;
        usage.surface_closure_mask |=
            ClosureUsage::bit(CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID);
        usage.microfacet_fresnel_mask |=
            ClosureUsage::fresnel_none | ClosureUsage::fresnel_dielectric;
      } else {
        usage.surface_closure_mask |=
            ClosureUsage::bit(CLOSURE_BSDF_TRANSPARENT_ID);
      }
    }
    if (has_positive_weight("SheenWeight")) {
      usage.principled_mask |= ClosureUsage::principled_sheen;
      if (open_pbr_layers()) {
        usage.principled_mask |= ClosureUsage::principled_open_pbr_layers;
      }
      usage.surface_closure_mask |= ClosureUsage::bit(CLOSURE_BSDF_SHEEN_ID);
      if (has_coat_normal && has_positive_weight("CoatWeight")) {
        usage.principled_mask |= ClosureUsage::principled_coat_normal;
      }
    }
    if (has_positive_weight("CoatWeight")) {
      usage.principled_mask |= ClosureUsage::principled_coat;
      usage.surface_closure_mask |=
          ClosureUsage::bit(CLOSURE_BSDF_MICROFACET_GGX_ID);
      usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_dielectric;
      if (has_positive_weight("CoatAnisotropic")) {
        usage.principled_mask |= ClosureUsage::principled_coat_anisotropic;
        usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_anisotropic;
      }
      if (is_nonunit_color("CoatTint")) {
        usage.principled_mask |= ClosureUsage::principled_coat_tint;
      }
      if (is_nonunit_color("CoatBaseAttenuation")) {
        usage.principled_mask |= ClosureUsage::principled_coat_base_attenuation;
      }
      if (has_coat_normal) {
        usage.principled_mask |= ClosureUsage::principled_coat_normal;
      }
    }
    if (emission_possible()) {
      usage.principled_mask |= ClosureUsage::principled_emission;
    }
    if (anisotropic_possible()) {
      usage.principled_mask |= ClosureUsage::principled_anisotropic;
      if ((principled_flags() & SVMNodePrincipledBsdfData::anisotropic_transmission) != 0u) {
        usage.principled_mask |= ClosureUsage::principled_anisotropic_transmission;
      }
      usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_anisotropic;
    }
    if (thin_film_possible()) {
      usage.principled_mask |= ClosureUsage::principled_thin_film;
    }
    if (is_nonhalf_float("SpecularIORLevel")) {
      usage.principled_mask |= ClosureUsage::principled_nondefault_specular_ior;
    }
    if (is_nonunit_color("SpecularTint")) {
      usage.principled_mask |= ClosureUsage::principled_specular_tint;
    }
    if ((principled_flags() & SVMNodePrincipledBsdfData::weighted_reflection) != 0u) {
      usage.principled_mask |= ClosureUsage::principled_weighted_reflection;
    }

    if (metal_constant_color() || specular_rgb_f0()) {
      usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_turquin_schlick |
                                       ClosureUsage::fresnel_positive_exponent;
    }
    // The metallic workflow also defines the pure dielectric endpoint.
    if (metal_constant_color()) {
      usage.principled_mask |= ClosureUsage::principled_metal_constant_color;
    }
    const auto full_metallic = is_always_unit_weight("Metallic");
    if (has_positive_weight("Metallic")) {
      usage.principled_mask |= ClosureUsage::principled_metallic;
      usage.surface_closure_mask |=
          ClosureUsage::bit(CLOSURE_BSDF_MICROFACET_GGX_ID);
      usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_f82_tint;
    }

    const auto may_thin_wall = thin_wall_possible();
    if (may_thin_wall) {
      usage.principled_mask |= ClosureUsage::principled_thin_wall;
    }

    if (!full_metallic) {
      const auto full_transmission =
          is_always_unit_weight("TransmissionWeight");
      if (has_positive_weight("TransmissionWeight")) {
        usage.principled_mask |= ClosureUsage::principled_transmission;
        if ((principled_flags() & SVMNodePrincipledBsdfData::independent_transmission) != 0u) {
          usage.principled_mask |= ClosureUsage::principled_independent_transmission;
        }
        if (may_thin_wall) {
          const auto mode = thin_wall_scattering();
          usage.principled_mask |= mode == SVMNodePrincipledBsdfData::sheet_multi
              ? ClosureUsage::principled_sheet_multi
              : mode == SVMNodePrincipledBsdfData::sheet_single
                    ? ClosureUsage::principled_sheet_single
                    : ClosureUsage::principled_sheet_cycles;
          if (open_pbr_layers()) {
            usage.principled_mask |= ClosureUsage::principled_open_pbr_layers;
          }
          usage.surface_closure_mask |=
              ClosureUsage::bit(CLOSURE_BSDF_MICROFACET_GGX_ID) |
              ClosureUsage::bit(CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID) |
              ClosureUsage::bit(CLOSURE_BSDF_TRANSPARENT_ID);
          usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_none;
        }
        if (!thin_wall()) {
          usage.surface_closure_mask |=
              ClosureUsage::bit(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
          usage.microfacet_fresnel_mask |=
              ClosureUsage::fresnel_generalized_schlick |
              ClosureUsage::fresnel_custom_generalized_schlick;
        }
      }

      if (!full_transmission) {
        // Specular
        usage.surface_closure_mask |=
            ClosureUsage::bit(CLOSURE_BSDF_MICROFACET_GGX_ID);
        if (specular_needs_generalized_schlick()) {
          usage.principled_mask |= ClosureUsage::principled_generalized_specular;
          if (specular_rgb_f0()) {
            usage.principled_mask |= ClosureUsage::principled_specular_rgb_f0;
            usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_positive_exponent;
          } else {
            // The VM can select the pure dielectric fast path after evaluating
            // linked inputs. Keep its Fresnel code even in a table containing
            // only materials that might need generalized Schlick.
            usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_dielectric;
          }
          usage.microfacet_fresnel_mask |=
              ClosureUsage::fresnel_generalized_schlick;
        } else {
          usage.microfacet_fresnel_mask |= ClosureUsage::fresnel_dielectric;
        }

        const auto oren_nayar = diffuse_oren_nayar_possible();
        if (oren_nayar) {
          usage.principled_mask |= ClosureUsage::principled_oren_nayar;
        }

        const auto full_subsurface = is_always_unit_weight("SubsurfaceWeight");
        if (has_positive_weight("SubsurfaceWeight")) {
          usage.principled_mask |= ClosureUsage::principled_subsurface;
          if ((principled_flags() & SVMNodePrincipledBsdfData::independent_subsurface) != 0u) {
            usage.principled_mask |= ClosureUsage::principled_independent_subsurface;
          }
          if (has_surface_bssrdf()) {
            usage.surface_closure_mask |=
                ClosureUsage::bit(*method) |
                ClosureUsage::bit(CLOSURE_BSDF_DIFFUSE_ID);
          }
          if (may_thin_wall) {
            usage.surface_closure_mask |=
                ClosureUsage::bit(CLOSURE_BSDF_DIFFUSE_ID) |
                ClosureUsage::bit(CLOSURE_BSDF_TRANSLUCENT_ID);
            if (oren_nayar) {
              usage.surface_closure_mask |=
                  ClosureUsage::bit(CLOSURE_BSDF_OREN_NAYAR_ID) |
                  ClosureUsage::bit(CLOSURE_BSDF_ROUGH_TRANSLUCENT_ID);
            }
          }
        }

        if (!full_subsurface) {
          const auto *roughness = input("DiffuseRoughness");
          const auto roughness_val =
              literal<float>(roughness, contract::SocketType::floating);
          if (!roughness_val || !std::isfinite(*roughness_val) ||
              *roughness_val < 1.0e-5f) {
            usage.surface_closure_mask |=
                ClosureUsage::bit(CLOSURE_BSDF_DIFFUSE_ID);
          }
          if (oren_nayar) {
            usage.surface_closure_mask |=
                ClosureUsage::bit(CLOSURE_BSDF_OREN_NAYAR_ID);
          }
        }
      }
    }
    return usage;
  }

  [[nodiscard]] std::uint32_t get_feature() const noexcept override {
    return GraphNode::get_feature() | kernel_feature_node_bsdf;
  }

  [[nodiscard]] bool has_spatial_varying() const noexcept override {
    return true;
  }

  [[nodiscard]] bool has_attribute_dependency() const noexcept override {
    return true;
  }

  [[nodiscard]] bool has_bump() const noexcept override {
    return has_non_default_normal(this);
  }

  [[nodiscard]] bool has_bssrdf_bump() const noexcept override {
    return has_surface_bssrdf() && has_bump();
  }

  [[nodiscard]] bool has_surface_transparent() const noexcept override {
    const auto *alpha = input("Alpha");
    const auto alpha_value =
        literal<float>(alpha, contract::SocketType::floating);
    if (!alpha_transmission() && alpha != nullptr &&
        (alpha->link != nullptr ||
         (alpha_value && *alpha_value < 1.0f - CLOSURE_WEIGHT_CUTOFF))) {
      return true;
    }

    const auto *thin = input("ThinWall");
    const auto thin_possible =
        thin != nullptr && (thin->link != nullptr || thin_wall());
    if (!thin_possible || !has_nonzero_weight("TransmissionWeight")) {
      return false;
    }
    const auto *roughness = input("Roughness");
    const auto *ior = input("IOR");
    if (roughness == nullptr || ior == nullptr ||
        roughness->link != nullptr || ior->link != nullptr) {
      return true;
    }
    const auto roughness_value =
        literal<float>(roughness, contract::SocketType::floating);
    const auto ior_value = literal<float>(ior, contract::SocketType::floating);
    if (!roughness_value || !ior_value) {
      return true;
    }
    const auto alpha_roughness = *roughness_value * *roughness_value;
    // Keep the non-camera Transparent shortcut consistent with the
    // widths used by principled_thin_wall_setup.
    if (open_pbr_layers()) {
      return alpha_roughness * alpha_roughness <= 2.0e-10f;
    }
    const auto eta = *ior_value;
    const auto eta_minus_half = eta - 0.5f;
    const auto eta_squared = eta * eta;
    const auto radicand =
        3.4f * (eta - 1.0f) * eta_minus_half * eta_minus_half /
        (eta_squared * eta);
    const auto transmission_roughness = std::clamp(
        alpha_roughness * std::sqrt(radicand), 0.0f, 1.0f);
    return transmission_roughness * transmission_roughness <= 2.0e-10f;
  }

  [[nodiscard]] bool equals(const GraphNode &) const noexcept override {
    return false;
  }

  [[nodiscard]] ShaderNodeType shader_node_type() const noexcept override {
    return NODE_CLOSURE_BSDF;
  }

  void attributes(const GraphAttributeContext &context,
                  AttributeRequestSet &requests) const override {
    const auto *tangent = input("Tangent");
    if (context.has_surface_link() && tangent != nullptr &&
        tangent->link == nullptr) {
      requests.add(ATTR_STD_GENERATED);
    }
    GraphNode::attributes(context, requests);
  }

  void simplify_settings() override {
    if (!has_surface_emission()) {
      disconnect_input(input("EmissionColor"));
      disconnect_input(input("EmissionStrength"));
    }

    if (thin_wall()) {
      disconnect_input(input("SubsurfaceRadius"));
      disconnect_input(input("SubsurfaceScale"));
      disconnect_input(input("SubsurfaceIOR"));
    } else if (!has_surface_bssrdf()) {
      disconnect_input(input("SubsurfaceWeight"));
      disconnect_input(input("SubsurfaceRadius"));
      disconnect_input(input("SubsurfaceScale"));
      disconnect_input(input("SubsurfaceIOR"));
      disconnect_input(input("SubsurfaceAnisotropy"));
    }

    if (!has_nonzero_weight("CoatWeight")) {
      disconnect_input(input("CoatWeight"));
      disconnect_input(input("CoatIOR"));
      disconnect_input(input("CoatRoughness"));
      disconnect_input(input("CoatTint"));
      disconnect_input(input("CoatBaseAttenuation"));
    }
    if (!has_positive_weight("CoatWeight") || !has_positive_weight("CoatAnisotropic")) {
      disconnect_input(input("CoatAnisotropic"));
      disconnect_input(input("CoatTangent"));
    }
    if (!has_nonzero_weight("SheenWeight")) {
      disconnect_input(input("SheenWeight"));
      disconnect_input(input("SheenRoughness"));
      disconnect_input(input("SheenTint"));
    }
    if (!has_nonzero_weight("Anisotropic")) {
      disconnect_input(input("Anisotropic"));
      disconnect_input(input("AnisotropicRotation"));
      disconnect_input(input("Tangent"));
    }
    if (!has_nonzero_weight("ThinFilmThickness")) {
      disconnect_input(input("ThinFilmThickness"));
      disconnect_input(input("ThinFilmIOR"));
    }
  }

  void compile(SVMCompiler &compiler) override {
    const auto distribution = principled_distribution(this);
    const auto method = subsurface_method(this, "SubsurfaceMethod");
    if (!distribution || !method) {
      compiler.fail("Cycles Principled BSDF enum property is not migrated exactly");
      return;
    }
    const auto tangent_offset =
        has_nonzero_weight("Anisotropic")
            ? compiler.input_link("Tangent")
            : SVM_STACK_INVALID;
    const auto flags = principled_flags();
    auto options = compiler.input_int("ThinWall");
    if (has_positive_weight("CoatWeight") && is_nonunit_color("CoatBaseAttenuation")) {
      options = SVMNodePrincipledBsdfData::with_coat_base_attenuation(
          options, compiler.input_stack("CoatBaseAttenuation"));
    }
    if ((flags & SVMNodePrincipledBsdfData::independent_transmission) != 0u) {
      const auto tint = is_nonunit_color("TransmissionTint")
                            ? compiler.input_stack("TransmissionTint")
                            : SVM_STACK_INVALID;
      options = SVMNodePrincipledBsdfData::with_transmission_tint(options, tint);
    }
    if ((flags & SVMNodePrincipledBsdfData::independent_subsurface) != 0u) {
      options = SVMNodePrincipledBsdfData::with_subsurface_color(
          options, compiler.input_stack("SubsurfaceColor"));
    }
    SVMNodeClosureBsdf header{
        .closure_type = CLOSURE_BSDF_PRINCIPLED_ID,
        .mix_weight_offset = compiler.closure_mix_weight_offset(),
        ._pad = {0u, 0u, 0u}};
    if (thin_wall_possible() && has_positive_weight("TransmissionWeight")) {
      const auto mode = thin_wall_scattering();
      if (!mode) {
        compiler.fail("Unknown Principled ThinWallScattering mode");
        return;
      }
      header._pad[0] |= *mode;
    }
    if (open_pbr_layers() && (has_positive_weight("SheenWeight") ||
                              (thin_wall_possible() && has_positive_weight("TransmissionWeight")))) {
      header = SVMNodePrincipledBsdfData::with_open_pbr_layers(header);
    }
    if (has_positive_weight("CoatWeight") && has_positive_weight("CoatAnisotropic")) {
      const auto amount = compiler.input_stack("CoatAnisotropic");
      header = SVMNodePrincipledBsdfData::with_coat_anisotropy(
          header, amount, compiler.input_link("CoatTangent"));
    }
    compiler.add_bsdf_node(
        header,
        SVMNodePrincipledBsdfData{
            .distribution = *distribution,
            .ior = compiler.input_float("IOR"),
            .roughness = compiler.input_float("Roughness"),
            .sheen_weight = compiler.input_float("SheenWeight"),
            .coat_weight = compiler.input_float("CoatWeight"),
            .metallic = compiler.input_float("Metallic"),
            .transmission_weight = compiler.input_float("TransmissionWeight"),
            .subsurface_weight = compiler.input_float("SubsurfaceWeight"),
            .base_color = compiler.input_float3("BaseColor"),
            .alpha = compiler.input_float("Alpha"),
            .diffuse_roughness = compiler.input_float("DiffuseRoughness"),
            .normal_offset = compiler.input_link("Normal"),
            .tangent_offset = tangent_offset,
            .coat_normal_offset = compiler.input_link("CoatNormal"),
            .flags = flags,
            .specular_tint = compiler.input_float3("SpecularTint"),
            .specular_ior_level = compiler.input_float("SpecularIORLevel"),
            .anisotropic = compiler.input_float("Anisotropic"),
            .anisotropic_rotation =
                compiler.input_float("AnisotropicRotation"),
            .emission_color = compiler.input_float3("EmissionColor"),
            .emission_strength = compiler.input_float("EmissionStrength"),
            .sheen_tint = compiler.input_float3("SheenTint"),
            .sheen_roughness = compiler.input_float("SheenRoughness"),
            .coat_tint = compiler.input_float3("CoatTint"),
            .coat_roughness = compiler.input_float("CoatRoughness"),
            .coat_ior = compiler.input_float("CoatIOR"),
            .subsurface_method = *method,
            .subsurface_radius = compiler.input_float3("SubsurfaceRadius"),
            .subsurface_scale = compiler.input_float("SubsurfaceScale"),
            .subsurface_ior = compiler.input_float("SubsurfaceIOR"),
            .subsurface_anisotropy =
                compiler.input_float("SubsurfaceAnisotropy"),
            .thin_film_thickness =
                compiler.input_float("ThinFilmThickness"),
            .thin_film_ior = compiler.input_float("ThinFilmIOR"),
            .thin_wall = options});
  }
};

class HoldoutNode final : public GraphNode {
public:
  [[nodiscard]] ClosureType get_closure_type() const noexcept override {
    return CLOSURE_HOLDOUT_ID;
  }
  [[nodiscard]] ClosureUsage
  get_surface_closure_usage() const noexcept override {
    auto usage = ClosureUsage::none();
    usage.surface_closure_mask = ClosureUsage::bit(CLOSURE_HOLDOUT_ID);
    return usage;
  }
  [[nodiscard]] bool is_linear_operation() const noexcept override { return true; }
  void compile(SVMCompiler &compiler) override {
    compiler.add_node(this, NODE_CLOSURE_SET_WEIGHT,
                      SVMNodeClosureSetWeight{.rgb = {1.0f, 1.0f, 1.0f}});
    compiler.add_node(this, NODE_CLOSURE_HOLDOUT,
                      SVMNodeClosureHoldout{.mix_weight_offset = compiler.closure_mix_weight_offset(),
                                           ._pad = {0u, 0u, 0u}});
  }
};

class EmissionNode final : public GraphNode {
public:
  [[nodiscard]] std::uint32_t get_feature() const noexcept override {
    return GraphNode::get_feature() | kernel_feature_node_emission;
  }

  [[nodiscard]] bool has_volume_support() const noexcept override {
    return true;
  }

  [[nodiscard]] bool has_surface_emission() const noexcept override {
    return true;
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    return true;
  }

  void constant_fold(const ConstantFolder &folder) override {
    auto *color = input("Color");
    auto *strength = input("Strength");
    const auto color_value =
        literal<Vec3f>(color, contract::SocketType::color);
    const auto strength_value =
        literal<float>(strength, contract::SocketType::floating);
    if ((color_value && *color_value == Vec3f{}) ||
        (strength_value && *strength_value == 0.0f)) {
      folder.discard();
    }
  }

  void compile(SVMCompiler &compiler) override {
    auto *color = input("Color");
    auto *strength = input("Strength");
    if (color == nullptr || strength == nullptr) {
      compiler.fail("Cycles Emission inputs are absent");
      return;
    }
    if (color->link != nullptr || strength->link != nullptr) {
      compiler.add_node(
          this, NODE_EMISSION_WEIGHT,
          SVMNodeEmissionWeight{.color = compiler.input_float3("Color"),
                                .strength =
                                    compiler.input_float("Strength")});
    } else {
      const auto c = literal<Vec3f>(color, contract::SocketType::color);
      const auto s =
          literal<float>(strength, contract::SocketType::floating);
      if (!c || !s) {
        compiler.fail("Cycles Emission inputs are ill typed");
        return;
      }
      compiler.add_node(
          this, NODE_CLOSURE_SET_WEIGHT,
          SVMNodeClosureSetWeight{.rgb = packed_float3{
                                      c->x * *s, c->y * *s, c->z * *s}});
    }
    compiler.add_node(
        this, NODE_CLOSURE_EMISSION,
        SVMNodeClosureEmission{
            .mix_weight_offset = compiler.closure_mix_weight_offset(),
            ._pad = {0u, 0u, 0u}});
  }
};

class BackgroundNode final : public GraphNode {
public:
  [[nodiscard]] std::uint32_t get_feature() const noexcept override {
    return GraphNode::get_feature() | kernel_feature_node_emission;
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    return true;
  }

  void constant_fold(const ConstantFolder &folder) override {
    auto *color = input("Color");
    auto *strength = input("Strength");
    const auto color_value =
        literal<Vec3f>(color, contract::SocketType::color);
    const auto strength_value =
        literal<float>(strength, contract::SocketType::floating);
    if ((color_value && *color_value == Vec3f{}) ||
        (strength_value && *strength_value == 0.0f)) {
      folder.discard();
    }
  }

  void compile(SVMCompiler &compiler) override {
    auto *color = input("Color");
    auto *strength = input("Strength");
    if (color == nullptr || strength == nullptr) {
      compiler.fail("Cycles Background inputs are absent");
      return;
    }
    if (color->link != nullptr || strength->link != nullptr) {
      compiler.add_node(
          this, NODE_EMISSION_WEIGHT,
          SVMNodeEmissionWeight{.color = compiler.input_float3("Color"),
                                .strength =
                                    compiler.input_float("Strength")});
    } else {
      const auto c = literal<Vec3f>(color, contract::SocketType::color);
      const auto s =
          literal<float>(strength, contract::SocketType::floating);
      if (!c || !s) {
        compiler.fail("Cycles Background inputs are ill typed");
        return;
      }
      compiler.add_node(
          this, NODE_CLOSURE_SET_WEIGHT,
          SVMNodeClosureSetWeight{.rgb = packed_float3{
                                      c->x * *s, c->y * *s, c->z * *s}});
    }
    compiler.add_node(
        this, NODE_CLOSURE_BACKGROUND,
        SVMNodeClosureBackground{
            .mix_weight_offset = compiler.closure_mix_weight_offset(),
            ._pad = {0u, 0u, 0u}});
  }
};

} // namespace

std::unique_ptr<GraphNode>
make_closure_graph_node(std::string_view type) {
  if (type == node_type::holdout) {
    return std::make_unique<HoldoutNode>();
  }
  if (type == node_type::background) {
    return std::make_unique<BackgroundNode>();
  }
  if (type == node_type::diffuse_bsdf) {
    return std::make_unique<DiffuseBsdfNode>();
  }
  if (type == node_type::translucent_bsdf) {
    return std::make_unique<TranslucentBsdfNode>();
  }
  if (type == node_type::transparent_bsdf) {
    return std::make_unique<TransparentBsdfNode>();
  }
  if (type == node_type::sheen_bsdf) {
    return std::make_unique<SheenBsdfNode>();
  }
  if (type == node_type::scattering_bsdf) {
    return std::make_unique<ScatteringBsdfNode>();
  }
  if (type == node_type::measured_bsdf) {
    return std::make_unique<MeasuredBsdfNode>();
  }
  if (type == node_type::toon_bsdf) {
    return std::make_unique<ToonBsdfNode>();
  }
  if (type == node_type::ray_portal_bsdf) {
    return std::make_unique<RayPortalBsdfNode>();
  }
  if (type == node_type::hair_bsdf) {
    return std::make_unique<HairBsdfNode>();
  }
  if (type == node_type::principled_hair_bsdf) {
    return std::make_unique<PrincipledHairBsdfNode>();
  }
  if (type == node_type::emission) {
    return std::make_unique<EmissionNode>();
  }
  if (type == node_type::principled_bsdf) {
    return std::make_unique<PrincipledBsdfNode>();
  }
  if (type == node_type::glass_bsdf) {
    return std::make_unique<GlassBsdfNode>();
  }
  if (type == node_type::glossy_bsdf) {
    return std::make_unique<GlossyBsdfNode>();
  }
  if (type == node_type::refraction_bsdf) {
    return std::make_unique<RefractionBsdfNode>();
  }
  if (type == node_type::metallic_bsdf) {
    return std::make_unique<MetallicBsdfNode>();
  }
  if (type == node_type::subsurface_scattering) {
    return std::make_unique<SubsurfaceScatteringNode>();
  }
  return nullptr;
}

std::uint32_t CyclesGraph::get_num_closures() const noexcept {
  // Cycles 5.2.1 ShaderGraph::get_num_closures. Count finalized graph nodes,
  // not SVM instructions, mix occurrences, or only the Surface output tree.
  auto count = std::uint32_t{};
  for (const auto &node : _nodes) {
    const auto type = node->get_closure_type();
    if (type == CLOSURE_NONE_ID) {
      continue;
    }
    if (CLOSURE_IS_BSSRDF(type)) {
      count += 3u;
    } else if (CLOSURE_IS_BSDF_MULTISCATTER(type)) {
      count += 2u;
    } else if (CLOSURE_IS_PRINCIPLED(type)) {
      count += 12u;
    } else if (CLOSURE_IS_VOLUME(type)) {
      count += 32u; // Cycles MAX_VOLUME_STACK_SIZE, not active stack depth.
    } else if (CLOSURE_IS_SCATTERING(type) || type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR ||
               type == CLOSURE_BSDF_F82_CONDUCTOR ||
               type == CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID ||
               type == CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID ||
               type == CLOSURE_BSDF_HAIR_CHIANG_ID ||
               type == CLOSURE_BSDF_HAIR_HUANG_ID) {
      count += 2u;
    } else {
      ++count;
    }
  }
  return count;
}

std::uint32_t GraphNode::get_surface_closure_slots() const noexcept {
  const auto type = get_closure_type();
  if (type == CLOSURE_NONE_ID || CLOSURE_IS_VOLUME(type)) {
    return 0u;
  }
  if (CLOSURE_IS_BSSRDF(type)) {
    return 3u;
  }
  if (CLOSURE_IS_BSDF_MULTISCATTER(type)) {
    return 2u;
  }
  if (CLOSURE_IS_PRINCIPLED(type)) {
    return 12u;
  }
  if (CLOSURE_IS_SCATTERING(type) || type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR ||
      type == CLOSURE_BSDF_F82_CONDUCTOR ||
      type == CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID ||
      type == CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID ||
      type == CLOSURE_BSDF_HAIR_CHIANG_ID ||
      type == CLOSURE_BSDF_HAIR_HUANG_ID) {
    return 2u;
  }
  return 1u;
}

std::uint32_t CyclesGraph::get_num_surface_closures() const noexcept {
  auto count = std::uint32_t{};
  for (const auto &node : _nodes) {
    count += node->get_surface_closure_slots();
  }
  return count;
}

} // namespace psycles::compiler::cycles_svm
