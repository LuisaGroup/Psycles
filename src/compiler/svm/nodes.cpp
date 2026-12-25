/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "nodes/attribute_nodes.h"
#include "nodes/camera_nodes.h"
#include "nodes/closure_nodes.h"
#include "compiler_internal.h"
#include "../graph/constant_fold.h"
#include "../graph/fold_color.h"
#include "../graph/fold_math.h"
#include "nodes/convert_nodes.h"
#include "nodes/fresnel_nodes.h"
#include "nodes/geometry_nodes.h"
#include "nodes/image_nodes.h"
#include "nodes/info_nodes.h"
#include "nodes/ies_nodes.h"
#include "nodes/light_path_nodes.h"
#include "nodes/light_falloff_nodes.h"
#include "nodes/mapping_nodes.h"
#include "nodes/noise_nodes.h"
#include "nodes/normal_nodes.h"
#include "../graph/osl/node.h"
#include "nodes/procedural_texture_nodes.h"
#include "nodes/ramp_nodes.h"
#include "nodes/sky_nodes.h"
#include "nodes/spectral_nodes.h"
#include "nodes/texture_coordinate_nodes.h"
#include "nodes/value_nodes.h"
#include "nodes/vector_nodes.h"
#include "nodes/volume_nodes.h"

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace psycles::compiler::svm {
namespace {

template<typename T>
[[nodiscard]] std::optional<T> literal(const GraphInput *input,
                                       scene::SocketType type) noexcept {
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
      iter->second.type != scene::SocketType::string) {
    return std::nullopt;
  }
  if (const auto *value = std::get_if<std::string>(&iter->second.value)) {
    return *value;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<bool> boolean_property(
    const GraphNode *node, std::string_view name) noexcept {
  const auto iter = node->properties.find(name);
  if (iter == node->properties.end() ||
      iter->second.type != scene::SocketType::boolean) {
    return std::nullopt;
  }
  if (const auto *value = std::get_if<bool>(&iter->second.value)) {
    return *value;
  }
  return std::nullopt;
}


[[nodiscard]] std::optional<NodeMathType>
math_type(const GraphNode *node) noexcept {
  const auto operation = string_property(node, "Operation");
  if (!operation) {
    return std::nullopt;
  }
#define PSYCLES_MATH_TYPE(name, value) \
  if (*operation == name) {                   \
    return value;                             \
  }
  PSYCLES_MATH_TYPE("ADD", NODE_MATH_ADD)
  PSYCLES_MATH_TYPE("SUBTRACT", NODE_MATH_SUBTRACT)
  PSYCLES_MATH_TYPE("MULTIPLY", NODE_MATH_MULTIPLY)
  PSYCLES_MATH_TYPE("DIVIDE", NODE_MATH_DIVIDE)
  PSYCLES_MATH_TYPE("MULTIPLY_ADD", NODE_MATH_MULTIPLY_ADD)
  PSYCLES_MATH_TYPE("POWER", NODE_MATH_POWER)
  PSYCLES_MATH_TYPE("LOGARITHM", NODE_MATH_LOGARITHM)
  PSYCLES_MATH_TYPE("SQRT", NODE_MATH_SQRT)
  PSYCLES_MATH_TYPE("INVERSE_SQRT", NODE_MATH_INV_SQRT)
  PSYCLES_MATH_TYPE("ABSOLUTE", NODE_MATH_ABSOLUTE)
  PSYCLES_MATH_TYPE("EXPONENT", NODE_MATH_EXPONENT)
  PSYCLES_MATH_TYPE("MINIMUM", NODE_MATH_MINIMUM)
  PSYCLES_MATH_TYPE("MAXIMUM", NODE_MATH_MAXIMUM)
  PSYCLES_MATH_TYPE("LESS_THAN", NODE_MATH_LESS_THAN)
  PSYCLES_MATH_TYPE("GREATER_THAN", NODE_MATH_GREATER_THAN)
  PSYCLES_MATH_TYPE("SIGN", NODE_MATH_SIGN)
  PSYCLES_MATH_TYPE("COMPARE", NODE_MATH_COMPARE)
  PSYCLES_MATH_TYPE("SMOOTH_MIN", NODE_MATH_SMOOTH_MIN)
  PSYCLES_MATH_TYPE("SMOOTH_MAX", NODE_MATH_SMOOTH_MAX)
  PSYCLES_MATH_TYPE("ROUND", NODE_MATH_ROUND)
  PSYCLES_MATH_TYPE("FLOOR", NODE_MATH_FLOOR)
  PSYCLES_MATH_TYPE("CEIL", NODE_MATH_CEIL)
  PSYCLES_MATH_TYPE("TRUNC", NODE_MATH_TRUNC)
  PSYCLES_MATH_TYPE("FRACT", NODE_MATH_FRACTION)
  PSYCLES_MATH_TYPE("MODULO", NODE_MATH_MODULO)
  PSYCLES_MATH_TYPE("FLOORED_MODULO", NODE_MATH_FLOORED_MODULO)
  PSYCLES_MATH_TYPE("WRAP", NODE_MATH_WRAP)
  PSYCLES_MATH_TYPE("SNAP", NODE_MATH_SNAP)
  PSYCLES_MATH_TYPE("PINGPONG", NODE_MATH_PINGPONG)
  PSYCLES_MATH_TYPE("SINE", NODE_MATH_SINE)
  PSYCLES_MATH_TYPE("COSINE", NODE_MATH_COSINE)
  PSYCLES_MATH_TYPE("TANGENT", NODE_MATH_TANGENT)
  PSYCLES_MATH_TYPE("ARCSINE", NODE_MATH_ARCSINE)
  PSYCLES_MATH_TYPE("ARCCOSINE", NODE_MATH_ARCCOSINE)
  PSYCLES_MATH_TYPE("ARCTANGENT", NODE_MATH_ARCTANGENT)
  PSYCLES_MATH_TYPE("ARCTAN2", NODE_MATH_ARCTAN2)
  PSYCLES_MATH_TYPE("SINH", NODE_MATH_SINH)
  PSYCLES_MATH_TYPE("COSH", NODE_MATH_COSH)
  PSYCLES_MATH_TYPE("TANH", NODE_MATH_TANH)
  PSYCLES_MATH_TYPE("RADIANS", NODE_MATH_RADIANS)
  PSYCLES_MATH_TYPE("DEGREES", NODE_MATH_DEGREES)
#undef PSYCLES_MATH_TYPE
  return std::nullopt;
}

[[nodiscard]] std::optional<NodeClampType>
clamp_type(const GraphNode *node) noexcept {
  const auto mode = string_property(node, "Mode");
  if (mode == "MINMAX") {
    return NODE_CLAMP_MINMAX;
  }
  if (mode == "RANGE") {
    return NODE_CLAMP_RANGE;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<NodeCombSepColorType>
combsep_color_type(const GraphNode *node) noexcept {
  const auto mode = string_property(node, "Mode");
  if (mode == "RGB") {
    return NODE_COMBSEP_COLOR_RGB;
  }
  if (mode == "HSV") {
    return NODE_COMBSEP_COLOR_HSV;
  }
  if (mode == "HSL") {
    return NODE_COMBSEP_COLOR_HSL;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<NodeMix>
mix_type(const GraphNode *node) noexcept {
  const auto mode = string_property(node, "BlendMode");
  if (mode == "MIX") {
    return NODE_MIX_BLEND;
  }
  if (mode == "ADD") {
    return NODE_MIX_ADD;
  }
  if (mode == "MULTIPLY") {
    return NODE_MIX_MUL;
  }
  if (mode == "SUBTRACT") {
    return NODE_MIX_SUB;
  }
  if (mode == "SCREEN") {
    return NODE_MIX_SCREEN;
  }
  if (mode == "DIVIDE") {
    return NODE_MIX_DIV;
  }
  if (mode == "DIFFERENCE") {
    return NODE_MIX_DIFF;
  }
  if (mode == "DARKEN") {
    return NODE_MIX_DARK;
  }
  if (mode == "LIGHTEN") {
    return NODE_MIX_LIGHT;
  }
  if (mode == "OVERLAY") {
    return NODE_MIX_OVERLAY;
  }
  if (mode == "DODGE") {
    return NODE_MIX_DODGE;
  }
  if (mode == "BURN") {
    return NODE_MIX_BURN;
  }
  if (mode == "HUE") {
    return NODE_MIX_HUE;
  }
  if (mode == "SATURATION") {
    return NODE_MIX_SAT;
  }
  if (mode == "VALUE") {
    return NODE_MIX_VAL;
  }
  if (mode == "COLOR") {
    return NODE_MIX_COL;
  }
  if (mode == "SOFT_LIGHT") {
    return NODE_MIX_SOFT;
  }
  if (mode == "LINEAR_LIGHT") {
    return NODE_MIX_LINEAR;
  }
  if (mode == "EXCLUSION") {
    return NODE_MIX_EXCLUSION;
  }
  return std::nullopt;
}

class UnsupportedNode final : public GraphNode {
public:
  void compile(SVMCompiler &compiler) override {
    compiler.fail("Cycles SVM node family is not migrated: " + type);
  }
};

class UnsupportedBsdfNode final : public GraphNode {
public:
  void compile(SVMCompiler &compiler) override {
    compiler.fail("Cycles SVM node family is not migrated: " + type);
  }

  [[nodiscard]] bool equals(const GraphNode &) const noexcept override {
    return false;
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    return true;
  }

  [[nodiscard]] std::uint32_t get_feature() const noexcept override {
    return GraphNode::get_feature() | kernel_feature_node_bsdf;
  }

  [[nodiscard]] ShaderNodeType shader_node_type() const noexcept override {
    return NODE_CLOSURE_BSDF;
  }
};


class NullNode final : public GraphNode {
public:
  void compile(SVMCompiler &) override {}
};

class AddClosureNode final : public GraphNode {
public:
  void compile(SVMCompiler &) override {}

  void constant_fold(const ConstantFolder &folder) override {
    auto *closure1 = input("Closure1");
    auto *closure2 = input("Closure2");
    if (closure1->link == nullptr) {
      folder.bypass_or_discard(closure2);
    } else if (closure2->link == nullptr) {
      folder.bypass_or_discard(closure1);
    }
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    return true;
  }
};

class MixClosureNode final : public GraphNode {
public:
  void compile(SVMCompiler &) override {}

  void constant_fold(const ConstantFolder &folder) override {
    auto *factor = input("Fac");
    auto *closure1 = input("Closure1");
    auto *closure2 = input("Closure2");
    if (closure1->link == closure2->link) {
      folder.bypass_or_discard(closure1);
    } else if (factor->link == nullptr) {
      const auto value =
          literal<float>(factor, scene::SocketType::floating);
      if (!value) {
        return;
      }
      if (*value <= 0.0f) {
        folder.bypass_or_discard(closure1);
      } else if (*value >= 1.0f) {
        folder.bypass_or_discard(closure2);
      }
    }
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    return true;
  }
};

class OutputNode final : public GraphNode {
public:
  [[nodiscard]] bool equals(const GraphNode &) const noexcept override {
    return false;
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    return true;
  }

  void compile(SVMCompiler &compiler) override {
    if (compiler.output_type() == SHADER_TYPE_DISPLACEMENT) {
      auto *displacement = input("Displacement");
      if (displacement != nullptr && displacement->link != nullptr) {
        compiler.add_node(
            this, NODE_SET_DISPLACEMENT,
            SVMNodeSetDisplacement{
                .fac_offset = compiler.input_link("Displacement"),
                ._pad = {0u, 0u, 0u}});
      }
    }
  }
};

class DisplacementNode final : public GraphNode {
public:
  [[nodiscard]] std::uint32_t get_feature() const noexcept override {
    return kernel_feature_node_bump;
  }

  [[nodiscard]] ShaderNodeType shader_node_type() const noexcept override {
    return NODE_DISPLACEMENT;
  }

  void constant_fold(const ConstantFolder &folder) override {
    if (!folder.all_inputs_constant()) {
      return;
    }
    const auto height =
        literal<float>(input("Height"), scene::SocketType::floating);
    const auto midlevel =
        literal<float>(input("Midlevel"), scene::SocketType::floating);
    const auto scale =
        literal<float>(input("Scale"), scene::SocketType::floating);
    if (height && midlevel && scale &&
        ((*height - *midlevel == 0.0f) || *scale == 0.0f)) {
      folder.make_zero();
    }
  }

  void compile(SVMCompiler &compiler) override {
    const auto space = string_property(this, "Space");
    if (!space || (*space != "OBJECT" && *space != "WORLD")) {
      compiler.fail("Cycles Displacement space is invalid");
      return;
    }
    compiler.add_node(
        this, NODE_DISPLACEMENT,
        SVMNodeDisplacement{
            .space = *space == "OBJECT" ? NODE_NORMAL_MAP_OBJECT
                                         : NODE_NORMAL_MAP_WORLD,
            .height = compiler.input_float("Height"),
            .midlevel = compiler.input_float("Midlevel"),
            .scale = compiler.input_float("Scale"),
            .normal_offset = compiler.input_link("Normal"),
            .out_offset = compiler.output("Displacement"),
            ._pad = {0u, 0u}});
  }
};

class VectorDisplacementNode final : public GraphNode {
public:
  [[nodiscard]] std::uint32_t get_feature() const noexcept override {
    return kernel_feature_node_bump;
  }

  [[nodiscard]] ShaderNodeType shader_node_type() const noexcept override {
    return NODE_VECTOR_DISPLACEMENT;
  }

  [[nodiscard]] bool has_attribute_dependency() const noexcept override {
    return true;
  }

  void attributes(const GraphAttributeContext &context,
                  AttributeRequestSet &requests) const override {
    const auto space = string_property(this, "Space");
    const auto attribute = string_property(this, "Attribute");
    if (context.has_surface_link() && space == "TANGENT" && attribute) {
      if (attribute->empty()) {
        requests.add(ATTR_STD_UV);
        requests.add(ATTR_STD_UV_TANGENT_UNDISPLACED);
        requests.add(ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED);
      } else {
        requests.add(*attribute);
        requests.add(std::string{*attribute} + ".undisplaced_tangent");
        requests.add(std::string{*attribute} +
                     ".undisplaced_tangent_sign");
      }
    }
    GraphNode::attributes(context, requests);
  }

  void constant_fold(const ConstantFolder &folder) override {
    if (!folder.all_inputs_constant()) {
      return;
    }
    const auto vector =
        literal<Vec3f>(input("Vector"), scene::SocketType::color);
    const auto midlevel =
        literal<float>(input("Midlevel"), scene::SocketType::floating);
    const auto scale =
        literal<float>(input("Scale"), scene::SocketType::floating);
    if (vector && midlevel && scale &&
        (((vector->x == 0.0f && vector->y == 0.0f && vector->z == 0.0f) &&
          *midlevel == 0.0f) ||
         *scale == 0.0f)) {
      folder.make_zero();
    }
  }

  void compile(SVMCompiler &compiler) override {
    const auto space = string_property(this, "Space");
    const auto attribute = string_property(this, "Attribute");
    if (!space || (*space != "TANGENT" && *space != "OBJECT" &&
                   *space != "WORLD")) {
      compiler.fail("Cycles Vector Displacement space is invalid");
      return;
    }
    if (!attribute) {
      compiler.fail("Cycles Vector Displacement attribute is invalid");
      return;
    }

    auto attr = std::uint32_t{};
    auto attr_sign = std::uint32_t{};
    if (*space == "TANGENT") {
      if (attribute->empty()) {
        attr = compiler.attribute(ATTR_STD_UV_TANGENT_UNDISPLACED);
        attr_sign =
            compiler.attribute(ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED);
      } else {
        attr = compiler.attribute(std::string{*attribute} +
                                  ".undisplaced_tangent");
        attr_sign = compiler.attribute(std::string{*attribute} +
                                       ".undisplaced_tangent_sign");
      }
    }

    compiler.add_node(
        this, NODE_VECTOR_DISPLACEMENT,
        SVMNodeVectorDisplacement{
            .space = *space == "TANGENT" ? NODE_NORMAL_MAP_TANGENT
                     : *space == "OBJECT" ? NODE_NORMAL_MAP_OBJECT
                                           : NODE_NORMAL_MAP_WORLD,
            .vector = compiler.input_float3("Vector"),
            .midlevel = compiler.input_float("Midlevel"),
            .scale = compiler.input_float("Scale"),
            .attr = static_cast<int>(attr),
            .attr_sign = static_cast<int>(attr_sign),
            .displacement_offset = compiler.output("Displacement"),
            ._pad = {0u, 0u, 0u}});
  }
};

class MixClosureWeightNode final : public GraphNode {
public:
  void compile(SVMCompiler &compiler) override {
    compiler.add_node(
        this, NODE_MIX_CLOSURE,
        SVMNodeMixClosure{.fac = compiler.input_float("Fac"),
                          .in_weight_offset = compiler.input_link("Weight"),
                          .weight1_offset = compiler.output("Weight1"),
                          .weight2_offset = compiler.output("Weight2"),
                          ._pad = {0u}});
  }
};

class MathNode final : public GraphNode {
public:
  void expand(LoweredGraph &graph) override {
    auto *result = output("Value");
    if (!boolean_property(this, "Clamp").value_or(false) ||
        result == nullptr || result->links.empty()) {
      return;
    }
    // Original MathNode::expand: append one ClampNode and relink every
    // consumer before connecting the unclamped result to its Value input.
    auto *clamp = graph.add_node(
        node_type::clamp_range, label + " Clamp",
        {{.name = "Value", .type = GraphSocketType::floating,
          .value = scene::SocketValue::floating(1.0f)},
         {.name = "Min", .type = GraphSocketType::floating,
          .value = scene::SocketValue::floating(0.0f)},
         {.name = "Max", .type = GraphSocketType::floating,
          .value = scene::SocketValue::floating(1.0f)}},
        {{.name = "Result", .type = GraphSocketType::floating, .links = {}}},
        GraphNodeSpecialType::none,
        {{"Mode", scene::SocketValue::string("MINMAX")}});
    const auto users = result->links;
    for (auto *input : users) {
      graph.disconnect(input);
      if (!graph.connect(clamp->output("Result"), input)) {
        graph.reject("Cycles Math Clamp output relink failed");
        return;
      }
    }
    if (!graph.connect(result, clamp->input("Value"))) {
      graph.reject("Cycles Math Clamp input connection failed");
    }
  }

  void compile(SVMCompiler &compiler) override {
    const auto operation = math_type(this);
    if (!operation) {
      compiler.fail("Cycles Math operation is not migrated exactly");
      return;
    }
    compiler.add_node(
        this, NODE_MATH,
        SVMNodeMath{.math_type = *operation,
                    .value1 = compiler.input_float("Value1"),
                    .value2 = compiler.input_float("Value2"),
                    .value3 = compiler.input_float("Value3"),
                    .result_offset = compiler.output("Value"),
                    ._pad = {0u, 0u, 0u}});
  }

  void constant_fold(const ConstantFolder &folder) override {
    const auto operation = math_type(this);
    if (!operation) {
      return;
    }
    if (folder.all_inputs_constant()) {
      const auto value1 =
          literal<float>(input("Value1"), scene::SocketType::floating);
      const auto value2 =
          literal<float>(input("Value2"), scene::SocketType::floating);
      const auto value3 =
          literal<float>(input("Value3"), scene::SocketType::floating);
      if (value1 && value2 && value3) {
        folder.make_constant(
            svm_math(*operation, *value1, *value2, *value3));
      }
    } else {
      folder.fold_math(*operation);
    }
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    const auto operation = math_type(this);
    if (!operation) {
      return false;
    }
    switch (*operation) {
      case NODE_MATH_ADD:
      case NODE_MATH_SUBTRACT:
      case NODE_MATH_MULTIPLY:
      case NODE_MATH_MULTIPLY_ADD:
        break;
      case NODE_MATH_DIVIDE:
        return input("Value2")->link == nullptr;
      default:
        return false;
    }
    auto variable_inputs = 0u;
    for (const auto &input_socket : inputs) {
      variable_inputs += input_socket.link != nullptr ? 1u : 0u;
    }
    return variable_inputs <= 1u;
  }
};

class InvertNode final : public GraphNode {
public:
  void constant_fold(const ConstantFolder &folder) override {
    auto *color = input("Color");
    auto *factor = input("Fac");
    if (factor == nullptr || factor->link != nullptr) {
      return;
    }
    const auto factor_value =
        literal<float>(factor, scene::SocketType::floating);
    if (!factor_value) {
      return;
    }
    if (color != nullptr && color->link == nullptr) {
      const auto color_value =
          literal<Vec3f>(color, scene::SocketType::color);
      if (color_value) {
        folder.make_constant(fold::invert_color(*color_value, *factor_value));
      }
    } else if (*factor_value == 0.0f) {
      folder.bypass(color->link);
    }
  }

  void compile(SVMCompiler &compiler) override {
    compiler.add_node(
        this, NODE_INVERT,
        SVMNodeInvert{.color = compiler.input_float3("Color"),
                      .fac = compiler.input_float("Fac"),
                      .out_offset = compiler.output("Color"),
                      ._pad = {0u, 0u, 0u}});
  }
};

class MixNode final : public GraphNode {
public:
  void constant_fold(const ConstantFolder &folder) override {
    const auto type = mix_type(this);
    const auto use_clamp = boolean_property(this, "ClampResult");
    if (!type || !use_clamp) {
      return;
    }
    if (folder.all_inputs_constant()) {
      const auto factor =
          literal<float>(input("Fac"), scene::SocketType::floating);
      const auto color1 =
          literal<Vec3f>(input("Color1"), scene::SocketType::color);
      const auto color2 =
          literal<Vec3f>(input("Color2"), scene::SocketType::color);
      if (factor && color1 && color2) {
        folder.make_constant_clamp(
            fold::color_mix_clamped_factor(*type, *factor, *color1, *color2),
            *use_clamp);
      }
    } else {
      folder.fold_mix(*type, *use_clamp);
    }
  }

  void compile(SVMCompiler &compiler) override {
    const auto type = mix_type(this);
    const auto use_clamp = boolean_property(this, "ClampResult");
    if (!type || !use_clamp) {
      compiler.fail(
          "Cycles legacy Mix node properties are not migrated exactly");
      return;
    }
    const auto color_offset = compiler.output("Color");
    compiler.add_node(
        this, NODE_MIX,
        SVMNodeMix{.mix_type = *type,
                   .c1 = compiler.input_float3("Color1"),
                   .c2 = compiler.input_float3("Color2"),
                   .fac = compiler.input_float("Fac"),
                   .result_offset = color_offset,
                   ._pad = {0u, 0u, 0u}});
    if (*use_clamp) {
      compiler.add_node(
          this, NODE_MIX,
          SVMNodeMix{
              .mix_type = NODE_MIX_CLAMP,
              .c1 = compiler.input_float3_from_offset(color_offset),
              .c2 = SVMInputFloat3{{0u}, {0u}, {0u}},
              .fac = SVMInputFloat{0u},
              .result_offset = color_offset,
              ._pad = {0u, 0u, 0u}});
    }
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    const auto type = mix_type(this);
    const auto use_clamp = boolean_property(this, "ClampResult");
    if (!type || !use_clamp) {
      return false;
    }
    switch (*type) {
      case NODE_MIX_BLEND:
      case NODE_MIX_ADD:
      case NODE_MIX_MUL:
      case NODE_MIX_SUB:
        break;
      default:
        return false;
    }
    const auto *factor = input("Fac");
    return !*use_clamp && factor != nullptr && factor->link == nullptr;
  }
};

class MixColorNode final : public GraphNode {
public:
  void compile(SVMCompiler &compiler) override {
    const auto type = mix_type(this);
    const auto use_clamp = boolean_property(this, "ClampFactor");
    const auto use_clamp_result = boolean_property(this, "ClampResult");
    if (!type || !use_clamp || !use_clamp_result) {
      compiler.fail("Cycles Mix Color properties are not migrated exactly");
      return;
    }
    compiler.add_node(
        this, NODE_MIX_COLOR,
        SVMNodeMixColor{.blend_type = *type,
                        .a = compiler.input_float3("A"),
                        .b = compiler.input_float3("B"),
                        .fac = compiler.input_float("Factor"),
                        .use_clamp = static_cast<std::uint8_t>(*use_clamp),
                        .use_clamp_result =
                            static_cast<std::uint8_t>(*use_clamp_result),
                        .result_offset = compiler.output("Result"),
                        ._pad = {0u}});
  }

  void constant_fold(const ConstantFolder &folder) override {
    const auto type = mix_type(this);
    const auto use_clamp = boolean_property(this, "ClampFactor");
    const auto use_clamp_result = boolean_property(this, "ClampResult");
    if (!type || !use_clamp || !use_clamp_result) {
      return;
    }
    if (folder.all_inputs_constant()) {
      const auto factor =
          literal<float>(input("Factor"), scene::SocketType::floating);
      const auto a = literal<Vec3f>(input("A"), scene::SocketType::color);
      const auto b = literal<Vec3f>(input("B"), scene::SocketType::color);
      if (factor && a && b) {
        const auto t = *use_clamp
                           ? fold::clamp(*factor, 0.0f, 1.0f)
                           : *factor;
        folder.make_constant_clamp(fold::color_mix(*type, t, *a, *b),
                                   *use_clamp_result);
      }
    } else {
      folder.fold_mix_color(*type, *use_clamp, *use_clamp_result);
    }
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    const auto type = mix_type(this);
    const auto use_clamp = boolean_property(this, "ClampFactor");
    const auto use_clamp_result = boolean_property(this, "ClampResult");
    if (!type || !use_clamp || !use_clamp_result) {
      return false;
    }
    switch (*type) {
      case NODE_MIX_BLEND:
      case NODE_MIX_ADD:
      case NODE_MIX_MUL:
      case NODE_MIX_SUB:
        break;
      default:
        return false;
    }
    const auto *factor = input("Factor");
    return !*use_clamp && !*use_clamp_result && factor != nullptr &&
           factor->link == nullptr;
  }
};

class MixFloatNode final : public GraphNode {
public:
  void compile(SVMCompiler &compiler) override {
    const auto use_clamp = boolean_property(this, "ClampFactor");
    if (!use_clamp) {
      compiler.fail("Cycles Mix Float properties are not migrated exactly");
      return;
    }
    compiler.add_node(
        this, NODE_MIX_FLOAT,
        SVMNodeMixFloat{.fac = compiler.input_float("Factor"),
                        .a = compiler.input_float("A"),
                        .b = compiler.input_float("B"),
                        .use_clamp = static_cast<std::uint8_t>(*use_clamp),
                        .result_offset = compiler.output("Result"),
                        ._pad = {0u, 0u}});
  }

  void constant_fold(const ConstantFolder &folder) override {
    const auto use_clamp = boolean_property(this, "ClampFactor");
    if (!use_clamp) {
      return;
    }
    if (folder.all_inputs_constant()) {
      const auto factor =
          literal<float>(input("Factor"), scene::SocketType::floating);
      const auto a =
          literal<float>(input("A"), scene::SocketType::floating);
      const auto b =
          literal<float>(input("B"), scene::SocketType::floating);
      if (factor && a && b) {
        const auto t = *use_clamp
                           ? fold::clamp(*factor, 0.0f, 1.0f)
                           : *factor;
        folder.make_constant(*a * (1.0f - t) + *b * t);
      }
    } else {
      folder.fold_mix_float(*use_clamp, false);
    }
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    const auto use_clamp = boolean_property(this, "ClampFactor");
    const auto *factor = input("Factor");
    return use_clamp && !*use_clamp && factor != nullptr &&
           factor->link == nullptr;
  }
};

class MixVectorNode final : public GraphNode {
public:
  void compile(SVMCompiler &compiler) override {
    const auto use_clamp = boolean_property(this, "ClampFactor");
    if (!use_clamp) {
      compiler.fail("Cycles Mix Vector properties are not migrated exactly");
      return;
    }
    compiler.add_node(
        this, NODE_MIX_VECTOR,
        SVMNodeMixVector{.a = compiler.input_float3("A"),
                         .b = compiler.input_float3("B"),
                         .fac = compiler.input_float("Factor"),
                         .use_clamp = static_cast<std::uint8_t>(*use_clamp),
                         .result_offset = compiler.output("Result"),
                         ._pad = {0u, 0u}});
  }

  void constant_fold(const ConstantFolder &folder) override {
    const auto use_clamp = boolean_property(this, "ClampFactor");
    if (!use_clamp) {
      return;
    }
    if (folder.all_inputs_constant()) {
      const auto factor =
          literal<float>(input("Factor"), scene::SocketType::floating);
      const auto a = literal<Vec3f>(input("A"), scene::SocketType::vector);
      const auto b = literal<Vec3f>(input("B"), scene::SocketType::vector);
      if (factor && a && b) {
        const auto t = *use_clamp
                           ? fold::clamp(*factor, 0.0f, 1.0f)
                           : *factor;
        folder.make_constant(
            {a->x * (1.0f - t) + b->x * t,
             a->y * (1.0f - t) + b->y * t,
             a->z * (1.0f - t) + b->z * t});
      }
    } else {
      folder.fold_mix_color(NODE_MIX_BLEND, *use_clamp, false);
    }
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    const auto use_clamp = boolean_property(this, "ClampFactor");
    const auto *factor = input("Factor");
    return use_clamp && !*use_clamp && factor != nullptr &&
           factor->link == nullptr;
  }
};

class MixVectorNonUniformNode final : public GraphNode {
public:
  void compile(SVMCompiler &compiler) override {
    const auto use_clamp = boolean_property(this, "ClampFactor");
    if (!use_clamp) {
      compiler.fail(
          "Cycles Mix Vector Non Uniform properties are not migrated exactly");
      return;
    }
    compiler.add_node(
        this, NODE_MIX_VECTOR_NON_UNIFORM,
        SVMNodeMixVectorNonUniform{
            .a = compiler.input_float3("A"),
            .b = compiler.input_float3("B"),
            .fac = compiler.input_float3("Factor"),
            .use_clamp = static_cast<std::uint8_t>(*use_clamp),
            .result_offset = compiler.output("Result"),
            ._pad = {0u, 0u}});
  }

  void constant_fold(const ConstantFolder &folder) override {
    const auto use_clamp = boolean_property(this, "ClampFactor");
    if (!use_clamp || !folder.all_inputs_constant()) {
      return;
    }
    const auto factor =
        literal<Vec3f>(input("Factor"), scene::SocketType::vector);
    const auto a = literal<Vec3f>(input("A"), scene::SocketType::vector);
    const auto b = literal<Vec3f>(input("B"), scene::SocketType::vector);
    if (factor && a && b) {
      const auto t = *use_clamp ? fold::saturate(*factor) : *factor;
      folder.make_constant(
          {a->x * (1.0f - t.x) + b->x * t.x,
           a->y * (1.0f - t.y) + b->y * t.y,
           a->z * (1.0f - t.z) + b->z * t.z});
    }
  }

  [[nodiscard]] bool is_linear_operation() const noexcept override {
    const auto use_clamp = boolean_property(this, "ClampFactor");
    const auto *factor = input("Factor");
    return use_clamp && !*use_clamp && factor != nullptr &&
           factor->link == nullptr;
  }
};

class GammaNode final : public GraphNode {
public:
  void inline_blender_constant_fold(const ConstantFolder &folder) override {
    if (!folder.all_inputs_constant()) { return; }
    const auto color = literal<Vec3f>(input("Color"), scene::SocketType::color);
    const auto gamma = literal<float>(input("Gamma"), scene::SocketType::floating);
    if (!color || !gamma) { return; }
    // Blender BLI_math_base.hh::safe_pow, before Cycles' distinct gamma==0
    // identity. RGB/Value node outputs are still links in this phase.
    const auto power = [exponent = *gamma](float value) {
      return value < 0.0f || (value == 0.0f && exponent <= 0.0f)
          ? value : std::pow(value, exponent);
    };
    folder.make_constant(Vec3f{power(color->x), power(color->y), power(color->z)});
  }

  void constant_fold(const ConstantFolder &folder) override {
    auto *color = input("Color");
    auto *gamma = input("Gamma");
    if (folder.all_inputs_constant()) {
      const auto color_value =
          literal<Vec3f>(color, scene::SocketType::color);
      const auto gamma_value =
          literal<float>(gamma, scene::SocketType::floating);
      if (color_value && gamma_value) {
        folder.make_constant(fold::apply_gamma(*color_value, *gamma_value));
      }
    } else if (folder.is_one(color) || folder.is_zero(gamma)) {
      folder.make_one();
    } else if (folder.is_one(gamma)) {
      static_cast<void>(folder.try_bypass_or_make_constant(color, false));
    }
  }

  void compile(SVMCompiler &compiler) override {
    compiler.add_node(
        this, NODE_GAMMA,
        SVMNodeGamma{.color = compiler.input_float3("Color"),
                     .gamma = compiler.input_float("Gamma"),
                     .out_offset = compiler.output("Color"),
                     ._pad = {0u, 0u, 0u}});
  }
};

class BrightContrastNode final : public GraphNode {
public:
  void constant_fold(const ConstantFolder &folder) override {
    if (!folder.all_inputs_constant()) {
      return;
    }
    const auto color =
        literal<Vec3f>(input("Color"), scene::SocketType::color);
    const auto bright =
        literal<float>(input("Bright"), scene::SocketType::floating);
    const auto contrast =
        literal<float>(input("Contrast"), scene::SocketType::floating);
    if (color && bright && contrast) {
      folder.make_constant(
          fold::brightness_contrast(*color, *bright, *contrast));
    }
  }

  void compile(SVMCompiler &compiler) override {
    compiler.add_node(
        this, NODE_BRIGHTCONTRAST,
        SVMNodeBrightContrast{.color = compiler.input_float3("Color"),
                              .bright = compiler.input_float("Bright"),
                              .contrast = compiler.input_float("Contrast"),
                              .out_offset = compiler.output("Color"),
                              ._pad = {0u, 0u, 0u}});
  }
};

class HSVNode final : public GraphNode {
public:
  void compile(SVMCompiler &compiler) override {
    compiler.add_node(
        this, NODE_HSV,
        SVMNodeHSV{.color = compiler.input_float3("Color"),
                   .hue = compiler.input_float("Hue"),
                   .sat = compiler.input_float("Saturation"),
                   .val = compiler.input_float("Value"),
                   .fac = compiler.input_float("Fac"),
                   .out_color_offset = compiler.output("Color"),
                   ._pad = {0u, 0u, 0u}});
  }
};

class ClampNode final : public GraphNode {
public:
  void constant_fold(const ConstantFolder &folder) override {
    if (!folder.all_inputs_constant()) {
      return;
    }
    const auto type = clamp_type(this);
    const auto value =
        literal<float>(input("Value"), scene::SocketType::floating);
    const auto minimum =
        literal<float>(input("Min"), scene::SocketType::floating);
    const auto maximum =
        literal<float>(input("Max"), scene::SocketType::floating);
    if (!type || !value || !minimum || !maximum) {
      return;
    }
    if (*type == NODE_CLAMP_RANGE && *minimum > *maximum) {
      folder.make_constant(fold::clamp(*value, *maximum, *minimum));
    } else {
      folder.make_constant(fold::clamp(*value, *minimum, *maximum));
    }
  }

  void compile(SVMCompiler &compiler) override {
    const auto type = clamp_type(this);
    if (!type) {
      compiler.fail("Cycles Clamp mode is not migrated exactly");
      return;
    }
    compiler.add_node(
        this, NODE_CLAMP,
        SVMNodeClamp{.clamp_type = *type,
                     .min = compiler.input_float("Min"),
                     .max = compiler.input_float("Max"),
                     .value = compiler.input_float("Value"),
                     .result_offset = compiler.output("Result"),
                     ._pad = {0u, 0u, 0u}});
  }
};

class SeparateColorNode final : public GraphNode {
public:
  void constant_fold(const ConstantFolder &folder) override {
    if (!folder.all_inputs_constant()) {
      return;
    }
    const auto type = combsep_color_type(this);
    const auto color =
        literal<Vec3f>(input("Color"), scene::SocketType::color);
    if (!type || !color) {
      return;
    }
    const auto separated = fold::separate_color(*type, *color);
    if (folder.output == output("Red")) {
      folder.make_constant(separated.x);
    } else if (folder.output == output("Green")) {
      folder.make_constant(separated.y);
    } else if (folder.output == output("Blue")) {
      folder.make_constant(separated.z);
    }
  }

  void compile(SVMCompiler &compiler) override {
    const auto type = combsep_color_type(this);
    if (!type) {
      compiler.fail("Cycles Separate Color mode is not migrated exactly");
      return;
    }
    compiler.add_node(
        this, NODE_SEPARATE_COLOR,
        SVMNodeSeparateColor{.color_type = *type,
                             .color = compiler.input_float3("Color"),
                             .red_offset = compiler.output("Red"),
                             .green_offset = compiler.output("Green"),
                             .blue_offset = compiler.output("Blue"),
                             ._pad = {0u}});
  }
};

class CombineColorNode final : public GraphNode {
public:
  void constant_fold(const ConstantFolder &folder) override {
    if (!folder.all_inputs_constant()) {
      return;
    }
    const auto type = combsep_color_type(this);
    const auto red =
        literal<float>(input("Red"), scene::SocketType::floating);
    const auto green =
        literal<float>(input("Green"), scene::SocketType::floating);
    const auto blue =
        literal<float>(input("Blue"), scene::SocketType::floating);
    if (type && red && green && blue) {
      folder.make_constant(fold::combine_color(*type, {*red, *green, *blue}));
    }
  }

  void compile(SVMCompiler &compiler) override {
    const auto type = combsep_color_type(this);
    if (!type) {
      compiler.fail("Cycles Combine Color mode is not migrated exactly");
      return;
    }
    compiler.add_node(
        this, NODE_COMBINE_COLOR,
        SVMNodeCombineColor{.color_type = *type,
                            .red = compiler.input_float("Red"),
                            .green = compiler.input_float("Green"),
                            .blue = compiler.input_float("Blue"),
                            .color_offset = compiler.output("Color"),
                            ._pad = {0u, 0u, 0u}});
  }
};

class CombineXYZNode final : public GraphNode {
public:
  void compile(SVMCompiler &compiler) override {
    const auto vector_output = compiler.output("Vector");
    compiler.add_node(
        this, NODE_COMBINE_VECTOR,
        SVMNodeCombineVector{.in = compiler.input_float("X"),
                             .vector_index = 0u,
                             .out_offset = vector_output,
                             ._pad = {0u, 0u}});
    compiler.add_node(
        this, NODE_COMBINE_VECTOR,
        SVMNodeCombineVector{.in = compiler.input_float("Y"),
                             .vector_index = 1u,
                             .out_offset = vector_output,
                             ._pad = {0u, 0u}});
    compiler.add_node(
        this, NODE_COMBINE_VECTOR,
        SVMNodeCombineVector{.in = compiler.input_float("Z"),
                             .vector_index = 2u,
                             .out_offset = vector_output,
                             ._pad = {0u, 0u}});
  }

  void constant_fold(const ConstantFolder &folder) override {
    if (!folder.all_inputs_constant()) {
      return;
    }
    const auto x =
        literal<float>(input("X"), scene::SocketType::floating);
    const auto y =
        literal<float>(input("Y"), scene::SocketType::floating);
    const auto z =
        literal<float>(input("Z"), scene::SocketType::floating);
    if (x && y && z) {
      folder.make_constant({*x, *y, *z});
    }
  }

  void inline_blender_constant_fold(
      const ConstantFolder &folder) override {
    // Combine XYZ has both a Blender multi-function and a Cycles host-side
    // constant fold, with identical scalar-to-vector semantics.
    constant_fold(folder);
  }
};

class SeparateXYZNode final : public GraphNode {
public:
  void compile(SVMCompiler &compiler) override {
    const auto vector_input = compiler.input_float3("Vector");
    compiler.add_node(
        this, NODE_SEPARATE_VECTOR,
        SVMNodeSeparateVector{.vector = vector_input,
                              .vector_index = 0u,
                              .out_offset = compiler.output("X"),
                              ._pad = {0u, 0u}});
    compiler.add_node(
        this, NODE_SEPARATE_VECTOR,
        SVMNodeSeparateVector{.vector = vector_input,
                              .vector_index = 1u,
                              .out_offset = compiler.output("Y"),
                              ._pad = {0u, 0u}});
    compiler.add_node(
        this, NODE_SEPARATE_VECTOR,
        SVMNodeSeparateVector{.vector = vector_input,
                              .vector_index = 2u,
                              .out_offset = compiler.output("Z"),
                              ._pad = {0u, 0u}});
  }

  void constant_fold(const ConstantFolder &folder) override {
    if (!folder.all_inputs_constant()) {
      return;
    }
    const auto vector =
        literal<Vec3f>(input("Vector"), scene::SocketType::color);
    if (!vector) {
      return;
    }
    for (auto channel = std::size_t{}; channel < outputs.size(); ++channel) {
      if (&outputs[channel] == folder.output) {
        const auto value =
            channel == 0u ? vector->x : channel == 1u ? vector->y : vector->z;
        folder.make_constant(value);
        return;
      }
    }
  }
};


} // namespace

void GraphNode::expand(LoweredGraph &) {}

void GraphNode::attributes(const GraphAttributeContext &context,
                           AttributeRequestSet &requests) const {
  // Direct counterpart of Cycles 5.2.1 ShaderNode::attributes. This phase
  // intentionally runs before default-input expansion and graph cleanup.
  for (const auto &shader_input : inputs) {
    if (shader_input.link != nullptr) {
      continue;
    }
    if ((shader_input.flags & graph_socket_link_texture_generated) != 0u) {
      if (context.has_surface_link()) {
        requests.add(ATTR_STD_GENERATED);
      }
      if (context.has_volume) {
        requests.add(ATTR_STD_GENERATED_TRANSFORM);
      }
    } else if ((shader_input.flags & graph_socket_link_texture_uv) != 0u &&
               context.has_surface_link()) {
      requests.add(ATTR_STD_UV);
    }
  }
}

void GraphNode::inline_blender_constant_fold(const ConstantFolder &) {}

void GraphNode::constant_fold(const ConstantFolder &) {}

void GraphNode::simplify_settings() {}

void GraphNode::copy_runtime_state_from(const GraphNode &) {}

TextureMapping *GraphNode::texture_mapping() noexcept { return nullptr; }

const TextureMapping *GraphNode::texture_mapping() const noexcept {
  return nullptr;
}

std::uint32_t GraphNode::get_feature() const noexcept {
  return bump == SHADER_BUMP_NONE ? 0u : kernel_feature_node_bump;
}

ShaderNodeType GraphNode::shader_node_type() const noexcept {
  return NODE_NONE;
}

bool GraphNode::equals(const GraphNode &other) const noexcept {
  if (type != other.type || bump != other.bump ||
      properties != other.properties || inputs.size() != other.inputs.size()) {
    return false;
  }
  for (auto index = std::size_t{}; index < inputs.size(); ++index) {
    const auto &lhs = inputs[index];
    const auto &rhs = other.inputs[index];
    if (lhs.name != rhs.name || lhs.type != rhs.type) {
      return false;
    }
    if (lhs.link == nullptr && rhs.link == nullptr) {
      if (lhs.value != rhs.value) {
        return false;
      }
    } else if (lhs.link == nullptr || rhs.link == nullptr ||
               lhs.link != rhs.link) {
      return false;
    }
  }
  return true;
}

bool GraphNode::has_volume_support() const noexcept { return false; }

bool GraphNode::has_surface_emission() const noexcept { return false; }

bool GraphNode::has_surface_transparent() const noexcept { return false; }

bool GraphNode::has_surface_bssrdf() const noexcept { return false; }

bool GraphNode::has_bump() const noexcept { return false; }

bool GraphNode::has_bssrdf_bump() const noexcept { return false; }

bool GraphNode::has_spatial_varying() const noexcept { return false; }

bool GraphNode::has_attribute_dependency() const noexcept { return false; }

bool GraphNode::is_linear_operation() const noexcept { return false; }

namespace {

std::unique_ptr<GraphNode> create_node(std::string_view type,
                                       const GraphProperties &properties) {
  if (type == lowered_node::output) {
    return std::make_unique<OutputNode>();
  }
  if (type == lowered_node::mix_weights) {
    return std::make_unique<MixClosureWeightNode>();
  }
  if (type == node_type::displacement) {
    return std::make_unique<DisplacementNode>();
  }
  if (type == node_type::vector_displacement) {
    return std::make_unique<VectorDisplacementNode>();
  }
  if (auto node = make_convert_graph_node(type)) {
    return node;
  }
  if (type == lowered_node::weight_add || type == node_type::math) {
    return std::make_unique<MathNode>();
  }
  if (type == node_type::invert_color) {
    return std::make_unique<InvertNode>();
  }
  if (type == node_type::legacy_mix_color) {
    return std::make_unique<MixNode>();
  }
  if (type == node_type::mix_color) {
    return std::make_unique<MixColorNode>();
  }
  if (type == node_type::mix_float) {
    return std::make_unique<MixFloatNode>();
  }
  if (type == node_type::mix_vector) {
    return std::make_unique<MixVectorNode>();
  }
  if (type == node_type::mix_vector_nonuniform) {
    return std::make_unique<MixVectorNonUniformNode>();
  }
  if (type == node_type::gamma_color) {
    return std::make_unique<GammaNode>();
  }
  if (type == node_type::brightness_contrast) {
    return std::make_unique<BrightContrastNode>();
  }
  if (type == node_type::hue_saturation) {
    return std::make_unique<HSVNode>();
  }
  if (type == node_type::clamp_range) {
    return std::make_unique<ClampNode>();
  }
  if (type == node_type::separate_color) {
    return std::make_unique<SeparateColorNode>();
  }
  if (type == node_type::combine_color) {
    return std::make_unique<CombineColorNode>();
  }
  if (type == node_type::combine_xyz) {
    return std::make_unique<CombineXYZNode>();
  }
  if (type == node_type::separate_xyz) {
    return std::make_unique<SeparateXYZNode>();
  }
  if (auto node = make_value_graph_node(type)) {
    return node;
  }
  if (auto node = make_vector_graph_node(type)) {
    return node;
  }
  if (auto node = make_geometry_graph_node(type)) {
    return node;
  }
  if (auto node = make_camera_graph_node(type)) {
    return node;
  }
  if (auto node = make_fresnel_graph_node(type)) {
    return node;
  }
  if (auto node = make_info_graph_node(type)) {
    return node;
  }
  if (auto node = make_light_path_graph_node(type)) {
    return node;
  }
  if (auto node = make_light_falloff_graph_node(type)) {
    return node;
  }
  if (auto node = make_ies_graph_node(type)) {
    return node;
  }
  if (auto node = make_texture_coordinate_graph_node(type)) {
    return node;
  }
  if (auto node = make_image_graph_node(type)) {
    return node;
  }
  if (auto node = make_mapping_graph_node(type)) {
    return node;
  }
  if (auto node = make_noise_graph_node(type)) {
    return node;
  }
  if (auto node = make_procedural_texture_graph_node(type)) {
    return node;
  }
  if (auto node = make_normal_graph_node(type)) {
    return node;
  }
  if (auto node = make_ramp_graph_node(type)) {
    return node;
  }
  if (auto node = make_sky_graph_node(type)) {
    return node;
  }
  if (auto node = make_spectral_graph_node(type)) {
    return node;
  }
  if (auto node = make_attribute_graph_node(type)) {
    return node;
  }
  if (auto node = make_closure_graph_node(type)) {
    return node;
  }
  if (auto node = make_volume_graph_node(type)) {
    return node;
  }
  if (type == node_type::osl_script) {
    return std::make_unique<compiler::osl::ScriptGraphNode>(properties);
  }
  if (type == node_type::null_closure || type == node_type::null_volume) {
    return std::make_unique<NullNode>();
  }
  if (type == node_type::add_closure || type == node_type::add_volume) {
    return std::make_unique<AddClosureNode>();
  }
  if (type == node_type::mix_closure || type == node_type::mix_volume) {
    return std::make_unique<MixClosureNode>();
  }
  return std::make_unique<UnsupportedNode>();
}

} // namespace

std::unique_ptr<GraphNode> make_graph_node(std::string_view type, GraphProperties properties) {
  auto node = create_node(type, properties);
  node->properties = std::move(properties);
  return node;
}

} // namespace psycles::compiler::svm
