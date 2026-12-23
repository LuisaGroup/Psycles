/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "cycles_svm_compiler_internal.h"

#include <psycles/compiler/core_nodes.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace psycles::compiler::cycles_svm {
namespace {

constexpr auto kernel_feature_node_mask_surface =
    kernel_feature_node_bsdf | kernel_feature_node_emission |
    kernel_feature_node_bump | kernel_feature_node_bump_state |
    kernel_feature_node_voronoi_extra | kernel_feature_node_raytrace |
    kernel_feature_node_aov | kernel_feature_node_light_path |
    kernel_feature_node_principled_hair | kernel_feature_node_portal;
constexpr auto kernel_feature_node_mask_volume =
    kernel_feature_node_emission | kernel_feature_node_volume |
    kernel_feature_node_voronoi_extra | kernel_feature_node_light_path |
    kernel_feature_node_portal;
constexpr auto kernel_feature_node_mask_displacement =
    kernel_feature_node_voronoi_extra | kernel_feature_node_bump |
    kernel_feature_node_bump_state | kernel_feature_node_portal;

class Stack {
private:
  std::array<int, SVM_STACK_SIZE> _users{};
  std::uint32_t _peak{};
  std::uint32_t _type_peak{};
  bool _failed{};

public:
  void clear() noexcept {
    _users.fill(0);
    _type_peak = 0u;
  }

  [[nodiscard]] SVMStackOffset assign(std::uint32_t size) noexcept {
    auto offset = -1;
    for (auto index = std::uint32_t{}, unused = std::uint32_t{};
         index < SVM_STACK_SIZE; ++index) {
      if (_users[index] != 0) {
        unused = 0u;
      } else {
        ++unused;
      }
      if (unused == size) {
        offset = static_cast<int>(index + 1u - size);
        _peak = std::max(_peak, index + 1u);
        _type_peak = std::max(_type_peak, index + 1u);
        while (static_cast<int>(index) >= offset) {
          _users[index] = 1;
          if (index == 0u) {
            break;
          }
          --index;
        }
        return static_cast<SVMStackOffset>(offset);
      }
    }
    _failed = true;
    return 0u;
  }

  void release(SVMStackOffset offset, std::uint32_t size) noexcept {
    const auto begin = static_cast<std::uint32_t>(offset);
    if (begin + size > SVM_STACK_SIZE) {
      std::abort();
    }
    for (auto index = std::uint32_t{}; index < size; ++index) {
      auto &users = _users[begin + index];
      if (users <= 0) {
        std::abort();
      }
      --users;
    }
  }

  void retain(SVMStackOffset offset, std::uint32_t size) noexcept {
    const auto begin = static_cast<std::uint32_t>(offset);
    if (begin + size > SVM_STACK_SIZE) {
      std::abort();
    }
    for (auto index = std::uint32_t{}; index < size; ++index) {
      auto &users = _users[begin + index];
      if (users <= 0) {
        std::abort();
      }
      ++users;
    }
  }

  [[nodiscard]] bool failed() const noexcept { return _failed; }
  [[nodiscard]] std::uint32_t peak() const noexcept { return _peak; }
  [[nodiscard]] std::uint32_t type_peak() const noexcept { return _type_peak; }
};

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

// Thin-film is a property of the finalized Cycles closure node, rather than
// of the serialized SVM words. A direct finite literal at or below Cycles'
// cutoff is the only host proof that the Airy/Fresnel table path cannot be
// observed. Links, missing values, and non-finite literals remain unknown.
[[nodiscard]] bool thin_film_input_is_inactive(
    const GraphNode *node) noexcept {
  const auto *input = node != nullptr
                          ? node->input("ThinFilmThickness")
                          : nullptr;
  const auto value = literal<float>(
      input, contract::SocketType::floating);
  return value && std::isfinite(*value) &&
         *value <= THINFILM_THICKNESS_CUTOFF;
}

[[nodiscard]] Vec3f add(Vec3f lhs, Vec3f rhs) noexcept {
  return {lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z};
}

[[nodiscard]] Vec3f multiply(Vec3f value, float scale) noexcept {
  return {value.x * scale, value.y * scale, value.z * scale};
}

[[nodiscard]] Vec3f multiply(Vec3f lhs, Vec3f rhs) noexcept {
  return {lhs.x * rhs.x, lhs.y * rhs.y, lhs.z * rhs.z};
}

// Based on Cycles 5.2.1 output_estimate_emission. Retain known strength
// factors on masked lights. Follow closure edges independently, including
// shared subgraphs, to estimate sampling importance. Emitted radiance is
// still evaluated by the shader.
[[nodiscard]] Vec3f output_estimate_emission(GraphOutput *output,
                                             bool &is_constant) noexcept {
  auto *node = output != nullptr ? output->parent : nullptr;
  if (node == nullptr) {
    return {};
  }

  if (node->type == node_type::emission ||
      node->type == node_type::background ||
      node->type == node_type::principled_bsdf) {
    const auto principled = node->type == node_type::principled_bsdf;
    auto *color = node->input(principled ? "EmissionColor" : "Color");
    auto *strength =
        node->input(principled ? "EmissionStrength" : "Strength");
    if (principled) {
      is_constant = false;
    }
    auto estimate = Vec3f{1.0f, 1.0f, 1.0f};
    if (color != nullptr && color->link != nullptr) {
      is_constant = false;
    } else if (const auto value =
                   literal<Vec3f>(color, contract::SocketType::color)) {
      estimate = multiply(estimate, *value);
    }
    if (strength != nullptr && strength->link != nullptr) {
      is_constant = false;
      estimate = multiply(
          estimate, output_estimate_emission(strength->link, is_constant));
    } else if (const auto value =
                   literal<float>(strength,
                                  contract::SocketType::floating)) {
      estimate = multiply(estimate, *value);
    }
    return estimate;
  }

  // A mask (for example 1 - Backfacing) varies across evaluations, but
  // multiplying it by a known strength still changes how often this light
  // should be sampled. Never turn a linked input into constant emission.
  if (node->type == node_type::math && output->type == GraphSocketType::floating) {
    const auto op = node->properties.find("Operation");
    const auto *name = op != node->properties.end()
                           ? std::get_if<std::string>(&op->second.value)
                           : nullptr;
    if (name && *name == "MULTIPLY") {
      is_constant = false;
      const auto *a = node->input("Value1");
      const auto *b = node->input("Value2");
      if (a && a->link) { std::swap(a, b); }
      const auto scale = literal<float>(a, contract::SocketType::floating);
      if (scale && std::isfinite(*scale) && *scale > 0.0f && b && b->link) {
        const auto estimate = output_estimate_emission(b->link, is_constant);
        const auto scaled = multiply(estimate, *scale);
        if (std::isfinite(scaled.x) && std::isfinite(scaled.y) &&
            std::isfinite(scaled.z) && (scaled.x || scaled.y || scaled.z)) {
          return scaled;
        }
      }
    }
  }

  if (node->type == node_type::light_falloff ||
      node->type == node_type::ies_light) {
    auto *strength = node->input("Strength");
    is_constant = false;
    if (strength != nullptr && strength->link != nullptr) {
      return output_estimate_emission(strength->link, is_constant);
    }
    const auto value =
        literal<float>(strength, contract::SocketType::floating)
            .value_or(0.0f);
    return {value, value, value};
  }

  if (node->type == node_type::add_closure) {
    const auto *closure1 = node->input("Closure1");
    const auto *closure2 = node->input("Closure2");
    return add(output_estimate_emission(
                   closure1 != nullptr ? closure1->link : nullptr,
                   is_constant),
               output_estimate_emission(
                   closure2 != nullptr ? closure2->link : nullptr,
                   is_constant));
  }

  if (node->type == node_type::mix_closure) {
    const auto *factor = node->input("Fac");
    const auto *closure1 = node->input("Closure1");
    const auto *closure2 = node->input("Closure2");
    const auto estimate1 = output_estimate_emission(
        closure1 != nullptr ? closure1->link : nullptr, is_constant);
    const auto estimate2 = output_estimate_emission(
        closure2 != nullptr ? closure2->link : nullptr, is_constant);
    if (factor != nullptr && factor->link != nullptr) {
      is_constant = false;
      return add(estimate1, estimate2);
    }
    const auto value =
        literal<float>(factor, contract::SocketType::floating).value_or(0.0f);
    return add(multiply(estimate1, 1.0f - value),
               multiply(estimate2, value));
  }

  auto estimate = Vec3f{};
  if (output->type == GraphSocketType::closure) {
    if (node->has_surface_emission()) {
      estimate = {1.0f, 1.0f, 1.0f};
      is_constant = false;
    }
    for (const auto &input : node->inputs) {
      if (input.type == GraphSocketType::closure && input.link != nullptr) {
        estimate = add(
            estimate, output_estimate_emission(input.link, is_constant));
      }
    }
    return estimate;
  }
  is_constant = false;
  return {1.0f, 1.0f, 1.0f};
}

[[nodiscard]] std::uint32_t stack_base_size(GraphSocketType type) noexcept {
  switch (type) {
    case GraphSocketType::floating:
    case GraphSocketType::integer:
      return 1u;
    case GraphSocketType::color:
    case GraphSocketType::vector:
    case GraphSocketType::normal:
    case GraphSocketType::point:
      return 3u;
    case GraphSocketType::closure:
      return 0u;
  }
  return 0u;
}

[[nodiscard]] ShaderNodeType node_type_with_derivatives(
    ShaderNodeType type) noexcept {
  switch (type) {
#define SHADER_NODE_TYPE_DERIVATIVE(name) \
  case name:                               \
    return name##_DERIVATIVE;
#include <psycles/compiler/cycles_svm_node_types_template.h>
    default:
      return type;
  }
}

class Compiler final : public SVMCompiler {
private:
  using SVMCompiler::add_node;

  struct CompilerState {
    explicit CompilerState(std::size_t node_capacity)
        : nodes_done_flag(node_capacity, false) {}

    GraphNodeSet nodes_done;
    GraphNodeSet closure_done;
    GraphNodeSet aov_nodes;
    std::vector<bool> nodes_done_flag;
    std::uint32_t node_feature_mask{};
  };

  CyclesGraph _graph;
  AttributeIDMap &_attribute_ids;
  ImageIDMap &_image_ids;
  IESIDMap &_ies_ids;
  BytecodeBuilder _stream;
  Stack _stack;
  AttributeRequestSet _attribute_requests;
  std::vector<OslScriptBinding> _osl_scripts;
  std::vector<std::uint32_t> _osl_script_patch_offsets;
  ShaderCompileMetadata _metadata;
  ShaderEntryUsageTable _entry_usage{};
  SvmShaderIr _ir{};
  std::vector<SvmBlockIr *> _ir_block_stack{};
  GraphNode *_current_node{};
  ShaderType _current_type{SHADER_TYPE_SURFACE};
  bool _background{};
  bool _use_bump_eval_state{};
  SVMStackOffset _mix_weight_offset{SVM_STACK_INVALID};
  SVMStackOffset _bump_state_offset{SVM_STACK_INVALID};
  std::string _diagnostic;

private:
  [[nodiscard]] ShaderEntryUsage &current_entry_usage() noexcept {
    // Cycles emits no END after BUMP: ShaderJump::surface enters that prefix
    // and continues into SURFACE. Their stack allocations are reused, so the
    // entry bound is the maximum of the two emission high-water marks.
    const auto entry = _current_type == SHADER_TYPE_BUMP
                           ? SHADER_TYPE_SURFACE : _current_type;
    return _entry_usage[static_cast<std::size_t>(entry)];
  }

  void begin_ir_jump_block(bool jump_if_one,
                           SVMStackOffset cond_offset) {
    if (_ir_block_stack.empty()) {
      return;
    }
    auto &parent = *_ir_block_stack.back();
    parent.push_back(SvmOpIr{.is_conditional = true,
                             .jump_if_one = jump_if_one,
                             .cond_stack_offset = cond_offset});
    _ir_block_stack.push_back(&parent.back().children);
  }

  void end_ir_jump_block() noexcept {
    if (_ir_block_stack.size() > 1u) {
      _ir_block_stack.pop_back();
    }
  }

  [[nodiscard]] bool reject(std::string diagnostic) {
    if (_diagnostic.empty()) {
      _diagnostic = std::move(diagnostic);
    }
    return false;
  }

  void fail(std::string diagnostic) override {
    static_cast<void>(reject(std::move(diagnostic)));
  }

  [[nodiscard]] std::uint32_t stack_size(const GraphInput *input) const
      noexcept {
    const auto size = stack_base_size(input->type);
    return (_current_type != SHADER_TYPE_VOLUME &&
            input->parent->need_derivatives)
               ? size * 3u
               : size;
  }

  [[nodiscard]] std::uint32_t stack_size(const GraphOutput *output) const
      noexcept {
    const auto size = stack_base_size(output->type);
    return (_current_type != SHADER_TYPE_VOLUME &&
            output->parent->outputs_have_derivatives())
               ? size * 3u
               : size;
  }

  [[nodiscard]] SVMStackOffset stack_find_offset(std::uint32_t size) {
    const auto offset = _stack.assign(size);
    if (_stack.failed()) {
      static_cast<void>(reject("Shader graph: out of SVM stack space"));
    }
    return offset;
  }

  void add_value_node(GraphNode *node, float value,
                      SVMStackOffset stack_offset) override {
    static_cast<void>(add_node(
        node, NODE_VALUE_F,
        SVMNodeValueF{.value = value,
                      .out_offset = stack_offset,
                      ._pad = {0u, 0u, 0u}}));
  }

  void add_value_node(GraphNode *node, Vec3f value,
                      SVMStackOffset stack_offset) override {
    static_cast<void>(add_node(
        node, NODE_VALUE_V,
        SVMNodeValueV{.out_offset = stack_offset,
                      ._pad = {0u, 0u, 0u},
                      .value = packed_float3{value.x, value.y, value.z}}));
  }

  [[nodiscard]] SVMStackOffset stack_assign(GraphInput *input) override {
    if (input->stack_offset == SVM_STACK_INVALID) {
      if (input->link != nullptr) {
        if (input->link->stack_offset == SVM_STACK_INVALID) {
          static_cast<void>(reject("Cycles SVM input producer was not scheduled"));
          return 0u;
        }
        input->stack_offset = input->link->stack_offset;
      } else {
        input->stack_offset = stack_find_offset(stack_size(input));
        if (!_diagnostic.empty()) {
          return 0u;
        }
        if (input->type == GraphSocketType::floating) {
          const auto value =
              literal<float>(input, contract::SocketType::floating);
          if (!value) {
            static_cast<void>(reject("Cycles SVM float input is ill typed"));
            return 0u;
          }
          add_value_node(input->parent, *value, input->stack_offset);
        } else if (input->type == GraphSocketType::integer) {
          std::optional<std::int32_t> value;
          if (input->value) {
            if (const auto *v = std::get_if<std::int64_t>(&input->value->value)) {
              value = static_cast<std::int32_t>(*v);
            } else if (const auto *v =
                           std::get_if<std::uint64_t>(&input->value->value)) {
              value = static_cast<std::int32_t>(*v);
            } else if (const auto *v = std::get_if<bool>(&input->value->value)) {
              value = *v ? 1 : 0;
            }
          }
          if (!value) {
            static_cast<void>(reject("Cycles SVM integer input is ill typed"));
            return 0u;
          }
          add_value_node(input->parent,
                         std::bit_cast<float>(static_cast<std::uint32_t>(*value)),
                         input->stack_offset);
        } else {
          std::optional<Vec3f> value;
          if (input->value) {
            value = std::visit(
                [](const auto &item) -> std::optional<Vec3f> {
                  using T = std::decay_t<decltype(item)>;
                  if constexpr (std::is_same_v<T, Vec3f>) {
                    return item;
                  }
                  return std::nullopt;
                },
                input->value->value);
          }
          if (!value) {
            static_cast<void>(reject("Cycles SVM vector input is ill typed"));
            return 0u;
          }
          add_value_node(input->parent, *value, input->stack_offset);
        }
      }
    }
    return input->stack_offset;
  }

  [[nodiscard]] SVMStackOffset stack_find_offset(GraphInput *input) override {
    if (input == nullptr) {
      static_cast<void>(reject("Cycles SVM temporary stack input is absent"));
      return 0u;
    }
    return stack_find_offset(stack_size(input));
  }

  void stack_clear_offset(GraphInput *input,
                          SVMStackOffset offset) override {
    if (input == nullptr) {
      static_cast<void>(reject("Cycles SVM temporary stack input is absent"));
      return;
    }
    _stack.release(offset, stack_size(input));
  }

  [[nodiscard]] SVMStackOffset stack_assign(GraphOutput *output_socket) {
    if (output_socket->stack_offset == SVM_STACK_INVALID) {
      output_socket->stack_offset = stack_find_offset(stack_size(output_socket));
    }
    return output_socket->stack_offset;
  }

  [[nodiscard]] SVMInputFloat input_float(std::string_view name) override {
    auto *input = _current_node->input(name);
    if (input == nullptr) {
      static_cast<void>(reject("Cycles SVM float input is absent: " +
                               std::string{name}));
      return {};
    }
    if (input->link != nullptr) {
      return cycles_svm::input_float(stack_assign(input));
    }
    const auto value = literal<float>(input, contract::SocketType::floating);
    if (!value) {
      static_cast<void>(reject("Cycles SVM float input is ill typed: " +
                               std::string{name}));
      return {};
    }
    return cycles_svm::input_float(*value);
  }

  [[nodiscard]] SVMInputInt input_int(std::string_view name) override {
    auto *input = _current_node->input(name);
    if (input == nullptr) {
      static_cast<void>(reject("Cycles SVM integer input is absent: " +
                               std::string{name}));
      return {};
    }
    std::optional<std::int32_t> value;
    if (input->value) {
      if (const auto *v = std::get_if<std::int64_t>(&input->value->value)) {
        value = static_cast<std::int32_t>(*v);
      } else if (const auto *v =
                     std::get_if<std::uint64_t>(&input->value->value)) {
        value = static_cast<std::int32_t>(*v);
      } else if (const auto *v = std::get_if<bool>(&input->value->value)) {
        value = *v ? 1 : 0;
      }
    }
    if (!value) {
      static_cast<void>(reject("Cycles SVM integer input is ill typed: " +
                               std::string{name}));
      return {};
    }
    return input->link != nullptr
               ? cycles_svm::input_int(stack_assign(input), *value)
               : cycles_svm::input_int(*value);
  }

  [[nodiscard]] SVMInputFloat3 input_float3(std::string_view name) override {
    auto *input = _current_node->input(name);
    if (input == nullptr) {
      static_cast<void>(reject("Cycles SVM float3 input is absent: " +
                               std::string{name}));
      return {};
    }
    if (input->link != nullptr) {
      return cycles_svm::input_float3(stack_assign(input));
    }
    std::optional<Vec3f> value;
    if (input->value) {
      value = std::visit(
          [](const auto &item) -> std::optional<Vec3f> {
            using T = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<T, Vec3f>) {
              return item;
            }
            return std::nullopt;
          },
          input->value->value);
    }
    if (!value) {
      static_cast<void>(reject("Cycles SVM float3 input is ill typed: " +
                               std::string{name}));
      return {};
    }
    return cycles_svm::input_float3(value->x, value->y, value->z);
  }

  [[nodiscard]] SVMStackOffset input_link(std::string_view name) override {
    auto *input = _current_node->input(name);
    if (input == nullptr) {
      static_cast<void>(reject("Cycles SVM linked input is absent: " +
                               std::string{name}));
      return SVM_STACK_INVALID;
    }
    return (input->link != nullptr || input->constant_folded_in)
               ? stack_assign(input)
               : SVM_STACK_INVALID;
  }

  [[nodiscard]] SVMStackOffset input_stack(std::string_view name) override {
    auto *input = _current_node->input(name);
    if (input == nullptr) {
      static_cast<void>(reject("Cycles SVM stack input is absent: " +
                               std::string{name}));
      return SVM_STACK_INVALID;
    }
    return stack_assign(input);
  }

  [[nodiscard]] SVMStackOffset output(std::string_view name) override {
    auto *shader_output = _current_node->output(name);
    if (shader_output == nullptr) {
      static_cast<void>(reject("Cycles SVM output is absent: " +
                               std::string{name}));
      return SVM_STACK_INVALID;
    }
    return !shader_output->links.empty() ? stack_assign(shader_output)
                                         : SVM_STACK_INVALID;
  }

  [[nodiscard]] std::uint32_t attribute(std::string_view name) override {
    return static_cast<std::uint32_t>(_attribute_ids.get_attribute_id(name));
  }

  [[nodiscard]] std::uint32_t
  attribute(AttributeStandard standard) override {
    return static_cast<std::uint32_t>(
        AttributeIDMap::get_attribute_id(standard));
  }

  [[nodiscard]] std::uint32_t
  attribute_standard(std::string_view name) override;

  [[nodiscard]] std::uint8_t illuminant_slot(io::LinearLightSpace space) override {
    return _image_ids.illuminant_slot(space);
  }
  [[nodiscard]] std::int32_t image(
      std::uint64_t resource_id,
      ImageInterpolation interpolation,
      ImageExtension extension) override {
    return _image_ids.get_image_id(
        {.resource_id = resource_id,
         .interpolation = interpolation,
         .extension = extension,
         .nishita = std::nullopt});
  }

  [[nodiscard]] std::int32_t
  image(NishitaImageBinding nishita) override {
    return _image_ids.get_image_id(
        {.resource_id = 0u,
         .interpolation = ImageInterpolation::linear,
         .extension = ImageExtension::extend,
         .nishita = nishita});
  }

  [[nodiscard]] std::uint32_t ies(std::string_view content) override {
    return _ies_ids.get_ies_slot(content);
  }

  [[nodiscard]] std::uint32_t add_osl_script(OslScriptBinding binding) override {
    for (std::size_t i = 0u; i < _osl_scripts.size(); ++i) {
      if (_osl_scripts[i] == binding) {
        return static_cast<std::uint32_t>(i);
      }
    }
    const auto id = static_cast<std::uint32_t>(_osl_scripts.size());
    _osl_scripts.emplace_back(std::move(binding));
    return id;
  }

  void stack_link(GraphInput *input, GraphOutput *output_socket) override {
    if (input == nullptr || output_socket == nullptr || input->link == nullptr ||
        stack_size(input->link) != stack_size(output_socket)) {
      static_cast<void>(reject("Cycles SVM stack link is ill formed"));
      return;
    }
    if (output_socket->stack_offset == SVM_STACK_INVALID) {
      output_socket->stack_offset = stack_assign(input);
      _stack.retain(output_socket->stack_offset, stack_size(output_socket));
    }
  }

  void add_node_payload(GraphNode *node, ShaderNodeType type,
                        const void *payload, std::size_t payload_size,
                        bool use_derivatives) override {
    if (payload_size % sizeof(std::uint32_t) != 0u) {
      std::abort();
    }
    const auto resolved =
        ((use_derivatives || (node != nullptr && node->need_derivatives)) &&
         _current_type != SHADER_TYPE_VOLUME)
            ? node_type_with_derivatives(type)
            : type;
    const auto is_noise = resolved == NODE_TEX_NOISE;
    const auto is_holdout = resolved == NODE_CLOSURE_HOLDOUT;
    const auto op_offset = add_node_typed(resolved);
    _stream.add_node_data(payload, payload_size);
    SvmInstructionSpecialization inst_spec{};
    if (is_noise) {
      auto &usage = current_entry_usage();
      if (payload == nullptr || payload_size != sizeof(SVMNodeTexNoise)) {
        usage.noise_usage.shape_mask = NoiseUsage::all_shapes;
        _metadata.noise_may_have_distortion = true;
        _metadata.noise_may_need_color = true;
      } else {
        SVMNodeTexNoise noise{};
        std::memcpy(&noise, payload, sizeof(noise));
        usage.noise_usage.add(noise.dimensions,
                              static_cast<std::uint32_t>(noise.noise_type));
        const bool has_dist = (noise.distortion.bits & 0x7fffffffu) != 0u;
        const bool need_col = noise.color_offset != SVM_STACK_INVALID;
        _metadata.noise_may_have_distortion =
            _metadata.noise_may_have_distortion || has_dist;
        _metadata.noise_may_need_color =
            _metadata.noise_may_need_color || need_col;
        inst_spec.noise_usage = NoiseUsage::none();
        inst_spec.noise_usage.add(noise.dimensions,
                                  static_cast<std::uint32_t>(noise.noise_type));
        inst_spec.noise_may_have_distortion = has_dist;
        inst_spec.noise_may_need_color = need_col;
      }
    } else if (resolved == NODE_MIX || resolved == NODE_MIX_COLOR) {
      if (payload == nullptr || payload_size < sizeof(std::uint32_t)) {
        _metadata.mix_blend_mask = ~0u;
      } else {
        std::uint32_t blend{};
        std::memcpy(&blend, payload, sizeof(blend));
        const auto m = (blend < 32u ? (1u << blend) : ~0u);
        _metadata.mix_blend_mask |= m;
        inst_spec.mix_blend_mask = m;
      }
    } else if (resolved == NODE_NORMAL_MAP) {
      if (payload == nullptr || payload_size != sizeof(SVMNodeNormalMap)) {
        _metadata.normal_map_space_mask = ~0u;
        _metadata.normal_map_uses_original_base = true;
      } else {
        SVMNodeNormalMap nm{};
        std::memcpy(&nm, payload, sizeof(nm));
        const auto sp = static_cast<std::uint32_t>(nm.space);
        const auto m = (sp < 32u ? (1u << sp) : ~0u);
        _metadata.normal_map_space_mask |= m;
        if (nm.use_original_base != 0) {
          _metadata.normal_map_uses_original_base = true;
        }
        inst_spec.normal_map_space_mask = m;
        inst_spec.normal_map_uses_original_base = nm.use_original_base != 0;
      }
    } else if (resolved == NODE_TEX_COORD ||
               resolved == NODE_TEX_COORD_DERIVATIVE) {
      if (payload == nullptr || payload_size != sizeof(SVMNodeTexCoord)) {
        _metadata.tex_coord_mask = ~0u;
      } else {
        SVMNodeTexCoord tc{};
        std::memcpy(&tc, payload, sizeof(tc));
        const auto ty = static_cast<std::uint32_t>(tc.texco_type);
        const auto m = (ty < 32u ? (1u << ty) : ~0u);
        _metadata.tex_coord_mask |= m;
        inst_spec.tex_coord_mask = m;
      }
    } else if (resolved == NODE_SET_BUMP) {
      if (payload == nullptr || payload_size != sizeof(SVMNodeSetBump)) {
        _metadata.bump_uses_object_space = true;
      } else {
        SVMNodeSetBump sb{};
        std::memcpy(&sb, payload, sizeof(sb));
        if (sb.use_object_space != 0u) {
          _metadata.bump_uses_object_space = true;
        }
        inst_spec.bump_uses_object_space = sb.use_object_space != 0u;
      }
    } else if (resolved == NODE_CURVES) {
      if (payload == nullptr || payload_size < sizeof(SVMNodeCurves)) {
        _metadata.curves_may_extrapolate = true;
      } else {
        SVMNodeCurves cv{};
        std::memcpy(&cv, payload, sizeof(cv));
        if (cv.extrapolate != 0u) {
          _metadata.curves_may_extrapolate = true;
        }
        inst_spec.curves_may_extrapolate = cv.extrapolate != 0u;
      }
    } else if (resolved == NODE_MATH) {
      if (payload == nullptr || payload_size != sizeof(SVMNodeMath)) {
        _metadata.math_type_mask = ~0ull;
      } else {
        SVMNodeMath m{};
        std::memcpy(&m, payload, sizeof(m));
        const auto op = static_cast<std::uint32_t>(m.math_type);
        const auto mask = (op < 64u ? (1ull << op) : ~0ull);
        _metadata.math_type_mask |= mask;
        inst_spec.math_type_mask = mask;
      }
    } else if (resolved == NODE_VECTOR_MATH ||
               resolved == NODE_VECTOR_MATH_DERIVATIVE) {
      if (payload == nullptr || payload_size != sizeof(SVMNodeVectorMath)) {
        _metadata.vector_math_type_mask = ~0ull;
      } else {
        SVMNodeVectorMath vm{};
        std::memcpy(&vm, payload, sizeof(vm));
        const auto op = static_cast<std::uint32_t>(vm.math_type);
        const auto mask = (op < 64u ? (1ull << op) : ~0ull);
        _metadata.vector_math_type_mask |= mask;
        inst_spec.vector_math_type_mask = mask;
      }
    } else if (resolved == NODE_MAPPING ||
               resolved == NODE_MAPPING_DERIVATIVE) {
      if (payload == nullptr || payload_size != sizeof(SVMNodeMapping)) {
        _metadata.mapping_type_mask = ~0u;
        _metadata.mapping_may_rotate = true;
      } else {
        SVMNodeMapping mp{};
        std::memcpy(&mp, payload, sizeof(mp));
        const auto ty = static_cast<std::uint32_t>(mp.mapping_type);
        const auto mask = (ty < 32u ? (1u << ty) : ~0u);
        const bool rot =
            ((mp.rotation.x.bits | mp.rotation.y.bits | mp.rotation.z.bits) &
             0x7fffffffu) != 0u;
        _metadata.mapping_type_mask |= mask;
        _metadata.mapping_may_rotate = _metadata.mapping_may_rotate || rot;
        inst_spec.mapping_type_mask = mask;
        inst_spec.mapping_may_rotate = rot;
      }
    } else if (resolved == NODE_MAP_RANGE) {
      if (payload == nullptr || payload_size != sizeof(SVMNodeMapRange)) {
        _metadata.map_range_type_mask = ~0u;
      } else {
        SVMNodeMapRange mr{};
        std::memcpy(&mr, payload, sizeof(mr));
        const auto ty = static_cast<std::uint32_t>(mr.range_type);
        const auto mask = (ty < 32u ? (1u << ty) : ~0u);
        _metadata.map_range_type_mask |= mask;
        inst_spec.map_range_type_mask = mask;
      }
    } else if (resolved == NODE_VECTOR_MAP_RANGE) {
      if (payload == nullptr || payload_size != sizeof(SVMNodeVectorMapRange)) {
        _metadata.map_range_type_mask = ~0u;
      } else {
        SVMNodeVectorMapRange mr{};
        std::memcpy(&mr, payload, sizeof(mr));
        const auto ty = static_cast<std::uint32_t>(mr.range_type);
        const auto mask = (ty < 32u ? (1u << ty) : ~0u);
        _metadata.map_range_type_mask |= mask;
        inst_spec.map_range_type_mask = mask;
      }
    } else if (resolved == NODE_TEX_VORONOI) {
      if (payload == nullptr || payload_size != sizeof(SVMNodeTexVoronoi)) {
        _metadata.voronoi_dimension_mask = ~0u;
        _metadata.voronoi_feature_mask = ~0u;
        _metadata.voronoi_metric_mask = ~0u;
        _metadata.voronoi_may_have_detail = true;
        _metadata.voronoi_may_normalize = true;
        _metadata.voronoi_may_need_color = true;
        _metadata.voronoi_may_need_position = true;
        _metadata.voronoi_may_need_radius = true;
      } else {
        SVMNodeTexVoronoi vor{};
        std::memcpy(&vor, payload, sizeof(vor));
        const auto dm = (vor.dimensions >= 1u && vor.dimensions <= 4u)
                            ? (1u << vor.dimensions)
                            : ~0u;
        const auto feat = static_cast<std::uint32_t>(vor.feature);
        const auto fm = (feat < 32u ? (1u << feat) : ~0u);
        const auto met = static_cast<std::uint32_t>(vor.metric);
        const auto mm = (met < 32u ? (1u << met) : ~0u);
        const bool det = (vor.detail.bits & 0x7fffffffu) != 0u;
        const bool norm = vor.normalize != 0u;
        const bool col = vor.color_offset != SVM_STACK_INVALID;
        const bool pos = vor.position_offset != SVM_STACK_INVALID ||
                         vor.w_out_offset != SVM_STACK_INVALID;
        const bool rad = vor.radius_offset != SVM_STACK_INVALID;
        _metadata.voronoi_dimension_mask |= dm;
        _metadata.voronoi_feature_mask |= fm;
        _metadata.voronoi_metric_mask |= mm;
        _metadata.voronoi_may_have_detail =
            _metadata.voronoi_may_have_detail || det;
        _metadata.voronoi_may_normalize =
            _metadata.voronoi_may_normalize || norm;
        _metadata.voronoi_may_need_color =
            _metadata.voronoi_may_need_color || col;
        _metadata.voronoi_may_need_position =
            _metadata.voronoi_may_need_position || pos;
        _metadata.voronoi_may_need_radius =
            _metadata.voronoi_may_need_radius || rad;
        inst_spec.voronoi_dimension_mask = dm;
        inst_spec.voronoi_feature_mask = fm;
        inst_spec.voronoi_metric_mask = mm;
        inst_spec.voronoi_may_have_detail = det;
        inst_spec.voronoi_may_normalize = norm;
        inst_spec.voronoi_may_need_color = col;
        inst_spec.voronoi_may_need_position = pos;
        inst_spec.voronoi_may_need_radius = rad;
      }
    } else if (resolved == NODE_TEX_WAVE) {
      if (payload == nullptr || payload_size != sizeof(SVMNodeTexWave)) {
        _metadata.wave_type_mask = ~0u;
        _metadata.wave_profile_mask = ~0u;
        _metadata.wave_may_have_distortion = true;
      } else {
        SVMNodeTexWave wv{};
        std::memcpy(&wv, payload, sizeof(wv));
        const auto wt = static_cast<std::uint32_t>(wv.wave_type);
        const auto wp = static_cast<std::uint32_t>(wv.profile);
        const auto wtm = (wt < 32u ? (1u << wt) : ~0u);
        const auto wpm = (wp < 32u ? (1u << wp) : ~0u);
        const bool dist = (wv.distortion.bits & 0x7fffffffu) != 0u;
        _metadata.wave_type_mask |= wtm;
        _metadata.wave_profile_mask |= wpm;
        _metadata.wave_may_have_distortion =
            _metadata.wave_may_have_distortion || dist;
        inst_spec.wave_type_mask = wtm;
        inst_spec.wave_profile_mask = wpm;
        inst_spec.wave_may_have_distortion = dist;
      }
    } else if (is_holdout && _current_type == SHADER_TYPE_SURFACE) {
      const auto cu =
          node != nullptr ? node->get_surface_closure_usage() : ClosureUsage{};
      _metadata.surface_closure_usage.merge(cu);
      inst_spec.closure_usage = cu;
      inst_spec.may_have_thin_film = false;
    } else if (resolved == NODE_OSL_SCRIPT) {
      _osl_script_patch_offsets.emplace_back(
          static_cast<std::uint32_t>(op_offset + 1u));
      if (_current_type == SHADER_TYPE_SURFACE && node != nullptr) {
        const auto cu = node->get_surface_closure_usage();
        _metadata.surface_closure_usage.merge(cu);
        _metadata.may_have_thin_film =
            _metadata.may_have_thin_film || cu.surface_closure_mask != 0ull;
        inst_spec.closure_usage = cu;
        inst_spec.may_have_thin_film = cu.surface_closure_mask != 0ull;
      }
    }
    if (!_ir_block_stack.empty() && resolved != NODE_JUMP_IF_ONE &&
        resolved != NODE_JUMP_IF_ZERO && resolved != NODE_END &&
        resolved != NODE_SHADER_JUMP) {
      _ir_block_stack.back()->push_back(SvmOpIr{
          .is_conditional = false,
          .instruction = SvmInstructionIr{
              .opcode = resolved,
              .payload_offset = static_cast<std::uint32_t>(op_offset + 1u),
              .payload_word_count =
                  static_cast<std::uint32_t>(payload_size / sizeof(std::uint32_t)),
              .specialization = inst_spec}});
    }
    if (node != nullptr) {
      node->added_to_svm = true;
    }
  }

  void add_node_data(const void *payload,
                     std::size_t payload_size) override {
    if (payload_size % sizeof(std::uint32_t) != 0u) {
      std::abort();
    }
    _stream.add_node_data(payload, payload_size);
    if (!_ir_block_stack.empty() && !_ir_block_stack.back()->empty() &&
        !_ir_block_stack.back()->back().is_conditional) {
      _ir_block_stack.back()->back().instruction.payload_word_count +=
          static_cast<std::uint32_t>(payload_size / sizeof(std::uint32_t));
    }
  }

  void add_bsdf_node_payload(const SVMNodeClosureBsdf &node,
                             const void *payload,
                             std::size_t payload_size) override {
    add_node_payload(_current_node, NODE_CLOSURE_BSDF, &node, sizeof(node),
                     false);
    add_node_data(payload, payload_size);
    if (_current_type == SHADER_TYPE_SURFACE) {
      ClosureUsage cu{};
      bool may_film = true;
      if (_current_node != nullptr) {
        cu = _current_node->get_surface_closure_usage();
        cu.svm_bsdf_node_mask |=
            ClosureUsage::bit(static_cast<std::uint32_t>(node.closure_type));
        const bool film_bearing =
            _current_node->type == node_type::principled_bsdf ||
            _current_node->type == node_type::glass_bsdf ||
            _current_node->type == node_type::metallic_bsdf;
        may_film = film_bearing && !thin_film_input_is_inactive(_current_node);
        _metadata.surface_closure_usage.merge(cu);
      } else {
        _metadata.surface_closure_usage = ClosureUsage{};
      }
      if (!_ir_block_stack.empty() && !_ir_block_stack.back()->empty() &&
          !_ir_block_stack.back()->back().is_conditional) {
        auto &spec = _ir_block_stack.back()->back().instruction.specialization;
        spec.closure_usage = cu;
        spec.may_have_thin_film = may_film;
      }
    }
  }

  [[nodiscard]] std::size_t add_node_typed(ShaderNodeType type) {
    const auto offset = _stream.add_node(type);
    current_entry_usage().node_types_used[type] = true;
    return offset;
  }

  [[nodiscard]] std::size_t add_node(ShaderNodeType type) override {
    const auto offset = add_node_typed(type);
    if (!_ir_block_stack.empty() && type != NODE_END &&
        type != NODE_SHADER_JUMP && type != NODE_JUMP_IF_ONE &&
        type != NODE_JUMP_IF_ZERO) {
      _ir_block_stack.back()->push_back(SvmOpIr{
          .is_conditional = false,
          .instruction = SvmInstructionIr{
              .opcode = type,
              .payload_offset = static_cast<std::uint32_t>(offset + 1u),
              .payload_word_count = 0u}});
    }
    if (type == NODE_TEX_NOISE) {
      // Untyped/raw Noise opcodes carry no shape proof.
      current_entry_usage().noise_usage.shape_mask = NoiseUsage::all_shapes;
      _metadata.noise_may_have_distortion = true;
      _metadata.noise_may_need_color = true;
    } else if (type == NODE_MATH) {
      _metadata.math_type_mask = ~0ull;
    } else if (type == NODE_VECTOR_MATH || type == NODE_VECTOR_MATH_DERIVATIVE) {
      _metadata.vector_math_type_mask = ~0ull;
    } else if (type == NODE_MAPPING || type == NODE_MAPPING_DERIVATIVE) {
      _metadata.mapping_type_mask = ~0u;
      _metadata.mapping_may_rotate = true;
    } else if (type == NODE_MAP_RANGE || type == NODE_VECTOR_MAP_RANGE) {
      _metadata.map_range_type_mask = ~0u;
    } else if (type == NODE_TEX_VORONOI) {
      _metadata.voronoi_dimension_mask = ~0u;
      _metadata.voronoi_feature_mask = ~0u;
      _metadata.voronoi_metric_mask = ~0u;
      _metadata.voronoi_may_have_detail = true;
      _metadata.voronoi_may_normalize = true;
      _metadata.voronoi_may_need_color = true;
      _metadata.voronoi_may_need_position = true;
      _metadata.voronoi_may_need_radius = true;
    } else if (type == NODE_TEX_WAVE) {
      _metadata.wave_type_mask = ~0u;
      _metadata.wave_profile_mask = ~0u;
      _metadata.wave_may_have_distortion = true;
    }
    return offset;
  }

  [[nodiscard]] SVMStackOffset
  closure_mix_weight_offset() const noexcept override {
    return _mix_weight_offset;
  }

  [[nodiscard]] SVMStackOffset get_bump_state_offset() const noexcept override {
    return _bump_state_offset;
  }

  [[nodiscard]] ShaderType output_type() const noexcept override {
    return _current_type;
  }

  [[nodiscard]] bool background() const noexcept override {
    return _background;
  }

  [[nodiscard]] bool is_sole_user(const GraphNode *node,
                                  const GraphOutput *output_socket,
                                  const GraphNodeSet &done) const {
    for (const auto *input : output_socket->links) {
      if (input->parent != node && !done.contains(input->parent)) {
        return false;
      }
    }
    return true;
  }

  void stack_clear_users(GraphNode *node, const GraphNodeSet &done) {
    for (auto &input : node->inputs) {
      auto *producer = input.link;
      if (producer != nullptr && producer->stack_offset != SVM_STACK_INVALID &&
          is_sole_user(node, producer, done)) {
        _stack.release(producer->stack_offset, stack_size(producer));
        producer->stack_offset = SVM_STACK_INVALID;
        for (auto *consumer : producer->links) {
          consumer->stack_offset = SVM_STACK_INVALID;
        }
      }
    }
  }

  void stack_clear_temporary(GraphNode *node) {
    for (auto &input : node->inputs) {
      if (input.link == nullptr && input.stack_offset != SVM_STACK_INVALID) {
        _stack.release(input.stack_offset, stack_size(&input));
        input.stack_offset = SVM_STACK_INVALID;
      }
    }
  }

  [[nodiscard]] bool generate_node(GraphNode *node, GraphNodeSet &done) {
    _current_node = node;
    node->compile(*this);
    _current_node = nullptr;
    if (!_diagnostic.empty()) {
      return false;
    }
    if (_current_type == SHADER_TYPE_SURFACE) {
      _metadata.has_surface_spatial_varying |= node->has_spatial_varying();
      _metadata.has_surface_raytrace |=
          (node->get_feature() & kernel_feature_node_raytrace) != 0u;
    } else if (_current_type == SHADER_TYPE_VOLUME) {
      _metadata.has_volume_spatial_varying |= node->has_spatial_varying();
      _metadata.has_volume_attribute_dependency |=
          node->has_attribute_dependency();
    }
    stack_clear_users(node, done);
    stack_clear_temporary(node);
    return true;
  }

  [[nodiscard]] std::uint32_t stack_node_output_size(
      const GraphNode *node) const noexcept {
    auto size = std::uint32_t{};
    for (const auto &output_socket : node->outputs) {
      if (!output_socket.links.empty() &&
          output_socket.stack_offset == SVM_STACK_INVALID) {
        size += stack_size(&output_socket);
      }
    }
    return size;
  }

  void find_dependencies(GraphNodeSet &dependencies, const GraphNodeSet &done,
                         GraphInput *input, GraphNode *skip_node = nullptr) {
    auto *node = input->link != nullptr ? input->link->parent : nullptr;
    if (node != nullptr && !done.contains(node) && node != skip_node &&
        !dependencies.contains(node)) {
      for (auto &dependency_input : node->inputs) {
        find_dependencies(dependencies, done, &dependency_input, skip_node);
      }
      dependencies.insert(node);
    }
  }

  [[nodiscard]] bool generate_svm_nodes(const GraphNodeSet &nodes,
                                        CompilerState *state) {
    auto &done = state->nodes_done;
    auto &done_flag = state->nodes_done_flag;

    auto get_producers = [&](const GraphNode *node,
                             std::vector<GraphNode *> &producers) {
      producers.clear();
      for (const auto &input : node->inputs) {
        if (input.link != nullptr) {
          auto *producer = input.link->parent;
          if (!done_flag[producer->id] &&
              std::find(producers.begin(), producers.end(), producer) ==
                  producers.end()) {
            producers.emplace_back(producer);
          }
        }
      }
    };

    std::unordered_map<const GraphNode *, int> num_consumers;
    std::vector<GraphNode *> consumers;
    for (auto *node : nodes) {
      if (done_flag[node->id]) {
        continue;
      }
      consumers.clear();
      for (const auto &output_socket : node->outputs) {
        for (const auto *input : output_socket.links) {
          auto *consumer = input->parent;
          if (!done_flag[consumer->id] && nodes.contains(consumer) &&
              std::find(consumers.begin(), consumers.end(), consumer) ==
                  consumers.end()) {
            consumers.emplace_back(consumer);
          }
        }
      }
      num_consumers[node] = static_cast<int>(consumers.size());
    }

    std::unordered_map<const GraphNode *, int> sethi_ullman_number;
    auto current_sethi_ullman_number = [&](GraphNode *node) {
      return num_consumers[node] > 1
                 ? static_cast<int>(stack_node_output_size(node))
                 : sethi_ullman_number[node];
    };
    auto node_order_key = [&](GraphNode *node) {
      return current_sethi_ullman_number(node) -
             static_cast<int>(stack_node_output_size(node));
    };
    auto node_order_compare = [&](GraphNode *lhs, GraphNode *rhs) {
      return node_order_key(lhs) > node_order_key(rhs) ||
             (node_order_key(lhs) == node_order_key(rhs) && lhs->id < rhs->id);
    };

    std::function<int(GraphNode *)> compute_sethi_ullman_number =
        [&](GraphNode *node) {
          const auto cached = sethi_ullman_number.find(node);
          if (cached != sethi_ullman_number.end()) {
            return cached->second;
          }
          std::vector<GraphNode *> producers;
          get_producers(node, producers);
          for (auto *producer : producers) {
            static_cast<void>(compute_sethi_ullman_number(producer));
          }
          std::sort(producers.begin(), producers.end(), node_order_compare);
          auto output_size = 0;
          auto peak_size = 0;
          for (auto *producer : producers) {
            peak_size = std::max(
                peak_size,
                output_size + current_sethi_ullman_number(producer));
            output_size += static_cast<int>(stack_node_output_size(producer));
          }
          peak_size =
              std::max(peak_size,
                       output_size +
                           static_cast<int>(stack_node_output_size(node)));
          sethi_ullman_number[node] = peak_size;
          return peak_size;
        };

    std::vector<GraphNode *> sinks;
    for (auto *node : nodes) {
      if (done_flag[node->id]) {
        continue;
      }
      static_cast<void>(compute_sethi_ullman_number(node));
      auto is_sink = true;
      for (const auto &output_socket : node->outputs) {
        for (const auto *input : output_socket.links) {
          if (!done_flag[input->parent->id] && nodes.contains(input->parent)) {
            is_sink = false;
            break;
          }
        }
        if (!is_sink) {
          break;
        }
      }
      if (is_sink) {
        sinks.emplace_back(node);
      }
    }
    std::sort(sinks.begin(), sinks.end(), node_order_compare);

    std::function<bool(GraphNode *)> generate = [&](GraphNode *node) {
      if (done_flag[node->id]) {
        return true;
      }
      std::vector<GraphNode *> producers;
      get_producers(node, producers);
      std::sort(producers.begin(), producers.end(), node_order_compare);
      for (auto *producer : producers) {
        if (!generate(producer)) {
          return false;
        }
      }
      if (!generate_node(node, done)) {
        return false;
      }
      done.insert(node);
      done_flag[node->id] = true;
      return true;
    };

    for (auto *node : sinks) {
      if (!generate(node)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool generate_closure_node(GraphNode *node,
                                           CompilerState *state) {
    const auto feature = node->get_feature();
    if ((state->node_feature_mask & feature) != feature) {
      return true;
    }
    const auto film_bearing_closure =
        node->type == node_type::principled_bsdf ||
        node->type == node_type::glass_bsdf ||
        node->type == node_type::metallic_bsdf;
    if (_current_type == SHADER_TYPE_SURFACE && film_bearing_closure) {
      // This runs only for closure leaves reached from the selected surface
      // root. Keep the initial false value when every such input is proven
      // inactive; any unknown input flips the shader fact to true.
      _metadata.may_have_thin_film |=
          !thin_film_input_is_inactive(node);
    }
    for (auto &input : node->inputs) {
      if (input.link != nullptr) {
        GraphNodeSet dependencies;
        find_dependencies(dependencies, state->nodes_done, &input);
        if (!generate_svm_nodes(dependencies, state)) {
          return false;
        }
      }
    }
    auto *weight = node->input(_current_type == SHADER_TYPE_VOLUME
                                   ? "VolumeMixWeight"
                                   : "SurfaceMixWeight");
    if (weight != nullptr) {
      const auto value = literal<float>(weight, contract::SocketType::floating);
      if (weight->link != nullptr || (value && *value != 1.0f)) {
        _mix_weight_offset = stack_assign(weight);
      } else {
        _mix_weight_offset = SVM_STACK_INVALID;
      }
    }
    if (!generate_node(node, state->nodes_done)) {
      return false;
    }
    if (_current_type == SHADER_TYPE_SURFACE) {
      _metadata.has_surface_transparent |= node->has_surface_transparent();
      const auto has_surface_bssrdf = node->has_surface_bssrdf();
      _metadata.has_surface_bssrdf |= has_surface_bssrdf;
      _metadata.has_bump_from_surface |= node->has_bump();
      _metadata.has_bssrdf_bump |=
          has_surface_bssrdf && node->has_bssrdf_bump();
    }
    _mix_weight_offset = SVM_STACK_INVALID;
    return true;
  }

  [[nodiscard]] bool generated_shared_closure_nodes(
      GraphNode *root_node, GraphNode *node, CompilerState *state,
      const GraphNodeSet &shared) {
    if (shared.contains(node)) {
      return generate_multi_closure(root_node, node, state);
    }
    for (auto &input : node->inputs) {
      if (input.type == GraphSocketType::closure && input.link != nullptr &&
          !generated_shared_closure_nodes(root_node, input.link->parent, state,
                                          shared)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool generate_multi_closure(GraphNode *root_node,
                                            GraphNode *node,
                                            CompilerState *state) {
    if (state->closure_done.contains(node)) {
      return true;
    }
    state->closure_done.insert(node);

    if (node->special_type == GraphNodeSpecialType::combine_closure) {
      auto *closure1 = node->input("Closure1");
      auto *closure2 = node->input("Closure2");
      auto *factor = node->input("Fac");
      if (closure1 == nullptr || closure2 == nullptr) {
        return reject("Cycles combine-closure sockets are incomplete");
      }
      if (closure1->link == nullptr && closure2->link == nullptr) {
        return true;
      }
      if (factor != nullptr && factor->link != nullptr) {
        GraphNodeSet dependencies;
        find_dependencies(dependencies, state->nodes_done, factor);
        if (!generate_svm_nodes(dependencies, state)) {
          return false;
        }

        GraphNodeSet closure1_dependencies;
        GraphNodeSet closure2_dependencies;
        GraphNodeSet shared_dependencies;
        find_dependencies(closure1_dependencies, state->nodes_done, closure1);
        find_dependencies(closure2_dependencies, state->nodes_done, closure2);
        std::set_intersection(
            closure1_dependencies.begin(), closure1_dependencies.end(),
            closure2_dependencies.begin(), closure2_dependencies.end(),
            std::inserter(shared_dependencies, shared_dependencies.begin()),
            GraphNodeIdComparator{});

        if (root_node != node) {
          for (auto &input : root_node->inputs) {
            GraphNodeSet root_dependencies;
            find_dependencies(root_dependencies, state->nodes_done, &input,
                              node);
            std::set_intersection(
                root_dependencies.begin(), root_dependencies.end(),
                closure1_dependencies.begin(), closure1_dependencies.end(),
                std::inserter(shared_dependencies,
                              shared_dependencies.begin()),
                GraphNodeIdComparator{});
            std::set_intersection(
                root_dependencies.begin(), root_dependencies.end(),
                closure2_dependencies.begin(), closure2_dependencies.end(),
                std::inserter(shared_dependencies,
                              shared_dependencies.begin()),
                GraphNodeIdComparator{});
          }
        }
        if (!shared_dependencies.empty()) {
          if (closure1->link != nullptr &&
              !generated_shared_closure_nodes(
                  root_node, closure1->link->parent, state,
                  shared_dependencies)) {
            return false;
          }
          if (closure2->link != nullptr &&
              !generated_shared_closure_nodes(
                  root_node, closure2->link->parent, state,
                  shared_dependencies)) {
            return false;
          }
          if (!generate_svm_nodes(shared_dependencies, state)) {
            return false;
          }
        }

        if (closure1->link != nullptr) {
          const auto start = _stream.size();
          const auto cond_offset = stack_assign(factor);
          static_cast<void>(add_node(
              nullptr, NODE_JUMP_IF_ONE,
              SVMNodeJumpIfOne{.jump_offset = 0,
                               .stack_offset = cond_offset,
                               ._pad = {0u, 0u, 0u}}));
          begin_ir_jump_block(true, cond_offset);
          if (!generate_multi_closure(root_node, closure1->link->parent,
                                      state)) {
            return false;
          }
          end_ir_jump_block();
          constexpr auto node_size =
              1u + sizeof(SVMNodeJumpIfOne) / sizeof(std::uint32_t);
          _stream.set_word(start + 1u,
                           static_cast<std::uint32_t>(_stream.size() -
                                                      (start + node_size)));
        }
        if (closure2->link != nullptr) {
          const auto start = _stream.size();
          const auto cond_offset = stack_assign(factor);
          static_cast<void>(add_node(
              nullptr, NODE_JUMP_IF_ZERO,
              SVMNodeJumpIfZero{.jump_offset = 0,
                                .stack_offset = cond_offset,
                                ._pad = {0u, 0u, 0u}}));
          begin_ir_jump_block(false, cond_offset);
          if (!generate_multi_closure(root_node, closure2->link->parent,
                                      state)) {
            return false;
          }
          end_ir_jump_block();
          constexpr auto node_size =
              1u + sizeof(SVMNodeJumpIfZero) / sizeof(std::uint32_t);
          _stream.set_word(start + 1u,
                           static_cast<std::uint32_t>(_stream.size() -
                                                      (start + node_size)));
        }
        factor->stack_offset = SVM_STACK_INVALID;
      } else {
        if (closure1->link != nullptr &&
            !generate_multi_closure(root_node, closure1->link->parent, state)) {
          return false;
        }
        if (closure2->link != nullptr &&
            !generate_multi_closure(root_node, closure2->link->parent, state)) {
          return false;
        }
      }
    } else if (!generate_closure_node(node, state)) {
      return false;
    }

    state->nodes_done.insert(node);
    state->nodes_done_flag[node->id] = true;
    return true;
  }

  void reset_type_state() {
    _stack.clear();
    for (const auto &node : _graph.nodes()) {
      node->added_to_svm = false;
      for (auto &input : node->inputs) {
        input.stack_offset = SVM_STACK_INVALID;
      }
      for (auto &output_socket : node->outputs) {
        output_socket.stack_offset = SVM_STACK_INVALID;
      }
    }
  }

  [[nodiscard]] bool compile_type(ShaderType type) {
    _current_type = type;
    const auto ir_entry =
        type == SHADER_TYPE_BUMP ? SHADER_TYPE_SURFACE : type;
    _ir_block_stack = {&_ir.routines[static_cast<std::size_t>(ir_entry)]};
    reset_type_state();
    CompilerState state{_graph.node_id_capacity()};
    GraphInput *root_input = nullptr;
    auto *output_node = _graph.output_node();
    if (output_node == nullptr) {
      return reject("Cycles SVM graph has no OutputNode");
    }
    switch (type) {
      case SHADER_TYPE_SURFACE:
        root_input = output_node->input("Surface");
        state.node_feature_mask = kernel_feature_node_mask_surface;
        break;
      case SHADER_TYPE_VOLUME:
        root_input = output_node->input("Volume");
        state.node_feature_mask = kernel_feature_node_mask_volume;
        break;
      case SHADER_TYPE_DISPLACEMENT:
        root_input = output_node->input("Displacement");
        state.node_feature_mask = kernel_feature_node_mask_displacement;
        break;
      case SHADER_TYPE_BUMP:
        root_input = output_node->input("Normal");
        state.node_feature_mask = kernel_feature_node_mask_displacement;
        break;
    }
    const auto need_bump_state =
        type == SHADER_TYPE_BUMP && _use_bump_eval_state;
    if (need_bump_state) {
      _bump_state_offset = stack_find_offset(SVM_BUMP_EVAL_STATE_SIZE);
      if (!_diagnostic.empty()) {
        _bump_state_offset = SVM_STACK_INVALID;
        return false;
      }
      SVMCompiler::add_node(
          nullptr, NODE_ENTER_BUMP_EVAL,
          SVMNodeEnterBumpEval{.state_offset = _bump_state_offset,
                               ._pad = {0u, 0u, 0u}});
    }
    if (root_input != nullptr && root_input->link != nullptr &&
        !generate_multi_closure(root_input->link->parent,
                                root_input->link->parent, &state)) {
      _bump_state_offset = SVM_STACK_INVALID;
      return false;
    }
    _current_node = output_node;
    output_node->compile(*this);
    _current_node = nullptr;
    if (!_diagnostic.empty()) {
      _bump_state_offset = SVM_STACK_INVALID;
      return false;
    }
    if (need_bump_state) {
      SVMCompiler::add_node(
          nullptr, NODE_LEAVE_BUMP_EVAL,
          SVMNodeLeaveBumpEval{.state_offset = _bump_state_offset,
                               ._pad = {0u, 0u, 0u}});
      _bump_state_offset = SVM_STACK_INVALID;
    }
    if (type != SHADER_TYPE_BUMP) {
      static_cast<void>(add_node(NODE_END));
    }
    auto &usage = current_entry_usage();
    usage.peak_stack_usage = std::max(usage.peak_stack_usage, _stack.type_peak());
    return _diagnostic.empty();
  }

  [[nodiscard]] ShaderImage finish(bool valid) {
    ShaderImage result;
    result.valid = valid && _diagnostic.empty();
    result.diagnostic = std::move(_diagnostic);
    result.words.assign(_stream.words().begin(), _stream.words().end());
    result.node_types_used = _stream.node_types_used();
    result.attribute_requests.assign(_attribute_requests.requests().begin(),
                                     _attribute_requests.requests().end());
    result.osl_scripts = _osl_scripts;
    result.osl_script_patch_offsets = _osl_script_patch_offsets;
    result.peak_stack_usage = _stack.peak();
    if (result.valid) {
      result.entry_usage = _entry_usage;
      result.ir = _ir;
    }
    result.metadata = _metadata;
    return result;
  }

public:
  Compiler(const ShaderProgram &shader, AttributeIDMap &attribute_ids,
           ImageIDMap &image_ids, IESIDMap &ies_ids,
           ShaderCompileContext context)
      : _graph{CyclesGraph::project(shader, context.color_space,
                                    context.enable_texture_derivatives)},
        _attribute_ids{attribute_ids},
        _image_ids{image_ids},
        _ies_ids{ies_ids},
        _background{context.background},
        _use_bump_eval_state{
            context.displacement_method == contract::DisplacementMethod::both} {
    // The compiler starts with a closed-world false fact and widens it while
    // traversing reachable finalized surface closures. Invalid/failed images
    // are never consumed by the scene linker, while inert holes explicitly
    // carry false metadata below.
    _metadata.may_have_thin_film = false;
    _metadata.surface_closure_usage = ClosureUsage::none();
    _metadata.mix_blend_mask = 0u;
    _metadata.normal_map_space_mask = 0u;
    _metadata.normal_map_uses_original_base = false;
    _metadata.noise_may_have_distortion = false;
    _metadata.noise_may_need_color = false;
    _metadata.tex_coord_mask = 0u;
    _metadata.bump_uses_object_space = false;
    _metadata.curves_may_extrapolate = false;
    _metadata.math_type_mask = 0ull;
    _metadata.vector_math_type_mask = 0ull;
    _metadata.mapping_type_mask = 0u;
    _metadata.mapping_may_rotate = false;
    _metadata.map_range_type_mask = 0u;
    _metadata.voronoi_dimension_mask = 0u;
    _metadata.voronoi_feature_mask = 0u;
    _metadata.voronoi_metric_mask = 0u;
    _metadata.voronoi_may_have_detail = false;
    _metadata.voronoi_may_normalize = false;
    _metadata.voronoi_may_need_color = false;
    _metadata.voronoi_may_need_position = false;
    _metadata.voronoi_may_need_radius = false;
    _metadata.wave_type_mask = 0u;
    _metadata.wave_profile_mask = 0u;
    _metadata.wave_may_have_distortion = false;
    _metadata.num_closures = _graph.get_num_closures();
    _metadata.surface_num_closures = _graph.get_num_surface_closures();
    for (auto &usage : _entry_usage) {
      usage.noise_usage = NoiseUsage::none();
    }
    _metadata.has_surface = _graph.root(GraphDomain::surface) != nullptr;
    _metadata.has_volume = _graph.root(GraphDomain::volume) != nullptr;
    _metadata.has_volume_connected =
        shader.graph().root(contract::ShaderDomain::volume).has_value();
    _metadata.kernel_features |=
        _metadata.has_volume_connected ? kernel_feature_volume : 0u;
    const auto has_displacement =
        shader.graph().root(contract::ShaderDomain::displacement).has_value();
    if (has_displacement) {
      _metadata.kernel_features |= kernel_feature_node_bump;
      if (context.displacement_method ==
          contract::DisplacementMethod::both) {
        _metadata.kernel_features |= kernel_feature_node_bump_state;
      }
    }
    _metadata.has_bump_from_displacement =
        context.displacement_method != contract::DisplacementMethod::displacement &&
        _graph.root(GraphDomain::surface) != nullptr &&
        _graph.root(GraphDomain::bump) != nullptr;
    _metadata.has_bssrdf_bump = _metadata.has_bump_from_displacement;
    for (const auto &node : _graph.nodes()) {
      _metadata.kernel_features |= node->get_feature();
      // ShaderManager::get_graph_kernel_features queries all finalized graph
      // nodes, unlike the surface-only flags collected during SVM emission.
      _metadata.kernel_features |=
          node->has_surface_transparent() ? kernel_feature_transparent : 0u;
      _metadata.kernel_features |=
          node->has_surface_bssrdf() ? kernel_feature_subsurface : 0u;
      _metadata.has_light_path_node |=
          node->special_type == GraphNodeSpecialType::light_path;
      if (node->special_type == GraphNodeSpecialType::output_aov) {
        _metadata.emission_is_constant = false;
      }
    }
    _metadata.emission_estimate = output_estimate_emission(
        _graph.root(GraphDomain::surface),
        _metadata.emission_is_constant);
    for (const auto &request : _graph.attribute_requests()) {
      if (request.standard != ATTR_STD_NONE) {
        _attribute_requests.add(request.standard);
      } else {
        _attribute_requests.add(request.name);
      }
    }
    if (context.displacement_method == contract::DisplacementMethod::both &&
        _graph.root(GraphDomain::displacement) != nullptr) {
      _attribute_requests.add(ATTR_STD_POSITION_UNDISPLACED);
      _attribute_requests.add(ATTR_STD_NORMAL_UNDISPLACED);
    }
  }

  [[nodiscard]] ShaderImage compile() {
    if (!_graph.valid()) {
      static_cast<void>(reject(_graph.diagnostic()));
      return finish(false);
    }
    const auto jump_index = _stream.add_node(
        NODE_SHADER_JUMP, SVMNodeShaderJump{0, 0, 0});
    if (jump_index != 0u) {
      std::abort();
    }
    for (auto &usage : _entry_usage) {
      usage.node_types_used[NODE_SHADER_JUMP] = true;
    }

    const auto has_bump = _graph.root(GraphDomain::bump) != nullptr;
    const auto surface_offset = _stream.size();
    if (has_bump && !compile_type(SHADER_TYPE_BUMP)) {
      return finish(false);
    }
    if (!compile_type(SHADER_TYPE_SURFACE)) {
      return finish(false);
    }
    const auto volume_offset = _stream.size();
    if (!compile_type(SHADER_TYPE_VOLUME)) {
      return finish(false);
    }
    const auto displacement_offset = _stream.size();
    if (!compile_type(SHADER_TYPE_DISPLACEMENT)) {
      return finish(false);
    }

    constexpr auto maximum_offset = static_cast<std::size_t>(
        std::numeric_limits<std::int32_t>::max());
    if (surface_offset > maximum_offset || volume_offset > maximum_offset ||
        displacement_offset > maximum_offset) {
      static_cast<void>(reject("Cycles SVM shader offsets overflow int32"));
      return finish(false);
    }
    _stream.set_word(1u, static_cast<std::uint32_t>(surface_offset));
    _stream.set_word(2u, static_cast<std::uint32_t>(volume_offset));
    _stream.set_word(3u, static_cast<std::uint32_t>(displacement_offset));
    return finish(true);
  }
};

std::uint32_t Compiler::attribute_standard(std::string_view name) {
  const auto standard = attribute_standard_from_name(name);
  return standard != ATTR_STD_NONE ? attribute(standard) : attribute(name);
}

} // namespace

std::uint64_t AttributeIDMap::get_attribute_id(std::string_view name) {
  const std::scoped_lock lock{_attribute_lock};
  const auto iter = _unique_attribute_id.find(std::string{name});
  if (iter != _unique_attribute_id.end()) {
    return iter->second;
  }
  const auto id = static_cast<std::uint64_t>(ATTR_STD_NUM) +
                  _unique_attribute_id.size();
  _unique_attribute_id.emplace(std::string{name}, id);
  return id;
}

std::vector<std::pair<std::string, std::uint64_t>>
AttributeIDMap::bindings() const {
  const std::scoped_lock lock{_attribute_lock};
  std::vector<std::pair<std::string, std::uint64_t>> result;
  result.reserve(_unique_attribute_id.size());
  for (const auto &[name, id] : _unique_attribute_id) {
    result.emplace_back(name, id);
  }
  std::ranges::sort(result, {}, &decltype(result)::value_type::second);
  return result;
}

std::int32_t ImageIDMap::get_image_id(ImageBinding binding) {
  const std::scoped_lock lock{_image_lock};
  if (const auto iter = _image_ids.find(binding); iter != _image_ids.end()) {
    return iter->second;
  }
  if (_bindings.size() >=
      static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    return std::numeric_limits<std::int32_t>::max();
  }
  const auto id = static_cast<std::int32_t>(_bindings.size());
  _bindings.emplace_back(binding);
  _image_ids.emplace(binding, id);
  return id;
}

std::uint8_t ImageIDMap::illuminant_slot(io::LinearLightSpace space) {
  const std::scoped_lock lock{_image_lock};
  const auto it = std::find(_illuminants.begin(), _illuminants.end(), space);
  if (it != _illuminants.end()) {
    return static_cast<std::uint8_t>(1u + std::distance(_illuminants.begin(), it));
  }
  _illuminants.emplace_back(space);
  return static_cast<std::uint8_t>(_illuminants.size());
}

std::vector<io::LinearLightSpace> ImageIDMap::illuminants() const {
  const std::scoped_lock lock{_image_lock};
  return _illuminants;
}

std::vector<ImageBinding> ImageIDMap::bindings() const {
  const std::scoped_lock lock{_image_lock};
  return _bindings;
}

ShaderImage compile_shader(const ShaderProgram &shader,
                           AttributeIDMap &attribute_ids,
                           ImageIDMap &image_ids,
                           IESIDMap &ies_ids,
                           ShaderCompileContext context) {
  return Compiler{shader, attribute_ids, image_ids, ies_ids, context}.compile();
}

ShaderImage compile_shader(const ShaderProgram &shader,
                           AttributeIDMap &attribute_ids,
                           ImageIDMap &image_ids,
                           ShaderCompileContext context) {
  IESIDMap ies_ids;
  return compile_shader(shader, attribute_ids, image_ids, ies_ids, context);
}

ShaderImage compile_shader(const ShaderProgram &shader,
                           AttributeIDMap &attribute_ids,
                           ShaderCompileContext context) {
  ImageIDMap image_ids;
  IESIDMap ies_ids;
  return compile_shader(shader, attribute_ids, image_ids, ies_ids, context);
}

} // namespace psycles::compiler::cycles_svm
