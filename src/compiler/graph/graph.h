/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/compiler/svm/attribute_request.h>
#include <psycles/compiler/svm/closure_usage.h>
#include <psycles/compiler/svm/types.h>
#include <psycles/compiler/graph/shader_program.h>
#include <psycles/scene/scene.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace psycles::compiler::svm {

class SVMCompiler;
class ConstantFolder;
class LoweredGraph;
class TextureMapping;

// These private tags identify nodes created during lowering. Equality and
// deduplication distinguish default coordinates and weight additions from
// authored nodes even when they use the same implementation.
namespace lowered_node {
inline constexpr auto output = "output";
inline constexpr auto default_coordinates = "default_coordinates";
inline constexpr auto mix_weights = "mix_weights";
inline constexpr auto weight_add = "weight_add";
inline constexpr auto auto_convert = "auto_convert";
inline constexpr auto set_normal = "set_normal";
inline constexpr auto vector_map_range = "vector_map_range";
} // namespace lowered_node

// The mutable graph follows the Cycles 5.2 ShaderGraph topology. Only the
// source graph in ShaderProgram crosses the scene serialization boundary.

enum class GraphSocketType : std::uint8_t {
  floating,
  integer,
  color,
  vector,
  normal,
  point,
  closure,
};

enum class GraphNodeSpecialType : std::uint8_t {
  none,
  autoconvert,
  geometry,
  bump,
  closure,
  combine_closure,
  output,
  output_aov,
  light_path,
};

enum ShaderBump : std::uint8_t {
  SHADER_BUMP_NONE,
  SHADER_BUMP_CENTER,
  SHADER_BUMP_DX,
  SHADER_BUMP_DY,
};

enum class GraphDomain : std::uint8_t {
  surface,
  volume,
  displacement,
  bump,
  count,
};

enum GraphSocketFlag : std::uint16_t {
  graph_socket_none = 0u,
  graph_socket_link_texture_generated = 1u << 0u,
  graph_socket_link_texture_normal = 1u << 1u,
  graph_socket_link_texture_uv = 1u << 2u,
  graph_socket_link_texture_incoming = 1u << 3u,
  graph_socket_link_incoming = 1u << 4u,
  graph_socket_link_normal = 1u << 5u,
  graph_socket_link_position = 1u << 6u,
  graph_socket_link_tangent = 1u << 7u,
  graph_socket_osl_internal = 1u << 8u,
};

struct GraphNode;
struct GraphOutput;

// Global shader storage uses the conservative graph bound. Surface evaluation
// can specialize its own pool after constant folding and layer pruning.
struct ClosureBudget {
  std::uint32_t total{};
  std::uint32_t surface{};

  // MAX_VOLUME_STACK_SIZE is the scene-wide bound. The active stack depth
  // may be smaller after transport specialization.
  [[nodiscard]] static constexpr ClosureBudget volume(std::uint32_t phases = 1u) noexcept {
    return {.total = 32u * phases, .surface = 0u};
  }
};

struct GraphAttributeContext {
  bool has_surface{};
  bool has_volume{};
  bool has_displacement{};

  [[nodiscard]] bool has_surface_link() const noexcept {
    return has_surface || has_displacement;
  }
};

struct GraphInput {
  GraphNode *parent{};
  std::string name;
  GraphSocketType type{};
  std::uint16_t flags{};
  std::optional<scene::SocketValue> value;
  GraphOutput *link{};
  SVMStackOffset stack_offset{SVM_STACK_INVALID};
  bool constant_folded_in{};

  // Folding removes the edge but keeps its value in the SVM stack.
  // Specialization and bytecode emission must agree on the input's presence.
  [[nodiscard]] bool has_linked_value() const noexcept {
    return link != nullptr || constant_folded_in;
  }
};

struct GraphOutput {
  GraphNode *parent{};
  std::string name;
  GraphSocketType type{};
  std::vector<GraphInput *> links;
  SVMStackOffset stack_offset{SVM_STACK_INVALID};
  // Temporary Blender LinkedSocketValue forwarding. Consumed when native
  // socket links are reconstructed, before Cycles cleanup or SVM compilation.
  GraphOutput *blender_source{};
};

using GraphProperties = decltype(scene::ShaderNode::properties);

struct GraphNode {
  virtual ~GraphNode() noexcept = default;

  std::uint32_t id{};
  std::string type;
  std::string label;
  std::vector<GraphInput> inputs;
  std::vector<GraphOutput> outputs;
  GraphProperties properties;
  GraphNodeSpecialType special_type{GraphNodeSpecialType::none};
  ShaderBump bump{SHADER_BUMP_NONE};
  float bump_filter_width{};
  bool added_to_svm{};
  bool need_derivatives{};
  scene::BlenderNodeCompatMeta::Origin origin{
      scene::BlenderNodeCompatMeta::Origin::authored};

  virtual void compile(SVMCompiler &compiler) = 0;
  virtual void attributes(const GraphAttributeContext &context,
                          AttributeRequestSet &requests) const;
  virtual void expand(LoweredGraph &graph);
  // Blender evaluates nodes backed by a multi-function before Cycles builds
  // its ShaderGraph. Keep that fold stage distinct from Cycles' own
  // ShaderNode::constant_fold pass: a value produced only by the latter must
  // not make a downstream Blender function node retroactively foldable.
  virtual void inline_blender_constant_fold(const ConstantFolder &folder);
  virtual void constant_fold(const ConstantFolder &folder);
  virtual void simplify_settings();
  // Subclass state which does not belong to the serialized socket/property
  // maps is copied explicitly when ShaderGraph duplicates bump dependencies.
  virtual void copy_runtime_state_from(const GraphNode &other);
  [[nodiscard]] virtual TextureMapping *texture_mapping() noexcept;
  [[nodiscard]] virtual const TextureMapping *texture_mapping() const noexcept;
  [[nodiscard]] virtual std::uint32_t get_feature() const noexcept;
  // A generic closure socket can feed more than one shader entry.
  [[nodiscard]] virtual std::uint32_t closure_features(ShaderType) const noexcept {
    return get_feature();
  }
  [[nodiscard]] virtual ClosureType get_closure_type() const noexcept {
    return CLOSURE_NONE_ID;
  }
  [[nodiscard]] virtual ClosureBudget closure_budget() const noexcept;
  [[nodiscard]] virtual ClosureUsage
  get_surface_closure_usage() const noexcept {
    return ClosureUsage::none();
  }
  [[nodiscard]] virtual ShaderNodeType shader_node_type() const noexcept;
  [[nodiscard]] bool outputs_have_derivatives() const noexcept;
  [[nodiscard]] virtual bool equals(const GraphNode &other) const noexcept;
  [[nodiscard]] virtual bool has_surface_emission() const noexcept;
  [[nodiscard]] virtual bool has_surface_transparent() const noexcept;
  [[nodiscard]] virtual bool has_surface_bssrdf() const noexcept;
  [[nodiscard]] virtual bool has_bump() const noexcept;
  [[nodiscard]] virtual bool has_bssrdf_bump() const noexcept;
  [[nodiscard]] virtual bool has_spatial_varying() const noexcept;
  [[nodiscard]] virtual bool has_volume_spatial_varying() const noexcept {
    return has_spatial_varying();
  }
  [[nodiscard]] virtual bool has_attribute_dependency() const noexcept;
  [[nodiscard]] virtual bool has_volume_support() const noexcept;
  [[nodiscard]] virtual bool is_linear_operation() const noexcept;

  [[nodiscard]] GraphInput *input(std::string_view name) noexcept;
  [[nodiscard]] const GraphInput *input(std::string_view name) const noexcept;
  [[nodiscard]] GraphOutput *output(std::string_view name) noexcept;
  [[nodiscard]] const GraphOutput *output(std::string_view name) const noexcept;
};

[[nodiscard]] std::unique_ptr<GraphNode>
make_graph_node(std::string_view type, GraphProperties properties = {});

struct GraphNodeIdComparator {
  [[nodiscard]] bool operator()(const GraphNode *lhs,
                                const GraphNode *rhs) const noexcept {
    return lhs->id < rhs->id;
  }
};

using GraphNodeSet = std::set<GraphNode *, GraphNodeIdComparator>;

class LoweredGraph {
private:
  std::vector<std::unique_ptr<GraphNode>> _nodes;
  std::uint32_t _next_node_id{};
  std::string _diagnostic;
  scene::ShaderColorSpace _color_space;
  std::vector<AttributeRequest> _attribute_requests;

public:
  [[nodiscard]] static LoweredGraph
  project(const ShaderProgram &shader,
          const scene::ShaderColorSpace &color_space = {},
          bool enable_texture_derivatives = false);

  [[nodiscard]] bool valid() const noexcept { return _diagnostic.empty(); }
  [[nodiscard]] const std::string &diagnostic() const noexcept {
    return _diagnostic;
  }
  [[nodiscard]] ClosureBudget closure_budget() const noexcept;
  [[nodiscard]] const std::vector<std::unique_ptr<GraphNode>> &nodes() const
      noexcept {
    return _nodes;
  }
  [[nodiscard]] std::size_t node_id_capacity() const noexcept {
    return _next_node_id;
  }
  [[nodiscard]] std::span<const AttributeRequest>
  attribute_requests() const noexcept {
    return _attribute_requests;
  }
  [[nodiscard]] Vec3f
  rec709_to_scene_linear(Vec3f value) const noexcept;
  [[nodiscard]] float linear_rgb_to_gray(Vec3f value) const noexcept;
  [[nodiscard]] float blender_rgb_to_gray(Vec3f value) const noexcept {
    const auto weights = _color_space.effective_luma_weights();
    return weights.x * value.x + weights.y * value.y + weights.z * value.z;
  }
  [[nodiscard]] GraphOutput *root(GraphDomain domain) const noexcept;
  [[nodiscard]] GraphNode *output_node() const noexcept {
    return _nodes.empty() ? nullptr : _nodes.front().get();
  }

  [[nodiscard]] GraphNode *add_node(
      std::string type, std::string label,
      std::vector<GraphInput> inputs,
      std::vector<GraphOutput> outputs,
      GraphNodeSpecialType special_type = GraphNodeSpecialType::none,
      GraphProperties properties = {});
  [[nodiscard]] bool connect(GraphOutput *output, GraphInput *input) noexcept;
  void disconnect(GraphInput *input) noexcept;
  void disconnect(GraphOutput *output) noexcept;
  // Node expansion uses the same first-error diagnostic as graph projection.
  void reject(std::string diagnostic);

  // Exact ShaderGraph::default_inputs and transform_multi_closure stages for
  // the SVM-visible graph. Unsupported source metadata fails projection.
  void default_inputs();
  void project_texture_mappings();
  void transform_multi_closure(GraphNode *node, GraphOutput *weight_output,
                               bool volume);
  void expand();
  void clean();
  void refine_bump_nodes();
  void propagate_derivatives(bool enable_texture_derivatives);

private:
  [[nodiscard]] bool connect_with_autoconvert(GraphOutput *output,
                                              GraphInput *input);
  void compose_float3_autoconverts();
  void project_socket_types();
  void inline_blender_functions();
  void collect_attribute_requests();
  void constant_fold();
  void simplify_settings();
  void deduplicate_nodes();
  void optimize_volume_output();
  void relink(GraphNode *node, GraphOutput *from, GraphOutput *to);
  void break_cycles(GraphNode *node, std::vector<bool> &visited,
                    std::vector<bool> &on_stack);
  void find_dependencies(GraphNodeSet &dependencies, GraphInput *input);
  void copy_nodes(
      GraphNodeSet &nodes,
      std::map<GraphNode *, GraphNode *, GraphNodeIdComparator> &node_map);
};

[[nodiscard]] std::optional<GraphSocketType>
graph_socket_type(scene::SocketType type) noexcept;

} // namespace psycles::compiler::svm
