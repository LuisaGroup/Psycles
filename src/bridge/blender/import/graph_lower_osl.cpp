#include "graph_lowering_component.h"

#include <psycles/compiler/graph/osl/script.h>

#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace psycles::adapter::blender::detail {
namespace {

using scene::SocketType;

[[nodiscard]] std::optional<SocketType> osl_blender_socket_type(
    std::string_view raw_type,
    SocketType closure_kind) noexcept {
  if (raw_type.find("Shader") != std::string_view::npos ||
      raw_type == "SHADER") {
    return closure_kind;
  }
  if (raw_type.find("Color") != std::string_view::npos || raw_type == "RGBA") {
    return SocketType::color;
  }
  if (raw_type.find("Vector") != std::string_view::npos ||
      raw_type == "VECTOR") {
    return SocketType::vector;
  }
  if (raw_type.find("Float") != std::string_view::npos ||
      raw_type == "VALUE") {
    return SocketType::floating;
  }
  if (raw_type.find("Bool") != std::string_view::npos ||
      raw_type == "BOOLEAN") {
    return SocketType::boolean;
  }
  if (raw_type.find("Int") != std::string_view::npos || raw_type == "INT") {
    return SocketType::integer;
  }
  if (raw_type.find("String") != std::string_view::npos ||
      raw_type == "STRING") {
    return SocketType::string;
  }
  return std::nullopt;
}

class OslNodeLoweringComponent final : public BlenderNodeLoweringComponent {
public:
  [[nodiscard]] std::optional<TypedOutput> lower(
      BlenderNodeLoweringContext &context,
      const BlenderNodeLoweringRequest &request) const override {
    if (request.type != "SCRIPT") {
      return std::nullopt;
    }

    const auto shared_key = "osl:" + request.socket;
    if (auto cached = context.shared_output(request.node_name, shared_key)) {
      return request.finish(*cached);
    }

    auto *osl_data = member(member(request.node, "special"), "osl");
    const auto oso_text = text(member(osl_data, "oso"));
    const auto script_name = text(member(osl_data, "script_name"));
    if (oso_text.empty()) {
      context.warn_once(
          "osl-empty:" + request.node_name,
          "OSL script node '" + request.node_name +
              "' has no compiled .oso bytecode; using default output");
      return request.finish(context.constant_from_output(
          request.node, request.socket, request.requested));
    }

    const auto closure_kind =
        request.requested == SocketType::volume_closure
            ? SocketType::volume_closure
            : SocketType::closure;

    compiler::osl::ScriptNode script{.name = script_name, .bytecode = oso_text};
    if (auto *raw_inputs = member(request.node, "inputs");
        raw_inputs != nullptr && yyjson_is_arr(raw_inputs)) {
      yyjson_arr_iter iter = yyjson_arr_iter_with(raw_inputs);
      while (auto *sock = yyjson_arr_iter_next(&iter)) {
        const auto id = text(member(sock, "identifier"));
        const auto raw_type = text(member(sock, "type"));
        const auto mapped = osl_blender_socket_type(raw_type, closure_kind);
        if (!mapped || id.empty()) {
          continue;
        }
        if (*mapped == SocketType::string) {
          script.strings.emplace_back(id, text(member(sock, "default")));
          continue;
        }
        script.inputs.push_back({.name = id, .type = *mapped});
      }
    }

    if (auto *raw_outputs = member(request.node, "outputs");
        raw_outputs != nullptr && yyjson_is_arr(raw_outputs)) {
      yyjson_arr_iter iter = yyjson_arr_iter_with(raw_outputs);
      while (auto *sock = yyjson_arr_iter_next(&iter)) {
        const auto id = text(member(sock, "identifier"));
        const auto raw_type = text(member(sock, "type"));
        const auto mapped = osl_blender_socket_type(raw_type, closure_kind);
        if (!mapped || id.empty() || *mapped == SocketType::string) {
          continue;
        }
        script.outputs.push_back({.name = id, .type = *mapped});
      }
    }

    const auto node_id = script.add_to(context.graph(), request.node_name);
    for (const auto &in : script.inputs) {
      static_cast<void>(
          context.bind(node_id, in.name, request.node, in.name, in.type));
    }

    std::optional<TypedOutput> matched;
    for (const auto &out : script.outputs) {
      TypedOutput typed{
          .ref = {.node = node_id, .socket = out.name},
          .type = out.type,
      };
      context.remember_shared_output(
          request.node_name, "osl:" + out.name, typed);
      if (out.name == request.socket) {
        matched = typed;
      }
    }

    if (matched) {
      return request.finish(*matched);
    }
    return request.finish(context.constant_from_output(
        request.node, request.socket, request.requested));
  }
};

} // namespace

std::unique_ptr<BlenderNodeLoweringComponent>
make_blender_osl_lowering_component() {
  return std::make_unique<OslNodeLoweringComponent>();
}

} // namespace psycles::adapter::blender::detail
