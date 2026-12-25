#include <psycles/compiler/graph/osl/script.h>

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <utility>

namespace psycles::compiler::osl {

namespace {

void append_escaped_param_line(std::string &dst,
                               std::string_view key,
                               std::string_view value) {
  auto escape = [&](std::string_view src) {
    for (const char ch : src) {
      if (ch == '\\') {
        dst += "\\\\";
      } else if (ch == '\n') {
        dst += "\\n";
      } else if (ch == '\r') {
        dst += "\\r";
      } else if (ch == '=') {
        dst += "\\=";
      } else {
        dst.push_back(ch);
      }
    }
  };
  escape(key);
  dst.push_back('=');
  escape(value);
  dst.push_back('\n');
}

} // namespace

StringParameters parse_string_parameters(std::string_view encoded) {
  StringParameters entries;
  std::size_t pos = 0u;
  while (pos < encoded.size()) {
    const auto nl = encoded.find('\n', pos);
    const auto line = encoded.substr(
        pos, nl == std::string_view::npos ? encoded.size() - pos : nl - pos);
    std::string key;
    std::string val;
    bool in_val = false;
    bool escaped = false;
    for (const char ch : line) {
      if (escaped) {
        char decoded = ch;
        if (ch == 'n') { decoded = '\n'; }
        else if (ch == 'r') { decoded = '\r'; }
        (in_val ? val : key).push_back(decoded);
        escaped = false;
      } else if (ch == '\\') {
        escaped = true;
      } else if (ch == '=' && !in_val) {
        in_val = true;
      } else {
        (in_val ? val : key).push_back(ch);
      }
    }
    if (in_val && !key.empty()) {
      entries.emplace_back(std::move(key), std::move(val));
    }
    if (nl == std::string_view::npos) {
      break;
    }
    pos = nl + 1u;
  }
  return entries;
}

scene::NodeId ScriptNode::add_to(scene::ShaderGraph &graph, std::string label) const {
  using scene::SocketType;
  using scene::SocketValue;
  const bool closure = std::any_of(outputs.begin(), outputs.end(), [](const auto &socket) {
    return socket.type == SocketType::closure || socket.type == SocketType::volume_closure;
  });
  std::string encoded;
  for (const auto &[key, value] : strings) {
    append_escaped_param_line(encoded, key, value);
  }
  const auto node = graph.add_node(node_type::osl_script, std::move(label));
  const auto property = [&](std::string key, SocketValue value) {
    static_cast<void>(graph.set_property(node, std::move(key), std::move(value)));
  };
  property("ScriptName", SocketValue::string(name));
  property("Bytecode", SocketValue::string(bytecode));
  property("InputTypes", SocketValue::string(scene::encode_dynamic_sockets(inputs)));
  property("OutputTypes", SocketValue::string(scene::encode_dynamic_sockets(outputs)));
  property("StringParams", SocketValue::string(std::move(encoded)));
  property("HasClosureOutput", SocketValue::boolean(closure));
  return node;
}

scene::NodeSchema script_schema() {
  using scene::ShaderFeature;
  using scene::SocketType;
  using scene::SocketValue;
  const auto text = [](std::string key) {
    return scene::PropertySchema{.name = std::move(key),
                                 .type = SocketType::string,
                                 .default_value = SocketValue::string("")};
  };
  return {.type = node_type::osl_script,
          .inputs = {},
          .outputs = {},
          .properties = {text("Bytecode"), text("ScriptName"), text("InputTypes"),
                         text("OutputTypes"), text("StringParams"),
                         {.name = "HasClosureOutput",
                          .type = SocketType::boolean,
                          .default_value = SocketValue::boolean(false)}},
          .required_features = feature_bit(ShaderFeature::surface) |
                               feature_bit(ShaderFeature::ray_state) |
                               feature_bit(ShaderFeature::attributes),
          .allow_dynamic_sockets = true};
}

} // namespace psycles::compiler::osl
