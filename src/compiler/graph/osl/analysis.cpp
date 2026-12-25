#include "analysis.h"
#include "../../osl/closures.h"

#include <algorithm>
#include <optional>
#include <utility>

namespace psycles::compiler::osl {
namespace {

[[nodiscard]] std::optional<ParamKind> kind_from_oso_type(
    std::string_view type_name) noexcept {
  if (type_name == "float") { return ParamKind::floating; }
  if (type_name == "int") { return ParamKind::integer; }
  if (type_name == "color") { return ParamKind::color; }
  if (type_name == "vector") { return ParamKind::vector; }
  if (type_name == "point") { return ParamKind::point; }
  if (type_name == "normal") { return ParamKind::normal; }
  if (type_name == "closure color") { return ParamKind::closure; }
  if (type_name == "string") { return ParamKind::string; }
  return std::nullopt;
}

[[nodiscard]] bool is_builtin_osl_attribute(std::string_view name) noexcept {
  return name.empty() || name.starts_with("geom:") ||
         name.starts_with("object:") || name.starts_with("camera:") ||
         name.starts_with("shader:") || name.starts_with("path:") ||
         name.starts_with("hit:") || name.starts_with("material:");
}

[[nodiscard]] std::string unquote_oso_string(std::string_view token) {
  if (token.size() >= 2u && token.front() == '"' && token.back() == '"') {
    token = token.substr(1u, token.size() - 2u);
  }
  std::string out;
  out.reserve(token.size());
  for (std::size_t i = 0u; i < token.size(); ++i) {
    if (token[i] == '\\' && i + 1u < token.size()) {
      const char next = token[++i];
      if (next == 'n') { out.push_back('\n'); }
      else if (next == 't') { out.push_back('\t'); }
      else { out.push_back(next); }
    } else {
      out.push_back(token[i]);
    }
  }
  return out;
}

[[nodiscard]] std::uint32_t oso_closure_slot_cost(
    std::string_view closure_name) noexcept {
  if (closure_name == "diffuse" || closure_name == "oren_nayar" ||
      closure_name == "oren_nayar_diffuse_bsdf" ||
      closure_name == "translucent" || closure_name == "translucent_bsdf" ||
      closure_name == "transparent" || closure_name == "transparent_bsdf" ||
      closure_name == "holdout" || closure_name == "reflection" ||
      closure_name == "refraction" || closure_name == "sheen" ||
      closure_name == "sheen_bsdf" || closure_name == "ashikhmin_velvet" ||
      closure_name == "ashikhmin_shirley" || closure_name == "diffuse_toon" ||
      closure_name == "glossy_toon" || closure_name == "microfacet_ggx" ||
      closure_name == "microfacet_beckmann" ||
      closure_name == "microfacet_ggx_aniso" ||
      closure_name == "microfacet_beckmann_aniso" ||
      closure_name == "microfacet_ggx_refraction" ||
      closure_name == "microfacet_beckmann_refraction" ||
      closure_name == "microfacet_multi_ggx" ||
      closure_name == "microfacet_multi_ggx_aniso") {
    return 1u;
  }
  // Dual-slot / extra-payload BSDFs (dielectric_bsdf, conductor_bsdf,
  // generalized_schlick_bsdf, microfacet glass, generic microfacet, unknown).
  return 2u;
}

} // namespace

ScriptAnalysis analyze_script(std::string_view oso) {
  ScriptAnalysis scan;
  scan.has_bytecode = !oso.empty();
  std::unordered_map<std::string, std::string> string_consts;
  bool in_code_section = false;
  std::uint32_t code_pc = 0u;
  auto add_attr = [&](std::string attr) {
    if (attr == "uv" || attr == "geom:uv") {
      scan.needs_uv = true;
    } else if (attr == "geom:generated") {
      scan.needs_generated = true;
    }
    if (is_builtin_osl_attribute(attr)) {
      return;
    }
    if (std::find(scan.attribute_names.begin(), scan.attribute_names.end(),
                  attr) == scan.attribute_names.end()) {
      scan.attribute_names.emplace_back(std::move(attr));
    }
  };

  std::size_t pos = 0u;
  while (pos < oso.size()) {
    const auto nl = oso.find('\n', pos);
    auto line = oso.substr(
        pos, nl == std::string_view::npos ? oso.size() - pos : nl - pos);
    if (!line.empty() && line.back() == '\r') {
      line.remove_suffix(1u);
    }
    pos = nl == std::string_view::npos ? oso.size() : nl + 1u;

    const auto first = line.find_first_not_of(" \t");
    if (first == std::string_view::npos) {
      continue;
    }
    line = line.substr(first);
    if (line.starts_with('#')) {
      continue;
    }

    // Tokenize keeping quoted literals together and splitting tabs/spaces
    std::vector<std::string_view> tokens;
    std::size_t p = 0u;
    while (p < line.size()) {
      while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) {
        ++p;
      }
      if (p >= line.size()) {
        break;
      }
      if (line[p] == '%') {
        break; // trailing %hint metadata
      }
      if (line[p] == '"') {
        std::size_t q = p + 1u;
        while (q < line.size()) {
          if (line[q] == '\\' && q + 1u < line.size()) {
            q += 2u;
            continue;
          }
          if (line[q] == '"') {
            ++q;
            break;
          }
          ++q;
        }
        tokens.emplace_back(line.substr(p, q - p));
        p = q;
      } else {
        std::size_t q = p;
        while (q < line.size() && line[q] != ' ' && line[q] != '\t') {
          ++q;
        }
        tokens.emplace_back(line.substr(p, q - p));
        p = q;
      }
    }
    if (tokens.empty()) {
      continue;
    }

    std::size_t head_idx = 0u;
    if (tokens[0].ends_with(':')) {
      head_idx = 1u;
      if (head_idx >= tokens.size()) {
        continue;
      }
    }
    const auto head = tokens[head_idx];
    // Certify only straight-line closure arithmetic. Globals, renderer
    // services and unknown opcodes can depend on the current ray position.
    if (head == "global" ||
        (in_code_section && head != "closure" && head != "mul" &&
         head != "add" && head != "assign" && head != "end" && head != "code")) {
      scan.uniform_expression = false;
    }
    if ((head == "param" || head == "oparam") &&
        head_idx + 2u < tokens.size()) {
      std::string_view type_tok = tokens[head_idx + 1u];
      std::size_t name_idx = head_idx + 2u;
      if (type_tok == "closure" && head_idx + 3u < tokens.size() &&
          tokens[head_idx + 2u] == "color") {
        type_tok = "closure color";
        name_idx = head_idx + 3u;
      }
      if (const auto kind = kind_from_oso_type(type_tok)) {
        scan.params.insert_or_assign(
            std::string{tokens[name_idx]},
            OsoParamDecl{
                .kind = *kind,
                .is_output = head == "oparam",
                .has_init = line.find("%init{") != std::string_view::npos ||
                            line.find("%initexpr") != std::string_view::npos,
            });
      }
    } else if (head == "code" && head_idx + 1u < tokens.size()) {
      in_code_section = true;
      if (tokens[head_idx + 1u] != "___main___") {
        if (const auto it = scan.params.find(std::string{tokens[head_idx + 1u]});
            it != scan.params.end()) {
          it->second.has_init = true;
        }
      }
    } else if (head == "end") {
      break;
    } else if (head == "const" && head_idx + 3u < tokens.size() &&
               tokens[head_idx + 1u] == "string") {
      string_consts.insert_or_assign(
          std::string{tokens[head_idx + 2u]},
          unquote_oso_string(tokens[head_idx + 3u]));
    } else if (head == "closure") {
      ++scan.closure_calls;
      std::string resolved_name;
      if (head_idx + 2u < tokens.size()) {
        const auto name_tok = tokens[head_idx + 2u];
        if (name_tok.starts_with('"')) {
          resolved_name = unquote_oso_string(name_tok);
        } else if (const auto it = string_consts.find(std::string{name_tok});
                   it != string_consts.end()) {
          resolved_name = it->second;
        }
      }
      const auto medium = volume_closure(resolved_name);
      if (medium) {
        scan.has_medium = true;
        if (medium->tag != ClosureTag::absorption) {
          ++scan.volume_phases;
        }
      } else if (resolved_name != "emission" && resolved_name != "background") {
        scan.closure_slots += oso_closure_slot_cost(resolved_name);
      }
      if (resolved_name == "transparent" || resolved_name == "transparent_bsdf") {
        scan.has_transparent = true;
      } else if (resolved_name == "emission" || resolved_name == "background") {
        scan.has_emission = true;
      }
      if ((medium || resolved_name == "medium_vdf") && scan.invalid_surface_closure.empty()) {
        scan.invalid_surface_closure = resolved_name;
      }
      if (!medium && resolved_name != "emission" && scan.invalid_volume_closure.empty()) {
        scan.invalid_volume_closure = resolved_name.empty() ? "<dynamic>" : resolved_name;
      }
    } else if (head == "trace") {
      scan.has_trace = true;
    } else if (head == "getattribute") {
      scan.has_getattribute = true;
      for (std::size_t i = head_idx + 1u; i < tokens.size(); ++i) {
        if (tokens[i].starts_with('"')) {
          add_attr(unquote_oso_string(tokens[i]));
        } else if (const auto it = string_consts.find(std::string{tokens[i]});
                   it != string_consts.end()) {
          add_attr(it->second);
        }
      }
    } else if (head == "for" || head == "while" || head == "dowhile") {
      scan.has_loop = true;
    } else if (head == "jump" || head == "if") {
      for (std::size_t i = head_idx + 1u; i < tokens.size(); ++i) {
        const auto tok = tokens[i];
        if (!tok.empty() && tok.front() >= '0' && tok.front() <= '9') {
          bool all_digits = true;
          std::uint64_t target = 0u;
          for (const char ch : tok) {
            if (ch < '0' || ch > '9') {
              all_digits = false;
              break;
            }
            target = target * 10u + static_cast<std::uint64_t>(ch - '0');
          }
          if (all_digits && target <= static_cast<std::uint64_t>(code_pc)) {
            scan.has_loop = true;
          }
        }
      }
    }
    if (in_code_section && head != "code") {
      ++code_pc;
    }
  }
  return scan;
}

} // namespace psycles::compiler::osl
