#include "openusd_stage_access.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::frontend_usd::stage_detail {

[[nodiscard]] std::string trim_ascii(std::string_view sv) {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1u);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1u);
    }
    return std::string{sv};
}

[[nodiscard]] std::string canonical_mdl_shader_id(
    std::string_view asset_or_name,
    std::string_view sub_id) {
    if (!sub_id.empty()) {
        std::string_view sub_base = sub_id;
        if (const auto paren = sub_base.find('('); paren != std::string_view::npos) {
            sub_base = sub_base.substr(0u, paren);
        }
        while (!sub_base.empty() &&
               (sub_base.back() == ' ' || sub_base.back() == '\t' || sub_base.back() == '\r')) {
            sub_base.remove_suffix(1u);
        }
        while (!sub_base.empty() &&
               (sub_base.front() == ' ' || sub_base.front() == '\t')) {
            sub_base.remove_prefix(1u);
        }
        if (sub_base == "OmniSurfacePresets") return "OmniSurface";
        if (sub_base.starts_with("Omni")) return std::string{sub_base};
    }
    const auto slash = asset_or_name.find_last_of("/\\");
    std::string_view base =
        slash == std::string_view::npos ? asset_or_name : asset_or_name.substr(slash + 1u);
    if (const auto dot = base.rfind('.'); dot != std::string_view::npos) {
        base = base.substr(0u, dot);
    }
    if (base == "OmniPBR") return "OmniPBR";
    if (base == "OmniGlass_Opacity") return "OmniGlass_Opacity";
    if (base == "OmniGlass") return "OmniGlass";
    if (base == "OmniSurface" || base == "OmniSurfacePresets") return "OmniSurface";
    if (base == "OmniProject_Environment") return "OmniProject_Environment";
    if (!sub_id.empty()) return std::string{sub_id};
    return std::string{base};
}

[[nodiscard]] bool is_supported_mdl_shader_id(std::string_view sid) noexcept {
    return sid == "OmniPBR" || sid == "OmniGlass" || sid == "OmniGlass_Opacity" ||
           sid == "OmniSurface" || sid.starts_with("OmniSurface_") ||
           sid == "OmniProject_Environment" ||
           sid == "OmniProject_Environment_SuperResolution";
}

[[nodiscard]] bool parse_mdl_number(std::string_view tok, float &out_val) {
    std::string s = trim_ascii(tok);
    if (s.ends_with(')') && (s.starts_with("float(") || s.starts_with("int("))) {
        const auto i = s.find('(') + 1u;
        s = trim_ascii(std::string_view{s}.substr(i, s.size() - i - 1u));
    }
    if (s.empty()) return false;
    if (s.back() == 'f' || s.back() == 'F') s.pop_back();
    if (s.empty()) return false;
    char *end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (end != s.c_str() + s.size() || !std::isfinite(v)) return false;
    out_val = v;
    return true;
}

// Select the exported preset named by info:mdl:sourceAsset:subIdentifier.
// Parse only direct instances. An '=' in a full material's parameter list
// is a default argument, not a wrapper definition.
[[nodiscard]] std::size_t mdl_wrapper_assignment(
    std::string_view text, std::string_view name) {
    constexpr std::string_view spaces = " \t\r\n";
    constexpr std::string_view start = "export material";
    std::size_t cursor = 0u;
    while ((cursor = text.find(start, cursor)) != std::string_view::npos) {
        cursor += start.size();
        const auto open = text.find('(', cursor);
        if (open == std::string_view::npos) break;
        if (!name.empty() && trim_ascii(text.substr(cursor, open - cursor)) != name) continue;
        const auto close = text.find(')', open + 1u);
        if (close == std::string_view::npos) break;
        const auto args = trim_ascii(text.substr(open + 1u, close - open - 1u));
        if (!args.empty() && args != "*") continue;
        const auto assignment = text.find_first_not_of(spaces, close + 1u);
        if (assignment != std::string_view::npos && text[assignment] == '=') return assignment;
    }
    return std::string_view::npos;
}

[[nodiscard]] bool parse_mdl_wrapper_file(
    const std::filesystem::path &mdl_path, std::string_view sub_id,
    MdlWrapperParsed &parsed_out) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(mdl_path, ec);
    const auto mtime = std::filesystem::last_write_time(mdl_path, ec);
    if (ec || fsize == 0u || fsize > 4u * 1024u * 1024u) {
        return false;
    }
    const auto requested = trim_ascii(sub_id.substr(0u, sub_id.find('(')));
    const auto sep = requested.rfind("::");
    const auto name = requested.substr(sep == std::string::npos ? 0u : sep + 2u);
    const std::string cache_key = io::image_path_utf8(mdl_path.lexically_normal()) +
                                  '\0' + name;
    struct MdlCacheEntry {
        std::uintmax_t size{};
        std::filesystem::file_time_type mtime{};
        bool ok{false};
        MdlWrapperParsed data;
    };
    static std::mutex cache_mu;
    static std::unordered_map<std::string, MdlCacheEntry> cache;
    {
        std::lock_guard lock(cache_mu);
        if (const auto it = cache.find(cache_key);
            it != cache.end() && it->second.size == fsize && it->second.mtime == mtime) {
            parsed_out = it->second.data;
            return it->second.ok;
        }
    }

    MdlWrapperParsed parsed;
    bool ok = false;
    std::ifstream ifs(mdl_path, std::ios::binary);
    if (ifs) {
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        std::string clean;
        clean.reserve(raw.size());
        bool in_str = false;
        for (std::size_t i = 0u; i < raw.size(); ++i) {
            const char c = raw[i];
            if (in_str) {
                clean.push_back(c);
                if (c == '\\' && i + 1u < raw.size()) {
                    clean.push_back(raw[++i]);
                } else if (c == '"') {
                    in_str = false;
                }
                continue;
            }
            if (c == '"') {
                in_str = true;
                clean.push_back(c);
                continue;
            }
            if (c == '/' && i + 1u < raw.size() && raw[i + 1u] == '*') {
                i += 2u;
                while (i + 1u < raw.size() && !(raw[i] == '*' && raw[i + 1u] == '/')) ++i;
                ++i;
                clean.push_back(' ');
                continue;
            }
            if (c == '/' && i + 1u < raw.size() && raw[i + 1u] == '/') {
                while (i < raw.size() && raw[i] != '\n') ++i;
                clean.push_back('\n');
                continue;
            }
            clean.push_back(c);
        }

        if ((name.empty() || name.starts_with("OmniProject_Environment")) &&
            clean.find("export material OmniProject_Environment") != std::string::npos) {
            parsed.shader_id = "OmniProject_Environment";
            ok = true;
        } else if (const auto eq_pos = mdl_wrapper_assignment(clean, name);
                   eq_pos != std::string::npos) {
            const auto open_p = clean.find('(', eq_pos + 1u);
            if (open_p != std::string::npos) {
                std::string callee = trim_ascii(std::string_view{clean}.substr(eq_pos + 1u, open_p - eq_pos - 1u));
                if (callee.starts_with("::")) callee.erase(0u, 2u);
                if (const auto sep = callee.rfind("::"); sep != std::string::npos) {
                    callee = callee.substr(sep + 2u);
                }
                parsed.shader_id = canonical_mdl_shader_id(callee, callee);
                int depth = 1;
                std::size_t close_p = open_p + 1u;
                in_str = false;
                for (; close_p < clean.size() && depth > 0; ++close_p) {
                    const char ch = clean[close_p];
                    if (in_str) {
                        if (ch == '\\' && close_p + 1u < clean.size()) ++close_p;
                        else if (ch == '"') in_str = false;
                        continue;
                    }
                    if (ch == '"') in_str = true;
                    else if (ch == '(') ++depth;
                    else if (ch == ')') --depth;
                }
                if (depth == 0 && close_p > open_p + 1u) {
                    const std::string_view body{clean.data() + open_p + 1u, close_p - open_p - 2u};
                    std::size_t start = 0u;
                    int d = 0;
                    in_str = false;
                    auto handle_entry = [&](std::string_view entry) {
                        const auto colon = entry.find(':');
                        if (colon == std::string_view::npos) return;
                        const std::string key = trim_ascii(entry.substr(0u, colon));
                        const std::string val_s = trim_ascii(entry.substr(colon + 1u));
                        if (key.empty() || val_s.empty()) return;
                        if (val_s == "true") {
                            parsed.inputs.insert_or_assign(key, UsdShaderInput{.value = true});
                        } else if (val_s == "false") {
                            parsed.inputs.insert_or_assign(key, UsdShaderInput{.value = false});
                        } else if (val_s.starts_with("texture_2d")) {
                            const auto q0 = val_s.find('"');
                            const auto q1 = (q0 != std::string::npos) ? val_s.find('"', q0 + 1u) : std::string::npos;
                            if (q0 != std::string::npos && q1 != std::string::npos && q1 > q0 + 1u) {
                                std::string rel = normalize_udim_token(val_s.substr(q0 + 1u, q1 - q0 - 1u));
                                auto p = io::image_path_from_utf8(rel);
                                if (p.is_relative()) p = mdl_path.parent_path() / p;
                                p = p.lexically_normal();
                                if (!is_apple_double(p)) {
                                    parsed.inputs.insert_or_assign(key, UsdShaderInput{
                                        .value = UsdShaderAsset{.path = io::image_path_utf8(p)}});
                                    if (val_s.find("gamma_srgb", q1) != std::string::npos) {
                                        parsed.inputs.insert_or_assign(
                                            key + "__colorspace", UsdShaderInput{.value = std::string{"srgb"}});
                                    } else if (val_s.find("gamma_linear", q1) != std::string::npos) {
                                        parsed.inputs.insert_or_assign(
                                            key + "__colorspace", UsdShaderInput{.value = std::string{"raw"}});
                                    }
                                }
                            }
                        } else if (val_s.starts_with("color") || val_s.starts_with("float3") ||
                                   val_s.starts_with("float2")) {
                            const bool is_v2 = val_s.starts_with("float2");
                            const auto p0 = val_s.find('(');
                            const auto p1 = val_s.rfind(')');
                            if (p0 != std::string::npos && p1 != std::string::npos && p1 > p0) {
                                const std::string_view inner{val_s.data() + p0 + 1u, p1 - p0 - 1u};
                                std::vector<float> nums;
                                std::size_t s0 = 0u;
                                while (s0 <= inner.size()) {
                                    const auto cm = inner.find(',', s0);
                                    float f = 0.f;
                                    if (parse_mdl_number(inner.substr(s0, cm == std::string_view::npos ? inner.size() - s0 : cm - s0), f)) {
                                        nums.push_back(f);
                                    }
                                    if (cm == std::string_view::npos) break;
                                    s0 = cm + 1u;
                                }
                                if (is_v2 && !nums.empty()) {
                                    parsed.inputs.insert_or_assign(key, UsdShaderInput{
                                        .value = Vec2f{nums[0], nums.size() > 1u ? nums[1] : nums[0]}});
                                } else if (!is_v2 && !nums.empty()) {
                                    parsed.inputs.insert_or_assign(key, UsdShaderInput{
                                        .value = Vec3f{nums[0],
                                                       nums.size() > 1u ? nums[1] : nums[0],
                                                       nums.size() > 2u ? nums[2] : nums[0]}});
                                }
                            }
                        } else {
                            float f = 0.f;
                            if (parse_mdl_number(val_s, f)) {
                                const bool has_dot = val_s.find('.') != std::string::npos ||
                                                     val_s.find('e') != std::string::npos ||
                                                     val_s.find('E') != std::string::npos ||
                                                     val_s.find('f') != std::string::npos ||
                                                     val_s.find('F') != std::string::npos;
                                if (!has_dot) {
                                    parsed.inputs.insert_or_assign(
                                        key, UsdShaderInput{.value = static_cast<std::int64_t>(f)});
                                } else {
                                    parsed.inputs.insert_or_assign(key, UsdShaderInput{.value = f});
                                }
                            } else {
                                parsed.inputs.insert_or_assign(key, UsdShaderInput{.value = val_s});
                            }
                        }
                    };
                    for (std::size_t idx = 0u; idx < body.size(); ++idx) {
                        const char ch = body[idx];
                        if (in_str) {
                            if (ch == '\\' && idx + 1u < body.size()) ++idx;
                            else if (ch == '"') in_str = false;
                            continue;
                        }
                        if (ch == '"') in_str = true;
                        else if (ch == '(') ++d;
                        else if (ch == ')') --d;
                        else if (ch == ',' && d == 0) {
                            handle_entry(body.substr(start, idx - start));
                            start = idx + 1u;
                        }
                    }
                    if (start < body.size()) handle_entry(body.substr(start));
                    ok = !parsed.shader_id.empty();
                }
            }
        }
    }

    {
        std::lock_guard lock(cache_mu);
        cache.insert_or_assign(cache_key, MdlCacheEntry{fsize, mtime, ok, parsed});
    }
    parsed_out = std::move(parsed);
    return ok;
}

[[nodiscard]] std::string decode_xml_entities(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (std::size_t i = 0u; i < sv.size(); ++i) {
        if (sv[i] == '&') {
            if (sv.substr(i).starts_with("&lt;")) { out.push_back('<'); i += 3u; continue; }
            if (sv.substr(i).starts_with("&gt;")) { out.push_back('>'); i += 3u; continue; }
            if (sv.substr(i).starts_with("&amp;")) { out.push_back('&'); i += 4u; continue; }
            if (sv.substr(i).starts_with("&quot;")) { out.push_back('"'); i += 5u; continue; }
            if (sv.substr(i).starts_with("&apos;")) { out.push_back('\''); i += 5u; continue; }
        }
        out.push_back(sv[i]);
    }
    return out;
}

[[nodiscard]] std::optional<UsdShaderValue> parse_mtlx_typed_value(
    std::string_view type,
    std::string_view val_raw,
    const std::filesystem::path &mtlx_dir) {
    const std::string val = trim_ascii(val_raw);
    if (type == "filename") {
        std::string p_str = normalize_udim_token(val);
        auto p = io::image_path_from_utf8(p_str);
        if (p.is_relative()) p = mtlx_dir / p;
        p = p.lexically_normal();
        if (is_apple_double(p)) return std::nullopt;
        return UsdShaderAsset{.path = io::image_path_utf8(p)};
    }
    if (type == "string") return val;
    if (type == "boolean") return (val == "true" || val == "1");
    if (type == "integer") {
        std::int64_t iv = 0;
        const auto [ptr, err] = std::from_chars(val.data(), val.data() + val.size(), iv);
        if (err == std::errc{} && ptr == val.data() + val.size()) return iv;
        return std::nullopt;
    }
    auto parse_floats = [&]() {
        std::vector<float> nums;
        std::size_t pos = 0u;
        while (pos <= val.size()) {
            const auto cm = val.find(',', pos);
            const std::string tok = trim_ascii(std::string_view{val}.substr(
                pos, cm == std::string_view::npos ? val.size() - pos : cm - pos));
            float fv = 0.f;
            if (!tok.empty()) {
                char *end = nullptr;
                fv = std::strtof(tok.c_str(), &end);
                if (end == tok.c_str() + tok.size() && std::isfinite(fv)) {
                    nums.push_back(fv);
                }
            }
            if (cm == std::string_view::npos) break;
            pos = cm + 1u;
        }
        return nums;
    };
    if (type == "float") {
        const auto nums = parse_floats();
        if (!nums.empty()) return nums[0];
        return std::nullopt;
    }
    if (type == "vector2") {
        const auto nums = parse_floats();
        if (!nums.empty()) return Vec2f{nums[0], nums.size() > 1u ? nums[1] : nums[0]};
        return std::nullopt;
    }
    if (type == "color3" || type == "vector3") {
        const auto nums = parse_floats();
        if (!nums.empty()) {
            return Vec3f{nums[0],
                         nums.size() > 1u ? nums[1] : nums[0],
                         nums.size() > 2u ? nums[2] : nums[0]};
        }
        return std::nullopt;
    }
    if (type == "color4" || type == "vector4") {
        const auto nums = parse_floats();
        if (!nums.empty()) {
            return Vec4f{nums[0],
                         nums.size() > 1u ? nums[1] : nums[0],
                         nums.size() > 2u ? nums[2] : nums[0],
                         nums.size() > 3u ? nums[3] : 1.0f};
        }
        return std::nullopt;
    }
    return val;
}

[[nodiscard]] bool is_supported_mdl_value_shader_id(std::string_view sid) noexcept {
    return sid == "construct_color" || sid.starts_with("construct_color(") ||
           sid == "construct_float" || sid.starts_with("construct_float(") ||
           sid == "x(color)" || sid == "y(color)" || sid == "z(color)" ||
           sid == "x(float3)" || sid == "y(float3)" || sid == "z(float3)" ||
           sid == "file_texture" || sid.starts_with("file_texture(") ||
           sid == "triplanar_file_texture" || sid.starts_with("triplanar_file_texture(") ||
           sid == "blend_colors" || sid.starts_with("blend_colors(");
}

[[nodiscard]] bool is_supported_mtlx_or_usd_shader(std::string_view sid) noexcept {
    return sid == "UsdPreviewSurface" || sid == "UsdUVTexture" ||
           sid.starts_with("UsdPrimvarReader_") || sid == "UsdTransform2d" ||
           sid.starts_with("ND_") || sid == "open_pbr_surface" ||
           sid == "standard_surface" || sid == "osl_script" ||
           sid == "PxrDisneyBsdf" || sid == "PxrSurface" ||
           sid == "PxrVolume" || sid == "PxrColorCorrect" ||
           sid == "PxrBlend" || sid == "PxrToFloat3" ||
           sid == "PxrBump" || sid == "PxrPtexture" ||
           sid == "HwPtexTexture_1" || sid == "PxrDisplace" ||
           sid == "PxrDispTransform" || is_supported_mdl_shader_id(sid) ||
           is_supported_mdl_value_shader_id(sid);
}

[[nodiscard]] bool parse_mtlx_file(
    const std::filesystem::path &mtlx_path,
    std::string_view preferred_mat_name,
    UsdShaderNetwork &net,
    std::set<std::string> &unknown_shaders) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(mtlx_path, ec);
    const auto mtime = std::filesystem::last_write_time(mtlx_path, ec);
    if (ec || fsize == 0u || fsize > 16u * 1024u * 1024u) return false;
    struct CachedMtlx {
        std::uintmax_t size{};
        std::filesystem::file_time_type mtime{};
        struct SurfaceMatRec {
            std::string name;
            std::string surface_node;
        };
        std::vector<SurfaceMatRec> surfacemats;
        std::vector<UsdShaderNode> nodes;
        std::vector<std::string> unknown_ids;
        bool ok{false};
    };
    const std::string cache_key = io::image_path_utf8(mtlx_path.lexically_normal());
    static std::mutex mtlx_mu;
    static std::unordered_map<std::string, CachedMtlx> mtlx_cache;
    CachedMtlx rec;
    bool hit = false;
    {
        std::lock_guard lock(mtlx_mu);
        if (const auto it = mtlx_cache.find(cache_key);
            it != mtlx_cache.end() && it->second.size == fsize && it->second.mtime == mtime) {
            rec = it->second;
            hit = true;
        }
    }
    if (!hit) {
        std::ifstream ifs(mtlx_path, std::ios::binary);
        if (!ifs) return false;
        const std::string xml((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        const std::filesystem::path mtlx_dir = mtlx_path.parent_path();
        rec.size = fsize;
        rec.mtime = mtime;

        auto parse_attrs = [](std::string_view tag_text) {
            std::map<std::string, std::string, std::less<>> attrs;
            std::size_t pos = 0u;
            while (pos < tag_text.size() && !std::isspace(static_cast<unsigned char>(tag_text[pos]))) ++pos;
            while (pos < tag_text.size()) {
                while (pos < tag_text.size() && std::isspace(static_cast<unsigned char>(tag_text[pos]))) ++pos;
                if (pos >= tag_text.size() || tag_text[pos] == '/') break;
                const std::size_t ks = pos;
                while (pos < tag_text.size() && tag_text[pos] != '=' &&
                       !std::isspace(static_cast<unsigned char>(tag_text[pos]))) ++pos;
                const std::string key{tag_text.substr(ks, pos - ks)};
                while (pos < tag_text.size() && std::isspace(static_cast<unsigned char>(tag_text[pos]))) ++pos;
                if (pos >= tag_text.size() || tag_text[pos] != '=') break;
                ++pos;
                while (pos < tag_text.size() && std::isspace(static_cast<unsigned char>(tag_text[pos]))) ++pos;
                if (pos >= tag_text.size() || (tag_text[pos] != '"' && tag_text[pos] != '\'')) break;
                const char q = tag_text[pos++];
                const std::size_t vs = pos;
                while (pos < tag_text.size() && tag_text[pos] != q) ++pos;
                attrs.insert_or_assign(key, decode_xml_entities(tag_text.substr(vs, pos - vs)));
                if (pos < tag_text.size()) ++pos;
            }
            return attrs;
        };

        std::size_t pos = 0u;
        int depth = 0;
        std::optional<std::size_t> active_node;
        bool active_is_surfacemat = false;
        while (pos < xml.size()) {
            const auto lt = xml.find('<', pos);
            if (lt == std::string::npos) break;
            if (std::string_view{xml}.substr(lt).starts_with("<!--")) {
                const auto ce = xml.find("-->", lt + 4u);
                pos = (ce == std::string::npos) ? xml.size() : ce + 3u;
                continue;
            }
            if (std::string_view{xml}.substr(lt).starts_with("<?")) {
                const auto pe = xml.find("?>", lt + 2u);
                pos = (pe == std::string::npos) ? xml.size() : pe + 2u;
                continue;
            }
            char q = '\0';
            std::size_t gt = lt + 1u;
            for (; gt < xml.size(); ++gt) {
                if (q != '\0') {
                    if (xml[gt] == q) q = '\0';
                } else if (xml[gt] == '"' || xml[gt] == '\'') {
                    q = xml[gt];
                } else if (xml[gt] == '>') {
                    break;
                }
            }
            if (gt >= xml.size()) break;
            const std::string_view inside{xml.data() + lt + 1u, gt - lt - 1u};
            pos = gt + 1u;
            if (inside.empty()) continue;
            if (inside.front() == '/') {
                if (depth == 2) {
                    active_node.reset();
                    active_is_surfacemat = false;
                }
                if (depth > 0) --depth;
                continue;
            }
            const bool self_closing = !inside.empty() && inside.back() == '/';
            std::size_t te = 0u;
            while (te < inside.size() && !std::isspace(static_cast<unsigned char>(inside[te])) &&
                   inside[te] != '/') ++te;
            const std::string tag{inside.substr(0u, te)};
            const auto attrs = parse_attrs(inside);
            if (tag == "materialx") {
                if (!self_closing) ++depth;
                continue;
            }
            if (depth == 1) {
                if (tag == "surfacematerial") {
                    const auto nit = attrs.find("name");
                    rec.surfacemats.push_back({nit != attrs.end() ? nit->second : std::string{}, ""});
                    if (!self_closing) active_is_surfacemat = true;
                } else if (tag != "look" && tag != "nodedef" && tag != "nodegraph") {
                    const auto nit = attrs.find("name");
                    const auto tit = attrs.find("type");
                    const std::string nname = nit != attrs.end() ? nit->second : std::string{};
                    const std::string ntype = tit != attrs.end() ? tit->second : std::string{};
                    std::string sid;
                    if (tag == "open_pbr_surface" || tag == "standard_surface") {
                        sid = tag;
                    } else if (tag == "image") {
                        sid = ntype.empty() ? "ND_image_color3" : ("ND_image_" + ntype);
                    } else if ((tag == "multiply" || tag == "constant") &&
                               (ntype == "float" || ntype == "color3")) {
                        sid = "ND_" + tag + "_" + ntype;
                    } else if (tag == "geompropvalue") {
                        sid = ntype.empty() ? "ND_geompropvalue_vector2" : ("ND_geompropvalue_" + ntype);
                    } else {
                        sid = "ND_" + tag;
                    }
                    if (sid == "ND_normalmap" || sid == "ND_extract" || sid == "ND_invert" ||
                        sid == "ND_combine3" || sid == "ND_colorcorrect" || sid == "ND_remap" ||
                        sid == "ND_ramp4" || sid == "ND_heighttonormal" ||
                        sid == "ND_image_color3" || sid == "ND_image_color4" ||
                        sid == "ND_image_float" || sid == "ND_image_vector2" ||
                        sid == "ND_image_vector3" || sid == "ND_geompropvalue_vector2" ||
                        sid == "ND_geompropvalue_vector3" || sid == "ND_multiply_color3" ||
                        sid == "ND_multiply_float" ||
                        sid == "ND_mix_color3" || sid == "ND_constant_color3" ||
                        sid == "ND_constant_float" || sid == "open_pbr_surface" ||
                        sid == "standard_surface") {
                        // recognized
                    } else {
                        rec.unknown_ids.push_back(sid);
                    }
                    if (!nname.empty()) {
                        rec.nodes.push_back(UsdShaderNode{.name = nname, .shader_id = sid});
                        if (!self_closing) active_node = rec.nodes.size() - 1u;
                    }
                }
            } else if (depth == 2 && tag == "input") {
                const auto init = attrs.find("name");
                if (init != attrs.end()) {
                    if (active_is_surfacemat && init->second == "surfaceshader" &&
                        !rec.surfacemats.empty()) {
                        if (const auto nref = attrs.find("nodename"); nref != attrs.end()) {
                            rec.surfacemats.back().surface_node = nref->second;
                        }
                    } else if (active_node && *active_node < rec.nodes.size()) {
                        auto &node = rec.nodes[*active_node];
                        UsdShaderInput uin;
                        const auto tit = attrs.find("type");
                        const std::string itype = tit != attrs.end() ? tit->second : "string";
                        if (const auto nref = attrs.find("nodename"); nref != attrs.end()) {
                            const auto oit = attrs.find("output");
                            uin.connection = UsdShaderConnection{
                                .node = nref->second,
                                .output = oit != attrs.end() ? oit->second : "out"};
                        } else if (const auto iref = attrs.find("interfacename"); iref != attrs.end()) {
                            uin.connection = UsdShaderConnection{
                                .node = "__material__",
                                .output = iref->second};
                        } else if (const auto vit = attrs.find("value"); vit != attrs.end()) {
                            uin.value = parse_mtlx_typed_value(itype, vit->second, mtlx_dir);
                        }
                        node.inputs.insert_or_assign(init->second, std::move(uin));
                        if (init->second == "file") {
                            if (const auto cit = attrs.find("colorspace"); cit != attrs.end()) {
                                node.inputs.insert_or_assign(
                                    "colorspace", UsdShaderInput{.value = cit->second});
                            }
                        }
                    }
                }
            }
            if (!self_closing) ++depth;
        }
        rec.ok = !rec.nodes.empty() && !rec.surfacemats.empty();
        std::lock_guard lock(mtlx_mu);
        mtlx_cache.insert_or_assign(cache_key, rec);
    }

    if (!rec.ok) return false;
    std::string chosen_surface;
    for (const auto &sm : rec.surfacemats) {
        if (!sm.surface_node.empty() && sm.name == preferred_mat_name) {
            chosen_surface = sm.surface_node;
            break;
        }
    }
    if (chosen_surface.empty()) {
        for (const auto &sm : rec.surfacemats) {
            if (!sm.surface_node.empty()) {
                chosen_surface = sm.surface_node;
                break;
            }
        }
    }
    if (chosen_surface.empty()) return false;
    for (const auto &uid : rec.unknown_ids) unknown_shaders.insert(uid);
    for (auto node : rec.nodes) {
        net.nodes.push_back(std::move(node));
    }
    net.surface_output = UsdShaderConnection{.node = chosen_surface, .output = "out"};
    return true;
}

// Some exporters leave a typed output wired to an explicitly empty
// implementation. This is different from an unsupported, real shader.
// In permissive mode, recover only the affected PreviewSurface inputs.
// Keep authored values on those inputs, and preserve every other edge.
[[nodiscard]] bool recover_empty_preview_inputs(
    UsdShaderNetwork &net,
    const pxr::UsdStageRefPtr &stage,
    const UsdSample &sample,
    std::vector<std::string> &diagnostics) {
    static const pxr::TfToken asset_token{"info:sourceAsset"};
    static const pxr::TfToken implementation{"sourceAsset"};
    bool recovered = false;
    for (auto &node : net.nodes) {
        if (node.shader_id != "UsdPreviewSurface") continue;
        for (auto &[socket, input] : node.inputs) {
            if (!input.connection) continue;
            const auto &name = input.connection->node;
            if (name.empty() || name.front() != '/' || net.find_node(name)) continue;
            const pxr::UsdShadeShader shader{stage->GetPrimAtPath(pxr::SdfPath{name})};
            if (!shader || shader.GetImplementationSource() != implementation) continue;
            const auto attr = shader.GetPrim().GetAttribute(asset_token);
            pxr::SdfAssetPath asset;
            if (!attr || !attr.HasAuthoredValueOpinion() ||
                !sample.attribute(attr, &asset) || !asset.GetAssetPath().empty()) continue;
            diagnostics.emplace_back(
                "Material '" + net.material_name + "': empty sourceAsset at '" +
                name + "' for " + socket +
                (input.value ? ", using the authored input value" : ", using the socket default"));
            input.connection.reset();
            recovered = true;
        }
    }
    return recovered;
}

[[nodiscard]] bool extract_usd_shader_network(
    const UsdSample &sample,
    const pxr::UsdShadeMaterial &mat,
    const pxr::UsdPrim *mesh_prim,
    const std::filesystem::path &stage_dir,
    UsdShaderNetwork &net,
    std::string &override_sig,
    std::set<std::string> &unknown_shaders,
    UsdLoadProfile &profile,
    bool *out_is_ri_surface,
    UsdMaterialPurpose material_purpose) {
    const auto timer = profile.measure(profile.extraction);
    net.material_name = mat.GetPrim().GetPath().GetString();

    static const pxr::TfToken kRi("ri");
    static const pxr::TfToken kMdl("mdl");
    static const pxr::TfToken kMtlx("mtlx");
    static const pxr::TfToken kGlslfx("glslfx");

    auto get_surf = [&](const pxr::TfToken &ctx) {
        return ctx.IsEmpty() ? mat.GetSurfaceOutput() : mat.GetSurfaceOutput(ctx);
    };
    auto get_vol = [&](const pxr::TfToken &ctx) {
        return ctx.IsEmpty() ? mat.GetVolumeOutput() : mat.GetVolumeOutput(ctx);
    };
    const pxr::SdfPath mat_path = mat.GetPrim().GetPath();

    // Unwrap UsdShadeNodeGraph boundaries while preserving the root Material
    // prim so per-mesh primvars:* overrides stay connected to "__material__".
    auto resolve_source = [&](pxr::UsdShadeConnectableAPI src,
                              pxr::TfToken src_name,
                              pxr::UsdShadeAttributeType src_type,
                              std::optional<UsdShaderValue> *fallback_val = nullptr)
        -> std::optional<std::pair<pxr::UsdShadeConnectableAPI, pxr::TfToken>> {
        int guard = 0;
        while (src && src.GetPrim().GetPath() != mat_path &&
               !src.GetPrim().IsA<pxr::UsdShadeMaterial>() &&
               src.GetPrim().IsA<pxr::UsdShadeNodeGraph>() && guard++ < 16) {
            const pxr::UsdShadeNodeGraph ng(src.GetPrim());
            if (src_type == pxr::UsdShadeAttributeType::Output) {
                const auto ng_out = ng.GetOutput(src_name);
                if (!ng_out || !ng_out.GetConnectedSource(&src, &src_name, &src_type)) {
                    return std::nullopt;
                }
            } else {
                const auto ng_in = ng.GetInput(src_name);
                if (!ng_in) {
                    return std::nullopt;
                }
                pxr::UsdShadeConnectableAPI next_src;
                pxr::TfToken next_name;
                pxr::UsdShadeAttributeType next_type{};
                if (ng_in.GetConnectedSource(&next_src, &next_name, &next_type)) {
                    src = next_src;
                    src_name = next_name;
                    src_type = next_type;
                } else {
                    if (fallback_val != nullptr) {
                        pxr::VtValue val;
                        if (sample.attribute(ng_in.GetAttr(), &val) && !val.IsEmpty()) {
                            *fallback_val = vt_to_usd_shader_value(
                                val, ng_in.GetAttr(), sample, stage_dir);
                        }
                    }
                    return std::nullopt;
                }
            }
        }
        if (!src || guard >= 16) {
            return std::nullopt;
        }
        return std::make_pair(src, src_name);
    };

    auto inspect_mdl_shader = [&](const pxr::UsdShadeShader &shader,
                                  MdlWrapperParsed *parsed_opt) -> std::string {
        pxr::SdfAssetPath mdl_asset;
        if (!shader.GetSourceAsset(&mdl_asset, kMdl)) return {};
        pxr::TfToken sub_id;
        shader.GetSourceAssetSubIdentifier(&sub_id, kMdl);
        const auto mdl_attr = shader.GetPrim().GetAttribute(pxr::TfToken("info:mdl:sourceAsset"));
        const auto disk_p = resolve_shader_asset(mdl_asset, mdl_attr, sample, stage_dir);
        MdlWrapperParsed local_parsed;
        MdlWrapperParsed &dst = parsed_opt ? *parsed_opt : local_parsed;
        if (!disk_p.empty() && std::filesystem::exists(disk_p) &&
            parse_mdl_wrapper_file(disk_p, sub_id.GetString(), dst)) {
            if (!sub_id.IsEmpty() && sub_id.GetString().starts_with("OmniProject_Environment")) {
                dst.shader_id = sub_id.GetString();
            }
            return dst.shader_id;
        }
        return canonical_mdl_shader_id(mdl_asset.GetAssetPath(), sub_id.GetString());
    };

    bool is_ri_surface = false;
    pxr::UsdShadeOutput surf_out = get_surf(kRi);
    if (surf_out && surf_out.HasConnectedSource()) {
        is_ri_surface = true;
    } else {
        const auto terminal_shader = [&](const pxr::UsdShadeOutput &output) {
            pxr::UsdShadeConnectableAPI source;
            pxr::TfToken name;
            pxr::UsdShadeAttributeType type{};
            if (output && output.GetConnectedSource(&source, &name, &type)) {
                if (const auto resolved = resolve_source(source, name, type)) {
                    return pxr::UsdShadeShader(resolved->first.GetPrim());
                }
            }
            return pxr::UsdShadeShader{};
        };
        const bool preview = material_purpose == UsdMaterialPurpose::preview;
        const auto mdl_out = preview ? pxr::UsdShadeOutput{} : get_surf(kMdl);
        const auto mdl = terminal_shader(mdl_out);
        if (mdl && is_supported_mdl_shader_id(inspect_mdl_shader(mdl, nullptr))) {
            surf_out = mdl_out;
        } else {
            // A composed USD (including a flattened .mtlx reference) can expose
            // only outputs:mtlx:surface. Prefer a supported native terminal over
            // a universal preview without displacing RI or supported MDL.
            const auto mtlx_out = get_surf(kMtlx);
            const auto shader = terminal_shader(mtlx_out);
            pxr::TfToken id;
            if (!preview && shader && shader.GetShaderId(&id) &&
                UsdMaterialFrontend::is_materialx_surface(id.GetString())) {
                surf_out = mtlx_out;
            } else {
                surf_out = get_surf(pxr::TfToken{});
                if (!surf_out || !surf_out.HasConnectedSource()) {
                    surf_out = get_surf(kGlslfx);
                }
                if (!surf_out || !surf_out.HasConnectedSource()) {
                    // Preserve an unsupported terminal for strict diagnostics.
                    surf_out = (mdl_out && mdl_out.HasConnectedSource()) ? mdl_out : mtlx_out;
                }
            }
        }
    }
    if (out_is_ri_surface) {
        *out_is_ri_surface = is_ri_surface;
    }

    pxr::UsdShadeOutput vol_out = get_vol(kRi);
    if (!vol_out || !vol_out.HasConnectedSource()) {
        vol_out = get_vol(pxr::TfToken{});
    }

    auto get_disp = [&](const pxr::TfToken &ctx) {
        return ctx.IsEmpty() ? mat.GetDisplacementOutput()
                             : mat.GetDisplacementOutput(ctx);
    };
    pxr::UsdShadeOutput disp_out = get_disp(kRi);
    if (!disp_out || !disp_out.HasConnectedSource()) {
        disp_out = get_disp(pxr::TfToken{});
    }

    if ((!surf_out || !surf_out.HasConnectedSource()) &&
        (!vol_out || !vol_out.HasConnectedSource())) {
        // Fallback for referenced MaterialX (.mtlx) assets when OpenUSD lacks usdMtlx.
        const auto check_asset_arc = [&](const std::string &asset,
                                         const pxr::SdfLayerHandle &layer,
                                         const pxr::SdfPath &target) {
            if (!to_lower_ascii(asset).ends_with(".mtlx")) return false;
            std::filesystem::path mp = io::image_path_from_utf8(asset);
            if (mp.is_relative()) {
                const auto base = (layer && !layer->GetRealPath().empty())
                    ? io::image_path_from_utf8(layer->GetRealPath()).parent_path()
                    : stage_dir;
                mp = base / mp;
            }
            mp = mp.lexically_normal();
            if (!std::filesystem::exists(mp)) return false;
            const auto name = target.IsEmpty() ? mat.GetPrim().GetName().GetString() : target.GetName();
            return parse_mtlx_file(mp, name, net, unknown_shaders);
        };
        for (const auto &spec : mat.GetPrim().GetPrimStack()) {
            const auto try_arcs = [&](const auto &arcs) {
                for (const auto &arc : arcs.GetAppliedItems()) {
                    if (check_asset_arc(arc.GetAssetPath(), spec->GetLayer(), arc.GetPrimPath())) {
                        return true;
                    }
                }
                return false;
            };
            if (try_arcs(spec->GetReferenceList()) || try_arcs(spec->GetPayloadList())) break;
        }
        if (!net.surface_output) return false;
    }

    std::vector<pxr::UsdPrim> worklist;
    std::unordered_set<std::string> visited_paths;
    auto enqueue_source = [&](const pxr::UsdShadeConnectableAPI &raw_src,
                              const pxr::TfToken &raw_name,
                              pxr::UsdShadeAttributeType raw_type,
                              std::optional<UsdShaderValue> *fallback_val = nullptr)
        -> std::optional<UsdShaderConnection> {
        const auto resolved = resolve_source(raw_src, raw_name, raw_type, fallback_val);
        if (!resolved) {
            return std::nullopt;
        }
        const auto &src_prim = resolved->first.GetPrim();
        const auto &src_name = resolved->second;
        if (!src_prim) {
            return std::nullopt;
        }
        if (src_prim.GetPath() == mat_path) {
            return UsdShaderConnection{
                .node = "__material__",
                .output = src_name.GetString()};
        }
        const std::string path_str = src_prim.GetPath().GetString();
        if (visited_paths.insert(path_str).second) {
            worklist.push_back(src_prim);
        }
        return UsdShaderConnection{
            .node = path_str,
            .output = src_name.GetString()};
    };

    // Capture Material interface inputs.
    for (const auto &in : mat.GetInputs()) {
        UsdShaderInput uin;
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (in.GetConnectedSource(&src, &src_name, &src_type)) {
            uin.connection = enqueue_source(src, src_name, src_type, &uin.value);
        } else {
            pxr::VtValue val;
            if (sample.attribute(in.GetAttr(), &val) && !val.IsEmpty()) {
                uin.value = vt_to_usd_shader_value(val, in.GetAttr(), sample, stage_dir);
            }
        }
        net.material_inputs.insert_or_assign(in.GetBaseName().GetString(),
                                             std::move(uin));
    }

    if (net.surface_output) {
        compose_mtlx_inputs(mat, sample, stage_dir, net, enqueue_source);
    }

    // Match authored mesh primvars to the material interface.
    if (mesh_prim != nullptr) {
        read_mesh_overrides(sample, *mesh_prim, stage_dir, net, override_sig, profile,
            [&](const std::string &base, UsdShaderInput ov) {
                net.material_inputs.insert_or_assign(base, std::move(ov));
            });
    }

    if (surf_out && surf_out.HasConnectedSource()) {
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (surf_out.GetConnectedSource(&src, &src_name, &src_type)) {
            net.surface_output = enqueue_source(src, src_name, src_type);
        }
    }
    if (vol_out && vol_out.HasConnectedSource()) {
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (vol_out.GetConnectedSource(&src, &src_name, &src_type)) {
            net.volume_output = enqueue_source(src, src_name, src_type);
        }
    }
    if (disp_out && disp_out.HasConnectedSource()) {
        pxr::UsdShadeConnectableAPI src;
        pxr::TfToken src_name;
        pxr::UsdShadeAttributeType src_type{};
        if (disp_out.GetConnectedSource(&src, &src_name, &src_type)) {
            net.displacement_output = enqueue_source(src, src_name, src_type);
        }
    }

    for (std::size_t idx = 0u; idx < worklist.size(); ++idx) {
        const pxr::UsdPrim &sprim = worklist[idx];
        pxr::UsdShadeShader shader(sprim);
        if (!shader) {
            continue;
        }
        pxr::TfToken shader_id_tok;
        const bool has_id = shader.GetShaderId(&shader_id_tok);
        pxr::SdfAssetPath mdl_asset;
        const bool has_mdl = shader.GetSourceAsset(&mdl_asset, kMdl);
        if (!has_id && !has_mdl) {
            continue;
        }
        std::string sid;
        MdlWrapperParsed mdl_parsed;
        if (has_mdl) {
            sid = inspect_mdl_shader(shader, &mdl_parsed);
        }
        if (sid.empty() && has_id) {
            sid = shader_id_tok.GetString();
        }
        if (sid.empty()) {
            continue;
        }
        if (!is_supported_mtlx_or_usd_shader(sid)) {
            unknown_shaders.insert(sid);
        }

        UsdShaderNode &unode =
            net.add_node(sprim.GetPath().GetString(), sid);
        if (has_mdl && !mdl_parsed.inputs.empty()) {
            for (auto &[k, v] : mdl_parsed.inputs) {
                unode.inputs.insert_or_assign(k, std::move(v));
            }
        }
        for (const auto &in : shader.GetInputs()) {
            UsdShaderInput uin;
            pxr::UsdShadeConnectableAPI src;
            pxr::TfToken src_name;
            pxr::UsdShadeAttributeType src_type{};
            if (in.GetConnectedSource(&src, &src_name, &src_type)) {
                uin.connection = enqueue_source(src, src_name, src_type, &uin.value);
            }
            pxr::VtValue val;
            if (!uin.value && sample.attribute(in.GetAttr(), &val) && !val.IsEmpty()) {
                uin.value = vt_to_usd_shader_value(val, in.GetAttr(), sample, stage_dir);
            }
            const std::string in_name = in.GetBaseName().GetString();
            if (has_mdl && unode.inputs.contains(in_name)) {
                // GetInputs also enumerates declarations. A material interface
                // without a value supplies no argument, so use the shader's
                // own input and finally the selected MDL preset. An authored
                // empty asset (@@), zero or false *is* a value.
                if (uin.connection && uin.connection->node == "__material__") {
                    const auto it = net.material_inputs.find(uin.connection->output);
                    if (it != net.material_inputs.end() && !it->second.value && !it->second.connection) {
                        uin.connection.reset();
                    }
                }
                if (!uin.connection && !uin.value && val.IsEmpty()) continue;
            }
            // Attribute metadata belongs to the bound asset. A composed
            // color space takes precedence over a wrapper's texture default.
            // Leave auto/absent alone so the declared role still applies.
            if (sid.starts_with("ND_image_") && in_name == "file") {
                // Match MaterialX file inputs from XML when the node is
                // authored directly in USD. An explicit input takes priority.
                const auto cs = in.GetAttr().GetColorSpace();
                if (!cs.IsEmpty()) {
                    unode.inputs.try_emplace(
                        "colorspace", UsdShaderInput{.value = cs.GetString()});
                }
            }
            if (has_mdl && in.GetTypeName() == pxr::SdfValueTypeNames->Asset) {
                const auto hint = to_lower_ascii(in.GetAttr().GetColorSpace().GetString());
                if (hint == "raw" || hint == "linear" || hint == "srgb") {
                    unode.inputs.insert_or_assign(
                        in_name + "__colorspace", UsdShaderInput{.value = hint, .connection = {}});
                }
            }
            unode.inputs.insert_or_assign(in_name, std::move(uin));
        }
    }

    return net.surface_output.has_value() || net.volume_output.has_value();
}

[[nodiscard]] PtexDisplacementSpec extract_displacement_spec_from_network(
    const UsdShaderNetwork &net,
    const std::filesystem::path &stage_dir) {
    PtexDisplacementSpec spec;
    auto resolve_input = [&](const UsdShaderInput *in) -> const UsdShaderInput * {
        const UsdShaderInput *cur = in;
        int guard = 0;
        while (cur != nullptr && cur->connection &&
               (cur->connection->node.empty() || cur->connection->node == "__material__") &&
               guard++ < 8) {
            const auto it = net.material_inputs.find(cur->connection->output);
            cur = (it != net.material_inputs.end()) ? &it->second : nullptr;
        }
        return cur;
    };
    auto find_in = [&](const UsdShaderNode &n, std::initializer_list<std::string_view> names)
        -> const UsdShaderInput * {
        for (const auto nm : names) {
            if (const auto it = n.inputs.find(nm); it != n.inputs.end()) {
                return &it->second;
            }
        }
        return nullptr;
    };
    auto read_float = [&](const UsdShaderInput *in) -> std::optional<float> {
        const auto *r = resolve_input(in);
        if (r == nullptr || !r->value) return std::nullopt;
        if (const auto *f = std::get_if<float>(&*r->value)) return *f;
        if (const auto *d = std::get_if<double>(&*r->value)) return static_cast<float>(*d);
        if (const auto *i = std::get_if<std::int64_t>(&*r->value)) return static_cast<float>(*i);
        return std::nullopt;
    };
    auto read_int = [&](const UsdShaderInput *in) -> std::optional<int> {
        const auto *r = resolve_input(in);
        if (r == nullptr || !r->value) return std::nullopt;
        if (const auto *i = std::get_if<std::int64_t>(&*r->value)) return static_cast<int>(*i);
        if (const auto *f = std::get_if<float>(&*r->value)) return static_cast<int>(*f);
        return std::nullopt;
    };
    auto read_path = [&](const UsdShaderInput *in) -> std::filesystem::path {
        const auto *r = resolve_input(in);
        if (r == nullptr || !r->value) return {};
        std::string raw;
        if (const auto *a = std::get_if<UsdShaderAsset>(&*r->value)) raw = a->path;
        else if (const auto *s = std::get_if<std::string>(&*r->value)) raw = *s;
        if (raw.empty()) return {};
        std::filesystem::path p{raw};
        if (p.is_relative() && !stage_dir.empty()) p = stage_dir / p;
        p = p.lexically_normal();
        return is_apple_double(p) ? std::filesystem::path{} : p;
    };

    auto collect_disp_terms = [&](auto &self, const UsdShaderConnection &conn, int depth) -> void {
        if (depth > 8 || conn.node.empty() || conn.node == "__material__") return;
        const auto *node = net.find_node(conn.node);
        if (node == nullptr) return;
        if (node->shader_id == "PxrPtexture" || node->shader_id == "HwPtexTexture_1") {
            const auto p = read_path(find_in(*node, {"filename", "file"}));
            if (!p.empty()) {
                spec.multiply_terms.push_back(PtexDisplacementTerm{.ptex_path = p});
            }
        } else if (node->shader_id == "PxrBlend") {
            const auto *top_in = resolve_input(find_in(*node, {"topRGB", "top"}));
            const auto *bot_in = resolve_input(find_in(*node, {"bottomRGB", "bottom"}));
            if (top_in != nullptr && top_in->connection) {
                self(self, *top_in->connection, depth + 1);
            }
            if (bot_in != nullptr && bot_in->connection) {
                self(self, *bot_in->connection, depth + 1);
            }
        } else if (node->shader_id == "PxrDispTransform") {
            if (const auto rm = read_int(find_in(*node, {"dispRemapMode"}))) spec.remap_mode = *rm;
            if (const auto dc = read_float(find_in(*node, {"dispCenter", "dispOffset"}))) spec.center = *dc;
            if (const auto dh = read_float(find_in(*node, {"dispHeight"}))) spec.height = *dh;
            if (const auto dd = read_float(find_in(*node, {"dispDepth"}))) spec.depth = *dd;
            const auto *sc_in = resolve_input(find_in(*node, {"dispScalar", "dispVector"}));
            if (sc_in != nullptr && sc_in->connection) {
                self(self, *sc_in->connection, depth + 1);
            }
        }
    };

    if (net.displacement_output) {
        if (const auto *disp_node = net.find_node(net.displacement_output->node);
            disp_node != nullptr && disp_node->shader_id == "PxrDisplace") {
            if (const auto amt = read_float(find_in(*disp_node, {"dispAmount", "dispScale"}))) {
                spec.amount = *amt;
            }
            if (const auto *sc_in = resolve_input(find_in(*disp_node, {"dispScalar"}));
                sc_in != nullptr && sc_in->connection) {
                collect_disp_terms(collect_disp_terms, *sc_in->connection, 0);
            }
        } else {
            collect_disp_terms(collect_disp_terms, *net.displacement_output, 0);
        }
    }

    if (std::abs(spec.amount) <= 1.0e-7f) {
        if (const auto it = net.material_inputs.find("dispScale"); it != net.material_inputs.end()) {
            if (const auto amt = read_float(&it->second)) spec.amount = *amt;
        }
    }
    if (const auto it = net.material_inputs.find("dispOffset"); it != net.material_inputs.end()) {
        if (const auto dc = read_float(&it->second)) spec.center = *dc;
    }
    if (const auto it = net.material_inputs.find("dispRemapMode"); it != net.material_inputs.end()) {
        if (const auto rm = read_int(&it->second)) spec.remap_mode = *rm;
    }
    if (spec.multiply_terms.empty()) {
        if (const auto it = net.material_inputs.find("displacementMap"); it != net.material_inputs.end()) {
            const auto p = read_path(&it->second);
            if (!p.empty()) {
                spec.multiply_terms.push_back(PtexDisplacementTerm{.ptex_path = p});
            }
        }
    }
    spec.enabled = (std::abs(spec.amount) > 1.0e-7f && !spec.multiply_terms.empty());
    return spec;
}

} // namespace psycles::frontend_usd::stage_detail

#endif // PSYCLES_HAS_OPENUSD
