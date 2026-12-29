#include <psycles/bridge/usd/import/usda_parser.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <utility>

namespace psycles::adapter::usd {
namespace {

struct Token {
    enum class Kind : std::uint8_t {
        eof,
        ident,
        string_lit,
        asset_lit,
        path_lit,
        number,
        lbrace,
        rbrace,
        lparen,
        rparen,
        lbracket,
        rbracket,
        equals,
        comma,
        colon,
        dot,
        semicolon
    };

    Kind kind{Kind::eof};
    std::string text;
    std::uint32_t line{1u};
};

class UsdaLexer {
private:
    std::string_view _src;
    std::size_t _pos{0u};
    std::uint32_t _line{1u};

    [[nodiscard]] char peek(std::size_t offset = 0u) const noexcept {
        return (_pos + offset < _src.size()) ? _src[_pos + offset] : '\0';
    }

    char advance() noexcept {
        if (_pos >= _src.size()) return '\0';
        const char ch = _src[_pos++];
        if (ch == '\n') ++_line;
        return ch;
    }

    void skip_ws_and_comments() noexcept {
        for (;;) {
            const char ch = peek();
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                advance();
                continue;
            }
            if (ch == '#') {
                while (_pos < _src.size() && peek() != '\n') {
                    advance();
                }
                continue;
            }
            if (ch == '/' && peek(1u) == '/') {
                while (_pos < _src.size() && peek() != '\n') {
                    advance();
                }
                continue;
            }
            if (ch == '/' && peek(1u) == '*') {
                advance();
                advance();
                while (_pos < _src.size() &&
                       !(peek() == '*' && peek(1u) == '/')) {
                    advance();
                }
                advance();
                advance();
                continue;
            }
            break;
        }
    }

public:
    explicit UsdaLexer(std::string_view src) noexcept : _src{src} {}

    [[nodiscard]] std::vector<Token> tokenize(std::string &error) {
        std::vector<Token> tokens;
        for (;;) {
            skip_ws_and_comments();
            if (_pos >= _src.size()) {
                tokens.push_back(Token{Token::Kind::eof, {}, _line});
                return tokens;
            }
            const std::uint32_t start_line = _line;
            const char ch = peek();
            switch (ch) {
                case '{': advance(); tokens.push_back({Token::Kind::lbrace, "{", start_line}); continue;
                case '}': advance(); tokens.push_back({Token::Kind::rbrace, "}", start_line}); continue;
                case '(': advance(); tokens.push_back({Token::Kind::lparen, "(", start_line}); continue;
                case ')': advance(); tokens.push_back({Token::Kind::rparen, ")", start_line}); continue;
                case '[': advance(); tokens.push_back({Token::Kind::lbracket, "[", start_line}); continue;
                case ']': advance(); tokens.push_back({Token::Kind::rbracket, "]", start_line}); continue;
                case '=': advance(); tokens.push_back({Token::Kind::equals, "=", start_line}); continue;
                case ',': advance(); tokens.push_back({Token::Kind::comma, ",", start_line}); continue;
                case ';': advance(); tokens.push_back({Token::Kind::semicolon, ";", start_line}); continue;
                case ':': advance(); tokens.push_back({Token::Kind::colon, ":", start_line}); continue;
                case '.': {
                    if (!std::isdigit(static_cast<unsigned char>(peek(1u)))) {
                        advance();
                        tokens.push_back({Token::Kind::dot, ".", start_line});
                        continue;
                    }
                    break;
                }
                case '"':
                case '\'': {
                    const char quote = advance();
                    std::string s;
                    if (peek() == quote && peek(1u) == quote) {
                        advance();
                        advance();
                        while (_pos < _src.size()) {
                            if (peek() == quote && peek(1u) == quote && peek(2u) == quote) {
                                advance();
                                advance();
                                advance();
                                break;
                            }
                            s.push_back(advance());
                        }
                    } else {
                        while (_pos < _src.size() && peek() != quote) {
                            const char c = advance();
                            if (c == '\\' && _pos < _src.size()) {
                                const char esc = advance();
                                switch (esc) {
                                    case 'n': s.push_back('\n'); break;
                                    case 't': s.push_back('\t'); break;
                                    case 'r': s.push_back('\r'); break;
                                    default: s.push_back(esc); break;
                                }
                            } else {
                                s.push_back(c);
                            }
                        }
                        if (peek() == quote) advance();
                    }
                    tokens.push_back({Token::Kind::string_lit, std::move(s), start_line});
                    continue;
                }
                case '@': {
                    advance();
                    const bool dbl = (peek() == '@');
                    if (dbl) advance();
                    std::string s;
                    while (_pos < _src.size()) {
                        if (dbl) {
                            if (peek() == '@' && peek(1u) == '@') {
                                advance();
                                advance();
                                break;
                            }
                        } else if (peek() == '@') {
                            advance();
                            break;
                        }
                        s.push_back(advance());
                    }
                    tokens.push_back({Token::Kind::asset_lit, std::move(s), start_line});
                    continue;
                }
                case '<': {
                    advance();
                    std::string s;
                    while (_pos < _src.size() && peek() != '>') {
                        s.push_back(advance());
                    }
                    if (peek() != '>') {
                        error = "Unterminated USD path literal at line " +
                                std::to_string(start_line);
                        return {};
                    }
                    advance();
                    tokens.push_back({Token::Kind::path_lit, std::move(s), start_line});
                    continue;
                }
                default: break;
            }

            if (ch == '.' || std::isdigit(static_cast<unsigned char>(ch)) ||
                ((ch == '-' || ch == '+') &&
                 (std::isdigit(static_cast<unsigned char>(peek(1u))) ||
                  peek(1u) == '.'))) {
                std::string num;
                num.push_back(advance());
                while (_pos < _src.size()) {
                    const char c = peek();
                    if (std::isdigit(static_cast<unsigned char>(c)) || c == '.') {
                        num.push_back(advance());
                    } else if (c == 'e' || c == 'E') {
                        num.push_back(advance());
                        if (peek() == '+' || peek() == '-') {
                            num.push_back(advance());
                        }
                    } else {
                        break;
                    }
                }
                tokens.push_back({Token::Kind::number, std::move(num), start_line});
                continue;
            }

            if (std::isalpha(static_cast<unsigned char>(ch)) || ch == '_') {
                std::string id;
                while (_pos < _src.size()) {
                    const char c = peek();
                    if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') {
                        id.push_back(advance());
                    } else {
                        break;
                    }
                }
                tokens.push_back({Token::Kind::ident, std::move(id), start_line});
                continue;
            }

            error = std::string{"Unexpected character '"} + ch +
                    "' in .usda at line " + std::to_string(start_line);
            return {};
        }
    }
};

class UsdaParserImpl {
private:
    std::vector<Token> _tokens;
    std::size_t _pos{0u};
    std::vector<std::string> _diagnostics;

    [[nodiscard]] const Token &cur() const noexcept {
        return _pos < _tokens.size() ? _tokens[_pos] : _tokens.back();
    }

    [[nodiscard]] const Token &peek(std::size_t k) const noexcept {
        const auto idx = _pos + k;
        return idx < _tokens.size() ? _tokens[idx] : _tokens.back();
    }

    const Token &consume() noexcept {
        const auto &t = cur();
        if (_pos + 1u < _tokens.size()) ++_pos;
        return t;
    }

    bool match(Token::Kind kind) noexcept {
        if (cur().kind == kind) {
            consume();
            return true;
        }
        return false;
    }

    bool match_ident(std::string_view value) noexcept {
        if (cur().kind == Token::Kind::ident && cur().text == value) {
            consume();
            return true;
        }
        return false;
    }

    void fail(std::string msg) {
        _diagnostics.push_back(
            std::move(msg) + " (line " + std::to_string(cur().line) + ")");
    }

    [[nodiscard]] bool parse_number(double &out) {
        if (cur().kind != Token::Kind::number) {
            return false;
        }
        const std::string text = consume().text;
        char *end = nullptr;
        out = std::strtod(text.c_str(), &end);
        return end != text.c_str();
    }

    [[nodiscard]] std::string parse_namespaced_ident() {
        std::string out;
        if (cur().kind != Token::Kind::ident) {
            return out;
        }
        out = consume().text;
        while (cur().kind == Token::Kind::colon &&
               peek(1u).kind == Token::Kind::ident) {
            consume();
            out.push_back(':');
            out += consume().text;
        }
        return out;
    }

    [[nodiscard]] std::optional<UsdaScalarValue> parse_scalar_value(
        std::string_view type_hint = {}) {
        if (cur().kind == Token::Kind::string_lit) {
            return UsdaScalarValue{consume().text};
        }
        if (cur().kind == Token::Kind::asset_lit) {
            return UsdaScalarValue{UsdaAssetPath{consume().text}};
        }
        if (cur().kind == Token::Kind::ident) {
            if (cur().text == "true") {
                consume();
                return UsdaScalarValue{true};
            }
            if (cur().text == "false") {
                consume();
                return UsdaScalarValue{false};
            }
            return UsdaScalarValue{consume().text};
        }
        if (cur().kind == Token::Kind::number) {
            const bool is_int =
                cur().text.find('.') == std::string::npos &&
                cur().text.find('e') == std::string::npos &&
                cur().text.find('E') == std::string::npos &&
                type_hint != "float" && type_hint != "double";
            if (is_int) {
                const std::string raw = consume().text;
                std::int64_t iv = 0;
                const auto res = std::from_chars(
                    raw.data(), raw.data() + raw.size(), iv);
                if (res.ec == std::errc{}) {
                    return UsdaScalarValue{iv};
                }
                return UsdaScalarValue{std::strtod(raw.c_str(), nullptr)};
            }
            double dv = 0.0;
            if (!parse_number(dv)) {
                fail("Invalid number literal");
                return std::nullopt;
            }
            return UsdaScalarValue{dv};
        }
        if (cur().kind == Token::Kind::lparen) {
            consume();
            if (cur().kind == Token::Kind::lparen) {
                // 4x4 matrix ((a,b,c,d), (e,f,g,h), (i,j,k,l), (m,n,o,p))
                Mat4f mat{};
                for (int r = 0; r < 4; ++r) {
                    if (!match(Token::Kind::lparen)) {
                        fail("Expected '(' for matrix row");
                        return std::nullopt;
                    }
                    for (int c = 0; c < 4; ++c) {
                        double v = 0.0;
                        if (!parse_number(v)) {
                            fail("Expected numeric entry in matrix4d");
                            return std::nullopt;
                        }
                        mat.elements[static_cast<std::size_t>(r * 4 + c)] =
                            static_cast<float>(v);
                        if (c < 3) match(Token::Kind::comma);
                    }
                    if (!match(Token::Kind::rparen)) {
                        fail("Expected ')' closing matrix row");
                        return std::nullopt;
                    }
                    match(Token::Kind::comma);
                }
                if (!match(Token::Kind::rparen)) {
                    fail("Expected ')' closing matrix4d");
                    return std::nullopt;
                }
                return UsdaScalarValue{mat};
            }
            std::vector<double> vals;
            while (cur().kind != Token::Kind::rparen &&
                   cur().kind != Token::Kind::eof) {
                double v = 0.0;
                if (!parse_number(v)) {
                    fail("Expected number in tuple literal");
                    return std::nullopt;
                }
                vals.push_back(v);
                if (!match(Token::Kind::comma)) break;
            }
            if (!match(Token::Kind::rparen)) {
                fail("Expected ')' closing tuple");
                return std::nullopt;
            }
            if (vals.size() == 2u) {
                return UsdaScalarValue{
                    Vec2f{static_cast<float>(vals[0u]),
                          static_cast<float>(vals[1u])}};
            }
            if (vals.size() == 3u) {
                return UsdaScalarValue{
                    Vec3f{static_cast<float>(vals[0u]),
                          static_cast<float>(vals[1u]),
                          static_cast<float>(vals[2u])}};
            }
            if (vals.size() == 4u) {
                if (type_hint == "quatf" || type_hint == "quatd" ||
                    type_hint == "quath") {
                    return UsdaScalarValue{
                        UsdaQuat{.real = static_cast<float>(vals[0u]),
                                 .i = static_cast<float>(vals[1u]),
                                 .j = static_cast<float>(vals[2u]),
                                 .k = static_cast<float>(vals[3u])}};
                }
                return UsdaScalarValue{
                    Vec4f{static_cast<float>(vals[0u]),
                          static_cast<float>(vals[1u]),
                          static_cast<float>(vals[2u]),
                          static_cast<float>(vals[3u])}};
            }
            fail("Unsupported tuple arity in .usda");
            return std::nullopt;
        }
        fail("Unexpected token parsing scalar value: '" + cur().text + "'");
        return std::nullopt;
    }

    [[nodiscard]] std::optional<UsdaArrayValue> parse_array_value(
        std::string_view elem_type) {
        if (!match(Token::Kind::lbracket)) {
            fail("Expected '[' starting array");
            return std::nullopt;
        }
        std::vector<UsdaScalarValue> items;
        while (cur().kind != Token::Kind::rbracket &&
               cur().kind != Token::Kind::eof) {
            auto s = parse_scalar_value(elem_type);
            if (!s) {
                return std::nullopt;
            }
            items.push_back(std::move(*s));
            match(Token::Kind::comma);
        }
        if (!match(Token::Kind::rbracket)) {
            fail("Expected ']' closing array");
            return std::nullopt;
        }

        if (elem_type == "int" || elem_type == "int64" || elem_type == "bool") {
            std::vector<std::int64_t> out;
            out.reserve(items.size());
            for (const auto &it : items) {
                if (const auto *i = std::get_if<std::int64_t>(&it)) {
                    out.push_back(*i);
                } else if (const auto *b = std::get_if<bool>(&it)) {
                    out.push_back(*b ? 1 : 0);
                } else if (const auto *d = std::get_if<double>(&it)) {
                    out.push_back(static_cast<std::int64_t>(*d));
                }
            }
            return UsdaArrayValue{std::move(out)};
        }
        if (elem_type == "float" || elem_type == "double" || elem_type == "half") {
            std::vector<double> out;
            out.reserve(items.size());
            for (const auto &it : items) {
                if (const auto *d = std::get_if<double>(&it)) out.push_back(*d);
                else if (const auto *i = std::get_if<std::int64_t>(&it)) {
                    out.push_back(static_cast<double>(*i));
                }
            }
            return UsdaArrayValue{std::move(out)};
        }
        if (elem_type == "string" || elem_type == "token" ||
            elem_type == "asset") {
            std::vector<std::string> out;
            out.reserve(items.size());
            for (const auto &it : items) {
                if (const auto *s = std::get_if<std::string>(&it)) {
                    out.push_back(*s);
                } else if (const auto *a = std::get_if<UsdaAssetPath>(&it)) {
                    out.push_back(a->path);
                }
            }
            return UsdaArrayValue{std::move(out)};
        }
        if (elem_type == "float2" || elem_type == "texCoord2f" ||
            elem_type == "double2" || elem_type == "half2") {
            std::vector<Vec2f> out;
            out.reserve(items.size());
            for (const auto &it : items) {
                if (const auto *v = std::get_if<Vec2f>(&it)) out.push_back(*v);
            }
            return UsdaArrayValue{std::move(out)};
        }
        if (elem_type == "float3" || elem_type == "point3f" ||
            elem_type == "normal3f" || elem_type == "color3f" ||
            elem_type == "vector3f" || elem_type == "double3" ||
            elem_type == "half3") {
            std::vector<Vec3f> out;
            out.reserve(items.size());
            for (const auto &it : items) {
                if (const auto *v = std::get_if<Vec3f>(&it)) out.push_back(*v);
            }
            return UsdaArrayValue{std::move(out)};
        }
        if (elem_type == "quatf" || elem_type == "quatd" ||
            elem_type == "quath") {
            std::vector<UsdaQuat> out;
            out.reserve(items.size());
            for (const auto &it : items) {
                if (const auto *q = std::get_if<UsdaQuat>(&it)) out.push_back(*q);
            }
            return UsdaArrayValue{std::move(out)};
        }
        if (elem_type == "float4" || elem_type == "color4f") {
            std::vector<Vec4f> out;
            out.reserve(items.size());
            for (const auto &it : items) {
                if (const auto *v = std::get_if<Vec4f>(&it)) out.push_back(*v);
            }
            return UsdaArrayValue{std::move(out)};
        }
        if (elem_type == "matrix4d" || elem_type == "matrix4f") {
            std::vector<Mat4f> out;
            out.reserve(items.size());
            for (const auto &it : items) {
                if (const auto *m = std::get_if<Mat4f>(&it)) out.push_back(*m);
            }
            return UsdaArrayValue{std::move(out)};
        }
        return UsdaArrayValue{std::vector<double>{}};
    }

    void parse_metadata_block(
        std::map<std::string, UsdaScalarValue, std::less<>> &meta,
        std::vector<std::string> *api_schemas = nullptr) {
        if (!match(Token::Kind::lparen)) return;
        while (cur().kind != Token::Kind::rparen &&
               cur().kind != Token::Kind::eof) {
            if (cur().kind == Token::Kind::string_lit) {
                consume();
                match(Token::Kind::semicolon);
                match(Token::Kind::comma);
                continue;
            }
            // Handle `customData = { ... }`, list-op metadata such as
            // `prepend apiSchemas = [...]`, or `key = val`.
            std::string key = parse_namespaced_ident();
            bool is_delete_op = false;
            if ((key == "prepend" || key == "append" || key == "add" ||
                 key == "delete" || key == "reorder") &&
                cur().kind == Token::Kind::ident) {
                is_delete_op = (key == "delete");
                key = parse_namespaced_ident();
            }
            if (key == "customData" && match(Token::Kind::equals) &&
                match(Token::Kind::lbrace)) {
                int depth = 1;
                while (depth > 0 && cur().kind != Token::Kind::eof) {
                    if (match(Token::Kind::lbrace)) ++depth;
                    else if (match(Token::Kind::rbrace)) --depth;
                    else consume();
                }
                match(Token::Kind::semicolon);
                match(Token::Kind::comma);
                continue;
            }
            if (key == "kind" || key == "doc") {
                if (match(Token::Kind::equals)) {
                    auto v = parse_scalar_value();
                    if (v) meta.insert_or_assign(key, *v);
                }
            } else if (match(Token::Kind::equals)) {
                if (cur().kind == Token::Kind::lbracket) {
                    auto arr = parse_array_value("string");
                    if (api_schemas != nullptr && key == "apiSchemas" && arr) {
                        if (const auto *strs =
                                std::get_if<std::vector<std::string>>(&*arr)) {
                            for (const auto &s : *strs) {
                                if (is_delete_op) {
                                    api_schemas->erase(
                                        std::remove(api_schemas->begin(),
                                                    api_schemas->end(), s),
                                        api_schemas->end());
                                } else if (std::find(api_schemas->begin(),
                                                     api_schemas->end(), s) ==
                                           api_schemas->end()) {
                                    api_schemas->push_back(s);
                                }
                            }
                        }
                    }
                } else {
                    auto v = parse_scalar_value();
                    if (v) meta.insert_or_assign(key, *v);
                }
            }
            match(Token::Kind::semicolon);
            match(Token::Kind::comma);
        }
        if (!match(Token::Kind::rparen)) {
            fail("Expected ')' closing metadata block");
        }
    }

    void parse_prim_body(UsdaPrim &prim, std::string_view parent_path) {
        if (!match(Token::Kind::lbrace)) {
            fail("Expected '{' opening prim body");
            return;
        }
        while (cur().kind != Token::Kind::rbrace &&
               cur().kind != Token::Kind::eof) {
            // Check child prim specifier
            if (cur().kind == Token::Kind::ident &&
                (cur().text == "def" || cur().text == "over" ||
                 cur().text == "class")) {
                auto child = parse_prim(parent_path);
                if (child) {
                    prim.children.push_back(std::move(*child));
                }
                continue;
            }
            // Consume property qualifiers
            while (cur().kind == Token::Kind::ident &&
                   (cur().text == "custom" || cur().text == "uniform" ||
                    cur().text == "varying" || cur().text == "prepend" ||
                    cur().text == "append" || cur().text == "delete")) {
                consume();
            }
            if (match_ident("rel")) {
                std::string rname = parse_namespaced_ident();
                UsdaProperty prop;
                prop.name = rname;
                prop.is_relationship = true;
                if (match(Token::Kind::equals)) {
                    if (match(Token::Kind::lbracket)) {
                        while (cur().kind != Token::Kind::rbracket &&
                               cur().kind != Token::Kind::eof) {
                            if (cur().kind == Token::Kind::path_lit) {
                                prop.targets.push_back(consume().text);
                            } else {
                                consume();
                            }
                            match(Token::Kind::comma);
                        }
                        match(Token::Kind::rbracket);
                    } else if (cur().kind == Token::Kind::path_lit) {
                        prop.targets.push_back(consume().text);
                    }
                }
                parse_metadata_block(prop.metadata);
                prim.properties.insert_or_assign(prop.name, std::move(prop));
                match(Token::Kind::semicolon);
                continue;
            }
            if (cur().kind == Token::Kind::ident) {
                std::string type_name = consume().text;
                bool is_array = false;
                if (match(Token::Kind::lbracket)) {
                    match(Token::Kind::rbracket);
                    is_array = true;
                }
                std::string attr_name = parse_namespaced_ident();
                bool is_connect = false;
                if (match(Token::Kind::dot)) {
                    const std::string suffix = consume().text;
                    if (suffix == "connect") {
                        is_connect = true;
                    } else {
                        attr_name += "." + suffix;
                    }
                }
                UsdaProperty prop;
                prop.name = attr_name;
                prop.type_name = type_name + (is_array ? "[]" : "");
                if (is_connect) {
                    auto &existing = prim.properties[attr_name];
                    existing.name = attr_name;
                    if (existing.type_name.empty()) {
                        existing.type_name = prop.type_name;
                    }
                    if (match(Token::Kind::equals)) {
                        if (match(Token::Kind::lbracket)) {
                            while (cur().kind != Token::Kind::rbracket &&
                                   cur().kind != Token::Kind::eof) {
                                if (cur().kind == Token::Kind::path_lit) {
                                    existing.targets.push_back(consume().text);
                                } else {
                                    consume();
                                }
                                match(Token::Kind::comma);
                            }
                            match(Token::Kind::rbracket);
                        } else if (cur().kind == Token::Kind::path_lit) {
                            existing.targets.push_back(consume().text);
                        }
                    }
                    parse_metadata_block(existing.metadata);
                    match(Token::Kind::semicolon);
                    continue;
                }
                if (match(Token::Kind::equals)) {
                    if (is_array || cur().kind == Token::Kind::lbracket) {
                        prop.array = parse_array_value(type_name);
                    } else {
                        prop.scalar = parse_scalar_value(type_name);
                    }
                }
                parse_metadata_block(prop.metadata);
                if (const auto ex = prim.properties.find(prop.name);
                    ex != prim.properties.end() && !ex->second.targets.empty()) {
                    prop.targets = std::move(ex->second.targets);
                }
                prim.properties.insert_or_assign(prop.name, std::move(prop));
                match(Token::Kind::semicolon);
                continue;
            }
            fail("Unexpected token inside prim '" + prim.path + "': '" +
                 cur().text + "'");
            consume();
        }
        if (!match(Token::Kind::rbrace)) {
            fail("Expected '}' closing prim body");
        }
    }

    [[nodiscard]] std::optional<UsdaPrim> parse_prim(
        std::string_view parent_path) {
        if (cur().kind != Token::Kind::ident ||
            (cur().text != "def" && cur().text != "over" &&
             cur().text != "class")) {
            fail("Expected prim specifier");
            return std::nullopt;
        }
        UsdaPrim prim;
        prim.specifier = consume().text;
        if (cur().kind == Token::Kind::ident) {
            prim.type_name = consume().text;
        }
        if (cur().kind != Token::Kind::string_lit) {
            fail("Expected quoted prim name");
            return std::nullopt;
        }
        prim.name = consume().text;
        prim.path = std::string{parent_path} + "/" + prim.name;
        parse_metadata_block(prim.metadata, &prim.api_schemas);
        parse_prim_body(prim, prim.path);
        return prim;
    }

public:
    explicit UsdaParserImpl(std::vector<Token> tokens) noexcept
        : _tokens{std::move(tokens)} {}

    [[nodiscard]] UsdaParseResult parse() {
        UsdaParseResult res;
        UsdaStage stage;
        if (cur().kind == Token::Kind::lparen) {
            std::map<std::string, UsdaScalarValue, std::less<>> stage_meta;
            parse_metadata_block(stage_meta);
            if (const auto it = stage_meta.find("upAxis");
                it != stage_meta.end()) {
                if (const auto *s = std::get_if<std::string>(&it->second)) {
                    stage.space.up_axis =
                        (*s == "Z" || *s == "z") ? UsdUpAxis::z : UsdUpAxis::y;
                }
            }
            if (const auto it = stage_meta.find("metersPerUnit");
                it != stage_meta.end()) {
                if (const auto *d = std::get_if<double>(&it->second)) {
                    stage.space.meters_per_unit = static_cast<float>(*d);
                } else if (const auto *i =
                               std::get_if<std::int64_t>(&it->second)) {
                    stage.space.meters_per_unit = static_cast<float>(*i);
                }
            }
            if (const auto it = stage_meta.find("defaultPrim");
                it != stage_meta.end()) {
                if (const auto *s = std::get_if<std::string>(&it->second)) {
                    stage.default_prim = *s;
                }
            }
        }
        while (cur().kind != Token::Kind::eof) {
            if (cur().kind == Token::Kind::ident &&
                (cur().text == "def" || cur().text == "over" ||
                 cur().text == "class")) {
                auto p = parse_prim("");
                if (p) {
                    stage.root_prims.push_back(std::move(*p));
                }
            } else {
                fail("Unexpected top-level token '" + cur().text + "'");
                consume();
            }
        }
        res.diagnostics = std::move(_diagnostics);
        if (res.diagnostics.empty()) {
            res.stage = std::move(stage);
        }
        return res;
    }
};

[[nodiscard]] const UsdaPrim *find_in_tree(
    const std::vector<UsdaPrim> &prims,
    std::string_view path) noexcept {
    for (const auto &p : prims) {
        if (p.path == path) {
            return &p;
        }
        if (path.starts_with(p.path + "/")) {
            if (const auto *found = find_in_tree(p.children, path)) {
                return found;
            }
        }
    }
    return nullptr;
}

}// namespace

const UsdaProperty *UsdaPrim::find_property(
    std::string_view prop_name) const noexcept {
    if (const auto it = properties.find(prop_name); it != properties.end()) {
        return &it->second;
    }
    return nullptr;
}

const UsdaPrim *UsdaStage::find_prim(
    std::string_view prim_path) const noexcept {
    return find_in_tree(root_prims, prim_path);
}

UsdaParseResult parse_usda(std::string_view text) {
    std::string lex_error;
    UsdaLexer lexer{text};
    auto tokens = lexer.tokenize(lex_error);
    if (!lex_error.empty()) {
        return {.stage = std::nullopt, .diagnostics = {std::move(lex_error)}};
    }
    UsdaParserImpl parser{std::move(tokens)};
    return parser.parse();
}

UsdaParseResult parse_usda_file(const std::filesystem::path &path) {
    std::ifstream in{path, std::ios::binary};
    if (!in) {
        return {
            .stage = std::nullopt,
            .diagnostics = {"Unable to open .usda file: " + path.string()}};
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return parse_usda(ss.str());
}

}// namespace psycles::adapter::usd
