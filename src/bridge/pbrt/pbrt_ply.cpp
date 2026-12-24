#include "pbrt_import.h"

#include <bit>
#include <charconv>
#include <cstring>
#include <limits>
#include <sstream>

namespace psycles::frontend_pbrt::detail {
namespace {
enum class Type { i8, u8, i16, u16, i32, u32, f32, f64 };
enum class Field { other, x, y, z, nx, ny, nz, u, v, face, face_id };
struct Property { Type type; std::optional<Type> list; Field field; std::string name; };
struct Element { std::string name; std::size_t count{}; std::vector<Property> props; };

Type type_of(std::string_view name) {
    if (name == "char" || name == "int8") { return Type::i8; }
    if (name == "uchar" || name == "uint8") { return Type::u8; }
    if (name == "short" || name == "int16") { return Type::i16; }
    if (name == "ushort" || name == "uint16") { return Type::u16; }
    if (name == "int" || name == "int32") { return Type::i32; }
    if (name == "uint" || name == "uint32") { return Type::u32; }
    if (name == "float" || name == "float32") { return Type::f32; }
    if (name == "double" || name == "float64") { return Type::f64; }
    throw std::runtime_error("invalid PLY type " + std::string(name));
}

Field field_of(const Element &e, std::string_view name) {
    if (e.name == "vertex") {
        if (name == "x") { return Field::x; }
        if (name == "y") { return Field::y; }
        if (name == "z") { return Field::z; }
        if (name == "nx") { return Field::nx; }
        if (name == "ny") { return Field::ny; }
        if (name == "nz") { return Field::nz; }
        if (name == "u" || name == "texture_u" || name == "s" || name == "texture_s") { return Field::u; }
        if (name == "v" || name == "texture_v" || name == "t" || name == "texture_t") { return Field::v; }
    } else if (e.name == "face") {
        if (name == "vertex_indices" || name == "vertex_index") { return Field::face; }
        if (name == "face_indices") { return Field::face_id; }
    }
    return Field::other;
}

struct Input {
    std::string_view data;
    bool ascii{}, swap{};
    std::string line() {
        auto n = data.find('\n');
        if (n == data.npos) { throw std::runtime_error("truncated PLY header"); }
        auto text = data.substr(0,n);
        data.remove_prefix(n+1);
        if (!text.empty() && text.back() == '\r') { text.remove_suffix(1); }
        return std::string(text);
    }
    template<typename T> T binary() {
        if (data.size() < sizeof(T)) { throw std::runtime_error("truncated PLY payload"); }
        T value;
        std::memcpy(&value,data.data(),sizeof(T));
        data.remove_prefix(sizeof(T));
        if (swap && sizeof(T) > 1) {
            auto *bytes = reinterpret_cast<unsigned char *>(&value);
            std::reverse(bytes,bytes+sizeof(T));
        }
        return value;
    }
    double read(Type t) {
        if (ascii) {
            auto first = data.find_first_not_of(" \n\r\t");
            if (first == data.npos) { throw std::runtime_error("truncated ASCII PLY"); }
            data.remove_prefix(first);
            if (data.front()=='+') { data.remove_prefix(1); }
            double value{};
            auto [p,ec] = std::from_chars(data.data(),data.data()+data.size(),value);
            if (ec != std::errc{}) { throw std::runtime_error("invalid ASCII PLY field"); }
            data.remove_prefix(std::size_t(p-data.data()));
            return value;
        }
        switch (t) {
            case Type::i8: return binary<std::int8_t>();
            case Type::u8: return binary<std::uint8_t>();
            case Type::i16: return binary<std::int16_t>();
            case Type::u16: return binary<std::uint16_t>();
            case Type::i32: return binary<std::int32_t>();
            case Type::u32: return binary<std::uint32_t>();
            case Type::f32: return binary<float>();
            case Type::f64: return binary<double>();
        }
        throw std::runtime_error("unhandled PLY field type");
    }
    std::uint32_t index(Type t) {
        const auto value = read(t);
        if (!(value >= 0. && value <= double(std::numeric_limits<std::uint32_t>::max()) &&
              value == std::trunc(value))) { throw std::runtime_error("invalid PLY index"); }
        return std::uint32_t(value);
    }
};

} // namespace

TriangleMeshDesc read_ply(const fs::path &path, bool &quads) {
    const auto raw = read_file(path);
    Input input{raw};
    if (input.line() != "ply") { throw std::runtime_error("missing PLY magic " + path.string()); }
    std::vector<Element> elements;
    bool declared_format{};
    for (;;) {
        std::istringstream line(input.line());
        std::string kind;
        line >> kind;
        if (kind == "end_header") { break; }
        if (kind == "comment" || kind == "obj_info" || kind.empty()) { continue; }
        if (kind == "format") {
            std::string fmt, version;
            line >> fmt >> version;
            if (version != "1.0") { throw std::runtime_error("unsupported PLY version " + version); }
            input.ascii = fmt == "ascii";
            if (!input.ascii && fmt != "binary_little_endian" && fmt != "binary_big_endian") {
                throw std::runtime_error("unsupported PLY format " + fmt);
            }
            input.swap = (fmt == "binary_big_endian") != (std::endian::native == std::endian::big);
            declared_format = true;
        } else if (kind == "element") {
            auto &e = elements.emplace_back();
            if (!(line >> e.name >> e.count) || e.count > raw.size() ||
                e.count > std::numeric_limits<std::uint32_t>::max()) {
                throw std::runtime_error("invalid PLY element");
            }
        } else if (kind == "property" && !elements.empty()) {
            auto &e = elements.back();
            std::string type,name;
            line >> type;
            std::optional<Type> list;
            if (type == "list") {
                line >> type;
                list = type_of(type);
                line >> type;
            }
            if (!(line >> name)) { throw std::runtime_error("missing PLY property name"); }
            const auto field = field_of(e,name);
            if (field != Field::other && list.has_value() != (field == Field::face)) {
                throw std::runtime_error("invalid PLY property " + name);
            }
            e.props.push_back({type_of(type),list,field,name});
        } else { throw std::runtime_error("unsupported PLY header keyword " + kind); }
    }
    if (!declared_format) { throw std::runtime_error("missing PLY format"); }
    TriangleMeshDesc m;
    m.name = path.filename().string();
    for (const auto &element : elements) {
        const auto has = [&](Field field) {
            return std::any_of(element.props.begin(),element.props.end(),
                               [field](const Property &p) { return p.field == field; });
        };
        const bool normals = has(Field::nx) && has(Field::ny) && has(Field::nz);
        const bool uv = has(Field::u) && has(Field::v);
        const bool face_ids = has(Field::face_id);
        if (element.name == "vertex") {
            if (!has(Field::x) || !has(Field::y) || !has(Field::z)) {
                throw std::runtime_error("missing PLY position");
            }
            if (normals != (has(Field::nx) || has(Field::ny) || has(Field::nz)) ||
                uv != (has(Field::u) || has(Field::v))) {
                throw std::runtime_error("incomplete PLY normals or UVs");
            }
            m.positions.reserve(element.count);
            if (normals) { m.normals.values.reserve(element.count); }
            if (uv) { m.uv.values.reserve(element.count); }
        } else if (element.name == "face") {
            if (!has(Field::face)) { throw std::runtime_error("missing PLY face indices"); }
            m.triangles.reserve(element.count);
        }
        for (std::size_t i = 0; i < element.count; ++i) {
            Vec3f p{}, n{};
            Vec2f st{};
            std::array<std::uint32_t,4> ids{};
            std::uint32_t corners{}, face{};
            for (const auto &prop : element.props) {
                if (prop.list) {
                    const auto count = input.index(*prop.list);
                    if (count > input.data.size()) { throw std::runtime_error("truncated PLY list"); }
                    if (prop.field == Field::face) {
                        if (count != 3u && count != 4u) {
                            throw std::runtime_error("PBRT PLY expects 3 or 4 corners per face");
                        }
                        corners = count;
                        for (unsigned j=0;j<count;++j) { ids[j] = input.index(prop.type); }
                    } else { for (unsigned j=0;j<count;++j) { (void)input.read(prop.type); } }
                    continue;
                }
                if (prop.field == Field::face_id) { face = input.index(prop.type); continue; }
                const float v = float(input.read(prop.type));
                if (!std::isfinite(v)) { throw std::runtime_error("nonfinite PLY value"); }
                switch (prop.field) {
                    case Field::x: p.x=v; break;
                    case Field::y: p.y=v; break;
                    case Field::z: p.z=v; break;
                    case Field::nx: n.x=v; break;
                    case Field::ny: n.y=v; break;
                    case Field::nz: n.z=v; break;
                    case Field::u: st.x=v; break;
                    case Field::v: st.y=v; break;
                    case Field::other:
                        if (element.name == "vertex") {
                            m.float_attributes["ply:"+prop.name].values.push_back(v);
                        }
                        break;
                    default: break;
                }
            }
            if (element.name == "vertex") {
                m.positions.push_back(p);
                if (normals) { m.normals.values.push_back(n); }
                if (uv) { m.uv.values.push_back(st); }
            }
            if (corners) {
                m.triangles.push_back({ids[0],ids[1],ids[2]});
                if (corners == 4) { m.triangles.push_back({ids[0],ids[2],ids[3]}); }
                if (face_ids) {
                    auto &f = m.float_attributes["pbrt:faceIndices"];
                    f.domain = MeshAttributeDomain::face;
                    f.values.insert(f.values.end(),corners-2u,float(face));
                }
                quads |= corners == 4u;
            }
        }
    }
    if (m.triangles.empty() || m.positions.empty()) { throw std::runtime_error("empty PLY mesh " + path.string()); }
    for (auto t : m.triangles) {
        if (std::max({t[0],t[1],t[2]}) >= m.positions.size()) { throw std::runtime_error("PLY index out of range"); }
    }
    return m;
}

} // namespace psycles::frontend_pbrt::detail
