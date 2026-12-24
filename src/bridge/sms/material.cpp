#include "import.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/direct_material_builder.h>

#include <algorithm>
#include <numbers>

namespace psycles::frontend_sms::detail {
namespace {

namespace nt = compiler::node_type;
using Type = SocketType;
using Literal = SocketValue;

// In the SMS light basis u=0 points along the light direction, u=1/4
// along direction x up and v=1 along up (the sampler uses row zero at v=0).
// The shared equirectangular mapping reads u=0 at -X, u=1/4 at +Y.
// Rotate the lookup vector in the graph so the IS table sees the same frame.
Vec3f dome_rotation(Import &job, const Import::Dome &dome) {
    const auto unit = [&](Vec3f v) {
        const float n = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
        if (!(n > 0.f && std::isfinite(n))) { job.r.fail("invalid dome frame " + dome.light.name); }
        return Vec3f{v.x/n, v.y/n, v.z/n};
    };
    const auto cross = [](Vec3f a, Vec3f b) {
        return Vec3f{a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
    };
    const auto z = unit(dome.up);
    const auto y = unit(cross(dome.direction, z));
    const auto x = cross(y, z);
    // Rz * Ry * Rx, including the pole where roll and yaw are coupled.
    const float c = std::hypot(z.y, z.z);
    const float ry = std::atan2(-z.x, c);
    if (c < 1.e-6f) { return {std::atan2(-z.x * x.y, y.y), ry, 0.f}; }
    return {std::atan2(z.y, z.z), ry, std::atan2(y.x, x.x)};
}

struct Value {
    Type type;
    std::variant<Literal, OutputRef> data;

    Value(Literal v) : type{v.type}, data{std::move(v)} {}
    Value(float v) : Value{Literal::floating(v)} {}
    Value(Vec3f v) : Value{Literal::color(v)} {}
    Value(Type t, NodeId id, std::string output) : type{t}, data{OutputRef{id, std::move(output)}} {}

    [[nodiscard]] bool is(float x) const {
        const auto *literal = std::get_if<Literal>(&data);
        if (!literal) { return false; }
        if (const auto *f = std::get_if<float>(&literal->value)) { return *f == x; }
        if (const auto *v = std::get_if<Vec3f>(&literal->value)) { return *v == Vec3f{x,x,x}; }
        return false;
    }
};

template<typename T>
T param(const Node &n, std::string_view key, T fallback) {
    const auto it = n.parameters.find(key);
    if (it == n.parameters.end()) { return fallback; }
    if (auto *v = std::get_if<T>(&it->second)) { return *v; }
    throw std::runtime_error{"invalid " + n.type + " parameter " + std::string{key}};
}

Vec3f gray(float v) { return {v,v,v}; }

struct Translator {
    Import &job;
    const std::string &material;
    const Graph &source;
    ShaderGraph &shader;
    std::map<std::string, Value, std::less<>> cache;
    std::set<std::string, std::less<>> visiting;
    std::optional<OutputRef> uv;

    void set(NodeId id, std::string key, Value value) {
        const auto *v = std::get_if<Literal>(&value.data);
        if (!(v ? shader.set_input(id, key, *v) : shader.connect(std::get<OutputRef>(value.data), id, key))) {
            job.r.fail("cannot bind " + material + "." + key);
        }
    }

    void property(NodeId id, std::string key, Literal v) {
        if (!shader.set_property(id, key, std::move(v))) { job.r.fail("invalid property " + key); }
    }

    Value cast(Value value, Type type) {
        if (value.type == type) { return value; }
        if (const auto *p = std::get_if<Literal>(&value.data)) {
            if (const auto *col = std::get_if<Vec3f>(&p->value)) {
                if (type == Type::floating) { return (col->x + col->y + col->z) / 3.f; }
                if (type == Type::vector) { return Literal::vector(*col); }
                if (type == Type::normal) { return Literal::normal(*col); }
                if (type == Type::color) { return *col; }
            }
            if (const auto *x = std::get_if<float>(&p->value)) {
                if (type == Type::color) { return gray(*x); }
                if (type == Type::vector) { return Literal::vector(gray(*x)); }
            }
        }
        const auto one = [&](const char *op, const char *in, const char *out) {
            const auto id = shader.add_node(op);
            set(id, in, value);
            return Value{type, id, out};
        };
        if (value.type == Type::color) {
            if (type == Type::vector) { return one(nt::color_to_vector, "Color", "Vector"); }
            // SMS uses arithmetic RGB mean, while the color-to-float SVM
            // conversion is luminance weighted. The vector conversion is mean.
            if (type == Type::floating || type == Type::normal) { return cast(cast(value, Type::vector), type); }
        }
        if (value.type == Type::vector) {
            if (type == Type::floating) { return one(nt::vector_to_scalar, "Vector", "Value"); }
            if (type == Type::color) { return one(nt::vector_to_color, "Vector", "Color"); }
            if (type == Type::normal) { return one(nt::vector_to_normal, "Vector", "Normal"); }
        }
        if (value.type == Type::floating) {
            if (type == Type::color) { return one(nt::scalar_to_color, "Value", "Color"); }
            if (type == Type::vector) { return cast(cast(value, Type::color), type); }
        }
        if (value.type == Type::normal && type == Type::color) {
            return cast(cast(value, Type::vector), type);
        }
        if (value.type == Type::normal && type == Type::vector) {
            return one(nt::normal_to_vector, "Normal", "Vector");
        }
        job.r.fail("incompatible shader connection " + material);
    }

    Value read(const Node &n, std::string_view key, Value fallback) {
        if (auto link = n.inputs.find(key); link != n.inputs.end()) {
            if (link->second.output != "out") {
                job.warn("non-default output unsupported " + link->second.output, material);
                return fallback;
            }
            return cast(translate(link->second.node), fallback.type);
        }
        auto it = n.parameters.find(key);
        if (it == n.parameters.end()) { return fallback; }
        const auto &v = it->second;
        if (auto *x = std::get_if<Vec4f>(&v)) { return cast(Vec3f{x->x,x->y,x->z}, fallback.type); }
        if (auto *x = std::get_if<float>(&v)) { return cast(*x, fallback.type); }
        if (auto *x = std::get_if<std::int32_t>(&v)) { return cast(static_cast<float>(*x), fallback.type); }
        job.r.fail("non-numeric socket " + std::string{key});
    }

    Value scale(Value a, float x) {
        if (x == 1.f) { return a; }
        if (const auto *v = std::get_if<Literal>(&a.data)) {
            if (const auto *b = std::get_if<float>(&v->value)) { return *b * x; }
            if (const auto *b = std::get_if<Vec3f>(&v->value)) { return Vec3f{b->x*x,b->y*x,b->z*x}; }
        }
        if (a.type == Type::color) { return blend(a, gray(x), 1.f, "MULTIPLY"); }
        const auto mul = shader.add_node(nt::multiply_float);
        set(mul, "A", a);
        set(mul, "B", x);
        return {Type::floating, mul, "Value"};
    }

    Value blend(Value a, Value b, Value factor = 1.f, const std::string &mode = "MIX") {
        if (factor.is(0.f)) { return a; }
        if (mode == "MIX" && factor.is(1.f)) { return b; }
        if ((mode == "ADD" || mode == "SUBTRACT") && b.is(0.f)) { return a; }
        if (mode == "MULTIPLY" && b.is(1.f)) { return a; }
        const auto id = shader.add_node(nt::mix_color);
        set(id, "Factor", factor);
        set(id, "A", a);
        set(id, "B", b);
        property(id, "BlendMode", Literal::string(mode));
        property(id, "ClampFactor", Literal::boolean(false));
        property(id, "ClampResult", Literal::boolean(false));
        return {Type::color, id, "Color"};
    }

    Value image(const Node &n, const std::string &name) {
        const auto pattern = param(n, "texture", std::string{});
        auto fallback = param(n, "fallback", Vec4f{.5f,.5f,.5f,1.f});
        fallback.w = 1.f;
        const auto id = job.image(pattern, fallback);
        if (!id) { return Vec3f{fallback.x, fallback.y, fallback.z}; }
        if (!uv) {
            const auto attr = shader.add_node(nt::uv_map);
            const auto vec = shader.add_node(nt::point_to_vector);
            set(vec, "Point", {Type::point, attr, "UV"});
            uv = OutputRef{vec, "Vector"};
        }
        if (n.inputs.contains("coord") || param(n, "u_offset", 0.f) || param(n, "v_offset", 0.f) ||
            param(n, "u_width", 1.f) != 1.f || param(n, "v_width", 1.f) != 1.f ||
            param(n, "frame_rotation", 0.f) || param(n, "center_rotation", 0.f) ||
            param(n, "stagger", 0) || param(n, "mirror_u", 0) || param(n, "mirror_v", 0) ||
            param(n, "tiling", Vec4f{1,1,1,1}) != Vec4f{1,1,1,1}) {
            job.warn("custom tex2d coordinate transform unsupported", name);
        }
        if (param(n, "wrap_u", std::string{"repeat"}) != "repeat" ||
            param(n, "wrap_v", std::string{"repeat"}) != "repeat") {
            job.warn("custom tex2d address mode unsupported", name);
        }
        const auto tex = shader.add_node(nt::image_texture, name);
        set(tex, "Vector", {Type::vector, uv->node, uv->socket});
        property(tex, "Image", Literal::unsigned_integer(id.value));
        const auto space = param(n, "space", std::string{});
        // Embedded .tx payloads are already in the source working space.
        const bool raw = pattern.find(".tx") != std::string::npos;
        const bool srgb = !raw && (space == "sRGB" || space == "srgb");
        if (!raw && !srgb && !space.empty() && space != "raw") {
            job.warn("tex2d color space used as raw " + space, name);
        }
        property(tex, "ColorSpace", Literal::string(srgb ? "sRGB" : "Non-Color"));
        property(tex, "UnassociateAlpha", Literal::boolean(false));
        property(tex, "Extension", Literal::string("REPEAT"));
        property(tex, "Interpolation", Literal::string("Linear"));
        property(tex, "Projection", Literal::string("FLAT"));
        Value color{Type::color, tex, "Color"};
        color = blend(color, read(n, "color_gain", gray(1)), 1.f, "MULTIPLY");
        return blend(color, read(n, "color_offset", gray(0)), 1.f, "ADD");
    }

    Value corrected(const Node &n) {
        auto original = read(n, "in", gray(1));
        if (param(n, "mode", std::string{"ai"}) != "ai") {
            job.warn("non-Arnold color correction mode unsupported", material);
            return original;
        }
        if (param(n, "invert", 3) == 1) {
            const auto id = shader.add_node(nt::invert_color);
            set(id, "Color", original);
            set(id, "Factor", 1.f);
            original = {Type::color, id, "Color"};
        }
        auto color = original;
        const float gamma = param(n, "gamma", 1.f);
        if (gamma != 1.f && gamma > 0.f) {
            const auto id = shader.add_node(nt::gamma_color);
            set(id, "Color", color);
            set(id, "Gamma", 1.f/gamma);
            color = {Type::color, id, "Color"};
        }
        auto hue = read(n, "hueShift", 0.f);
        auto saturation = read(n, "saturation", 1.f);
        if (!hue.is(0.f) || !saturation.is(1.f)) {
            const auto hsv = shader.add_node(nt::hue_saturation);
            const auto bias = shader.add_node(nt::add_float);
            set(bias, "A", hue);
            set(bias, "B", .5f);
            set(hsv, "Hue", {Type::floating, bias, "Value"});
            set(hsv, "Saturation", saturation);
            set(hsv, "Value", 1.f);
            set(hsv, "Factor", 1.f);
            set(hsv, "Color", color);
            color = {Type::color, hsv, "Color"};
        }
        const float contrast = param(n, "contrast", 1.f);
        const float pivot = param(n, "pivot", .18f);
        const float exposure = std::exp2(param(n, "exposure", 0.f));
        color = scale(color, contrast * exposure);
        color = blend(color, gray((1.f - contrast) * pivot * exposure), 1.f, "ADD");
        color = blend(color, read(n, "gain", gray(1)), 1.f, "MULTIPLY");
        color = blend(color, read(n, "add", gray(0)), 1.f, "ADD");
        return blend(original, color, read(n, "mask", 1.f));
    }

    Value math(const char *op, Value x, Value y) {
        auto id = shader.add_node(nt::math);
        property(id, "Operation", Literal::string(op));
        set(id, "A", x);
        set(id, "B", y);
        return {Type::floating, id, "Value"};
    }

    Value bias(Value x, float b) {
        if (b == .5f) { return x; }
        if (b <= 0.f) { return 0.f; }
        if (b >= 1.f) { return 1.f; }
        return math("DIVIDE", x, math("ADD", 1.f, scale(math("SUBTRACT", 1.f, x), 1.f/b - 2.f)));
    }

    Value gain(Value x, float b) {
        if (b == .5f) { return x; }
        auto folded = math("MINIMUM", x, math("SUBTRACT", 1.f, x));
        auto lo = scale(bias(scale(folded, 2.f), b), .5f);
        const auto id = shader.add_node(nt::mix_float);
        set(id, "A", lo);
        set(id, "B", math("SUBTRACT", 1.f, lo));
        set(id, "Factor", math("GREATER_THAN", x, .5f));
        return {Type::floating, id, "Value"};
    }

    Value remap(const Node &n) {
        const auto x = read(n, "in", gray(1));
        const auto low = param(n, "input_min", 0.f), hi = param(n, "input_max", 1.f);
        const auto a = param(n, "output_min", 0.f), b = param(n, "output_max", 1.f);
        const auto contrast = param(n, "contrast", 1.f), pivot = param(n, "pivot", .5f);
        const auto range = std::abs(hi - low) < 1.e-8f ? 1.f : hi - low;
        const auto bg = param(n, "bias", .5f), gg = param(n, "gain", .5f);
        const bool smooth = param(n, "smoothstep", 0) != 0;
        const bool clamp = param(n, "doclamp", 0) != 0;
        const auto gamma = param(n, "gamma", Vec4f{1,1,1,1});
        if (gamma.x != 1 || gamma.y != 1 || gamma.z != 1) { job.warn("range gamma unsupported", material); }
        if (!smooth && !clamp && bg == .5f && gg == .5f) {
            const float m = (b - a) * contrast / range;
            const float c = (a - pivot) * contrast + pivot - low * m;
            return blend(scale(x, m), gray(c), 1.f, "ADD");
        }
        const auto sep = shader.add_node(nt::separate_color);
        set(sep, "Color", x);
        const auto comb = shader.add_node(nt::combine_color);
        for (auto channel : {"R", "G", "B"}) {
            const auto id = shader.add_node(nt::map_range);
            set(id, "Value", {Type::floating, sep, channel});
            set(id, "FromMin", low);
            set(id, "FromMax", low + range);
            set(id, "ToMin", 0.f);
            set(id, "ToMax", 1.f);
            property(id, "Clamp", Literal::boolean(smooth));
            property(id, "Interpolation", Literal::string(smooth ? "SMOOTHSTEP" : "LINEAR"));
            auto v = gain(bias({Type::floating, id, "Result"}, bg), 1.f - gg);
            v = math("ADD", scale(v, (b-a)*contrast), (a-pivot)*contrast+pivot);
            if (clamp) { v = math("MAXIMUM", std::min(a,b), math("MINIMUM", std::max(a,b), v)); }
            set(comb, channel, v);
        }
        return {Type::color, comb, "Color"};
    }

    Value composite(const Node &n) {
        Value out{gray(0)};
        Value prev{0.f};
        for (unsigned i = 0; i < 8; ++i) {
            const auto index = std::to_string(i);
            const auto key = "layer_" + index;
            if (!param(n, "enable_" + index, 1) || !n.inputs.contains(key)) { continue; }
            auto a = read(n, key, gray(0));
            const auto opacity = read(n, "opacity_" + index, 1.f);
            switch (param(n, "mode_" + index, 0)) {
                case 1: out = blend(out, a, scale(opacity, .5f)); break;
                case 2: out = blend(out, a, opacity, "ADD"); break;
                case 5: out = blend(out, a, opacity, "MULTIPLY"); break;
                case 8: out = blend(out, a, opacity, "SCREEN"); break;
                case 14: out = blend(out, blend(a, out, 1.f, "OVERLAY"), opacity); break;
                case 25: out = blend(out, a, opacity); break;
                default:
                    if (prev.is(0.f)) { out = blend(out, a, opacity, "ADD"); }
                    else if (!prev.is(1.f)) { out = blend(out, a, math("MULTIPLY", opacity,
                                                                     math("SUBTRACT", 1.f, prev)), "ADD"); }
                    break;
            }
            prev = opacity;
        }
        return out;
    }

    Value unit_weight(Value v) {
        if (const auto *lit = std::get_if<Literal>(&v.data)) {
            return std::clamp(std::get<float>(lit->value), 0.f, 1.f);
        }
        return math("MINIMUM", 1.f, math("MAXIMUM", 0.f, v));
    }

    // The SMS interface tint is applied at each crossing. Principled takes
    // the square root of BaseColor for a solid interface, but uses it directly
    // for a thin sheet. A medium with a finite absorption depth is separate.
    Value interface_color(const Node &n) {
        const auto color = read(n, "transmission_color", gray(1));
        const bool medium = param(n, "transmission_depth", 0.f) > 0.f ||
                            n.inputs.contains("transmission_depth");
        if (medium || param(n, "extra_roughness", 0.f) || n.inputs.contains("extra_roughness")) {
            job.warn("transmission depth or extra roughness unsupported", material);
        }
        if (medium || param(n, "thin_walled", 0)) { return color; }
        if (const auto *lit = std::get_if<Literal>(&color.data)) {
            const auto c = std::get<Vec3f>(lit->value);
            const auto sq = [](float x) { x = std::clamp(x, 0.f, 1.f); return x * x; };
            return Vec3f{sq(c.x), sq(c.y), sq(c.z)};
        }
        const auto bounded = shader.add_node(nt::mix_color);
        set(bounded, "A", gray(0.f));
        set(bounded, "B", color);
        set(bounded, "Factor", 1.f);
        property(bounded, "BlendMode", Literal::string("MIX"));
        property(bounded, "ClampResult", Literal::boolean(true));
        const Value rgb{Type::color, bounded, "Color"};
        return blend(rgb, rgb, 1.f, "MULTIPLY");
    }

    Value surface(const Node &n, const std::string &name) {
        const auto t = read(n, "transmission", 0.f);
        const auto m = read(n, "metalness", 0.f);
        if (t.is(0.f) || m.is(1.f)) { return principled(n, name, m); }

        // Standard Surface keeps the diffuse/conductor color independent of
        // transmission. Sharing one interpolated color paints the opaque
        // fraction with glass tint. Preserve m, (1-m)*t and (1-m)*(1-t)
        // using two standard closures with the same interface and layer inputs.
        const auto metal = unit_weight(m);
        auto glass_weight = unit_weight(t);
        auto opaque_metal = metal;
        if (!metal.is(0.f)) {
            glass_weight = math("MULTIPLY", math("SUBTRACT", 1.f, metal), glass_weight);
            opaque_metal = math("DIVIDE", metal, math("SUBTRACT", 1.f, glass_weight));
        }
        if (glass_weight.is(0.f)) { return principled(n, name, metal); }
        const auto glass = principled(n, name + ".transmission", 0.f, interface_color(n));
        if (glass_weight.is(1.f)) { return glass; }
        const auto opaque = principled(n, name, opaque_metal);
        const auto id = shader.add_node(nt::mix_closure);
        set(id, "A", opaque);
        set(id, "B", glass);
        set(id, "Factor", glass_weight);
        return {Type::closure, id, "Closure"};
    }

    Value principled(const Node &n, const std::string &name, Value metal,
                     std::optional<Value> glass = {}) {
        const auto id = shader.add_node(nt::principled_bsdf, name);
        const auto scalar = [&](const char *key, const char *socket, float fallback = 0.f) {
            set(id, socket, read(n, key, fallback));
        };
        const auto tint = [&](const char *key, const char *socket) {
            set(id, socket, read(n, key, gray(1)));
        };
        if (glass) {
            set(id, "BaseColor", *glass);
            set(id, "TransmissionWeight", 1.f);
        } else {
            auto base = scale(read(n, "base_color", gray(1)), param(n, "base", 1.f));
            auto subsurface = read(n, "subsurface", 0.f);
            if (!subsurface.is(0.f)) {
                // Both lobes share a single color in the Cycles Principled BSDF.
                job.warn("subsurface and diffuse colors combined for Principled", material);
                base = blend(base, read(n, "subsurface_color", gray(1)), subsurface);
                set(id, "SubsurfaceWeight", subsurface);
                set(id, "SubsurfaceRadius", cast(read(n, "subsurface_radius", gray(1)), Type::vector));
                set(id, "SubsurfaceScale", scale(read(n, "subsurface_scale", 1.f), job.options.meters_per_unit));
                scalar("subsurface_anisotropy", "SubsurfaceAnisotropy");
            }
            set(id, "BaseColor", base);
        }
        set(id, "Metallic", metal);
        scalar("specular_roughness", "Roughness", .2f);
        scalar("specular_IOR", "IOR", 1.5f);
        scalar("diffuse_roughness", "DiffuseRoughness");
        set(id, "SpecularIORLevel", scale(read(n, "specular", 1.f), .5f));
        tint("specular_color", "SpecularTint");
        scalar("specular_anisotropy", "Anisotropic");
        scalar("specular_rotation", "AnisotropicRotation");
        scalar("coat", "CoatWeight");
        scalar("coat_roughness", "CoatRoughness", .1f);
        scalar("coat_IOR", "CoatIOR", 1.5f);
        tint("coat_color", "CoatTint");
        scalar("sheen", "SheenWeight");
        scalar("sheen_roughness", "SheenRoughness", .3f);
        tint("sheen_color", "SheenTint");
        scalar("thin_film_thickness", "ThinFilmThickness");
        scalar("thin_film_IOR", "ThinFilmIOR", 1.5f);
        scalar("emission", "EmissionStrength");
        tint("emission_color", "EmissionColor");
        set(id, "ThinWall", Literal::boolean(param(n, "thin_walled", 0) != 0));
        scalar("opacity", "Alpha", 1.f);
        if (n.inputs.contains("normal")) { set(id, "Normal", read(n, "normal", Literal::normal({}))); }
        if (n.inputs.contains("coat_normal")) { set(id, "CoatNormal", read(n, "coat_normal", Literal::normal({}))); }
        if (param(n, "dispersion", 0.f) || param(n, "coat_anisotropy", 0.f)) {
            job.warn("dispersion or anisotropic coat unsupported", material);
        }
        return {Type::closure, id, "Closure"};
    }

    Value hair(const Node &n, const std::string &name) {
        const auto id = shader.add_node(nt::principled_hair_bsdf, name);
        property(id, "Parametrization", Literal::string("STANDARD_HAIR"));
        const auto diffuse = read(n, "diffuse_weight", 0.f);
        const auto color = read(n, "base_color", gray(1));
        set(id, "Color", blend(color, gray(0), diffuse));
        set(id, "Melanin", read(n, "melanin", 0.f));
        set(id, "MelaninRedness", read(n, "pheomelanin", 0.f));
        set(id, "RandomColor", read(n, "melanin_randomness", 0.f));
        set(id, "ReflectionTint", read(n, "specularTint", gray(1)));
        set(id, "TransmissionTint", read(n, "transmissionTint", gray(1)));
        set(id, "SecondaryReflectionTint", read(n, "specular2Tint", gray(1)));
        const auto rough = read(n, "roughness_x", .3f);
        set(id, "Roughness", rough);
        set(id, "RadialRoughness", param(n, "roughness_aniso", 0) ? read(n, "roughness_y", .3f) : rough);
        set(id, "IOR", read(n, "ior", 1.55f));
        // Chiang stores -Offset. Standard Hair uses positive scale tilt.
        set(id, "Offset", scale(read(n, "shift", 0.f), -std::numbers::pi_v<float>/180.f));
        Value result{Type::closure, id, "Closure"};
        if (!diffuse.is(0.f)) {
            job.warn("fiber diffuse angular distribution uses Lambertian", material);
            const auto base = shader.add_node(nt::diffuse_bsdf);
            set(base, "Color", read(n, "diffuse_color", gray(1)));
            const auto mix = shader.add_node(nt::mix_closure);
            set(mix, "A", result);
            set(mix, "B", {Type::closure, base, "Closure"});
            set(mix, "Factor", diffuse);
            result = {Type::closure, mix, "Closure"};
        }
        const auto opacity = read(n, "opacity", gray(1));
        if (!opacity.is(1.f)) {
            const auto transparent = shader.add_node(nt::transparent_bsdf);
            set(transparent, "Color", gray(1));
            const auto mix = shader.add_node(nt::mix_closure);
            set(mix, "A", {Type::closure, transparent, "Closure"});
            set(mix, "B", result);
            set(mix, "Factor", cast(opacity, Type::floating));
            result = {Type::closure, mix, "Closure"};
        }
        return result;
    }

    Value layers(const Node &n) {
        const auto mode = param(n, "mode", 0);
        if (mode != 0) { job.warn("non-residual surface mixture unsupported", material); }
        std::vector<std::pair<Value, Value>> layers;
        for (unsigned i = 0; i < 8; ++i) {
            const auto index = std::to_string(i);
            const auto link = n.inputs.find("layer_" + index);
            if (!param(n, "enable_" + index, 1) || link == n.inputs.end()) { continue; }
            auto layer = translate(link->second.node);
            // Source layer sockets may contain color links. Only BSDFs take
            // part in surface selection and coverage in the original reader.
            if (layer.type != Type::closure) {
                job.warn("non-BSDF layer excluded from surface selection", material);
                continue;
            }
            layers.emplace_back(layer, read(n, "weight_" + index, 1.f));
        }
        if (layers.empty()) { job.r.fail("surface mix without active inputs " + material); }
        // A high layer consumes its absolute weight first. Express each lower
        // layer as a fraction of the remaining coverage for Cycles Mix Closure.
        Value remaining{1.f};
        for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
            auto &weight = it->second;
            if (weight.is(1.f)) { break; }
            if (weight.is(0.f)) { continue; }
            if (remaining.is(1.f)) {
                remaining = math("MAXIMUM", 0.f, math("SUBTRACT", 1.f, weight));
            } else {
                auto absolute = math("MAXIMUM", 0.f, weight);
                weight = math("DIVIDE", absolute, remaining);
                remaining = math("MAXIMUM", 0.f, math("SUBTRACT", remaining, absolute));
            }
        }
        std::optional<Value> current;
        for (auto &[layer, weight] : layers) {
            if (weight.is(1.f)) { current = layer; continue; }
            if (!current) {
                const auto transparent = shader.add_node(nt::transparent_bsdf);
                set(transparent, "Color", gray(1));
                current = Value{Type::closure, transparent, "Closure"};
            }
            if (weight.is(0.f)) { continue; }
            const auto id = shader.add_node(nt::mix_closure);
            set(id, "A", *current);
            set(id, "B", layer);
            set(id, "Factor", weight);
            current = Value{Type::closure, id, "Closure"};
        }
        return *current;
    }

    Value evaluate(const Node &n, const std::string &name) {
        const auto &type = n.type;
        if (type == "standard_surface") { return surface(n, name); }
        if (type == "hair") { return hair(n, name); }
        if (type == "mix_surface") { return layers(n); }
        if (type == "tex2d") { return image(n, name); }
        if (type == "color_correct") { return corrected(n); }
        if (type == "remap") { return remap(n); }
        if (type == "composite_value") { return composite(n); }
        if (type == "normal_map") {
            const auto id = shader.add_node(nt::normal_map, name);
            auto color = read(n, "normal", Vec3f{.5f,.5f,1});
            if (!param(n, "color_to_signed", 1)) { color = blend(scale(color, .5f), gray(.5f), 1.f, "ADD"); }
            set(id, "Color", color);
            set(id, "Strength", read(n, "intensity", 1.f));
            return {Type::normal, id, "Normal"};
        }
        if (type == "surface_switch" || type == "switch_rgba") {
            int index = param(n, "index", 0);
            if (auto it = n.inputs.find("index"); it != n.inputs.end()) {
                auto choice = cast(translate(it->second.node), Type::floating);
                if (auto v = std::get_if<Literal>(&choice.data)) {
                    const float f = std::get<float>(v->value);
                    if (!(f >= 0.f && f < 65536.f)) { job.r.fail("switch index out of range"); }
                    index = static_cast<int>(f);
                } else { job.warn("dynamic switch uses authored index", name); }
            }
            const auto socket = (type == "surface_switch" ? "input_" : "color_") + std::to_string(index);
            if (type == "switch_rgba") { return read(n, socket, gray(0)); }
            const auto entry = n.inputs.find(socket);
            if (entry == n.inputs.end()) { job.r.fail("unbound surface switch " + name + "." + socket); }
            return translate(entry->second.node);
        }
        if (type == "arithmetic") {
            const auto op = param(n, "mode", 0);
            auto x = scale(read(n, "X", gray(1)), param(n, "x_amount", 1.f));
            auto y = scale(read(n, "Y", gray(1)), param(n, "y_amount", 1.f));
            if (op == 0) { return blend(x, y, 1.f, "ADD"); }
            if (op == 1) { return blend(x, y, 1.f, "SUBTRACT"); }
            if (op == 2) { return blend(x, y, .5f); }
            if (op == 3) { return blend(x, y, 1.f, "MULTIPLY"); }
            job.warn("unsupported arithmetic mode " + std::to_string(op), material);
            return x;
        }
        if (type == "primvar_read") {
            const auto key = param(n, "name", std::string{});
            job.warn("primvar read uses authored default " + key, material);
            if (param(n, "mode", 0) == 1) { return static_cast<float>(param(n, "default_int", 0)); }
            return read(n, "default", gray(0));
        }
        if (type == "constant_value" || type == "uv_injection") { return read(n, "in", gray(1)); }
        if (type == "mix_value") {
            return blend(read(n, "X", gray(0)), read(n, "Y", gray(1)), read(n, "alpha", 0.f));
        }
        if (type == "fall_off") {
            const auto lw = shader.add_node(nt::layer_weight);
            set(lw, "Blend", .5f);
            Value f{Type::floating, lw, "Facing"};
            if (param(n, "mode", 0) == 1) {
                if (param(n, "linear", 0)) { job.warn("angular falloff unsupported", material); }
                f = math("SUBTRACT", 1.f, f);
                f = bias(gain(f, param(n, "gain", .5f)), param(n, "bias", .5f));
                if (param(n, "invert", 0)) { f = math("SUBTRACT", 1.f, f); }
                return cast(f, Type::color);
            }
            if (param(n, "invert", 0)) { f = math("SUBTRACT", 1.f, f); }
            return blend(read(n, "X", gray(0)), read(n, "Y", gray(1)), f);
        }
        if (type == "clamp") {
            auto x = read(n, "val", gray(0));
            if (read(n, "low", gray(0)).is(0.f) && read(n, "high", gray(1)).is(1.f)) {
                auto id = shader.add_node(nt::mix_color);
                set(id, "Factor", 1.f);
                set(id, "A", gray(0));
                set(id, "B", x);
                property(id, "ClampResult", Literal::boolean(true));
                return {Type::color, id, "Color"};
            }
        }
        if (type == "random_color") {
            job.warn("per-instance random color variation unsupported", material);
            return read(n, "input", gray(1));
        }
        if (type == "arnold_noise") {
            job.warn("Arnold noise unsupported, using authored color1", material);
            return read(n, "color1", gray(0));
        }
        if (type == "shader_globals") {
            job.warn("light-dependent shader globals unavailable, returned zero", material);
            return 0.f;
        }
        job.r.fail("unsupported node type " + type + " " + material);
    }

    Value translate(const std::string &name) {
        if (auto it = cache.find(name); it != cache.end()) { return it->second; }
        const auto it = source.nodes.find(name);
        if (it == source.nodes.end()) { job.r.fail("missing linked node " + name); }
        if (visiting.size() > 128u || !visiting.insert(name).second) {
            job.r.fail("cyclic or excessively deep material graph " + material);
        }
        auto value = evaluate(it->second, name);
        visiting.erase(name);
        cache.emplace(name, value);
        return value;
    }

    void build() {
        auto value = translate(source.root);
        if (value.type != Type::closure) { job.r.fail("material root is not a surface " + material); }
        shader.set_root(ShaderDomain::surface, std::get<OutputRef>(value.data));
    }
};

} // namespace

void Import::build_materials() {
    const auto registry = compiler::make_core_node_registry();
    for (const auto &[name, id] : materials) {
        const auto source = graphs.find(name);
        if (source == graphs.end()) { r.fail("unresolved material " + name); }
        MaterialDesc desc;
        desc.name = name;
        Translator{*this, name, source->second, desc.shader}.build();
        const auto validation = validate_shader_graph(desc.shader, registry);
        if (!validation.ok()) {
            for (const auto &d : validation.diagnostics) {
                if (d.severity == DiagnosticSeverity::error) {
                    r.fail("invalid shader " + name + " " + d.message);
                }
            }
            r.fail("invalid shader " + name);
        }
        delta.emplace<UpsertMaterial>(id, std::move(desc));
    }
    if (dome) {
        const auto &light = dome->light;
        compiler::BackgroundMaterialParams env;
        env.name = light.name;
        env.color = light.color;
        env.strength = light.power;
        if (!dome->path.empty()) {
            if (auto id = image(dome->path, dome->fallback)) {
                env.environment_image = id;
                env.environment_is_srgb = false;
                env.environment_rotation_rad = dome_rotation(*this, *dome);
            } else {
                env.color = {dome->fallback.x, dome->fallback.y, dome->fallback.z};
            }
        }
        const auto world = MaterialId{materials.size() + 1u};
        const compiler::DirectMaterialBuilder builder;
        compiler::BackgroundMaterialParams dark;
        dark.name = light.name;
        dark.strength = 0.f;
        const bool camera = (light.visibility_mask & visibility_bit(RayVisibility::camera)) != 0;
        delta.emplace<UpsertMaterial>(world, camera ? builder.build_background(env)
                                                  : builder.build_dual_background(env, dark));
        delta.emplace<SetWorldShader>(world);
    }
    r.seek(stats.parsed_bytes);
}

} // namespace psycles::frontend_sms::detail
