#include <psycles/compiler/graph/surfaces/layered_dielectric.h>

#include <psycles/compiler/graph/closures.h>
#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace psycles::compiler::surfaces {
namespace {

using graph::ScalarSocket;
using graph::ValueBuilder;
using scene::NodeId;
using scene::OutputRef;
using scene::SocketType;
using scene::SocketValue;

struct Partition {
    float scale{1.f};
    std::optional<OutputRef> refraction;
    std::optional<OutputRef> base;
};

Partition partition(ValueBuilder &ops, const LayeredDielectric &p) {
    Partition result;
    if (!(p.reflection || p.refraction) || !(p.diffuse || p.translucent)) return result;

    // Normalize positive gains as 1 / max(1, sum). Sum texture terms in
    // order, then add the folded constant to keep the same rounding.
    float constant{};
    std::array<OutputRef, 3> terms;
    std::size_t count{};
    const auto accumulate = [&](const WeightedTint &tint) {
        if (!tint.gain && !tint.scalar_gain) {
            throw std::invalid_argument{"A varying layer gain needs a scalar input"};
        }
        const auto weight = tint.gain ? ScalarSocket{*tint.gain} : tint.scalar_gain();
        if (weight.link) {
            terms[count++] = ops.math(tint.label + "_pos", "MAXIMUM", weight.link, 0.f, {}, 0.f);
        } else {
            constant += std::max(0.f, weight.value);
        }
    };
    if (p.refraction) accumulate(p.transmission);
    if (p.diffuse) accumulate(*p.diffuse);
    if (p.translucent) accumulate(*p.translucent);

    auto &g = ops.graph;
    const auto as_color = [&](OutputRef value, const std::string &name) {
        return graph::convert_output(g, {value, SocketType::floating}, SocketType::color, name).ref;
    };
    std::optional<OutputRef> inverse;
    if (!count) {
        result.scale = 1.f / std::max(1.f, constant);
    } else {
        auto sum = terms[0];
        for (std::size_t i = 1; i < count; ++i) {
            sum = ops.math(p.label + "_sg_add", "ADD", sum, 0.f, terms[i], 0.f);
        }
        if (constant > 0.f) {
            sum = ops.math(p.label + "_sg_cadd", "ADD", sum, 0.f, {}, constant);
        }
        const auto total = ops.math(p.label + "_sg_max", "MAXIMUM", sum, 0.f, {}, 1.f);
        inverse = ops.math(p.label + "_sg_inv", "DIVIDE", {}, 1.f, total, 0.f);
        if (p.refraction) result.refraction = as_color(*inverse, p.label + "_invs");
    }

    // Glass already accounts for (1 - F). Only the layers under it need
    // an explicit Fresnel gate with the same IOR and shading normal.
    const auto fresnel = g.add_node(node_type::fresnel, ops.unique_name(p.label + "_fres"));
    if (p.bind_ior) p.bind_ior(fresnel, "IOR");
    if (p.normal) {
        static_cast<void>(g.connect(*p.normal, fresnel, "Normal"));
        static_cast<void>(g.set_property(fresnel, "NormalLinked", SocketValue::boolean(true)));
    }
    auto base = ops.math(p.label + "_omf", "SUBTRACT", {}, 1.f, OutputRef{fresnel, "Factor"}, 0.f, true);
    if (inverse || std::abs(result.scale - 1.f) > 1.e-6f) {
        base = ops.math(p.label + "_uw_scale", "MULTIPLY", base, 0.f, inverse, result.scale);
    }
    result.base = as_color(base, p.label + "_uw");
    return result;
}

void bind_tint(ValueBuilder &ops, const WeightedTint &tint, NodeId target,
               std::string_view socket, const std::optional<OutputRef> &factor = {},
               float scale = 1.f) {
    auto &g = ops.graph;
    const auto color = [&](NodeId id, std::string_view input) {
        if (tint.bind_color) {
            tint.bind_color(id, input);
        } else if (tint.color) {
            static_cast<void>(g.set_input(id, std::string{input}, SocketValue::color(*tint.color)));
        } else {
            throw std::invalid_argument{"A varying layer color needs a color input"};
        }
    };
    const auto bind = [&](NodeId id, std::string_view input) {
        if (tint.gain == 1.f) {
            color(id, input);
            return;
        }
        const auto node = g.add_node(node_type::multiply_color, ops.unique_name(tint.label));
        color(node, "A");
        if (tint.bind_gain) {
            tint.bind_gain(node, "B");
        } else if (tint.gain) {
            const auto s = *tint.gain;
            static_cast<void>(g.set_input(node, "B", SocketValue::color({s, s, s})));
        } else {
            throw std::invalid_argument{"A varying layer gain needs a tint input"};
        }
        static_cast<void>(g.connect({node, "Color"}, id, std::string{input}));
    };
    if (!factor && std::abs(scale - 1.f) <= 1.e-6f) {
        bind(target, socket);
        return;
    }
    if (!factor && tint.color && tint.gain) {
        const auto c = *tint.color;
        const auto s = *tint.gain * scale;
        static_cast<void>(g.set_input(target, std::string{socket},
                                      SocketValue::color({c.x * s, c.y * s, c.z * s})));
        return;
    }
    const auto node = g.add_node(node_type::multiply_color, ops.unique_name(tint.label + "_part"));
    bind(node, "A");
    if (factor) static_cast<void>(g.connect(*factor, node, "B"));
    else static_cast<void>(g.set_input(node, "B", SocketValue::color({scale, scale, scale})));
    static_cast<void>(g.connect({node, "Color"}, target, std::string{socket}));
}

void bind_base_color(ValueBuilder &ops, const LayeredDielectric &p, NodeId base,
                     const std::optional<OutputRef> &weight) {
    auto &g = ops.graph;
    const auto socket = p.specular_base ? "BaseColor" : "Color";
    if (!p.diffuse) {
        static_cast<void>(g.set_input(base, socket, SocketValue::color({})));
    } else if (p.two_sided && !p.back_diffuse) {
        bind_tint(ops, *p.diffuse, base, socket, weight);
    } else {
        const auto geometry = g.add_node(node_type::geometry, ops.unique_name(p.label + "_side"));
        const auto side = g.add_node(node_type::mix_color, ops.unique_name(p.label + "_sides"));
        static_cast<void>(g.connect({geometry, "Backfacing"}, side, "Factor"));
        bind_tint(ops, *p.diffuse, side, "A", weight);
        if (p.back_diffuse) bind_tint(ops, *p.back_diffuse, side, "B", weight);
        static_cast<void>(g.connect({side, "Color"}, base, socket));
    }
}

} // namespace

scene::OutputRef layered_dielectric(ValueBuilder &ops, const LayeredDielectric &p) {
    auto &g = ops.graph;
    const auto weights = partition(ops, p);
    std::optional<OutputRef> result;
    const auto append = [&](NodeId id) {
        if (p.normal) static_cast<void>(g.connect(*p.normal, id, "Normal"));
        const OutputRef next{id, "Closure"};
        result = result ? graph::add(g, *result, next, ops.unique_name(p.label + "_sum")) : next;
    };
    if (p.reflection || p.refraction) {
        const auto glass = g.add_node(node_type::glass_bsdf, ops.unique_name(p.label + "_glass"));
        if (p.bind_roughness) p.bind_roughness(glass, "Roughness");
        if (p.bind_ior) p.bind_ior(glass, "IOR");
        if (p.bind_reflection) p.bind_reflection(glass, "ReflectionTint");
        bind_tint(ops, p.transmission, glass, "TransmissionTint", weights.refraction, weights.scale);
        append(glass);
    }
    if (p.diffuse || p.specular_base) {
        const auto base = g.add_node(p.specular_base ? node_type::principled_bsdf : node_type::diffuse_bsdf,
                                     ops.unique_name(p.label + "_base"));
        bind_base_color(ops, p, base, weights.base);
        if (p.bind_base) p.bind_base(base);
        append(base);
    }
    if (p.translucent) {
        const auto trans = g.add_node(node_type::translucent_bsdf, ops.unique_name(p.label + "_dtrans"));
        bind_tint(ops, *p.translucent, trans, "Color", weights.base);
        append(trans);
    }
    if (!result) {
        const auto black = g.add_node(node_type::diffuse_bsdf, ops.unique_name(p.label + "_black"));
        static_cast<void>(g.set_input(black, "Color", SocketValue::color({})));
        append(black);
    }
    if (p.refraction && p.thin_shadow) {
        const auto path = g.add_node(node_type::light_path, ops.unique_name(p.label + "_thin_lp"));
        const auto shadow = g.add_node(node_type::transparent_bsdf, ops.unique_name(p.label + "_thin_tr"));
        bind_tint(ops, p.transmission, shadow, "Color");
        return graph::mix(g, *result, {shadow, "Closure"}, {path, "IsShadowRay"},
                          ops.unique_name(p.label + "_thin_sh_mix"));
    }
    return *result;
}

} // namespace psycles::compiler::surfaces
