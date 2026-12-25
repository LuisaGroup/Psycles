#include <psycles/compiler/graph/surfaces/dielectric.h>

#include <psycles/compiler/graph/core_nodes.h>

#include <algorithm>
#include <cmath>
#include <optional>

namespace psycles::compiler::surfaces {

using graph::ScalarSocket;
using graph::convert_output;
using scene::NodeId;
using scene::OutputRef;
using scene::SocketType;
using scene::SocketValue;

namespace {

void base_attenuation(
    graph::ValueBuilder &ops, const CoatedDielectric &params, NodeId pbr, ScalarSocket amount,
    ScalarSocket internal_ratio, ScalarSocket specular_weight, ScalarSocket diffuse_fraction,
    ScalarSocket metal, ScalarSocket opaque_fraction) {
    if (amount.is(0.f) || internal_ratio.is(0.f)) return;
    auto &graph = ops.graph;
    const auto name = params.label + "_coat_base";
    constexpr Vec3f white{1.f, 1.f, 1.f};
    const auto mix = [&](std::optional<OutputRef> a, OutputRef b, ScalarSocket factor) {
        if (factor.is(1.f)) return b;
        const auto m = graph.add_node(node_type::mix_color, ops.unique_name(name));
        if (a) static_cast<void>(graph.connect(*a, m, "A"));
        else static_cast<void>(graph.set_input(m, "A", SocketValue::color(white)));
        static_cast<void>(graph.connect(b, m, "B"));
        ops.bind_scalar(m, "Factor", factor);
        return OutputRef{.node = m, .socket = "Color"};
    };
    const auto as_vector = [&](OutputRef ref) {
        return convert_output(graph, {ref, SocketType::color}, SocketType::vector,
                              ops.unique_name(name)).ref;
    };
    const auto as_color = [&](OutputRef ref) {
        return convert_output(graph, {ref, SocketType::vector}, SocketType::color,
                              ops.unique_name(name)).ref;
    };
    const auto scale = [&](OutputRef ref, ScalarSocket x) {
        return ops.vector_math(name, "SCALE", ref, {}, std::nullopt, {},
                               std::nullopt, {}, x.link, x.value);
    };
    const auto base = params.base_color();
    const auto sss = params.subsurface();
    const auto base_weight = params.base_weight();
    const auto weighted = base_weight.is(1.f) ? base
        : as_color(scale(as_vector(base), base_weight));
    auto energy = weighted;
    if (!metal.is(1.f)) {
        energy = mix(std::nullopt, weighted, diffuse_fraction);
        if (!sss.is(0.f)) {
            const auto scatter = params.subsurface_color();
            energy = mix(energy, scatter, sss);
        }
        // Transmission already has its own interface tint or absorbing
        // medium. A clear sheet must pass a white furnace test even if
        // the unused diffuse color is black.
        energy = mix(std::nullopt, energy, opaque_fraction);
    }
    if (!metal.is(0.f)) {
        const auto conductor = specular_weight.is(1.f) ? weighted
            : as_color(scale(as_vector(weighted), specular_weight));
        energy = mix(energy, conductor, metal);
    }
    // (1-K)/(1-K*E) = 1/(1 + K/(1-K)*(1-E)). Bound the energy estimate
    // to avoid a pole from out-of-gamut inputs, preserving the actual colors.
    auto loss = ops.vector_math(name, "SUBTRACT", std::nullopt, white, as_vector(energy), {});
    loss = ops.vector_math(name, "MAXIMUM", loss, {}, std::nullopt, {});
    loss = ops.vector_math(name, "MINIMUM", loss, {}, std::nullopt, white);
    const auto denom = ops.vector_math(name, "ADD", scale(loss, internal_ratio), {},
                                       std::nullopt, white);
    const auto delta = ops.vector_math(name, "DIVIDE", std::nullopt, white, denom, {});
    static_cast<void>(graph.connect(mix(std::nullopt, as_color(delta), amount),
                                    pbr, "CoatBaseAttenuation"));
}

} // namespace

void bind_dielectric(graph::ValueBuilder &ops, NodeId pbr, const CoatedDielectric &params) {
    using S = ScalarSocket;
    const auto op = [&](const char *name, S a, S b, float folded) -> S {
        if (!a.link && !b.link) return {folded};
        return {0.f, ops.math(params.label + "_layer", name, a.link, a.value, b.link, b.value)};
    };
    const auto mul = [&](S a, S b) {
        if (a.is(0.f) || b.is(0.f)) return S{};
        if (a.is(1.f)) return b;
        if (b.is(1.f)) return a;
        return op("MULTIPLY", a, b, a.value * b.value);
    };
    const auto add = [&](S a, S b) { return op("ADD", a, b, a.value + b.value); };
    const auto sub = [&](S a, S b) { return op("SUBTRACT", a, b, a.value - b.value); };
    const auto div = [&](S a, S b) { return op("DIVIDE", a, b, b.value != 0.f ? a.value / b.value : 0.f); };
    const auto hi = [&](S a, S b) { return op("MAXIMUM", a, b, std::max(a.value, b.value)); };
    const auto lo = [&](S a, S b) { return op("MINIMUM", a, b, std::min(a.value, b.value)); };
    const auto power = [&](S a, float e) { return op("POWER", a, {e}, std::pow(a.value, e)); };
    const auto blend = [&](S a, S b, S t) {
        if (t.is(0.f)) return a;
        if (t.is(1.f)) return b;
        return add(a, mul(t, sub(b, a)));
    };
    const S one{1.f};
    S eta = hi(params.ior(), {1e-5f});
    S rough = params.roughness();
    const S coat = params.coat();
    const S eta_c = hi(params.coat_ior(), {1e-5f});
    const S rough_c = params.coat_roughness();
    ops.bind_scalar(pbr, "CoatWeight", coat);
    ops.bind_scalar(pbr, "CoatIOR", eta_c);
    ops.bind_scalar(pbr, "CoatRoughness", rough_c);
    if (!coat.is(0.f)) {
        const bool window = params.thin_walled && !params.transmission().is(0.f);
        // Keep the direction of the interface ratio for thin transmission.
        // The BSDF needs both this ratio and the IOR relative to air.
        eta = window ? div(eta, blend(one, eta_c, coat))
                     : blend(eta, hi(div(eta, eta_c), div(eta_c, eta)), coat);
        if (!rough_c.is(0.f) && !eta_c.is(1.f)) {
            // Under the coat, rays cross a refracting boundary. Follow the
            // Adobe OpenPBR BSDF's IOR-dependent broadening estimate.
            // At matched indices even a rough interface cannot deflect rays.
            const S spread = sub(one, lo(eta_c, div(one, eta_c)));
            const S sum = add(power(rough, 4.f), mul(spread, power(rough_c, 4.f)));
            rough = blend(rough, power(lo(one, sum), .25f), coat);
        }
    }
    const S weight = params.specular();
    if (!weight.is(1.f)) {
        const S root = div(sub(eta, one), add(eta, one));
        const S eps = mul(root, power(hi(weight, {}), .5f));
        const float limit = std::sqrt(.99999f);
        const S safe = lo({limit}, hi({-limit}, eps));
        eta = div(add(one, safe), sub(one, safe));
    }
    if (!coat.is(0.f)) {
        const S dark = params.darkening();
        const S c = hi(eta_c, one);
        const S metal = params.metallic();
        const S trans = params.transmission();
        if (!dark.is(0.f) && !c.is(1.f) && !(metal.is(0.f) && trans.is(1.f))) {
            // OpenPBR 1.1 coat, normal-incidence estimate. Interpolate from
            // K_s = F_c to K_r = 1-(1-F_c)/c^2 with the base roughness.
            // Use the modulated base IOR so specular_weight is counted once.
            const auto square = [&](S a) { return mul(a, a); };
            const S f0 = square(div(sub(eta, one), add(eta, one)));
            const S r = blend(one, rough, blend(f0, one, metal));
            const S escape = blend(one, div(one, square(c)), lo(one, hi(r, {})));
            const S inv_transmittance = div(square(add(c, one)), mul({4.f}, c));
            const S ratio = hi(sub(div(inv_transmittance, escape), one), {});
            base_attenuation(ops, params, pbr, mul(coat, dark), ratio,
                             weight, sub(one, f0), metal, sub(one, trans));
        }
    }
    ops.bind_scalar(pbr, "IOR", eta);
    ops.bind_scalar(pbr, "SpecularIORLevel", {.5f});
    ops.bind_scalar(pbr, "Roughness", rough);
}

} // namespace psycles::compiler::surfaces
