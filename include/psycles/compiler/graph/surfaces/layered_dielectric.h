#pragma once

#include <psycles/compiler/graph/values.h>

#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace psycles::compiler::surfaces {

// An adapter may know a connected parameter's literal value. Keep it available
// for folding while allowing the original graph to supply the actual socket.
// A textured gain can be used as both a tint and a scalar in the energy sum.
struct WeightedTint {
    using Bind = std::function<void(scene::NodeId, std::string_view)>;

    std::string label{};
    std::optional<Vec3f> color{Vec3f{1.f, 1.f, 1.f}};
    std::optional<float> gain{1.f};
    // Bindings override literals on graph edges. When a literal is unknown
    // provide the corresponding binder and, for a varying gain, scalar_gain.
    Bind bind_color{};
    Bind bind_gain{};
    std::function<graph::ScalarSocket()> scalar_gain{};
};

struct LayeredDielectric {
    std::string label{};
    std::optional<scene::OutputRef> normal;
    bool reflection{};
    bool refraction{};
    bool thin_shadow{};
    bool two_sided{};
    bool specular_base{};
    WeightedTint transmission{.gain = 0.f};
    std::optional<WeightedTint> diffuse;
    std::optional<WeightedTint> back_diffuse;
    std::optional<WeightedTint> translucent;

    // Resolve linked inputs synchronously, only for active layers.
    WeightedTint::Bind bind_ior;
    WeightedTint::Bind bind_roughness;
    WeightedTint::Bind bind_reflection;
    std::function<void(scene::NodeId)> bind_base;
};

// A dielectric interface above a diffuse or coated base. Reflection keeps
// its full Fresnel response. Transmission and the base share the remainder.
[[nodiscard]] scene::OutputRef layered_dielectric(
    graph::ValueBuilder &ops, const LayeredDielectric &params);

} // namespace psycles::compiler::surfaces
