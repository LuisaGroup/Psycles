#pragma once

#include <psycles/compiler/graph/values.h>

#include <functional>
#include <string>

namespace psycles::compiler::surfaces {

// Evaluating a linked input can append an entire texture network. Query
// only the active branches, synchronously, in dependency order.
struct CoatedDielectric {
    using Scalar = std::function<graph::ScalarSocket()>;
    using Color = std::function<scene::OutputRef()>;

    std::string label;
    bool thin_walled{};
    Scalar ior;
    Scalar roughness;
    Scalar coat;
    Scalar coat_ior;
    Scalar coat_roughness;
    Scalar specular;
    Scalar darkening;
    Scalar metallic;
    Scalar transmission;
    Scalar subsurface;
    Scalar base_weight;
    Color base_color;
    Color subsurface_color;
};

// The exterior coat changes the substrate's relative IOR, roughness
// and normal-incidence energy. Keep opacity and emission independent.
void bind_dielectric(graph::ValueBuilder &ops, scene::NodeId principled,
                     const CoatedDielectric &params);

} // namespace psycles::compiler::surfaces
