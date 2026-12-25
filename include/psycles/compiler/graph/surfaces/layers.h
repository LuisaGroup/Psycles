#pragma once

#include <psycles/compiler/graph/values.h>

#include <vector>

namespace psycles::compiler::surfaces {

struct Layer {
    scene::OutputRef closure;
    graph::Signal weight;
};

// Layers run from bottom to top. Each weight consumes absolute coverage,
// and the remaining area is transparent.
[[nodiscard]] scene::OutputRef residual_layers(
    graph::ValueBuilder &ops, std::vector<Layer> layers);

} // namespace psycles::compiler::surfaces
