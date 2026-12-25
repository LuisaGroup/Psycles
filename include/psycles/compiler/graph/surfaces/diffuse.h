#pragma once

#include <psycles/scene/shader_graph.h>

#include <string>

namespace psycles::compiler {

struct DiffuseMaterialParams {
    std::string name{"Diffuse"};
    Vec3f color{0.8f, 0.8f, 0.8f};
    float roughness{0.0f};
};

struct RandomWalkSssParams {
    std::string name{"RandomWalkSSS"};
    Vec3f color{0.85f, 0.55f, 0.45f};
    float scale{0.02f};
    Vec3f radius{1.0f, 0.35f, 0.2f};
    float ior{1.4f};
    float roughness{0.8f};
    float anisotropy{0.0f};
    bool principled{false};
};

namespace surfaces {

[[nodiscard]] scene::OutputRef diffuse(
    scene::ShaderGraph &graph, const DiffuseMaterialParams &params);

[[nodiscard]] scene::OutputRef random_walk(
    scene::ShaderGraph &graph, const RandomWalkSssParams &params);

} // namespace surfaces
} // namespace psycles::compiler
