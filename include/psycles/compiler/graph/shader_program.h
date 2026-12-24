#pragma once

#include <memory>
#include <utility>
#include <vector>

#include <psycles/scene/shader_graph.h>

namespace psycles::compiler {

class ShaderProgram {

private:
    scene::ShaderGraph _graph;
    scene::GraphAnalysis _analysis;

public:
    ShaderProgram(scene::ShaderGraph graph, scene::GraphAnalysis analysis) noexcept
        : _graph{std::move(graph)}, _analysis{std::move(analysis)} {}

    [[nodiscard]] const scene::ShaderGraph &graph() const noexcept { return _graph; }
    [[nodiscard]] const scene::GraphAnalysis &analysis() const noexcept { return _analysis; }
};

struct ShaderCompilation {
    std::shared_ptr<const ShaderProgram> program;
    std::vector<scene::GraphDiagnostic> diagnostics;

    [[nodiscard]] bool ok() const noexcept { return program != nullptr; }
};

class ShaderCompiler {

private:
    scene::NodeRegistry _registry;

public:
    explicit ShaderCompiler(scene::NodeRegistry registry) noexcept
        : _registry{std::move(registry)} {}

    [[nodiscard]] const scene::NodeRegistry &registry() const noexcept {
        return _registry;
    }

    [[nodiscard]] ShaderCompilation compile(const scene::ShaderGraph &graph) const;
};

}// namespace psycles::compiler
