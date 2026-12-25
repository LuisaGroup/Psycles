#include <psycles/bridge/registry.h>

#include <psycles/bridge/usd/graph/builder.h>
#include <psycles/compiler/graph/direct_builder.h>

#include <memory>

namespace psycles::adapter {

compiler::ShaderFrontendRegistry make_graph_registry() {
    return compiler::ShaderFrontendRegistry{
        std::make_shared<compiler::DirectMaterialBuilder>(),
        std::make_shared<usd::graph::MaterialBuilder>()};
}

} // namespace psycles::adapter
