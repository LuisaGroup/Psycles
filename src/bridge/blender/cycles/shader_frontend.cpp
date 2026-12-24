#include <psycles/bridge/blender/cycles/shader_frontend.h>

#include <utility>

namespace psycles::adapter::blender {

CyclesShaderFrontend::CyclesShaderFrontend()
    : _mappings{make_core_cycles_node_mappings()} {}

CyclesShaderFrontend::CyclesShaderFrontend(CyclesNodeMappingRegistry mappings)
    : _mappings{std::move(mappings)} {}

compiler::ShaderFrontendResult CyclesShaderFrontend::adapt(
    const CyclesNormalizedShaderGraph &source,
    std::string material_name) const {
    compiler::ShaderFrontendResult out;
    auto adapted = adapt_cycles_shader_graph(source, _mappings);
    if (!adapted.ok()) {
        out.diagnostics.reserve(adapted.diagnostics.size());
        for (const auto &d : adapted.diagnostics) {
            out.diagnostics.push_back(compiler::ShaderFrontendDiagnostic{
                .message = d.message,
                .node_name =
                    d.node ? ("CyclesNode#" + std::to_string(*d.node)) : "",
                .input_name = d.socket});
        }
        return out;
    }
    contract::MaterialDesc mat{
        .name = std::move(material_name),
        .shader = std::move(*adapted.graph)};
    return compiler::validate_material_graph(std::move(mat));
}

}// namespace psycles::adapter::blender
