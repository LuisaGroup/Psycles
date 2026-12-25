// This consumer only links the normalized graph adapter, without a renderer or JSON reader.
#include <psycles/bridge/blender/cycles/shader_graph.h>

int main() {
    using namespace psycles::adapter::blender;
    const auto mappings = make_core_cycles_node_mappings();
    CyclesNormalizedShaderGraph source;
    if (!mappings.size() || !adapt_cycles_shader_graph(source, mappings).ok()) {
        return 1;
    }
    source.stage = CyclesGraphStage::svm_lowered;
    const auto invalid = adapt_cycles_shader_graph(source, mappings);
    return !invalid.ok() && invalid.diagnostics.size() == 1u &&
                   invalid.diagnostics.front().code ==
                       CyclesAdapterDiagnosticCode::graph_already_svm_lowered
               ? 0 : 2;
}
