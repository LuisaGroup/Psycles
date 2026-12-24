#include <psycles/compiler/lowering/translator.h>

int main() {
    namespace svm = psycles::compiler::cycles_svm;
    using psycles::luisa_backend::cycles_svm::device_shader_error;
    svm::ShaderTableImage table;
    if (!device_shader_error(table).empty()) { return 1; }
#if defined(PSYCLES_WITH_LUISA_OSL)
    constexpr bool enabled = true;
#else
    constexpr bool enabled = false;
#endif
    table.node_types_used[svm::NODE_OSL_SCRIPT] = true;
    if (device_shader_error(table).empty() != enabled) { return 2; }
    table.node_types_used[svm::NODE_OSL_SCRIPT] = false;
    table.osl_scripts.emplace_back();
    if (device_shader_error(table).empty() != enabled) { return 3; }
    if (!enabled && device_shader_error(table).find("PSYCLES_ENABLE_OSL") == std::string_view::npos) {
        return 4;
    }
    return 0;
}
