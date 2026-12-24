#include <psycles/compiler/graph/shader_frontend.h>

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/direct_material_builder.h>
#include <psycles/compiler/graph/shader_program.h>
#include <psycles/compiler/graph/usd_material_frontend.h>

#include <algorithm>
#include <utility>

namespace psycles::compiler {

ShaderFrontendResult validate_material_graph(contract::MaterialDesc material) {
    ShaderFrontendResult result;
    const ShaderCompiler compiler{make_core_node_registry()};
    const auto compiled = compiler.compile(material.shader);
    if (!compiled.ok()) {
        result.diagnostics.reserve(compiled.diagnostics.size());
        for (const auto &d : compiled.diagnostics) {
            result.diagnostics.push_back(ShaderFrontendDiagnostic{
                .message = d.message,
                .node_name = {},
                .input_name = d.socket});
        }
        return result;
    }
    result.material = std::move(material);
    return result;
}

bool ShaderFrontendRegistry::register_frontend(
    std::shared_ptr<const ShaderGraphFrontend> frontend) {
    if (!frontend || frontend->frontend_name().empty()) {
        return false;
    }
    const auto name = std::string{frontend->frontend_name()};
    const auto desc = std::string{frontend->frontend_description()};
    std::scoped_lock lock{_mutex};
    for (const auto &entry : _entries) {
        if (entry.info.name == name) {
            return false;
        }
    }
    _entries.push_back(Entry{
        .info = {.name = name, .description = desc},
        .frontend = std::move(frontend)});
    return true;
}

std::shared_ptr<const ShaderGraphFrontend> ShaderFrontendRegistry::find(
    std::string_view name) const {
    std::scoped_lock lock{_mutex};
    for (const auto &entry : _entries) {
        if (entry.info.name == name) {
            return entry.frontend;
        }
    }
    return nullptr;
}

std::vector<ShaderFrontendInfo> ShaderFrontendRegistry::list() const {
    std::scoped_lock lock{_mutex};
    std::vector<ShaderFrontendInfo> out;
    out.reserve(_entries.size());
    for (const auto &entry : _entries) {
        out.push_back(entry.info);
    }
    return out;
}

std::vector<std::string> ShaderFrontendRegistry::names() const {
    std::scoped_lock lock{_mutex};
    std::vector<std::string> out;
    out.reserve(_entries.size());
    for (const auto &entry : _entries) {
        out.push_back(entry.info.name);
    }
    return out;
}

ShaderFrontendRegistry &default_shader_frontend_registry() {
    static ShaderFrontendRegistry *const registry = []() {
        auto *reg = new ShaderFrontendRegistry{};
        static_cast<void>(
            reg->register_frontend(std::make_shared<DirectMaterialBuilder>()));
        static_cast<void>(
            reg->register_frontend(std::make_shared<UsdMaterialFrontend>()));
        return reg;
    }();
    return *registry;
}

}// namespace psycles::compiler
