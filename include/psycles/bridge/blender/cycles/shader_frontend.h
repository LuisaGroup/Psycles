#pragma once

#include <psycles/bridge/blender/cycles/shader_graph.h>
#include <psycles/compiler/graph/shader_frontend.h>

#include <string>

namespace psycles::adapter::blender {

class CyclesShaderFrontend final : public compiler::ShaderGraphFrontend {
private:
    CyclesNodeMappingRegistry _mappings;

public:
    CyclesShaderFrontend();
    explicit CyclesShaderFrontend(CyclesNodeMappingRegistry mappings);

    [[nodiscard]] std::string_view frontend_name() const noexcept override {
        return "cycles";
    }

    [[nodiscard]] std::string_view
    frontend_description() const noexcept override {
        return "Cycles/Blender normalized shader graph frontend";
    }

    [[nodiscard]] const CyclesNodeMappingRegistry &mappings() const noexcept {
        return _mappings;
    }

    [[nodiscard]] compiler::ShaderFrontendResult adapt(
        const CyclesNormalizedShaderGraph &source,
        std::string material_name = "CyclesMaterial") const;
};

}// namespace psycles::adapter::blender
