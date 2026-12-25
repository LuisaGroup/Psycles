#pragma once

#include <psycles/compiler/graph/emitter_builder.h>
#include <psycles/compiler/graph/surface_builder.h>
#include <psycles/compiler/graph/volume_builder.h>
#include <psycles/compiler/graph/shader_frontend.h>

#include <string_view>

namespace psycles::compiler {

// The registry exposes one typed entry point. Callers that need only one
// domain can include and use its stateless builder directly.
class DirectMaterialBuilder final : public ShaderGraphFrontend,
                                    public SurfaceBuilder,
                                    public VolumeBuilder,
                                    public EmitterBuilder {
public:
    [[nodiscard]] std::string_view frontend_name() const noexcept override {
        return "direct";
    }

    [[nodiscard]] std::string_view
    frontend_description() const noexcept override {
        return "Direct typed C++/Python material builders targeting canonical ShaderGraph";
    }
};

} // namespace psycles::compiler
