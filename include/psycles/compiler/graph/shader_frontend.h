#pragma once

#include <psycles/scene/scene.h>

#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace psycles::compiler {

struct ShaderFrontendDiagnostic {
    std::string message;
    std::string node_name;
    std::string input_name;
};

struct ShaderFrontendResult {
    std::optional<scene::MaterialDesc> material;
    std::vector<ShaderFrontendDiagnostic> diagnostics;

    [[nodiscard]] bool ok() const noexcept {
        return material.has_value() && diagnostics.empty();
    }
};

struct ShaderFrontendInfo {
    std::string name;
    std::string description;
};

class ShaderGraphFrontend {
public:
    virtual ~ShaderGraphFrontend() noexcept = default;

    [[nodiscard]] virtual std::string_view
    frontend_name() const noexcept = 0;

    [[nodiscard]] virtual std::string_view
    frontend_description() const noexcept = 0;
};

[[nodiscard]] ShaderFrontendResult validate_material_graph(
    scene::MaterialDesc material);

class ShaderFrontendRegistry {
private:
    struct Entry {
        ShaderFrontendInfo info;
        std::shared_ptr<const ShaderGraphFrontend> frontend;
    };

    mutable std::mutex _mutex;
    std::vector<Entry> _entries;

public:
    ShaderFrontendRegistry() = default;
    explicit ShaderFrontendRegistry(
        std::initializer_list<std::shared_ptr<const ShaderGraphFrontend>> builders);

    bool register_frontend(std::shared_ptr<const ShaderGraphFrontend> frontend);

    [[nodiscard]] std::shared_ptr<const ShaderGraphFrontend> find(
        std::string_view name) const;

    [[nodiscard]] std::vector<ShaderFrontendInfo> list() const;

    [[nodiscard]] std::vector<std::string> names() const;
};

}// namespace psycles::compiler
