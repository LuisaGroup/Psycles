#pragma once

#include "../../luisa/path_tracer_internal.h"

#include <set>

namespace psycles::luisa_backend::detail {

struct AmbientOcclusionScenePlan {
    bool enabled{};
    bool local_requested{};
    std::uint32_t triangle_instance_count{};

    [[nodiscard]] bool local_enabled() const noexcept {
        return local_requested && triangle_instance_count != 0u;
    }
};

class AmbientOcclusionSceneComponent final {

private:
    AmbientOcclusionScenePlan _plan;

public:
    explicit AmbientOcclusionSceneComponent(
        const compiler::cycles_svm::CompiledShaderTable &compilation,
        std::uint32_t triangle_instance_count) noexcept;

    [[nodiscard]] bool local_enabled() const noexcept {
        return _plan.local_enabled();
    }

    [[nodiscard]] std::set<contract::MaterialId>
    collect_local_raytrace_materials(
        const CyclesSvmRuntime &svm,
        const std::set<contract::MaterialId> &surface_materials) const;

    void initialize(
        const std::shared_ptr<LuisaSceneData> &scene,
        bool dynamic_tlas = false) const;

    void upload_distance(
        Stream &stream,
        const std::shared_ptr<LuisaSceneData> &scene,
        float distance) const;

    void append_triangle_instance(
        const std::shared_ptr<LuisaSceneData> &scene,
        std::uint32_t primary_instance,
        std::uint32_t geometry_index,
        const Mat4f &transform) const;
};

}// namespace psycles::luisa_backend::detail
