#pragma once

#include "scene_data.h"

#include <memory>
#include <utility>

namespace psycles::luisa_backend::detail {

struct SceneDeltaHostState;

class LuisaCompiledScene final : public contract::CompiledScene {

private:
    std::shared_ptr<LuisaSceneData> _data;
    std::shared_ptr<SceneDeltaHostState> _delta_state;

public:
    explicit LuisaCompiledScene(
        std::shared_ptr<LuisaSceneData> data,
        std::shared_ptr<SceneDeltaHostState> delta_state = {}) noexcept
        : _data{std::move(data)},
          _delta_state{std::move(delta_state)} {}

    [[nodiscard]] std::uint64_t source_revision()
        const noexcept override {
        return _data->revision;
    }

    [[nodiscard]] const std::shared_ptr<LuisaSceneData> &
    data() const noexcept {
        return _data;
    }

    [[nodiscard]] const std::shared_ptr<SceneDeltaHostState> &
    delta_state() const noexcept {
        return _delta_state;
    }

    [[nodiscard]] contract::SceneUpdateResult apply_delta(
        const contract::SceneSnapshot &snapshot,
        const contract::SceneDelta &delta,
        std::uint64_t change_mask) override;

    [[nodiscard]] std::uint64_t blas_build_count()
        const noexcept override {
        return _data ? _data->blas_build_count : 0u;
    }

    [[nodiscard]] std::uint64_t tlas_build_count()
        const noexcept override {
        return _data ? _data->tlas_build_count : 0u;
    }
};

}// namespace psycles::luisa_backend::detail
