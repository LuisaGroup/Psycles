#pragma once

#include <psycles/capi/psycles_capi.h>
#include <psycles/contract/render.h>
#include <psycles/contract/scene.h>
#include <psycles/luisa/path_tracer.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>

namespace psycles::capi::detail {

[[nodiscard]] inline std::filesystem::path utf8_path(std::string_view value) {
    return std::filesystem::path{std::u8string_view{
        reinterpret_cast<const char8_t *>(value.data()), value.size()}};
}

[[nodiscard]] inline std::string path_to_utf8(
    const std::filesystem::path &path) {
    const auto u8 = path.u8string();
    return std::string{
        reinterpret_cast<const char *>(u8.data()), u8.size()};
}

void write_cstr(char *dst, std::size_t cap, std::string_view text) noexcept;

class CoreOutputSink final : public psycles::contract::OutputSink {
private:
    bool _flip_y{true};
    bool _cancelled{false};
    psycles::contract::PixelWindow _window;
    std::uint32_t _width{};
    std::uint32_t _height{};
    std::vector<float> _rgba;

public:
    void set_flip_y(bool flip_y) noexcept { _flip_y = flip_y; }
    [[nodiscard]] bool cancelled() const noexcept { return _cancelled; }
    [[nodiscard]] std::uint32_t width() const noexcept { return _width; }
    [[nodiscard]] std::uint32_t height() const noexcept { return _height; }
    [[nodiscard]] const std::vector<float> &rgba() const noexcept {
        return _rgba;
    }

    void begin(const psycles::contract::RenderSettings &settings) override;
    void write(const psycles::contract::PassTile &tile) override;
    void end(bool cancelled) override { _cancelled = cancelled; }
};

struct CoreEngineImpl {
    std::unique_ptr<luisa::compute::Context> context;
    std::unique_ptr<psycles::luisa_backend::LuisaPathTracerBackend> renderer;
    std::string backend_name;
};

struct CoreSceneImpl {
    // Declared first so `compiled` always destroys before `engine`.
    std::shared_ptr<CoreEngineImpl> engine;
    std::mutex scene_mutex;
    psycles::contract::SceneDatabase database;
    std::map<std::uint64_t, psycles::contract::NodeId> diffuse_color_nodes;
    psycles::contract::CameraDesc default_camera{};
    std::unique_ptr<psycles::contract::CompiledScene> compiled;
};

struct CoreSessionImpl {
    // Declared first so `session` always destroys before `scene` and `engine`.
    std::shared_ptr<CoreSceneImpl> scene;
    std::mutex op_mutex;
    psycles::contract::RenderSettings settings{};
    CoreOutputSink sink;
    std::atomic_bool cancelled{false};
    std::unique_ptr<psycles::contract::RenderSession> session;
};

[[nodiscard]] psycles::contract::CameraDesc convert_camera(
    const PsyclesCoreCameraDesc &src);

[[nodiscard]] psycles::contract::RenderSettings make_render_settings(
    const PsyclesCoreRenderParams *params);

}// namespace psycles::capi::detail

struct PsyclesCoreEngine {
    std::shared_ptr<psycles::capi::detail::CoreEngineImpl> impl;
};

struct PsyclesCoreSceneBuilder {
    psycles::contract::SceneDatabase database;
    std::uint64_t next_id{1u};
    std::map<std::uint64_t, psycles::contract::NodeId> diffuse_color_nodes;
    psycles::contract::CameraDesc default_camera{};
};

struct PsyclesCoreScene {
    std::shared_ptr<psycles::capi::detail::CoreSceneImpl> impl;
};

struct PsyclesCoreSession {
    std::shared_ptr<psycles::capi::detail::CoreSessionImpl> impl;
};
