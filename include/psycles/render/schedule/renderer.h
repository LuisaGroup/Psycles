#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/schedule/renderer.h> through a Psycles Luisa target."
#endif

#include <memory>
#include <optional>
#include <string>

#include <psycles/scene/render.h>
#include <psycles/render/schedule/engine_config.h>

#include <luisa/runtime/device.h>

namespace psycles::render {

namespace detail {
class FilmPassCache;
} // namespace detail

class LuisaPathTracerBackend final : public scene::RendererBackend {

private:
  luisa::compute::Device _device;
  LuisaPathTracerOptions _options;
  std::shared_ptr<detail::FilmPassCache> _film_pass_cache;

public:
  explicit LuisaPathTracerBackend(luisa::compute::Device device,
                                  LuisaPathTracerOptions options = {}) noexcept;

  [[nodiscard]] scene::SceneCompilation
  compile_scene(const scene::SceneSnapshot &snapshot) override;

  // A known initial render lets the residency planner account for the
  // actual film window and passes before committing optional resources.
  // This neither retains the reference nor restricts subsequent sessions.
  [[nodiscard]] scene::SceneCompilation
  compile_scene(const scene::SceneSnapshot &snapshot,
                const scene::RenderSettings &initial_render);

  [[nodiscard]] std::unique_ptr<scene::RenderSession>
  create_session(const scene::CompiledScene &scene,
                 const scene::RenderSettings &settings) override;
};

[[nodiscard]] std::string
luisa_compiled_scene_fatal_error(const scene::CompiledScene &scene);

[[nodiscard]] std::optional<std::string>
luisa_compiled_scene_ooc_partition_stats_json(
    const scene::CompiledScene &scene);

} // namespace psycles::render
