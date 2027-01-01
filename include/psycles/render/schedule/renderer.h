#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

#include <psycles/scene/render.h>
#include <psycles/render/schedule/engine_config.h>

#include <luisa/runtime/device.h>

namespace psycles::render {

namespace detail {
class FilmPassCache;
class SceneUploadInput;
} // namespace detail

class Engine final : public scene::RendererBackend {

private:
  luisa::compute::Device _device;
  EngineConfig _options;
  std::shared_ptr<detail::FilmPassCache> _film_pass_cache;

  [[nodiscard]] scene::SceneCompilation
  compile_scene_impl(detail::SceneUploadInput input,
                     const scene::RenderSettings &initial_render);

public:
  explicit Engine(luisa::compute::Device device, EngineConfig options = {}) noexcept;

  [[nodiscard]] scene::SceneCompilation
  compile_scene(const scene::SceneSnapshot &snapshot) override;

  // A known initial render lets the residency planner account for the
  // actual film window and passes before committing optional resources.
  // This neither retains the reference nor restricts subsequent sessions.
  [[nodiscard]] scene::SceneCompilation
  compile_scene(const scene::SceneSnapshot &snapshot,
                const scene::RenderSettings &initial_render);

  // Transfer the caller's reference for a one-shot import. When it is
  // the last reference, release the source after host uploads complete.
  [[nodiscard]] scene::SceneCompilation
  compile_owned_scene(std::shared_ptr<const scene::SceneSnapshot> snapshot,
                      const scene::RenderSettings &initial_render);

  // Transfer exclusive mutable ownership for a one-shot import. When this is
  // the last reference, stage-2 upload may release each mesh's raw source
  // arrays once copied into upload storage, cutting peak host memory.
  [[nodiscard]] scene::SceneCompilation
  compile_owned_scene(std::shared_ptr<scene::SceneSnapshot> snapshot,
                      const scene::RenderSettings &initial_render);

  [[nodiscard]] scene::SceneCompilation
  compile_owned_scene(std::nullptr_t,
                      const scene::RenderSettings &initial_render) {
    return compile_owned_scene(std::shared_ptr<const scene::SceneSnapshot>{},
                               initial_render);
  }

  [[nodiscard]] std::unique_ptr<scene::RenderSession>
  create_session(const scene::CompiledScene &scene,
                 const scene::RenderSettings &settings) override;
};

[[nodiscard]] std::string
compiled_scene_fatal_error(const scene::CompiledScene &scene);

[[nodiscard]] std::optional<std::string>
compiled_scene_ooc_partition_stats_json(
    const scene::CompiledScene &scene);

[[nodiscard]] bool
compiled_scene_pack_virtual_textures(const scene::CompiledScene &scene);

[[nodiscard]] bool
compiled_scene_pack_virtual_textures(const scene::CompiledScene &scene,
                                     const scene::RenderSettings &preflight_settings,
                                     std::uint32_t preflight_passes = 1u,
                                     bool expand_touched_sources = false);

} // namespace psycles::render
