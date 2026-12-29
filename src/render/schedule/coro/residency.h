#pragma once

#include "../memory/ooc/accel_cache.h"
#include "../memory/ooc/instance_partition_cache.h"
#include "../memory/vt/cache.h"
#include "../transitions.h"

#include <luisa/dsl/coro_func.h>

#include <array>

namespace psycles::render::detail::scheduler {

// A stage publishes the exact missing key. The resumed operation rechecks
// residency before committing any estimator output.
inline void wait_texture(luisa::compute::Expr<luisa::uint> page) noexcept {
  $suspend(path_transition::texture_cache,
           luisa::compute::coro_stage(luisa::string{vt_extension_schema})
               .read(luisa::string{vt_extension_binding}, page)
               .blocking_async()
               .async_domain(luisa::string{vt_extension_schema}));
}

inline void wait_geometry(luisa::compute::Expr<luisa::uint> geometry) noexcept {
  $suspend(path_transition::accel_cache,
           luisa::compute::coro_stage(luisa::string{ooc_accel_extension_schema})
               .read(luisa::string{ooc_accel_extension_binding}, geometry));
}

inline void wait_partition(OocInstancePartitionCache &partitions,
                           luisa::compute::Expr<luisa::uint> index) noexcept {
  luisa::compute::UInt cell = index;
  partitions.record_main_wait(cell, true);
  $suspend(path_transition::accel_part_cache,
           luisa::compute::coro_stage(luisa::string{ooc_part_extension_schema})
               .read(luisa::string{ooc_part_extension_binding}, cell));
  partitions.record_main_wait(cell, false);
}

struct ReplayBindings {
  std::array<luisa::compute::coro::CoroExtensionMemoryBinding, 3u> handlers{};
  std::size_t count{};

  [[nodiscard]] luisa::compute::coro::CoroExtensionMemoryBindings view() const noexcept {
    return {{handlers.data(), count}};
  }
};

struct ReplayStages {
  bool textures{};
  bool geometry{};
  bool partitions{};

  [[nodiscard]] bool active() const noexcept { return textures || geometry || partitions; }

  // Enumerate the same handlers for the cold plan and the live binding.
  // Luisa resolves actual suspension sites, domains and shared quotas.
  template<typename Scene, typename Visit>
  void for_each_cache(Scene &scene, Visit visit) const {
    if (textures) { visit(*scene.virtual_texture_cache); }
    if (geometry) { visit(*scene.ooc_accel_cache); }
    if (partitions) { visit(*scene.ooc_instance_partition_cache); }
  }

  template<typename Scene>
  [[nodiscard]] ReplayBindings memory_bindings(const Scene &scene) const noexcept {
    ReplayBindings result{};
    for_each_cache(scene, [&](const auto &cache) {
      result.handlers[result.count++] = cache.extension_memory_binding();
    });
    return result;
  }

  template<typename Scheduler, typename Scene>
  void bind(Scheduler &scheduler, luisa::compute::Stream &stream, Scene &scene) const {
    for_each_cache(scene, [&](auto &cache) {
      scheduler.register_extension_handler(stream, cache.make_wavefront_extension_handler());
    });
  }
};

} // namespace psycles::render::detail::scheduler
