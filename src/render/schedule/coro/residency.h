#pragma once

#include "../memory/ooc/accel_cache.h"
#include "../memory/ooc/instance_partition_cache.h"
#include "../memory/vt/cache.h"
#include "../transitions.h"

#include <luisa/dsl/coro_func.h>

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

struct ReplayStages {
  bool textures{};
  bool geometry{};
  bool partitions{};

  [[nodiscard]] bool active() const noexcept { return textures || geometry || partitions; }

  template<typename Scheduler, typename Scene>
  void bind(Scheduler &scheduler, luisa::compute::Stream &stream, Scene &scene) const {
    if (textures) {
      scheduler.register_extension_handler(
          stream, scene.virtual_texture_cache->make_wavefront_extension_handler());
    }
    if (geometry) {
      scheduler.register_extension_handler(
          stream, scene.ooc_accel_cache->make_wavefront_extension_handler());
    }
    if (partitions) {
      scheduler.register_extension_handler(
          stream, scene.ooc_instance_partition_cache->make_wavefront_extension_handler());
    }
  }
};

} // namespace psycles::render::detail::scheduler
