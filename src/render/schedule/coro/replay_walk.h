// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "residency.h"

namespace psycles::render::detail::scheduler {

// Every attempt starts at the same logical ID and random address. The
// recorder must defer publishing estimator state until all accesses hit.
struct ReplayKeys {
  luisa::compute::UInt vt{vt_invalid_page};
  luisa::compute::UInt geometry{ooc_invalid_geometry};
  luisa::compute::UInt partition{ooc_part_invalid_id};

  [[nodiscard]] luisa::compute::Bool missed() const noexcept {
    return (vt != vt_invalid_page) | (geometry != ooc_invalid_geometry) |
           (partition != ooc_part_invalid_id);
  }
};

template<typename Scene, typename Record, typename Report>
inline void record_with_replay(
    Scene &scene, ReplayStages stages, std::uint32_t limit, bool statistics,
    Record record, Report report) noexcept {
  using namespace luisa::compute;
  if (!stages.active()) {
    const auto keys = record();
    // A missing page in a resident launch must never drop a path silently.
    $if(keys.missed()) { report(UInt{limit + 1u}); };
    return;
  }
  UInt rounds = 0u;
  $loop {
    const auto keys = record();
    $if(!keys.missed()) { $break; };
    rounds += 1u;
    $if(rounds > limit) {
      report(rounds);
      $break;
    };
    if (statistics) { report(rounds); }
    if (stages.textures) {
      $if(keys.vt != vt_invalid_page) { wait_texture(keys.vt); };
    }
    if (stages.geometry) {
      $if(keys.geometry != ooc_invalid_geometry) { wait_geometry(keys.geometry); };
    }
    if (stages.partitions) {
      $if(keys.partition != ooc_part_invalid_id) {
        wait_partition(*scene.ooc_instance_partition_cache, keys.partition);
      };
    }
  };
}

} // namespace psycles::render::detail::scheduler
