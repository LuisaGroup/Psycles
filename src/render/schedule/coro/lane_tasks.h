// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "coro_transitions.h"

#include <luisa/luisa-compute.h>

namespace psycles::render::detail::scheduler {

// Scratch for several tasks emitted by a single bounce. Logical lanes keep
// their addresses across suspensions. Only the count and cursor need to
// survive in the frame. The planner supplies the same bound as the recorder.
template<typename Task>
struct LaneTasks {
  const luisa::compute::BufferVar<Task> &items;
  const luisa::compute::UInt &lane;
  const luisa::compute::UInt &lanes;
  std::uint32_t slots;
  luisa::compute::UInt count{0u};

  void append(const luisa::compute::Var<Task> &item) noexcept {
    luisa::compute::device_assert(count < slots);
    items.write(count * lanes + lane, item);
    count += 1u;
  }

  template<typename Consume>
  void drain(PathCoroutineCutPolicy cuts, const char *name, Consume &&consume) const noexcept {
    luisa::compute::UInt cursor = 0u;
    $while(cursor < count) {
      maybe_suspend(cuts, name);
      consume(items.read(cursor * lanes + lane));
      cursor += 1u;
    };
  }
};

} // namespace psycles::render::detail::scheduler
