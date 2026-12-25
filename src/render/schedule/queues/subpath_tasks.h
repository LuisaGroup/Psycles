// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <luisa/luisa-compute.h>

namespace psycles::render::detail::scheduler {

// For explicit wavefront programs with a planner-proven per-lane upper
// bound. The task payload belongs to the caller and carries its lane ID.
template<typename Task>
struct TaskWriter {
  const luisa::compute::BufferVar<Task> &items;
  const luisa::compute::BufferUInt &counters;
  luisa::compute::UInt index;
  luisa::compute::UInt capacity;

  void operator()(const luisa::compute::Var<Task> &task) const noexcept {
    const auto slot = counters.atomic(index).fetch_add(1u);
    $if(slot < capacity) { items.write(slot, task); };
  }
};

} // namespace psycles::render::detail::scheduler
