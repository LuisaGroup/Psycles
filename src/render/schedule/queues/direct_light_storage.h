// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../memory/buffer_plan.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace psycles::render::detail {

enum DirectLightQueueTraceCounter : std::uint32_t {
  shadow_cursor_advances = 7u,
  shadow_regular_reuses,
  shadow_partition_blocks_on_regular_miss,
  shadow_retained_batch_relocations,
  shadow_regular_miss_requests,
  direct_light_queue_count_words
};
using DirectLightQueueCounts = std::array<std::uint32_t, direct_light_queue_count_words>;

namespace direct_light_queue {

struct StorageRequest {
  std::uint32_t capacity{};
  std::uint32_t slot_bytes{};
  bool track_misses{};
  bool shade_shadow{};
  bool continue_shadow{};
  bool fused{};
  std::uint32_t sort_counters{};
};

// The task payload, the queue bookkeeping and the optional spatial sorter
// have different owners in the memory report. A traversal batch can also be
// shared with the main path, so it is accounted for by its own owner.
struct StoragePlan {
  core::RenderMemoryPlan tasks;
  core::RenderMemoryPlan queue;

  [[nodiscard]] core::RenderMemoryPlan total() const noexcept {
    auto result = tasks;
    result.merge(queue);
    return result;
  }
};

struct Storage {
  luisa::compute::ByteBuffer task_buffer;
  // First unresolved geometry, retained hits, total transparent hits and
  // completed query flags. Hit records live in the traversal batch.
  luisa::compute::Buffer<luisa::uint4> shadow_progress;
  luisa::compute::Buffer<luisa::uint2> previous_shadow_triangle;
  luisa::compute::Buffer<luisa::uint> tokens;
  luisa::compute::Buffer<luisa::uint> indices;
  std::array<luisa::compute::Buffer<luisa::uint>, 2u> chained_indices;
  luisa::compute::Buffer<luisa::uint> scratch_count;
  luisa::compute::Buffer<luisa::uint> relocation_counts;
  // Counts 0..2 are live stages, 3 is the append extent, 4 and 5 report
  // pending virtual texture and geometry misses, respectively.
  luisa::compute::Buffer<luisa::uint> count;

  [[nodiscard]] StoragePlan plan(StorageRequest request) const noexcept {
    StoragePlan result{};
    visit(*this, request, scheduler::MeasureBuffers{result.tasks},
          scheduler::MeasureBuffers{result.queue});
    return result;
  }

  void reserve(luisa::compute::Device &device, StorageRequest request) {
    const scheduler::ReserveBuffers allocate{device};
    visit(*this, request, allocate, allocate);
  }

private:
  template<typename Self, typename Op>
  static void visit(Self &self, StorageRequest request, Op task, Op queue) {
    const std::size_t n = request.capacity;
    task(self.task_buffer, n * request.slot_bytes);
    task(self.shadow_progress, request.track_misses ? n : 0u);
    task(self.previous_shadow_triangle, request.shade_shadow && request.continue_shadow ? n : 0u);
    queue(self.tokens, n);
    queue(self.indices, n);
    queue(self.chained_indices[0], request.fused ? n : 0u);
    queue(self.chained_indices[1], request.fused && request.shade_shadow ? n : 0u);
    queue(self.scratch_count, n ? 5u : 0u);
    queue(self.relocation_counts, n ? 2u : 0u);
    queue(self.count, n ? std::size_t{direct_light_queue_count_words} + request.sort_counters : 0u);
  }
};

} // namespace direct_light_queue
} // namespace psycles::render::detail
