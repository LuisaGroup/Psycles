#pragma once

#include <cstddef>
#include <cstdint>
#include <luisa/core/logging.h>

namespace luisa::compute {
struct CoroFrameDesc;
namespace coro {
class CoroGraph;
struct CoroFrameIOPlan;
} // namespace coro
} // namespace luisa::compute

namespace psycles::render::detail::scheduler {

void log_frame_domain(const char *label, const luisa::compute::CoroFrameDesc &frame,
                      const luisa::compute::coro::CoroGraph &graph,
                      const luisa::compute::coro::CoroFrameIOPlan &plan,
                      std::size_t domain, std::uint32_t capacity, std::uint64_t bytes);

// Inspect the actual lowered graph. Child descriptors do not use parent slot
// numbers, even for values originally captured from the parent.
template<typename Program, typename Scheduler>
void log_frame_io(const char *label, const Program &program, const Scheduler &scheduler) {
  const auto &graph = program.graph();
  std::uint64_t frames = 0u;
  const auto count = graph.frame_domain_count() ? graph.frame_domain_count() : 1u;
  for (std::size_t d = 0u; d < count; ++d) {
    const auto &frame = d ? graph.frame_domain(d).frame_desc : program.frame();
    const auto bytes = scheduler.domain_frame_bytes(d);
    log_frame_domain(label, frame, graph, scheduler.frame_io_plan(d), d,
                     scheduler.domain_frame_capacity(d), bytes);
    frames += bytes;
  }
  LUISA_ASSERT(frames == scheduler.device_memory_usage().frame_bytes,
               "Inconsistent Coro domain accounting for '{}'.", label);
}

} // namespace psycles::render::detail::scheduler
