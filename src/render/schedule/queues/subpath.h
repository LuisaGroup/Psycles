#pragma once

#include <luisa/runtime/buffer.h>

#include <cstdint>

namespace psycles::luisa_backend::detail::scheduler {

// Explicit walks use two index queues and one dense intersection record
// per active lane. Coro and scalar walks keep these in the local frame.
template<typename Ray, typename Hit>
struct SubpathQueues {
  luisa::compute::Buffer<std::uint32_t> active_a;
  luisa::compute::Buffer<std::uint32_t> active_b;
  luisa::compute::Buffer<Ray> trace_rays;
  luisa::compute::Buffer<Hit> trace_hits;
};

template<typename Queues, typename Request>
void visit_subpath_queues(Queues &queues, std::uint32_t lanes, Request request) {
  request(queues.active_a, lanes);
  request(queues.active_b, lanes);
  request(queues.trace_rays, lanes);
  request(queues.trace_hits, lanes);
}

} // namespace psycles::luisa_backend::detail::scheduler
