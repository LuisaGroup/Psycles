#pragma once

#include <luisa/runtime/buffer.h>

#include <cstdint>

namespace psycles::render::detail::scheduler {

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
void visit_subpath_queues(Queues &queues, std::uint32_t lanes, Request request,
                          bool ping_pong = true) {
  // A dense primary pass can feed a single compact list (B) to the walk.
  // Only a walk that compacts again needs the other half of the pair.
  request(queues.active_a, ping_pong ? lanes : 0u);
  request(queues.active_b, lanes);
  request(queues.trace_rays, lanes);
  request(queues.trace_hits, lanes);
}

} // namespace psycles::render::detail::scheduler
