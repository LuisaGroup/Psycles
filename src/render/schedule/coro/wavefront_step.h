#pragma once

#include <cstdint>

namespace psycles::luisa_backend::detail::scheduler {

// Iteration zero consumes A. Counters 0 and 1 travel with their buffers.
// The estimator retains its own bounce numbering and any auxiliary queues.
template<typename Queue>
struct WavefrontStep {
  Queue &input;
  Queue &output;
  std::uint32_t input_count;
  std::uint32_t output_count;
};

template<typename Queue>
[[nodiscard]] constexpr WavefrontStep<Queue> wavefront_step(
    Queue &a, Queue &b, std::uint32_t iteration) noexcept {
  if ((iteration & 1u) != 0u) {
    return {b, a, 1u, 0u};
  }
  return {a, b, 0u, 1u};
}

// Batched streams may need to combine the counter clear with the
// estimator dispatch in a single command list. The scheduler still owns
// the ping-pong order and restarts every subpath on queue A.
template<typename Queue, typename Record>
void record_wavefront_steps(Queue &a, Queue &b, std::uint32_t first_depth,
                            std::uint32_t end_depth, Record &&record) {
  for (auto depth = first_depth; depth < end_depth; ++depth) {
    record(depth, wavefront_step(a, b, depth - first_depth));
  }
}

// Immediate streams only. Batched dispatches perform the same two operations
// while constructing a command list.
template<typename Queue, typename Tracer, typename Stream, typename Rays,
         typename Hits, typename Counters>
void begin_wavefront_step(WavefrontStep<Queue> step, Tracer &tracer, Stream &stream,
                          Rays &rays, Hits &hits, Counters &counts, std::uint32_t capacity) {
  tracer.trace_closest(stream, rays, hits, counts, step.input_count, capacity);
  tracer.clear_u32(stream, counts.view(step.output_count, 1u), 1u);
}

// Host recorder for one stream. The shade continuation emits commands now,
// so its references never need to outlive the call. No waits or readbacks
// between bounces. The caller owns any barriers between distinct walks.
template<typename Stream, typename Tracer, typename Queue, typename Rays,
         typename Hits, typename Counters>
struct ImmediateWavefront {
  Stream &stream;
  Tracer &tracer;
  Queue &a;
  Queue &b;
  Rays &rays;
  Hits &hits;
  Counters &counts;

  // Each walk starts on A, independent of the estimator's first depth.
  template<typename Shade>
  void walk(std::uint32_t first_depth, std::uint32_t end_depth,
            std::uint32_t capacity, Shade &&shade) const {
    record_wavefront_steps(a, b, first_depth, end_depth, [&](auto depth, auto step) {
      begin_wavefront_step(step, tracer, stream, rays, hits, counts, capacity);
      shade(depth, step);
    });
  }

  // Drain each producer's shadows to its own destination before the next
  // producer can reuse the same counter and records on this stream.
  template<typename Items, typename Target, typename Emit>
  void shadows(Items &items, std::uint32_t slot, std::uint32_t capacity,
               Target &target, Emit &&emit) const {
    tracer.clear_u32(stream, counts.view(slot, 1u), 1u);
    emit();
    tracer.trace_shadow_single(stream, items, counts, slot, capacity, target);
  }
};

} // namespace psycles::luisa_backend::detail::scheduler
