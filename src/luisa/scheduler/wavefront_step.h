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

// Immediate streams only. Batched and fused kernels use wavefront_step directly.
template<typename Queue, typename Tracer, typename Stream, typename Rays,
         typename Hits, typename Counters>
[[nodiscard]] WavefrontStep<Queue> begin_wavefront_step(
    Queue &a, Queue &b, std::uint32_t iteration, Tracer &tracer, Stream &stream,
    Rays &rays, Hits &hits, Counters &counts, std::uint32_t capacity) {
  auto step = wavefront_step(a, b, iteration);
  tracer.trace_closest(stream, rays, hits, counts, step.input_count, capacity);
  tracer.clear_u32(stream, counts.view(step.output_count, 1u), 1u);
  return step;
}

} // namespace psycles::luisa_backend::detail::scheduler
