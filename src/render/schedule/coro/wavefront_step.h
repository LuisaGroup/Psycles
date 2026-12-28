#pragma once

#include <cstdint>

namespace psycles::render::detail::scheduler {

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

// A walk can resume after a separately recorded primary ray. Counter parity
// follows the number of completed iterations, independent of depth numbering.
struct WavefrontRange {
  std::uint32_t first_depth;
  std::uint32_t end_depth;
  std::uint32_t completed{};
};

template<typename Queue, typename Record>
void record_wavefront_steps(Queue &a, Queue &b, WavefrontRange range, Record &&record) {
  for (auto depth = range.first_depth; depth < range.end_depth; ++depth) {
    record(depth, wavefront_step(a, b, range.completed++));
  }
}

// Immediate streams only. Batched dispatches perform the same two operations
// while constructing a command list.
template<typename Queue, typename Tracer, typename Clear, typename Stream, typename Rays,
         typename Hits, typename Counters>
void begin_wavefront_step(WavefrontStep<Queue> step, Tracer &tracer, Clear &, Stream &stream,
                          Rays &rays, Hits &hits, Counters &counts, std::uint32_t capacity,
                          std::uint32_t extra_clear_slot0 = 0xffffffffu,
                          std::uint32_t extra_clear_slot1 = 0xffffffffu) {
  tracer.trace_closest(stream, rays, hits, counts, step.input_count, capacity,
                       step.output_count, extra_clear_slot0, extra_clear_slot1);
}

// Host recorder for one stream. The shade continuation emits commands now,
// so its references never need to outlive the call. No waits or readbacks
// between bounces. The caller owns any barriers between distinct walks.
template<typename Stream, typename Tracer, typename Clear, typename Queue, typename Rays,
         typename Hits, typename Counters>
struct ImmediateWavefront {
  Stream &stream;
  Tracer &tracer;
  Clear &clear;
  Queue &a;
  Queue &b;
  Rays &rays;
  Hits &hits;
  Counters &counts;

  // Each walk starts on A, independent of the estimator's first depth.
  template<typename Shade>
  void walk(std::uint32_t first_depth, std::uint32_t end_depth,
            std::uint32_t capacity, Shade &&shade,
            std::uint32_t extra_clear_slot0 = 0xffffffffu,
            std::uint32_t extra_clear_slot1 = 0xffffffffu) const {
    record_wavefront_steps(a, b, {first_depth, end_depth}, [&](auto depth, auto step) {
      begin_wavefront_step(step, tracer, clear, stream, rays, hits, counts, capacity,
                           extra_clear_slot0, extra_clear_slot1);
      shade(depth, step);
    });
  }

  // Drain each producer's shadows to its own destination before the next
  // producer can reuse the same counter and records on this stream.
  template<typename Items, typename Target, typename Parameters, typename Emit>
  void shadows(Items &items, std::uint32_t slot, std::uint32_t capacity,
               Target &target, const Parameters &parameters, Emit &&emit,
               bool slot_precleared = false) const {
    if (!slot_precleared) {
      clear(stream, counts.view(slot, 1u), 1u);
    }
    emit();
    tracer.trace_shadow_single(stream, items, counts, slot, capacity, target, parameters);
  }
};

} // namespace psycles::render::detail::scheduler
