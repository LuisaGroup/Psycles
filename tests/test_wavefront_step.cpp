#include "../src/render/schedule/coro/wavefront_step.h"

#include <cstdint>
#include <iostream>
#include <vector>

namespace {
struct Counts {
  unsigned slots[5];
  unsigned *view(unsigned offset, unsigned size) {
    return offset < 5 && size <= 5 - offset ? &slots[offset] : nullptr;
  }
};

struct Recorder {
  unsigned read_slot{};
  unsigned capacity{};
  unsigned trace_order{};
  unsigned clear_order{};

  void trace_closest(unsigned &seq, int &, int &, Counts &, unsigned slot, unsigned lanes) {
    read_slot = slot;
    capacity = lanes;
    trace_order = ++seq;
  }
  void clear_u32(unsigned &seq, unsigned *dst, unsigned size) {
    if (dst && size == 1) {
      *dst = 0;
      clear_order = ++seq;
    }
  }
};

enum class Op {
  closest, clear, bounce, camera, light, connect, shadow,
  base, shift, subsurface, visibility, reconnect
};

struct Command {
  Op op;
  unsigned slot;
  unsigned count;
  unsigned payload{};
  bool operator==(const Command &) const = default;
};
using Commands = std::vector<Command>;

struct TraceRecorder {
  Counts &counts;

  void trace_closest(Commands &log, int &, int &, Counts &, unsigned slot, unsigned lanes) {
    log.push_back({Op::closest, slot, lanes});
  }
  void clear_u32(Commands &log, unsigned *dst, unsigned size) {
    if (!dst) {
      log.push_back({Op::clear, ~0u, size});
      return;
    }
    log.push_back({Op::clear, static_cast<unsigned>(dst - counts.slots), size});
    for (unsigned i = 0; i < size; ++i) {
      dst[i] = 0;
    }
  }
  void trace_shadow_single(Commands &log, int &, Counts &active, unsigned slot,
                           unsigned lanes, unsigned &target) {
    log.push_back({Op::shadow, slot, lanes, target});
    target += active.slots[slot];
  }
};

// The reference follows the original command order explicitly. The camera
// and light walks must restart on A even when the previous walk was odd.
bool check_walks(unsigned depth, unsigned lanes) {
  using namespace psycles::luisa_backend::detail::scheduler;
  Counts counts{{7, 7, 13, 17}};
  TraceRecorder tracer{counts};
  Commands actual, expected;
  int a{}, b{}, rays{}, hits{}, items{};
  const ImmediateWavefront traversal{actual, tracer, a, b, rays, hits, counts};
  unsigned proposal = 0, bootstrap = 100;
  traversal.walk(1u, 1u, lanes, [&](unsigned, auto) {
    actual.push_back({Op::bounce, 0, 0});
  });

  // PSSMLT emits and drains NEE shadows at each depth, including depth zero.
  traversal.walk(0u, depth + 1u, lanes, [&](unsigned d, auto step) {
    traversal.shadows(items, 2u, lanes, proposal, [&] {
      actual.push_back({Op::bounce, step.input_count, step.output_count, d});
      ++counts.slots[2];
    });
  });
  for (unsigned d = 0; d <= depth; ++d) {
    const auto src = d % 2;
    expected.push_back({Op::closest, src, lanes});
    expected.push_back({Op::clear, 1 - src, 1});
    expected.push_back({Op::clear, 2, 1});
    expected.push_back({Op::bounce, src, 1 - src, d});
    expected.push_back({Op::shadow, 2, lanes, d});
  }

  // MMLT starts both walks at depth one. Connections own a separate shadow
  // capacity and destination, and must wait for both walks to finish.
  for (auto op : {Op::camera, Op::light}) {
    traversal.walk(1u, depth + 2u, lanes, [&](unsigned d, auto step) {
      actual.push_back({op, step.input_count, step.output_count, d});
    });
    for (unsigned d = 1; d < depth + 2; ++d) {
      const auto src = (d % 2 == 0) ? 1u : 0u;
      expected.push_back({Op::closest, src, lanes});
      expected.push_back({Op::clear, 1 - src, 1});
      expected.push_back({op, src, 1 - src, d});
    }
  }
  traversal.shadows(items, 2u, 2 * lanes, bootstrap, [&] {
    actual.push_back({Op::connect, 2, lanes});
    counts.slots[2] += 2;
  });
  expected.push_back({Op::clear, 2, 1});
  expected.push_back({Op::connect, 2, lanes});
  expected.push_back({Op::shadow, 2, 2 * lanes, 100});
  return actual == expected && proposal == depth + 1 && bootstrap == 102 &&
         counts.slots[3] == 17;
}

// GDPT consumes the entire base walk before launching four shifted paths
// per lane. A partial tile still dispatches auxiliary work at allocated size.
bool check_gradient_walks(unsigned depth, unsigned lanes, bool has_sss) {
  using namespace psycles::luisa_backend::detail::scheduler;
  constexpr unsigned base_capacity = 32768;
  constexpr unsigned shift_capacity = 4 * base_capacity;
  const unsigned base_shadows = base_capacity * (has_sss ? 2 : 1);
  const unsigned shift_shadows = shift_capacity * (has_sss ? 3 : 2);
  Counts counts{};
  TraceRecorder tracer{counts};
  Commands actual, expected;
  int a{}, b{}, rays{}, hits{};
  const ImmediateWavefront traversal{actual, tracer, a, b, rays, hits, counts};
  traversal.walk(0u, depth + 1u, lanes, [&](unsigned d, auto step) {
    tracer.clear_u32(actual, counts.view(2, 2), 2);
    actual.push_back({Op::base, step.input_count, step.output_count, d});
    if (has_sss) {
      actual.push_back({Op::subsurface, 3, base_capacity, step.output_count});
    }
    actual.push_back({Op::shadow, 2, base_shadows});
  });
  traversal.walk(0u, depth + 1u, 4 * lanes, [&](unsigned d, auto step) {
    tracer.clear_u32(actual, counts.view(2, 3), 3);
    actual.push_back({Op::shift, step.input_count, step.output_count, d});
    if (has_sss) {
      actual.push_back({Op::subsurface, 4, shift_capacity, step.output_count});
    }
    actual.push_back({Op::shadow, 2, shift_shadows});
    tracer.clear_u32(actual, counts.view(2, 1), 1);
    actual.push_back({Op::visibility, 3, shift_capacity});
    actual.push_back({Op::reconnect, 2, shift_capacity});
  });

  for (bool shifted : {false, true}) {
    for (unsigned d = 0; d <= depth; ++d) {
      const unsigned src = d % 2;
      const unsigned dst = 1 - src;
      expected.push_back({Op::closest, src, shifted ? 4 * lanes : lanes});
      expected.push_back({Op::clear, dst, 1});
      expected.push_back({Op::clear, 2, shifted ? 3u : 2u});
      expected.push_back({shifted ? Op::shift : Op::base, src, dst, d});
      if (has_sss) {
        expected.push_back({Op::subsurface, shifted ? 4u : 3u,
                            shifted ? shift_capacity : base_capacity, dst});
      }
      expected.push_back({Op::shadow, 2, shifted ? shift_shadows : base_shadows});
      if (shifted) {
        expected.push_back({Op::clear, 2, 1});
        expected.push_back({Op::visibility, 3, shift_capacity});
        expected.push_back({Op::reconnect, 2, shift_capacity});
      }
    }
  }
  return actual == expected;
}
} // namespace

int main() {
  using namespace psycles::luisa_backend::detail::scheduler;
  int a{}, b{}, rays{}, hits{};
  for (unsigned i = 0; i < 65; ++i) {
    Recorder recorder;
    Counts counts{{7, 7, 13, 17}};
    unsigned seq = 0;
    auto step = wavefront_step(a, b, i);
    begin_wavefront_step(step, recorder, seq, rays, hits, counts, i * 3);
    auto [in, out, src, dst] = step;
    if (&in != (i % 2 ? &b : &a) || &out != (i % 2 ? &a : &b) ||
        src != i % 2 || dst != 1 - src || recorder.read_slot != src ||
        recorder.capacity != i * 3 || recorder.trace_order != 1 ||
        recorder.clear_order != 2 || counts.slots[src] != 7 || counts.slots[dst] ||
        counts.slots[2] != 13 || counts.slots[3] != 17) {
      return 1;
    }
  }
  for (unsigned depth = 0; depth <= 10; ++depth) {
    for (unsigned lanes : {1u, 13u, 4096u, 65536u}) {
      if (!check_walks(depth, lanes)) {
        std::cerr << "Wavefront schedule differs at depth " << depth
                  << " with " << lanes << " lanes\n";
        return 2;
      }
    }
  }
  for (unsigned depth = 1; depth <= 12; ++depth) {
    for (unsigned lanes : {1u, 13u, 32768u}) {
      for (bool has_sss : {false, true}) {
        if (!check_gradient_walks(depth, lanes, has_sss)) {
          std::cerr << "GDPT schedule differs at depth " << depth
                    << " with " << lanes << " lanes and SSS=" << has_sss << '\n';
          return 3;
        }
      }
    }
  }
}
