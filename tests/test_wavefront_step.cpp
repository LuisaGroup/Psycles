#include "../src/luisa/scheduler/wavefront_step.h"

#include <cstdint>

namespace {
struct Counts {
  unsigned slots[4];
  unsigned *view(unsigned offset, unsigned size) {
    return size == 1 ? &slots[offset] : nullptr;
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
} // namespace

int main() {
  using namespace psycles::luisa_backend::detail::scheduler;
  int a{}, b{}, rays{}, hits{};
  for (unsigned i = 0; i < 65; ++i) {
    Recorder recorder;
    Counts counts{{7, 7, 13, 17}};
    unsigned seq = 0;
    auto [in, out, src, dst] = begin_wavefront_step(
        a, b, i, recorder, seq, rays, hits, counts, i * 3);
    if (&in != (i % 2 ? &b : &a) || &out != (i % 2 ? &a : &b) ||
        src != i % 2 || dst != 1 - src || recorder.read_slot != src ||
        recorder.capacity != i * 3 || recorder.trace_order != 1 ||
        recorder.clear_order != 2 || counts.slots[src] != 7 || counts.slots[dst] ||
        counts.slots[2] != 13 || counts.slots[3] != 17) {
      return 1;
    }
  }
}
