#include "../src/luisa/scheduler/sample_waves.h"

#include <cstdint>
#include <iostream>
#include <limits>

using psycles::luisa_backend::detail::scheduler::SampleWaves;

// Compute the next expected span independently from the global linear index.
// A partial plane must never coalesce with the start of the following plane.
bool check(SampleWaves w, std::uint32_t first) {
  const auto total = std::uint64_t{w.pixels} * w.samples;
  const auto cap = std::min<std::uint64_t>(total, w.limit);
  if (cap != w.capacity()) { return false; }
  std::uint64_t next = 0u;
  bool ok = true;
  w.record(first, [&](SampleWaves::Wave wave) {
    if (!w.pixels || !cap) {
      ok = false;
      return;
    }
    const auto pixel = next % w.pixels;
    const auto sample = next / w.pixels;
    const auto lanes = cap < w.pixels
        ? std::min(cap, w.pixels - pixel)
        : std::min(total - next, cap - cap % w.pixels);
    ok &= wave.first_pixel == pixel && wave.first_sample == first + sample &&
          wave.pixel_count == std::min<std::uint64_t>(lanes, w.pixels) &&
          wave.lanes == lanes && wave.lanes > 0 && wave.lanes <= cap;
    next += wave.lanes;
  });
  return ok && next == (cap ? total : 0u);
}

int main() {
  constexpr auto largest = std::numeric_limits<std::uint32_t>::max();
  for (const unsigned limit : {32768u, 131072u}) {
    for (const unsigned pixels : {0u, 1u, 5u, limit / 3u, limit - 1u,
                                  limit, limit + 1u, 3u * limit + 17u, largest}) {
      for (const unsigned samples : {0u, 1u, 2u, 7u}) {
        if (!check({pixels, samples, limit}, 12345u)) {
          std::cerr << "Bad wave at " << pixels << " pixels, " << samples
                    << " samples, limit " << limit << '\n';
          return 1;
        }
      }
    }
  }
  return check({128u, 9u, 0u}, 0u) && check({1u, largest, 32768u}, 0u) ? 0 : 2;
}
