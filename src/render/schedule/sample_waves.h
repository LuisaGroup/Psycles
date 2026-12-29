#pragma once

#include <algorithm>
#include <cstdint>

namespace psycles::render::detail::scheduler {

// Plane-major work for subpaths. Pack whole sample planes when they fit,
// otherwise emit consecutive pixel spans of a single plane. The caller
// derives any auxiliary capacities (shifted paths, shadows) from capacity().
struct SampleWaves {
  std::uint32_t pixels;
  std::uint32_t samples;
  std::uint32_t limit;

  // Serial walks assign one writer to a pixel at a time. Staged walks
  // can admit independent sample planes into the same bounded dispatch.
  [[nodiscard]] static constexpr SampleWaves for_paths(
      std::uint32_t pixels, std::uint32_t samples, std::uint32_t limit,
      bool staged) noexcept {
    return {pixels, samples, staged ? limit : std::min(limit, pixels)};
  }

  [[nodiscard]] constexpr std::uint32_t capacity() const noexcept {
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(std::uint64_t{pixels} * samples, limit));
  }

  struct Wave {
    std::uint32_t first_sample;
    std::uint32_t first_pixel;
    std::uint32_t pixel_count;
    std::uint32_t lanes;
  };

  template<typename Record>
  void record(std::uint32_t first, Record &&emit) const {
    const auto cap = capacity();
    if (!cap) { return; }
    const auto planes = std::max(1u, cap / pixels);
    for (std::uint32_t s = 0u; s < samples;) {
      const auto batch = std::min(planes, samples - s);
      for (std::uint32_t p = 0u; p < pixels;) {
        const auto count = std::min(cap, pixels - p);
        emit(Wave{first + s, p, count, count * batch});
        p += count;
      }
      s += batch;
    }
  }
};

} // namespace psycles::render::detail::scheduler
