#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {

struct WavefrontPixelOrder {
  enum Mode { current, plane, tile_spp, drain, drain_spp };
  Mode mode{current};
  std::uint32_t edge{};

  [[nodiscard]] static std::optional<WavefrontPixelOrder> parse(std::string_view value) {
    if (value.empty() || value == "current") { return WavefrontPixelOrder{}; }
    if (value == "plane") { return WavefrontPixelOrder{plane}; }
    if (value == "tile-spp") { return WavefrontPixelOrder{tile_spp}; }
    Mode mode;
    if (value.starts_with("drain:")) {
      mode = drain;
      value.remove_prefix(6u);
    } else if (value.starts_with("drain-spp:")) {
      mode = drain_spp;
      value.remove_prefix(10u);
    } else {
      return std::nullopt;
    }
    std::uint32_t edge{};
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, edge);
    if (result.ec != std::errc{} || result.ptr != end || !edge) { return std::nullopt; }
    return WavefrontPixelOrder{mode, edge};
  }
};

struct WavefrontScreenTile {
  std::uint32_t x{}, y{}, width{}, height{};
};

// Effective soft-tile edge for the non-drained wavefront pixel order. Shared
// between AST construction and host fast-division parameter preparation so
// both always observe the same value.
[[nodiscard]] inline std::uint32_t
soft_tile_edge_host() noexcept {
  constexpr std::uint32_t default_edge = 128u;
  if (const auto *value = std::getenv("PSYCLES_WAVEFRONT_SOFT_TILE")) {
    const std::string_view setting{value};
    std::uint32_t requested = 0u;
    const auto end = setting.data() + setting.size();
    const auto parsed = std::from_chars(setting.data(), end, requested);
    if (parsed.ec == std::errc{} && parsed.ptr == end && requested &&
        requested <= default_edge) {
      return requested;
    }
  }
  return default_edge;
}

// The same integer map is used to emit the device expression and check every
// (local pixel, epoch-relative sample) pair on the CPU.
template<typename UInt>
[[nodiscard]] std::pair<UInt, UInt> decode_wavefront_tile_work(
    const UInt &linear, const UInt &pixels, const UInt &samples, bool spp_inner) {
  if (spp_inner) {
    const auto pixel = linear / samples;
    return {pixel, linear - pixel * samples};
  }
  const auto sample = linear / pixels;
  return {linear - sample * pixels, sample};
}

// Match both the band order and the clipped final column of the serpentine
// camera-ray admission map. Keeping only the current rectangle permits edge 1
// without allocating a host vector for every pixel in a large film.
template<typename Visit>
void for_each_wavefront_screen_tile(std::uint32_t width, std::uint32_t height,
                                    std::uint32_t edge, Visit &&visit) {
  if (!width || !height || !edge) { return; }
  bool reverse = false;
  for (std::uint32_t y = 0u; y < height; reverse = !reverse) {
    const auto h = std::min(edge, height - y);
    for (std::uint32_t offset = 0u; offset < width;) {
      const auto w = std::min(edge, width - offset);
      const auto x = reverse ? width - offset - w : offset;
      visit(WavefrontScreenTile{x, y, w, h});
      offset += w;
    }
    y += h;
  }
}

struct VspgSampleMilestone {
  std::uint32_t first{};
  std::uint32_t count{};
  bool filter_volume_guiding{false};
};

// Effective per-dispatch coroutine slot capacity requested by the host
// wavefront scheduler configuration.
struct WavefrontFrameCapacityPlan {
  std::uint32_t effective_capacity{};

  [[nodiscard]] static constexpr std::optional<WavefrontFrameCapacityPlan>
  make(std::uint64_t pixel_count, std::uint32_t requested_capacity) noexcept {
    if (pixel_count == 0u || requested_capacity == 0u) {
      return std::nullopt;
    }
    return WavefrontFrameCapacityPlan{.effective_capacity = requested_capacity};
  }
};

struct PixelSampleDispatchIndex {
  std::uint32_t pixel{};
  std::uint32_t sample_offset{};
};

// A sample-major flattening of the Cartesian product
//
//   [0, pixel_count) x [0, sample_count).
//
// The bijection is
//
//   work = sample_offset * pixel_count + pixel,
//
// with inverse pixel = work % pixel_count and
// sample_offset = work / pixel_count. Adjacent work items therefore visit
// distinct pixels before advancing to the next sample plane, which avoids
// concentrating same-pixel film atomics in one hardware wave. The checked
// host plan is also the single source of truth for the device mapping.
struct PixelSampleDispatchPlan {
  std::uint32_t pixel_count{};
  std::uint32_t sample_count{};
  std::uint32_t work_count{};

  [[nodiscard]] static constexpr std::optional<PixelSampleDispatchPlan>
  make(std::uint32_t pixels, std::uint32_t samples) noexcept {
    if (pixels == 0u || samples == 0u) {
      return std::nullopt;
    }
    const auto work =
        static_cast<std::uint64_t>(pixels) * static_cast<std::uint64_t>(samples);
    if (work >
        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
      return std::nullopt;
    }
    return PixelSampleDispatchPlan{
        .pixel_count = pixels,
        .sample_count = samples,
        .work_count = static_cast<std::uint32_t>(work)};
  }

  // A film may exceed the 32-bit work index of a single dispatch. Consume
  // whole sample planes, preserving the absolute sample range and executing
  // the guiding filter only at the integrator's original milestone.
  template<typename Milestone>
  [[nodiscard]] static constexpr std::optional<Milestone>
  take_batch(std::span<Milestone> &pending, std::uint64_t pixels,
             bool separate_samples = false) noexcept {
    constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
    if (pending.empty() || pixels == 0u || pixels > limit) {
      return std::nullopt;
    }
    auto &front = pending.front();
    if (front.count == 0u || front.first > limit - front.count) {
      return std::nullopt;
    }
    auto batch = front;
    if (separate_samples && batch.count > 1u) {
      // A nonlinear sensor operation must observe a complete individual
      // sample. Leave the original volume-guiding filter on the last plane.
      batch.count = 1u;
      batch.filter_volume_guiding = false;
      ++front.first;
      --front.count;
    } else if (make(static_cast<std::uint32_t>(pixels), batch.count)) {
      pending = pending.subspan(1u);
    } else {
      batch.count = static_cast<std::uint32_t>(limit / pixels);
      batch.filter_volume_guiding = false;
      front.first += batch.count;
      front.count -= batch.count;
    }
    return batch;
  }

  [[nodiscard]] constexpr std::optional<PixelSampleDispatchIndex>
  decode(std::uint32_t work) const noexcept {
    if (pixel_count == 0u || sample_count == 0u || work >= work_count) {
      return std::nullopt;
    }
    return PixelSampleDispatchIndex{
        .pixel = work % pixel_count, .sample_offset = work / pixel_count};
  }

  [[nodiscard]] constexpr std::optional<std::uint32_t>
  encode(std::uint32_t pixel, std::uint32_t sample_offset) const noexcept {
    if (pixel >= pixel_count || sample_offset >= sample_count) {
      return std::nullopt;
    }
    return sample_offset * pixel_count + pixel;
  }
};

// Splits a sample interval [sample_first, sample_first + sample_count) along
// volumetric statistical guiding (VSPG) power-of-two sample milestones (1, 2, 4,
// 8, ...) without dividing at arbitrary dispatch boundaries.
struct VspgSampleMilestonePlan {
  [[nodiscard]] static std::uint32_t
  next_milestone(std::uint32_t rendered_samples) noexcept {
    if (rendered_samples == 0u) {
      return 1u;
    }
    std::uint64_t milestone = 1u;
    while (milestone <= rendered_samples &&
           milestone <=
               static_cast<std::uint64_t>(
                   std::numeric_limits<std::uint32_t>::max())) {
      milestone <<= 1u;
    }
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(
        milestone, std::numeric_limits<std::uint32_t>::max()));
  }

  [[nodiscard]] static std::vector<VspgSampleMilestone>
  make(std::uint32_t sample_first, std::uint32_t sample_count,
       std::uint32_t rendered_samples, std::uint32_t total_samples) {
    if (sample_count == 0u || total_samples == 0u) {
      return {};
    }
    const auto end_sample =
        static_cast<std::uint64_t>(sample_first) +
        static_cast<std::uint64_t>(sample_count);
    const auto end_rendered =
        static_cast<std::uint64_t>(rendered_samples) +
        static_cast<std::uint64_t>(sample_count);
    if (end_sample >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::uint32_t>::max()) ||
        end_rendered > static_cast<std::uint64_t>(total_samples)) {
      return {};
    }
    std::vector<VspgSampleMilestone> batches;
    auto cursor = sample_first;
    auto remaining = sample_count;
    auto rendered = rendered_samples;
    while (remaining != 0u) {
      const auto milestone = next_milestone(rendered);
      const auto until_milestone =
          milestone > rendered ? (milestone - rendered) : remaining;
      const auto count = std::min(remaining, until_milestone);
      const auto rendered_after =
          static_cast<std::uint64_t>(rendered) +
          static_cast<std::uint64_t>(count);
      const bool hit_milestone =
          rendered_after >= static_cast<std::uint64_t>(milestone);
      const bool has_remaining_total =
          rendered_after < static_cast<std::uint64_t>(total_samples);
      batches.push_back(VspgSampleMilestone{
          .first = cursor,
          .count = count,
          .filter_volume_guiding = hit_milestone && has_remaining_total});
      cursor += count;
      remaining -= count;
      rendered = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          rendered_after, std::numeric_limits<std::uint32_t>::max()));
    }
    return batches;
  }
};

struct SchedulerTile {
  std::uint32_t first_row{};
  std::uint32_t row_count{};
  std::uint32_t first_pixel{};
  std::uint32_t pixel_count{};
  std::uint32_t sample_first{};
  std::uint32_t sample_count{};
};

// Scheduler-owned internal dispatch tiling.
// Megakernels use row bands (with sample-slice fallback if even 1 row * samples
// exceeds the GPU watchdog bound) so every finite render extent makes bounded
// forward progress. Wavefront schedulers perform zero watchdog slicing and split
// only when the 32-bit work count (width * height * samples) overflows uint32.
struct SchedulerTilePlan {
  [[nodiscard]] static std::vector<SchedulerTile>
  make_megakernel(std::uint32_t width, std::uint32_t height,
                  std::uint32_t sample_first, std::uint32_t sample_count,
                  std::uint32_t max_pixel_samples) {
    if (width == 0u || height == 0u || sample_count == 0u ||
        max_pixel_samples == 0u) {
      return {};
    }
    const auto pixel_count =
        static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
    const auto end_sample =
        static_cast<std::uint64_t>(sample_first) +
        static_cast<std::uint64_t>(sample_count);
    if (pixel_count >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::uint32_t>::max()) ||
        end_sample >
            static_cast<std::uint64_t>(
                std::numeric_limits<std::uint32_t>::max())) {
      return {};
    }
    const auto bound = static_cast<std::uint64_t>(max_pixel_samples);
    const auto width_u64 = static_cast<std::uint64_t>(width);
    const auto work_per_row =
        width_u64 * static_cast<std::uint64_t>(sample_count);
    std::vector<SchedulerTile> tiles;
    if (work_per_row <= bound) {
      const auto max_rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          height, std::max<std::uint64_t>(1u, bound / work_per_row)));
      for (std::uint32_t row = 0u; row < height; row += max_rows) {
        const auto rows = std::min(max_rows, height - row);
        tiles.push_back(SchedulerTile{
            .first_row = row,
            .row_count = rows,
            .first_pixel = row * width,
            .pixel_count = rows * width,
            .sample_first = sample_first,
            .sample_count = sample_count});
      }
      return tiles;
    }
    // Even 1 complete row * all samples exceeds `bound`: split sample_count
    // into slices so every row band still covers all pixels cleanly without
    // sub-row partial buffer views.
    const auto max_slice_samples = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(
            sample_count, std::max<std::uint64_t>(1u, bound / width_u64)));
    for (std::uint32_t s_off = 0u; s_off < sample_count;
         s_off += max_slice_samples) {
      const auto slice_spp =
          std::min(max_slice_samples, sample_count - s_off);
      const auto slice_work_per_row =
          width_u64 * static_cast<std::uint64_t>(slice_spp);
      const auto max_rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          height, std::max<std::uint64_t>(1u, bound / slice_work_per_row)));
      for (std::uint32_t row = 0u; row < height; row += max_rows) {
        const auto rows = std::min(max_rows, height - row);
        tiles.push_back(SchedulerTile{
            .first_row = row,
            .row_count = rows,
            .first_pixel = row * width,
            .pixel_count = rows * width,
            .sample_first = sample_first + s_off,
            .sample_count = slice_spp});
      }
    }
    return tiles;
  }

  [[nodiscard]] static std::vector<SchedulerTile>
  make_wavefront(std::uint32_t width, std::uint32_t height,
                 std::uint32_t sample_first, std::uint32_t sample_count) {
    return make_megakernel(width, height, sample_first, sample_count,
                           std::numeric_limits<std::uint32_t>::max());
  }
};

} // namespace psycles::luisa_backend::detail
