#pragma once

#include <cstdint>
#include <optional>

namespace psycles::render {

// Host decisions made before recording. These values never become kernel
// arguments. One recording, including all its outlined functions, uses one
// immutable snapshot.
struct RecordingOptions {
  // 80-96 byte closures occupy more registers than compact 64 byte closures.
  // Zero selects indexed storage. The volume limit excludes the terminator.
  std::uint32_t closure_ssa_slots{1u};
  std::uint32_t compact_closure_ssa_slots{2u};
  std::uint32_t volume_stack_ssa_entries{2u};
  bool optional_light_passes{false};

  // Above this light count the upload may build a BVH. The recorder uses
  // the actual uploaded layout, including any fallback to a linear scan.
  std::uint32_t intersectable_light_bvh_threshold{16u};

  // 0 uses direct atomics, 1 reduces a whole warp at one pixel, 2 also
  // combines adjacent matching lanes. An unset value follows pixel order.
  std::optional<std::uint32_t> film_warp_aggregation;

  [[nodiscard]] constexpr RecordingOptions for_pixel_order(
      bool adjacent_samples) const noexcept {
    auto resolved = *this;
    resolved.film_warp_aggregation =
        film_warp_aggregation.value_or(adjacent_samples ? 2u : 0u);
    return resolved;
  }
};

} // namespace psycles::render
