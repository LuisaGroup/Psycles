#include "../src/luisa/path_tracer_backend_policy.h"
#include "../src/luisa/detail/geometry_residency_plan.h"
#include "../src/luisa/scheduler_tiling.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

namespace {

// Placement is independent of array order. Preserve equal-size groups,
// account for local tables, and decline activation on insufficient memory.
constexpr bool check_geometry_residency_plan() {
  using psycles::luisa_backend::detail::plan_geometry_residency;
  constexpr std::uint64_t m = 1u << 20;
  constexpr std::array sizes{80*m, 160*m, 2*m, 80*m, 64*m};
  const auto adaptive = plan_geometry_residency(sizes, 200*m, 70*m, 512*m, true);
  const auto standard = plan_geometry_residency(sizes, 200*m, 70*m, 512*m, false);
  const auto tight = plan_geometry_residency(sizes, 200*m, 12*m, 512*m, true);
  return adaptive.host_threshold == 80*m && adaptive.mapped_bytes == 320*m &&
         adaptive.local_bytes == 66*m && standard.mapped_bytes == 384*m &&
         tight.host_threshold == 64*m && tight.local_bytes == 2*m &&
         !plan_geometry_residency(sizes, 0, 70*m, 512*m, true).host_threshold &&
         !plan_geometry_residency(sizes, 200*m, 70*m, 200*m, true).host_threshold &&
         !plan_geometry_residency(sizes, 390*m, 70*m, 512*m, true).host_threshold;
}
static_assert(check_geometry_residency_plan());
constexpr bool check_intersection_residency() {
  using namespace psycles::luisa_backend::detail;
  constexpr std::uint64_t m = 1u << 20;
  constexpr std::array tables{96*m, 4*m};
  const auto tight = plan_geometry_access(tables, 96*m, 96*m, 100*m - 1, 256*m, false, true);
  const auto shortfall = plan_geometry_access(tables, 96*m, 96*m + 1, 100*m, 256*m, true, true);
  const auto equal = plan_geometry_access(tables, 96*m, 96*m, 100*m, 256*m, false, true);
  const auto priority = plan_geometry_access(std::array{96*m, 64*m, 4*m}, 128*m,
                                             160*m, 132*m, 320*m, true, true);
  return !tight.keep_candidate_local && tight.placement.local_bytes == 4*m &&
         !shortfall.keep_candidate_local && shortfall.placement.mapped_bytes == 192*m &&
         equal.keep_candidate_local && equal.placement.local_bytes == 100*m &&
         equal.placement.mapped_bytes == 96*m && priority.keep_candidate_local &&
         priority.placement.mapped_bytes == 160*m && priority.placement.local_bytes == 132*m &&
         !plan_geometry_access(tables, 96*m, 0, 100*m, 256*m, true, true).placement.host_threshold;
}
static_assert(check_intersection_residency());
static_assert(psycles::luisa_backend::detail::post_geometry_reserve(1u << 20u) >
              psycles::luisa_backend::detail::post_geometry_reserve(1u << 19u));

using psycles::luisa_backend::detail::PixelSampleDispatchPlan;
using psycles::luisa_backend::detail::SchedulerTilePlan;
using psycles::luisa_backend::detail::VspgSampleMilestone;
using psycles::luisa_backend::detail::VspgSampleMilestonePlan;
using psycles::luisa_backend::detail::WavefrontFrameCapacityPlan;
using psycles::luisa_backend::detail::WavefrontPixelOrder;
using psycles::luisa_backend::detail::WavefrontScreenTile;
using psycles::luisa_backend::detail::backend_watchdog_max_pixel_samples;
using psycles::luisa_backend::detail::decode_wavefront_tile_work;
using psycles::luisa_backend::detail::for_each_wavefront_screen_tile;
using psycles::luisa_backend::detail::watchdog_max_pixel_samples_per_dispatch;

void require(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << '\n';
    std::exit(EXIT_FAILURE);
  }
}

void require_exact_tile_cover(
    std::uint32_t width, std::uint32_t height, std::uint32_t first,
    std::uint32_t count, std::uint32_t max_pixel_samples,
    const std::vector<psycles::luisa_backend::detail::SchedulerTile> &tiles) {
  require(!tiles.empty(), "valid tile plan produced no tiles");
  std::vector<std::uint32_t> hit_count(
      static_cast<std::size_t>(width) * height * count, 0u);
  for (const auto &t : tiles) {
    require(t.row_count > 0u && t.pixel_count == t.row_count * width &&
                t.first_pixel == t.first_row * width,
            "tile geometry violated complete-row invariant");
    require(t.first_row + t.row_count <= height, "tile exceeded image height");
    require(t.sample_count > 0u && t.sample_first >= first &&
                t.sample_first + t.sample_count <= first + count,
            "tile exceeded sample range");
    const auto work = static_cast<std::uint64_t>(t.pixel_count) * t.sample_count;
    require(work <= static_cast<std::uint64_t>(max_pixel_samples),
            "tile exceeded watchdog bound");
    for (std::uint32_t r = 0u; r < t.row_count; ++r) {
      for (std::uint32_t x = 0u; x < width; ++x) {
        for (std::uint32_t s = 0u; s < t.sample_count; ++s) {
          const auto px = (t.first_row + r) * width + x;
          const auto so = (t.sample_first - first) + s;
          hit_count[static_cast<std::size_t>(so) * width * height + px] += 1u;
        }
      }
    }
  }
  for (const auto h : hit_count) {
    require(h == 1u, "scheduler tiles missed or duplicated a pixel-sample");
  }
}

void require_screen_tile_order(std::uint32_t width, std::uint32_t height,
                               std::uint32_t edge, std::uint32_t first,
                               std::uint32_t samples, bool spp_inner) {
  std::vector<std::uint32_t> emitted;
  std::vector<std::uint32_t> expected;
  for_each_wavefront_screen_tile(width, height, edge, [&](WavefrontScreenTile tile) {
    require(tile.width && tile.height && tile.x + tile.width <= width &&
                tile.y + tile.height <= height, "screen tile exceeded the film window");
    const auto pixels = tile.width * tile.height;
    for (auto lane = 0u; lane < pixels * samples; ++lane) {
      const auto [pixel, offset] = decode_wavefront_tile_work(lane, pixels, samples, spp_inner);
      const auto local_x = pixel % tile.width;
      const auto x = tile.x + ((tile.y / edge) % 2u ? tile.width - 1u - local_x : local_x);
      const auto y = tile.y + pixel / tile.width;
      emitted.push_back(((first + offset) * height + y) * width + x);
    }
  });
  // Construct the desired sequence directly from screen coordinates, including
  // right-to-left traversal and an independent clipped row/column calculation.
  for (auto y0 = 0u; y0 < height; y0 += edge) {
    for (auto x0 = 0u; x0 < width; x0 += edge) {
      auto visit_pixel = [&](auto fn) {
        for (auto y = y0; y < std::min(y0 + edge, height); ++y) {
          for (auto axis = x0; axis < std::min(x0 + edge, width); ++axis) {
            const auto x = (y0 / edge) % 2u ? width - 1u - axis : axis;
            fn(y * width + x);
          }
        }
      };
      auto record = [&](auto pixel, auto sample) { expected.push_back(sample * height * width + pixel); };
      if (spp_inner) {
        visit_pixel([&](auto pixel) {
          for (auto s = first; s < first + samples; ++s) { record(pixel, s); }
        });
      } else {
        for (auto s = first; s < first + samples; ++s) {
          visit_pixel([&](auto pixel) { record(pixel, s); });
        }
      }
    }
  }
  require(emitted == expected, "entry order or pixel/sample identity changed within a drained tile");
  std::sort(emitted.begin(), emitted.end());
  require(emitted.size() == width * height * samples, "incomplete tile work count");
  for (std::uint32_t i = 0u; i < emitted.size(); ++i) {
    require(emitted[i] == first * width * height + i, "missing or duplicated pixel/sample identity");
  }
}

} // namespace

int main() {
  require(WavefrontPixelOrder::parse("")->mode == WavefrontPixelOrder::current &&
          WavefrontPixelOrder::parse("plane")->mode == WavefrontPixelOrder::plane &&
          WavefrontPixelOrder::parse("tile-spp")->mode == WavefrontPixelOrder::tile_spp &&
          WavefrontPixelOrder::parse("tile-spp")->edge == 0u &&
          WavefrontPixelOrder::parse("drain:128")->edge == 128u &&
          WavefrontPixelOrder::parse("drain-spp:7")->mode == WavefrontPixelOrder::drain_spp &&
          !WavefrontPixelOrder::parse("drain:0") && !WavefrontPixelOrder::parse("drain:4x") &&
          !WavefrontPixelOrder::parse("drain-spp:4294967296"), "wavefront pixel order parsing failed");
  require_screen_tile_order(139u, 135u, 128u, 17u, 3u, true);
  for (auto width : {1u, 7u, 19u}) {
    for (auto height : {1u, 9u, 13u}) {
      for (auto edge : {1u, 4u, 16u}) {
        for (auto samples : {1u, 2u, 3u, 8u}) {
          for (bool spp_inner : {false, true}) {
            require_screen_tile_order(width, height, edge, 17u, samples, spp_inner);
          }
        }
      }
    }
  }
  require(!WavefrontFrameCapacityPlan::make(0u, 1u) &&
              !WavefrontFrameCapacityPlan::make(1u, 0u),
          "empty wavefront capacity domain was accepted");
  constexpr auto full_capacity =
      WavefrontFrameCapacityPlan::make(640u * 480u, 1u << 20u);
  static_assert(full_capacity &&
                full_capacity->effective_capacity == (1u << 20u));

  require(
      backend_watchdog_max_pixel_samples("metal") ==
              watchdog_max_pixel_samples_per_dispatch &&
          backend_watchdog_max_pixel_samples("vk") ==
              watchdog_max_pixel_samples_per_dispatch,
      "a watchdog-managed backend lost its megakernel dispatch bound");
  require(
      backend_watchdog_max_pixel_samples("fallback") ==
              std::numeric_limits<std::uint32_t>::max() &&
          backend_watchdog_max_pixel_samples("hip") ==
              std::numeric_limits<std::uint32_t>::max() &&
          backend_watchdog_max_pixel_samples("dx") ==
              std::numeric_limits<std::uint32_t>::max(),
      "a backend without the watchdog policy was unexpectedly bounded");

  require(SchedulerTilePlan::make_megakernel(0u, 1u, 0u, 1u, 1u).empty(),
          "zero-width tile plan was accepted");
  require(SchedulerTilePlan::make_megakernel(1u, 1u, 0u, 0u, 1u).empty(),
          "zero-sample tile plan was accepted");

  // Contiguous row bands when 1 row * samples <= watchdog bound.
  const auto row_tiled =
      SchedulerTilePlan::make_megakernel(1920u, 1080u, 0u, 16u, 131072u);
  require_exact_tile_cover(1920u, 1080u, 0u, 16u, 131072u, row_tiled);

  // Wide-row sample-splitting fallback when 1 row * samples > watchdog bound.
  const auto wide_tiled =
      SchedulerTilePlan::make_megakernel(8192u, 4u, 10u, 64u, 131072u);
  require_exact_tile_cover(8192u, 4u, 10u, 64u, 131072u, wide_tiled);

  // Wavefront performs zero watchdog slicing when work <= uint32_max.
  const auto wf_single =
      SchedulerTilePlan::make_wavefront(1920u, 1080u, 0u, 256u);
  require(wf_single.size() == 1u && wf_single.front().row_count == 1080u &&
              wf_single.front().sample_count == 256u,
          "wavefront unnecessarily split fits-in-uint32 dispatch");

  // Bijective pixel/sample mapping.
  for (auto pixels = 1u; pixels <= 13u; ++pixels) {
    for (auto samples = 1u; samples <= 13u; ++samples) {
      const auto plan = PixelSampleDispatchPlan::make(pixels, samples);
      require(plan.has_value(), "valid PixelSampleDispatchPlan rejected");
      for (auto work = 0u; work < plan->work_count; ++work) {
        const auto decoded = plan->decode(work);
        require(decoded && plan->encode(decoded->pixel, decoded->sample_offset) == work,
                "pixel/sample decode is not a left inverse");
      }
      require(!plan->decode(plan->work_count) && !plan->encode(pixels, 0u) &&
                  !plan->encode(0u, samples),
              "out-of-domain pixel/sample coordinates were accepted");
    }
  }

  constexpr auto max_sample = std::numeric_limits<std::uint32_t>::max();
  require(VspgSampleMilestonePlan::make(max_sample - 3u, 4u, 0u, 16u).empty(),
          "overflowing half-open interval was accepted");
  require(VspgSampleMilestonePlan::make(0u, 2u, 7u, 8u).empty(),
          "VSPG plan exceeded total samples");

  const auto guided = VspgSampleMilestonePlan::make(0u, 8u, 0u, 8u);
  require(guided.size() == 4u, "power-of-two VSPG schedule was not split");
  constexpr std::array expected_counts{1u, 1u, 2u, 4u};
  constexpr std::array expected_filter{true, true, true, false};
  std::uint32_t guided_first = 0u;
  for (std::size_t index = 0u; index < expected_counts.size(); ++index) {
    require(guided[index].first == guided_first &&
                guided[index].count == expected_counts[index] &&
                guided[index].filter_volume_guiding == expected_filter[index],
            "canonical VSPG update schedule changed");
    guided_first += expected_counts[index];
  }

  const auto resumed = VspgSampleMilestonePlan::make(17u, 5u, 3u, 8u);
  require(resumed.size() == 2u && resumed[0].first == 17u &&
              resumed[0].count == 1u && resumed[0].filter_volume_guiding &&
              resumed[1].first == 18u && resumed[1].count == 4u &&
              !resumed[1].filter_volume_guiding,
          "resumed VSPG schedule lost its cumulative boundary");

  std::cout << "All scheduler tiling and dispatch invariants passed.\n";
  return EXIT_SUCCESS;
}
